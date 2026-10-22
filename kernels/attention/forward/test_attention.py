import math

import pytest
import torch

from kernels.attention.forward.run import attention, prepare

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def reference(q, k, v, causal, qlens, klens):
    b, hq, nq, d = q.shape
    nk, group = k.shape[2], hq // k.shape[1]
    keys, values = (
        k.double().repeat_interleave(group, dim=1),
        v.double().repeat_interleave(group, dim=1),
    )
    scores = (q.double() @ keys.transpose(-1, -2)) / math.sqrt(d)
    qi = torch.arange(nq, device=q.device)[None, :, None]
    kj = torch.arange(nk, device=q.device)[None, None, :]
    ql = torch.tensor(qlens, device=q.device)[:, None, None]
    kl = torch.tensor(klens, device=q.device)[:, None, None]
    mask = (qi < ql) & (kj < kl)
    if causal:
        mask &= kj <= kl - ql + qi
    probabilities = torch.nan_to_num(
        scores.masked_fill(~mask[:, None], -float("inf")).softmax(-1)
    )
    return (probabilities @ values).to(q.dtype)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1, 1, 1, 1, 1),
        (2, 4, 2, 7, 9, 17, 11),
        (1, 4, 1, 1, 65, 64, 32),
        (1, 2, 1, 9, 3, 33, 65),
        (1, 2, 2, 5, 33, 128, 128),
        (1, 1, 1, 0, 3, 7, 5),
        (1, 1, 1, 3, 0, 7, 5),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("version", ["split", "online", "tiled"])
def test_forward(shape, dtype, causal, version):
    b, hq, hkv, nq, nk, d, dv = shape
    torch.manual_seed(123)
    q, k, v = [
        torch.randn(s, device="cuda", dtype=dtype)
        for s in ((b, hq, nq, d), (b, hkv, nk, d), (b, hkv, nk, dv))
    ]
    workspace = prepare(q, k, v, split=version == "split")
    out = attention(q, k, v, causal=causal, version=version, workspace=workspace)
    expected = reference(q, k, v, causal, [nq] * b, [nk] * b)
    tolerance = 2e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(out, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("version", ["split", "online", "tiled"])
def test_variable_lengths(version):
    torch.manual_seed(123)
    q = torch.randn(3, 4, 7, 17, device="cuda")
    k, v = (torch.randn(3, 2, 9, d, device="cuda") for d in (17, 11))
    qlens, klens = [7, 3, 0], [3, 5, 0]
    workspace = prepare(
        q, k, v, split=version == "split", query_lengths=qlens, key_lengths=klens
    )
    storage = torch.full(
        (q.shape[0] * q.shape[1] * q.shape[2] * v.shape[-1] + 2,),
        float("nan"),
        device="cuda",
    )
    out = storage[1:-1].reshape(3, 4, 7, 11)
    attention(q, k, v, causal=True, version=version, workspace=workspace, out=out)
    torch.testing.assert_close(
        out, reference(q, k, v, True, qlens, klens), atol=2e-5, rtol=2e-5
    )
    assert (out[2] == 0).all()
    assert torch.isnan(storage[[0, -1]]).all()


def test_rejections_and_stream():
    q = torch.ones(1, 4, 3, 8, device="cuda")
    k, v = (torch.ones(1, 2, 5, 8, device="cuda") for _ in range(2))
    with pytest.raises(ValueError):
        attention(q.double(), k.double(), v.double())
    with pytest.raises(ValueError):
        attention(q, k, v, out=q)
    with pytest.raises(ValueError):
        prepare(q, k, v, key_lengths=[6])
    with pytest.raises(ValueError):
        attention(q, k, v, version="split", workspace=prepare(q, k, v))
    with torch.cuda.stream(torch.cuda.Stream()):
        a, b, c = q * 2, k * 3, v * 4
        torch.testing.assert_close(
            attention(a, b, c),
            reference(a, b, c, False, [3], [5]),
            atol=2e-5,
            rtol=2e-5,
        )
    torch.cuda.synchronize()


@pytest.mark.parametrize("version", ["split", "online", "tiled"])
@pytest.mark.parametrize("large", [False, True])
def test_equal_and_large_scores(version, large):
    torch.manual_seed(123)
    q = torch.zeros(1, 2, 5, 33, device="cuda")
    k = torch.randn(1, 1, 37, 33, device="cuda")
    v = torch.randn(1, 1, 37, 17, device="cuda")
    if large:
        q = torch.randn_like(q) * 50
        k *= 50
    actual = attention(q, k, v, version=version)
    expected = reference(q, k, v, False, [5], [37])
    torch.testing.assert_close(
        actual, expected, atol=2e-4 if large else 2e-5, rtol=2e-4 if large else 2e-5
    )
