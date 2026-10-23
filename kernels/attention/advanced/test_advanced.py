import math

import pytest
import torch

from kernels.attention.advanced import ragged, training

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def dense_reference(q, k, v, causal, keep=None, dropout_p=0.0):
    group = q.shape[1] // k.shape[1]
    keys, values = (x.double().repeat_interleave(group, dim=1) for x in (k, v))
    scores = (q.double() @ keys.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        nq, nk = q.shape[2], k.shape[2]
        mask = (
            torch.arange(nk, device=q.device)[None, :]
            <= nk - nq + torch.arange(nq, device=q.device)[:, None]
        )
        scores = scores.masked_fill(~mask, -float("inf"))
    # Avoid NaN derivatives for entirely masked rows.
    valid = scores.ne(-float("inf")).any(-1, keepdim=True)
    scores = torch.where(valid, scores, 0.0)
    p = scores.softmax(-1) * valid
    if keep is not None:
        p = p * keep.ne(0) / (1 - dropout_p)
    return p @ values


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 2, 7, 9, 17, 11),
        (1, 2, 1, 9, 3, 33, 65),
        (1, 2, 2, 5, 33, 128, 128),
        (1, 1, 1, 3, 0, 7, 5),
        (1, 2, 1, 0, 3, 7, 5),
    ],
)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dropout_p", [0.0, 0.25])
def test_training(shape, causal, dropout_p):
    b, hq, hkv, nq, nk, d, dv = shape
    torch.manual_seed(123)
    q, k, v = [
        torch.randn(s, device="cuda")
        for s in ((b, hq, nq, d), (b, hkv, nk, d), (b, hkv, nk, dv))
    ]
    keep = (
        (torch.rand(b, hq, nq, nk, device="cuda") > 0.25).to(torch.uint8)
        if dropout_p
        else None
    )
    dout = torch.randn(b, hq, nq, dv, device="cuda")
    ref_inputs = [x.double().requires_grad_() for x in (q, k, v)]
    ref = dense_reference(*ref_inputs, causal, keep, dropout_p)
    expected = torch.autograd.grad(ref, ref_inputs, dout.double())
    workspace = training.prepare(q, k, v)
    actual = training.forward(
        q, k, v, causal=causal, keep=keep, dropout_p=dropout_p, workspace=workspace
    )
    grads = training.backward(
        q,
        k,
        v,
        dout,
        causal=causal,
        keep=keep,
        dropout_p=dropout_p,
        workspace=workspace,
    )
    torch.testing.assert_close(actual, ref.float(), atol=3e-5, rtol=3e-5)
    for grad, want in zip(grads, expected):
        torch.testing.assert_close(grad, want.float(), atol=6e-5, rtol=6e-5)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("splits", [1, 3, 16])
def test_ragged(paged, causal, splits):
    torch.manual_seed(123)
    qo, ko = [0, 3, 3, 8, 9], [0, 5, 5, 7, 40]
    hq, hkv, d, dv = 4, 2, 17, 33
    q = torch.randn(qo[-1], hq, d, device="cuda")
    flatk, flatv = [torch.randn(ko[-1], hkv, c, device="cuda") for c in (d, dv)]
    if paged:
        size = 4
        table = [
            [4, 1, -1, -1, -1, -1, -1, -1, -1],
            [-1] * 9,
            [7, -1, -1, -1, -1, -1, -1, -1, -1],
            [12, 2, 6, 0, 3, 8, 5, 11, 9],
        ]
        k, v = [
            torch.full((13, size, hkv, c), float("nan"), device="cuda") for c in (d, dv)
        ]
        for b in range(4):
            for j in range(ko[b + 1] - ko[b]):
                k[table[b][j // size], j % size] = flatk[ko[b] + j]
                v[table[b][j // size], j % size] = flatv[ko[b] + j]
        workspace = ragged.prepare(
            q, k, v, qo, pages=table, key_lengths=[5, 0, 2, 33], splits=splits
        )
    else:
        k, v = flatk, flatv
        workspace = ragged.prepare(q, k, v, qo, key_offsets=ko, splits=splits)
    guard = torch.full((q.shape[0] * hq * dv + 2,), float("nan"), device="cuda")
    out = guard[1:-1].reshape(q.shape[0], hq, dv)
    ragged.attention(q, k, v, workspace, causal=causal, out=out)
    for b in range(4):
        inputs = [
            x[lo:hi].transpose(0, 1)[None]
            for x, lo, hi in (
                (q, qo[b], qo[b + 1]),
                (flatk, ko[b], ko[b + 1]),
                (flatv, ko[b], ko[b + 1]),
            )
        ]
        want = dense_reference(*inputs, causal)[0].transpose(0, 1).float()
        torch.testing.assert_close(out[qo[b] : qo[b + 1]], want, atol=3e-5, rtol=3e-5)
    assert torch.isnan(guard[[0, -1]]).all()


@pytest.mark.parametrize("splits", [1, 3, 16])
def test_empty_and_large_common_score(splits):
    q = torch.full((1, 2, 1), 1e10, device="cuda")
    k = torch.full((4, 1, 1), 1e10, device="cuda")
    v = torch.tensor([0.0, 0.0, 0.0, 4.0], device="cuda").reshape(4, 1, 1)
    workspace = ragged.prepare(q, k, v, [0, 1], key_offsets=[0, 4], splits=splits)
    torch.testing.assert_close(
        ragged.attention(q, k, v, workspace),
        torch.ones(1, 2, 1, device="cuda"),
        atol=0,
        rtol=0,
    )
    workspace = ragged.prepare(
        q, k[:0], v[:0], [0, 1], key_offsets=[0, 0], splits=splits
    )
    assert (ragged.attention(q, k[:0], v[:0], workspace) == 0).all()


def test_rejections_and_stream():
    q = torch.ones(1, 2, 3, 8, device="cuda")
    k = v = torch.ones(1, 1, 5, 8, device="cuda")
    with pytest.raises(ValueError):
        training.forward(q, k, v, dropout_p=0.5)
    with pytest.raises(ValueError):
        training.backward(q, k, v, q, gradients=(q, k, v))
    with pytest.raises(ValueError):
        training.forward(q.half(), k.half(), v.half())
    packed = [x[0].transpose(0, 1).contiguous() for x in (q, k, v)]
    with pytest.raises(ValueError):
        ragged.prepare(*packed, [0, 4], key_offsets=[0, 5])
    with pytest.raises(ValueError):
        ragged.prepare(*packed, [0, 3], key_offsets=[0, 5], splits=0)
    pages = k.reshape(1, 5, 1, 8)
    with pytest.raises(ValueError):
        ragged.prepare(packed[0], pages, pages, [0, 3], pages=[[1]], key_lengths=[1])
    with torch.cuda.stream(torch.cuda.Stream()):
        q1, k1, v1 = q * 2, k * 3, v * 4
        torch.testing.assert_close(
            training.forward(q1, k1, v1), dense_reference(q1, k1, v1, False).float()
        )
        packed = [x[0].transpose(0, 1).contiguous() for x in (q1, k1, v1)]
        workspace = ragged.prepare(*packed, [0, 3], key_offsets=[0, 5], splits=3)
        torch.testing.assert_close(
            ragged.attention(*packed, workspace),
            torch.full((3, 2, 8), 4.0, device="cuda"),
        )
    torch.cuda.synchronize()
