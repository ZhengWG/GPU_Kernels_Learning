import pytest
import torch

from kernels.attention.fused_training.reference import inputs, reference
from kernels.attention.fused_training.run import backward, forward, prepare

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "bshd", "slice"])
@pytest.mark.parametrize(
    "causal,p", [(False, 0), (True, 0), (True, 0.25), (False, 0.7)]
)
def test_reference(dtype, layout, causal, p):
    q, k, v = inputs(dtype, layout)
    go = torch.randn(*q.shape[:3], v.shape[-1], device="cuda")
    out, state = forward(q, k, v, causal=causal, dropout_p=p, seed=711, offset=13)
    grads = backward(q, k, v, go, state)
    expected, expected_grads = reference(q, k, v, go, causal, p, 711, 13)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.double(), expected, atol=3e-5, rtol=3e-5)
    for actual, gold in zip(grads, expected_grads):
        torch.testing.assert_close(actual.double(), gold, atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize(
    "nq,nk,d,dv",
    [(0, 9, 1, 128), (5, 0, 128, 1), (9, 3, 3, 7), (1, 1, 128, 128), (17, 19, 65, 33)],
)
def test_boundaries(nq, nk, d, dv):
    q, k, v = inputs(torch.float32, "contiguous", b=2, nq=nq, nk=nk, d=d, dv=dv)
    go = torch.randn(*q.shape[:3], dv, device="cuda")
    out, state = forward(q, k, v, causal=True, dropout_p=0.2, seed=3)
    grads = backward(q, k, v, go, state)
    gold, gg = reference(q, k, v, go, True, 0.2, 3, 0)
    torch.testing.assert_close(out.double(), gold, atol=5e-5, rtol=5e-5)
    for actual, expected in zip(grads, gg):
        torch.testing.assert_close(actual.double(), expected, atol=8e-5, rtol=8e-5)


def test_large_common_score():
    q = torch.full((1, 1, 3, 1), 1e10, device="cuda")
    k = torch.full((1, 1, 4, 1), 1e10, device="cuda")
    v = torch.arange(4, device="cuda", dtype=torch.float32).view(1, 1, 4, 1)
    out, state = forward(q, k, v)
    assert torch.equal(out, torch.full_like(out, 1.5))
    dq, dk, dv = backward(q, k, v, torch.ones_like(out), state)
    # Cancellation of O(1e10) terms is ill-conditioned in FP32, even when the
    # exact dQ is zero. Bound error by term scale, not by the zero result.
    gold, gradients = reference(q, k, v, torch.ones_like(out), False, 0, 0, 0)
    torch.testing.assert_close(out.double(), gold, atol=0, rtol=0)
    assert (dq.double() - gradients[0]).abs().max() / 1e10 < 2e-7
    torch.testing.assert_close(dk.double(), gradients[1], atol=0, rtol=2e-7)
    torch.testing.assert_close(dv.double(), gradients[2], atol=0, rtol=2e-7)


def test_memory_graph_and_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        q, k, v = inputs(torch.bfloat16, "bshd", nq=13, nk=19)
        state = prepare(q, k, v)
        assert state.auxiliary_bytes == 12 * q.shape[0] * q.shape[1] * q.shape[2]
        out, state = forward(q, k, v, workspace=state, dropout_p=0.3, seed=41)
        go = torch.randn_like(out)
        grads = backward(q, k, v, go, state)
        expected = [out.clone(), *[t.clone() for t in grads]]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward(q, k, v, workspace=state, dropout_p=0.3, seed=41)
            backward(q, k, v, go, state, gradients=grads)
        graph.replay()
        for a, b in zip((out, *grads), expected):
            assert torch.equal(a, b)


def test_logical_rng_independent_of_strides():
    q, k, v = inputs(torch.float16, "contiguous", hq=6, hkv=2)
    options = {"seed": 812, "offset": 2**32 + 3, "dropout_p": 0.4, "causal": True}
    a, state = forward(q, k, v, **options)
    go = torch.randn_like(a)
    grads = backward(q, k, v, go, state)
    strided = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v)]
    b, other = forward(*strided, **options)
    assert torch.equal(a, b)
    for x, y in zip(grads, backward(*strided, go, other)):
        assert torch.equal(x, y)


def test_guards():
    q, k, v = inputs(torch.float32, "contiguous")
    state = prepare(q, k, v)
    go = torch.zeros_like(state.output)
    with pytest.raises(ValueError):
        backward(q, k, v, go, state)
    with pytest.raises(ValueError):
        forward(
            q.expand(2, -1, -1, -1), k.expand(2, -1, -1, -1), v.expand(2, -1, -1, -1)
        )
    with pytest.raises(ValueError):
        forward(q, k, v, dropout_p=1)
    with pytest.raises(ValueError):
        forward(q, k, v, seed=-1)
    _out, state = forward(q, k, v)
    with pytest.raises(ValueError):
        backward(q, k, v, go.half(), state)
    with pytest.raises(ValueError):
        backward(q, k, v, go, state, gradients=(q, None, None))
    state.output.add_(1)
    with pytest.raises(ValueError):
        backward(q, k, v, go, state)
    _, state = forward(q, k, v)
    q.add_(1)
    with pytest.raises(ValueError):
        backward(q, k, v, go, state)
