import pytest
import torch

from kernels.gemm.hopper.run import gemm, prepare

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "shape", [(64, 8, 16), (128, 24, 48), (192, 64, 128), (64, 8, 1024)]
)
@pytest.mark.parametrize("tma", [False, True])
def test_random(shape, tma):
    m, n, k = shape
    torch.manual_seed(123)
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(n, k, device="cuda", dtype=torch.float16)
    actual = gemm(a, b, tma=tma)
    torch.testing.assert_close(
        actual.double(), a.double() @ b.double().T, atol=2e-4, rtol=2e-4
    )


@pytest.mark.parametrize("tma", [False, True])
def test_coordinates(tma):
    # Non-symmetric values expose swapped fragments, rows and K halves.
    a = torch.arange(64 * 16, device="cuda").reshape(64, 16).remainder(31).half()
    b = torch.arange(8 * 16, device="cuda").reshape(8, 16).remainder(7).half()
    assert torch.equal(gemm(a, b, tma=tma).double(), a.double() @ b.double().T)


def test_reuse_graph_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        a = torch.randn(128, 64, device="cuda", dtype=torch.float16)
        b = torch.randn(16, 64, device="cuda", dtype=torch.float16)
        maps = prepare(a, b)
        out = gemm(a, b, maps=maps)
        expected = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gemm(a, b, maps=maps, out=out)
        graph.replay()
        assert torch.equal(out, expected)
        a.zero_()
        assert torch.equal(gemm(a, b, maps=maps), torch.zeros_like(out))


def test_guards():
    a = torch.ones(64, 16, device="cuda", dtype=torch.float16)
    b = torch.ones(8, 16, device="cuda", dtype=torch.float16)
    maps = prepare(a, b)
    for aa, bb in [
        (a[:63], b),
        (a, b[:7]),
        (a[:, :15].contiguous(), b[:, :15].contiguous()),
        (a.float(), b.float()),
        (a.T, b),
    ]:
        with pytest.raises(ValueError):
            gemm(aa, bb)
    with pytest.raises(ValueError):
        gemm(a.clone(), b, maps=maps)
    with pytest.raises(ValueError):
        gemm(a, b, out=a[:, :8])
