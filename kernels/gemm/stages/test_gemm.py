import pytest
import torch

from kernels.gemm.stages.run import gemm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    "shape",
    [
        (0, 3, 7),
        (3, 0, 7),
        (3, 7, 0),
        (1, 1, 1),
        (3, 5, 7),
        (16, 16, 16),
        (17, 33, 15),
        (65, 37, 33),
        (128, 128, 128),
        (32, 64, 513),
    ],
)
@pytest.mark.parametrize("version", ["direct", "shared", "register", "async", "wmma"])
def test_shapes_and_tails(shape, version):
    m, n, k = shape
    torch.manual_seed(123)
    dtype = torch.float16 if version == "wmma" else torch.float32
    a, b = (
        torch.randn(m, k, device="cuda", dtype=dtype),
        torch.randn(k, n, device="cuda", dtype=dtype),
    )
    storage = torch.full((m * n + 2,), float("nan"), device="cuda")
    out = storage[1:-1].reshape(m, n)
    gemm(a, b, out=out, version=version)
    reference = (a.double() @ b.double()).float()
    torch.testing.assert_close(out, reference, atol=2e-4, rtol=5e-5)
    assert torch.isnan(storage[[0, -1]]).all()


def test_rejections_and_stream():
    a = torch.ones(3, 7, device="cuda")
    b = torch.ones(7, 3, device="cuda")
    for wrong in (a.cpu(), a.double(), a.T):
        with pytest.raises(ValueError):
            gemm(wrong, b)
    with pytest.raises(ValueError):
        gemm(a, b, version="wmma")
    with pytest.raises(ValueError):
        gemm(a, b[:3])
    with pytest.raises(ValueError):
        gemm(
            torch.ones(3, 3, device="cuda"),
            torch.ones(3, 3, device="cuda"),
            out=a[:, :3],
        )
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.arange(21, device="cuda", dtype=torch.float32).reshape(3, 7)
        y = torch.ones(7, 5, device="cuda")
        torch.testing.assert_close(gemm(x, y), x @ y, atol=0, rtol=0)
    torch.cuda.synchronize()
