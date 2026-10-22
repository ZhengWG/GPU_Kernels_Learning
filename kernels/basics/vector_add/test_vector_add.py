import pytest
import torch

from kernels.basics.vector_add.run import vector_add

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("n", [0, 1, 31, 32, 33, 255, 256, 257, 1000, 1048583])
@pytest.mark.parametrize("version", ["direct", "loop"])
def test_values_and_tail(n, version):
    torch.manual_seed(123)
    x, z = (torch.randn(n, device="cuda") for _ in range(2))
    storage = torch.full((n + 2,), float("nan"), device="cuda")
    out = storage[1:-1]
    vector_add(x, z, out=out, version=version)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x + z, atol=0, rtol=0)
    assert torch.isnan(storage[[0, -1]]).all()


def test_rejections_and_stream():
    x = torch.ones(8, device="cuda")
    for wrong in (x.cpu(), x.double(), torch.ones(16, device="cuda")[::2]):
        with pytest.raises(ValueError):
            vector_add(wrong, x)
    with pytest.raises(ValueError):
        vector_add(x, x, out=x)
    with pytest.raises(ValueError):
        vector_add(x, x[:4])
    with torch.cuda.stream(torch.cuda.Stream()):
        a = torch.arange(8, device="cuda", dtype=torch.float32)
        actual = vector_add(a, a)
        torch.testing.assert_close(actual, 2 * a, atol=0, rtol=0)
