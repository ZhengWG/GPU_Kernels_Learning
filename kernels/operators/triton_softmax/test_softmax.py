import pytest
import torch

from kernels.operators.triton_softmax.run import softmax

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(0, 7), (1, 1), (33, 65), (511, 781), (3, 8192)])
@pytest.mark.parametrize("strided", [False, True])
def test_softmax(dtype, shape, strided):
    torch.manual_seed(123)
    r, c = shape
    if strided:
        x = torch.randn(r * 2, c * 2, device="cuda", dtype=dtype)[::2, ::2]
    else:
        x = torch.randn(r, c, device="cuda", dtype=dtype)
    guard = torch.full((r * c + 2,), float("nan"), device="cuda", dtype=dtype)
    out = guard[1:-1].reshape(shape)
    softmax(x, out=out)
    tol = {
        torch.float32: (2e-7, 2e-5),
        torch.float16: (2e-6, 2e-3),
        torch.bfloat16: (2e-5, 8e-3),
    }[dtype]
    torch.testing.assert_close(
        out, x.double().softmax(-1).to(dtype), atol=tol[0], rtol=tol[1]
    )
    assert torch.isnan(guard[[0, -1]]).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_large_and_masked(dtype):
    x = torch.tensor(
        [
            [1000.0, 1000.0, -float("inf")],
            [-float("inf")] * 3,
            [-1000.0, -1001.0, -1002.0],
        ],
        device="cuda",
        dtype=dtype,
    )
    out = softmax(x, num_warps=8)
    expected = torch.nan_to_num(x.double().softmax(-1)).to(dtype)
    torch.testing.assert_close(out, expected, atol=2e-5, rtol=8e-3)


def test_rejections_and_stream():
    x = torch.ones(3, 5, device="cuda")
    with pytest.raises(ValueError):
        softmax(x, out=x)
    with pytest.raises(ValueError):
        softmax(x.double())
    with pytest.raises(ValueError):
        softmax(x, num_warps=3)
    with torch.cuda.stream(torch.cuda.Stream()):
        y = x * 3
        torch.testing.assert_close(softmax(y), torch.softmax(y, -1))
    torch.cuda.synchronize()


def test_large_physical_offset():
    # Only 51 logical elements, but the last row starts beyond 2**31 elements.
    # Reserve ~4 GiB on H20; touch only the three small rows.
    x = torch.empty_strided(
        (3, 17), (2**30 + 256, 1), device="cuda", dtype=torch.float16
    )
    values = torch.arange(51, device="cuda", dtype=torch.float16).reshape(3, 17) / 8
    x.copy_(values)
    torch.testing.assert_close(
        softmax(x), values.double().softmax(-1).half(), atol=2e-6, rtol=2e-3
    )
