import pytest
import torch

from kernels.operators.classic.run import (
    fused_bias_relu,
    norm,
    quantize,
    rope,
    row_operation,
    scan,
    transpose,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    "shape",
    [(0, 3), (1, 1), (1, 33), (33, 1), (3, 5), (31, 33), (65, 37), (1025, 1023)],
)
@pytest.mark.parametrize("version", ["direct", "shared", "padded"])
def test_transpose(shape, version):
    x = torch.arange(shape[0] * shape[1], device="cuda", dtype=torch.float32).reshape(
        shape
    )
    actual = transpose(x, version=version)
    torch.testing.assert_close(actual, x.T, atol=0, rtol=0)


@pytest.mark.parametrize("d", [1, 31, 33, 257, 1024, 4097])
def test_row_operations(d):
    torch.manual_seed(123)
    x = torch.randn(7, d, device="cuda")
    ref = x.double().sum(-1).float()
    for operation in ("serial_sum", "sum"):
        torch.testing.assert_close(
            row_operation(x, operation=operation), ref, atol=3e-4, rtol=3e-5
        )
    for scores in (x, x + 1000, x * 100):
        actual = row_operation(scores, operation="softmax")
        reference = scores.double().softmax(-1).float()
        torch.testing.assert_close(actual, reference, atol=2e-7, rtol=3e-5)
    masked = x.clone()
    masked[0] = -float("inf")
    masked[1, ::2] = -float("inf")
    actual = row_operation(masked, operation="softmax")
    assert (actual[0] == 0).all()
    expected = torch.nan_to_num(masked.double().softmax(-1)).float()
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=3e-5)


@pytest.mark.parametrize("d", [1, 3, 33, 257, 4097])
def test_normalization_and_fusion(d):
    torch.manual_seed(123)
    x = torch.randn(7, d, device="cuda")
    x[0] = 0
    x[1] = 3
    gamma = torch.linspace(0.5, 1.5, d, device="cuda")
    beta = torch.linspace(-0.2, 0.3, d, device="cuda")
    reference = torch.nn.functional.layer_norm(
        x.double(), (d,), gamma.double(), beta.double(), 1e-5
    ).float()
    torch.testing.assert_close(
        norm(x, gamma, beta=beta), reference, atol=3e-6, rtol=3e-5
    )
    for residual in (None, torch.randn_like(x)):
        u = x if residual is None else x + residual
        ref = (
            u.double()
            * torch.rsqrt(u.double().square().mean(-1, keepdim=True) + 1e-5)
            * gamma.double()
        ).float()
        torch.testing.assert_close(
            norm(x, gamma, residual=residual), ref, atol=3e-6, rtol=3e-5
        )
    torch.testing.assert_close(
        fused_bias_relu(x, beta), torch.relu(x + beta), atol=0, rtol=0
    )


@pytest.mark.parametrize("d", [1, 3, 31, 33, 255, 256])
def test_scan(d):
    x = (torch.arange(7 * d, device="cuda") % 5 - 2).float().reshape(7, d)
    torch.testing.assert_close(scan(x), x.cumsum(-1), atol=0, rtol=0)


@pytest.mark.parametrize("d", [2, 6, 64, 130])
@pytest.mark.parametrize("split", [False, True])
def test_rope(d, split):
    torch.manual_seed(123)
    x = torch.randn(7, d, device="cuda")
    angles = torch.randn(7, d // 2, device="cuda")
    c, s = angles.cos(), angles.sin()
    a, b = (x[:, : d // 2], x[:, d // 2 :]) if split else (x[:, ::2], x[:, 1::2])
    y = rope(x, c, s, split=split)
    ya, yb = (y[:, : d // 2], y[:, d // 2 :]) if split else (y[:, ::2], y[:, 1::2])
    torch.testing.assert_close(ya, a * c - b * s, atol=5e-7, rtol=2e-6)
    torch.testing.assert_close(yb, a * s + b * c, atol=5e-7, rtol=2e-6)


@pytest.mark.parametrize("d", [1, 33, 257, 4097])
def test_quantize(d):
    torch.manual_seed(123)
    x = torch.randn(7, d, device="cuda")
    x[0] = 0
    q, scale = quantize(x)
    expected_scale = x.abs().amax(-1) / 127
    expected_scale = torch.where(expected_scale == 0, 1, expected_scale)
    torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)
    torch.testing.assert_close(
        q, (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8), atol=0, rtol=0
    )
    assert ((q.float() * scale[:, None] - x).abs() <= scale[:, None] / 2 + 1e-6).all()


def test_rejected_inputs_and_nondefault_stream():
    x = torch.ones((3, 33), device="cuda")
    gamma = torch.ones(33, device="cuda")
    for wrong in (x.cpu(), x.double(), x.T):
        with pytest.raises(ValueError):
            transpose(wrong)
    with pytest.raises(ValueError):
        row_operation(x, operation="unknown")
    with pytest.raises(ValueError):
        norm(x, gamma, eps=0)
    with pytest.raises(ValueError):
        norm(x, gamma[:2])
    with pytest.raises(ValueError):
        norm(x, gamma, out=x)
    with pytest.raises(ValueError):
        scan(torch.ones((1, 257), device="cuda"))
    with pytest.raises(ValueError):
        rope(x, x, x)
    with torch.cuda.stream(torch.cuda.Stream()):
        z = torch.arange(3 * 33, device="cuda", dtype=torch.float32).reshape(3, 33)
        torch.testing.assert_close(transpose(z), z.T, atol=0, rtol=0)
    torch.cuda.synchronize()
