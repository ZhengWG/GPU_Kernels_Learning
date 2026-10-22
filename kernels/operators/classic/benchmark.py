import argparse

import torch
import torch.nn.functional as F

from common.gpu import measure, write_report
from kernels.operators.classic.run import (
    fused_bias_relu,
    norm,
    quantize,
    rope,
    row_operation,
    scan,
    transpose,
)


def run_case(
    cases,
    operation,
    shape,
    variants,
    output,
    reference,
    *,
    atol,
    rtol,
    logical_bytes=None,
):
    for function in variants.values():
        output.fill_(float("nan"))
        returned = function()
        actual = returned if isinstance(returned, torch.Tensor) else output
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
    times = measure(variants)
    cases.append(
        {
            "operation": operation,
            "shape": list(shape),
            "dtype": "float32",
            "atol": atol,
            "rtol": rtol,
            "logical_bytes": logical_bytes,
            "variants": times,
        }
    )
    print(
        operation,
        shape,
        {k: round(v["median_us"], 3) for k, v in times.items()},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    cases = []
    for m, n in ((33, 65), (1024, 1024), (4096, 4096)):
        x = torch.randn(m, n, device="cuda")
        out = torch.empty(n, m, device="cuda")
        variants = {
            v: (lambda v=v: transpose(x, out=out, version=v))
            for v in ("direct", "shared", "padded")
        }
        variants["torch"] = lambda: out.copy_(x.T)
        run_case(
            cases,
            "transpose",
            x.shape,
            variants,
            out,
            x.T,
            atol=0,
            rtol=0,
            logical_bytes=8 * m * n,
        )
    for rows, d in ((32, 33), (1024, 1024), (256, 4097)):
        x = torch.randn(rows, d, device="cuda")
        out = torch.empty_like(x)
        gamma, beta = torch.rand(d, device="cuda") + 0.5, torch.randn(d, device="cuda")
        sums = torch.empty(rows, device="cuda")
        variants = {
            v: (lambda v=v: row_operation(x, out=sums, operation=v))
            for v in ("serial_sum", "sum")
        }
        variants["torch"] = lambda: torch.sum(x, dim=-1, out=sums)
        run_case(
            cases,
            "sum",
            x.shape,
            variants,
            sums,
            x.double().sum(-1).float(),
            atol=3e-4,
            rtol=3e-5,
        )
        variants = {
            "block": lambda: row_operation(x, operation="softmax", out=out),
            "torch": lambda: torch.softmax(x, dim=-1, out=out),
        }
        run_case(
            cases,
            "softmax",
            x.shape,
            variants,
            out,
            x.double().softmax(-1).float(),
            atol=2e-7,
            rtol=3e-5,
        )
        variants = {
            "two_pass": lambda: norm(x, gamma, beta=beta, out=out),
            "torch_native_out": lambda: torch.ops.aten.native_layer_norm.out(
                x, [d], gamma, beta, 1e-5, out0=out, out1=mean, out2=rstd
            ),
        }
        mean, rstd = (torch.empty(rows, 1, device="cuda") for _ in range(2))
        variants["torch_functional"] = lambda: F.layer_norm(x, (d,), gamma, beta, 1e-5)
        reference = F.layer_norm(
            x.double(), (d,), gamma.double(), beta.double(), 1e-5
        ).float()
        run_case(
            cases, "layernorm", x.shape, variants, out, reference, atol=3e-6, rtol=3e-5
        )
        # Fixed workspaces make the composed baseline's allocation policy explicit.
        squares = torch.empty_like(x)
        statistic = torch.empty(rows, 1, device="cuda")

        def torch_rms():
            torch.mul(x, x, out=squares)
            torch.mean(squares, dim=-1, keepdim=True, out=statistic)
            statistic.add_(1e-5).rsqrt_()
            torch.mul(x, statistic, out=out)
            out.mul_(gamma)

        variants = {
            "block": lambda: norm(x, gamma, out=out),
            "torch_composed": torch_rms,
            "torch_functional": lambda: F.rms_norm(x, (d,), gamma, 1e-5),
        }
        reference = (
            x.double()
            * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-5)
            * gamma.double()
        ).float()
        run_case(
            cases, "rmsnorm", x.shape, variants, out, reference, atol=3e-6, rtol=3e-5
        )
        temporary = torch.empty_like(x)

        def separated_bias():
            torch.add(x, beta, out=temporary)
            torch.clamp_min(temporary, 0, out=out)

        variants = {
            "fused": lambda: fused_bias_relu(x, beta, out=out),
            "torch_separate": separated_bias,
        }
        run_case(
            cases,
            "bias_relu",
            x.shape,
            variants,
            out,
            torch.relu(x + beta),
            atol=0,
            rtol=0,
        )
        residual = torch.randn_like(x)

        def separate_residual():
            torch.add(x, residual, out=temporary)
            norm(temporary, gamma, out=out)

        variants = {
            "fused_recompute": lambda: norm(x, gamma, residual=residual, out=out),
            "separate_cuda": separate_residual,
        }
        u = (x + residual).double()
        reference = (
            u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-5) * gamma.double()
        ).float()
        run_case(
            cases,
            "residual_rmsnorm",
            x.shape,
            variants,
            out,
            reference,
            atol=3e-6,
            rtol=3e-5,
        )
    x = (torch.arange(1024 * 255, device="cuda") % 5 - 2).float().reshape(1024, 255)
    out = torch.empty_like(x)
    run_case(
        cases,
        "inclusive_scan",
        x.shape,
        {
            "block": lambda: scan(x, out=out),
            "torch": lambda: torch.cumsum(x, -1, out=out),
        },
        out,
        x.cumsum(-1),
        atol=0,
        rtol=0,
    )
    x = torch.randn(4096, 128, device="cuda")
    angle = torch.randn(4096, 64, device="cuda")
    c, s = angle.cos(), angle.sin()
    out, first, second = torch.empty_like(x), torch.empty_like(c), torch.empty_like(c)

    def torch_rope():
        torch.mul(x[:, ::2], c, out=first)
        torch.mul(x[:, 1::2], s, out=second)
        torch.sub(first, second, out=out[:, ::2])
        torch.mul(x[:, ::2], s, out=first)
        torch.mul(x[:, 1::2], c, out=second)
        torch.add(first, second, out=out[:, 1::2])

    reference = torch.empty_like(x)
    reference[:, ::2] = x[:, ::2] * c - x[:, 1::2] * s
    reference[:, 1::2] = x[:, ::2] * s + x[:, 1::2] * c
    run_case(
        cases,
        "rope_adjacent",
        x.shape,
        {"fused": lambda: rope(x, c, s, out=out), "torch_composed": torch_rope},
        out,
        reference,
        atol=5e-7,
        rtol=2e-6,
    )
    q = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(x.shape[0], device="cuda")
    quantize(x, out=q, scales=scales)
    expected_scale = x.abs().amax(-1) / 127
    torch.testing.assert_close(scales, expected_scale, atol=0, rtol=0)
    torch.testing.assert_close(
        q, (x / scales[:, None]).round().clamp(-127, 127).to(torch.int8), atol=0, rtol=0
    )
    cases.append(
        {
            "operation": "int8_quantization",
            "shape": list(x.shape),
            "variants": measure(
                {"row_quantize": lambda: quantize(x, out=q, scales=scales)}
            ),
        }
    )
    write_report(
        args.output,
        cases,
        reference_policy="FP64 oracle; torch baselines name fused or composed explicitly",
    )


if __name__ == "__main__":
    main()
