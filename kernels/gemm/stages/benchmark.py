import argparse

import torch

from common.gpu import measure, write_report
from kernels.gemm.stages.run import gemm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(123)
    cases = []
    for dtype in (torch.float32, torch.float16):
        for m, n, k in ((32, 32, 32), (129, 127, 65), (512, 512, 512), (32, 64, 2048)):
            a, b = (
                torch.randn(m, k, device="cuda", dtype=dtype),
                torch.randn(k, n, device="cuda", dtype=dtype),
            )
            out = torch.empty(m, n, device="cuda")
            versions = (
                ("direct", "shared", "register", "async")
                if dtype == torch.float32
                else ("wmma",)
            )
            variants = {
                v: (lambda v=v: gemm(a, b, out=out, version=v)) for v in versions
            }
            if dtype == torch.float32:
                variants["torch"] = lambda: torch.mm(a, b, out=out)
            else:
                variants["torch"] = lambda: torch.mm(
                    a, b, out_dtype=torch.float32, out=out
                )
            reference = (a.double() @ b.double()).float()
            for function in variants.values():
                out.fill_(float("nan"))
                function()
                torch.testing.assert_close(out, reference, atol=5e-4, rtol=1e-4)
            times = measure(variants)
            for result in times.values():
                result["TFLOP_s"] = 2 * m * n * k / (result["median_us"] * 1e6)
            cases.append(
                {
                    "shape_mnk": [m, n, k],
                    "input_dtype": str(dtype),
                    "output_dtype": "float32",
                    "atol": 5e-4,
                    "rtol": 1e-4,
                    "variants": times,
                }
            )
            print(
                dtype,
                (m, n, k),
                {v: round(t["median_us"], 3) for v, t in times.items()},
                flush=True,
            )
    write_report(
        args.output,
        cases,
        tf32=False,
        fp16_reduced_precision_reduction=False,
        precision_policy="FP32 SIMT and FP16 WMMA are separate comparisons; all outputs FP32",
    )


if __name__ == "__main__":
    main()
