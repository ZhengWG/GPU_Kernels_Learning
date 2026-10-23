import argparse
from functools import partial

import torch

from common.gpu import measure, write_report
from kernels.gemm.hopper.run import gemm, prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    cases = []
    for m, n, k in [(64, 8, 16), (128, 64, 128), (512, 512, 512), (64, 64, 2048)]:
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(n, k, device="cuda", dtype=torch.float16)
        out = torch.empty(m, n, device="cuda")
        maps = prepare(a, b)
        variants = {
            "sync_wgmma": partial(gemm, a, b, tma=False, out=out),
            "tma_wgmma": partial(gemm, a, b, maps=maps, out=out),
            "torch_mm": partial(torch.mm, a, b.T, out_dtype=torch.float32, out=out),
        }
        reference = a.double() @ b.double().T
        errors = {}
        for name, fn in variants.items():
            out.fill_(float("nan"))
            fn()
            torch.testing.assert_close(out.double(), reference, atol=5e-4, rtol=2e-4)
            errors[name] = float((out.double() - reference).abs().max())
        times = measure(variants)
        for value in times.values():
            value["TFLOP_s"] = 2 * m * n * k / (value["median_us"] * 1e6)
        cases.append(
            {
                "shape_mnk": [m, n, k],
                "input_dtype": "float16",
                "output_dtype": "float32",
                "maximum_absolute_error_fp64": errors,
                "variants": times,
            }
        )
        print(
            (m, n, k),
            {name: round(t["median_us"], 3) for name, t in times.items()},
            flush=True,
        )
    write_report(
        args.output,
        cases,
        architecture="compute_90a -> sm_90a",
        fp16_reduced_precision_reduction=False,
        scope="preallocated output and tensor maps; no map encoding in measured calls",
    )


if __name__ == "__main__":
    main()
