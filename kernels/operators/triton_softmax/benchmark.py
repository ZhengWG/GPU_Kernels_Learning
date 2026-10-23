import argparse

import torch
import triton

from common.gpu import measure, write_report
from kernels.operators.classic.run import row_operation
from kernels.operators.triton_softmax.run import softmax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    cases = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for rows, cols, strided in (
            (33, 65, False),
            (1024, 1024, False),
            (4096, 4096, False),
            (511, 781, True),
        ):
            x = (
                torch.randn(rows * 2, cols * 2, device="cuda", dtype=dtype)[::2, ::2]
                if strided
                else torch.randn(rows, cols, device="cuda", dtype=dtype)
            )
            out = torch.empty(rows, cols, device="cuda", dtype=dtype)
            variants = {
                "triton_4warps": lambda: softmax(x, out=out, num_warps=4),
                "triton_8warps": lambda: softmax(x, out=out, num_warps=8),
                "torch_out": lambda: torch.softmax(x, -1, out=out),
            }
            if dtype == torch.float32 and not strided:
                variants["cuda_3pass"] = lambda: row_operation(
                    x, out=out, operation="softmax"
                )
            want = x.double().softmax(-1).to(dtype)
            tol = {
                torch.float32: (2e-7, 2e-5),
                torch.float16: (2e-6, 2e-3),
                torch.bfloat16: (2e-5, 8e-3),
            }[dtype]
            for name, fn in variants.items():
                torch.testing.assert_close(
                    fn(), want, atol=tol[0], rtol=tol[1], msg=name
                )
            times = measure(variants)
            cases.append(
                {
                    "shape": [rows, cols],
                    "strides": list(x.stride()),
                    "dtype": str(dtype),
                    "atol": tol[0],
                    "rtol": tol[1],
                    "variants": times,
                }
            )
            print(
                dtype,
                (rows, cols),
                strided,
                {k: round(v["median_us"], 3) for k, v in times.items()},
                flush=True,
            )
    write_report(
        args.output,
        cases,
        triton=triton.__version__,
        policy="FP32 reductions; output=input dtype; all -inf rows zero",
    )


if __name__ == "__main__":
    main()
