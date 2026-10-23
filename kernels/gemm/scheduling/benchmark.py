import argparse

import torch

from common.gpu import measure, write_report
from kernels.gemm.scheduling.run import prepare, run
from kernels.gemm.stages.run import gemm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = []
    for shapes in (
        [(32, 64, 2048)],
        [(512, 512, 512)],
        [(17 + 3 * i, 64, 128) for i in range(16)],
    ):
        problems = [
            (torch.randn(m, k, device="cuda"), torch.randn(k, n, device="cuda"))
            for m, n, k in shapes
        ]
        workspace = prepare(problems)
        variants = {
            "grouped_grid": lambda: run(workspace),
            "persistent_78": lambda: run(workspace, persistent_ctas=78),
            "persistent_78_swizzle": lambda: run(
                workspace, persistent_ctas=78, swizzle=True
            ),
            "torch_loop": lambda: tuple(
                torch.mm(a, b, out=out)
                for (a, b), out in zip(problems, workspace.outputs)
            ),
            "shared_loop": lambda: tuple(
                gemm(a, b, out=out) for (a, b), out in zip(problems, workspace.outputs)
            ),
        }
        if len(problems) == 1:
            for splits in (2, 4, 16):
                sw = prepare(problems, splits=splits)
                variants[f"split_k_{splits}"] = lambda w=sw: run(w)
        for name, function in variants.items():
            for actual, (a, b) in zip(function(), problems):
                torch.testing.assert_close(
                    actual,
                    (a.double() @ b.double()).float(),
                    atol=5e-4,
                    rtol=1e-4,
                    msg=name,
                )
        times = measure(variants)
        cases.append(
            {
                "shapes_m_n_k": shapes,
                "dtype": "float32",
                "atol": 5e-4,
                "rtol": 1e-4,
                "variants": times,
            }
        )
        print(
            shapes, {k: round(v["median_us"], 3) for k, v in times.items()}, flush=True
        )
    write_report(
        args.output,
        cases,
        tf32=False,
        scope="grouped outputs preallocated; descriptors prepared outside timing",
    )


if __name__ == "__main__":
    main()
