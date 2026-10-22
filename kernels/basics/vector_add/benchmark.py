import argparse

import torch

from common.gpu import measure, write_report
from kernels.basics.vector_add.run import vector_add


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    cases = []
    for n in (1000, 1048583, 16777216):
        x, z = (torch.randn(n, device="cuda") for _ in range(2))
        out = torch.empty_like(x)
        variants = {
            "direct": lambda: vector_add(x, z, out=out),
            "loop": lambda: vector_add(x, z, out=out, version="loop"),
            "torch": lambda: torch.add(x, z, out=out),
            "torch_aa": lambda: torch.add(x, z, out=out),
        }
        reference = x + z
        for function in variants.values():
            out.fill_(float("nan"))
            function()
            torch.testing.assert_close(out, reference, atol=0, rtol=0)
        times = measure(variants)
        for timing in times.values():
            timing["logical_GB_s"] = 12 * n / (timing["median_us"] * 1000)
        cases.append(
            {
                "shape": [n],
                "dtype": "float32",
                "logical_bytes": 12 * n,
                "variants": times,
            }
        )
        print(n, {k: round(v["median_us"], 3) for k, v in times.items()}, flush=True)
    write_report(args.output, cases)


if __name__ == "__main__":
    main()
