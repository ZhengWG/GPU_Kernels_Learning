"""Record PyTorch's SDPA operator dispatch for the benchmark's inputs."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    for dtype in (torch.float32, torch.float16):
        for hq, hkv, nq, nk, causal in (
            (4, 4, 64, 64, False),
            (4, 2, 129, 131, True),
            (8, 2, 1, 1024, True),
            (4, 4, 256, 256, True),
        ):
            q, k, v = [
                torch.randn(shape, device="cuda", dtype=dtype)
                for shape in ((1, hq, nq, 64), (1, hkv, nk, 64), (1, hkv, nk, 64))
            ]
            mask = None
            if causal and nq != nk and nq != 1:
                mask = (
                    torch.arange(nk, device="cuda")[None, :]
                    <= nk - nq + torch.arange(nq, device="cuda")[:, None]
                )
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile:
                F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=mask,
                    is_causal=causal and nq == nk,
                    enable_gqa=hq != hkv,
                )
                torch.cuda.synchronize()
            names = [
                event.key
                for event in profile.key_averages()
                if "attention" in event.key
            ]
            results.append(
                {
                    "dtype": str(dtype),
                    "shape_hq_hkv_lq_lk": [hq, hkv, nq, nk],
                    "causal": causal,
                    "attention_operators": names,
                }
            )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "torch": torch.__version__,
                "method": "CPU operator dispatch events; not kernel timings",
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
