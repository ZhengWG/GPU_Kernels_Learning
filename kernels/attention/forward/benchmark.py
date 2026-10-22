import argparse

import torch
import torch.nn.functional as F

from common.gpu import measure, write_report
from kernels.attention.forward.run import attention, prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(123)
    cases = []
    for dtype in (torch.float32, torch.float16):
        for hq, hkv, nq, nk, causal in (
            (4, 4, 64, 64, False),
            (4, 2, 129, 131, True),
            (8, 2, 1, 1024, True),
            (4, 4, 256, 256, True),
        ):
            d = dv = 64
            q, k, v = [
                torch.randn(s, device="cuda", dtype=dtype)
                for s in ((1, hq, nq, d), (1, hkv, nk, d), (1, hkv, nk, dv))
            ]
            out = torch.empty_like(q)
            workspace = prepare(q, k, v, split=True)
            variants = {
                name: (
                    lambda name=name: attention(
                        q,
                        k,
                        v,
                        causal=causal,
                        version=name,
                        workspace=workspace,
                        out=out,
                    )
                )
                for name in ("split", "online", "tiled")
            }
            # Rectangular causal attention is right-aligned; torch's flag alone is not that convention.
            mask = None
            if causal and nq != nk and nq != 1:
                mask = (
                    torch.arange(nk, device="cuda")[None, :]
                    <= nk - nq + torch.arange(nq, device="cuda")[:, None]
                )
            variants["torch_sdpa"] = lambda: F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=causal and nq == nk,
                enable_gqa=hq != hkv,
            )
            keys, values = (
                k.double().repeat_interleave(hq // hkv, dim=1),
                v.double().repeat_interleave(hq // hkv, dim=1),
            )
            scores = (q.double() @ keys.transpose(-1, -2)) / d**0.5
            if causal:
                allowed = (
                    torch.arange(nk, device="cuda")[None, :]
                    <= nk - nq + torch.arange(nq, device="cuda")[:, None]
                )
                scores.masked_fill_(~allowed, -float("inf"))
            reference = (scores.softmax(-1) @ values).to(dtype)
            tol = 2e-5 if dtype == torch.float32 else 2e-3
            for function in variants.values():
                actual = function()
                torch.testing.assert_close(actual, reference, atol=tol, rtol=tol)
            times = measure(variants)
            cases.append(
                {
                    "shape_b_hq_hkv_lq_lk_d_dv": [1, hq, hkv, nq, nk, d, dv],
                    "dtype": str(dtype),
                    "causal": causal,
                    "causal_alignment": "bottom_right",
                    "atol": tol,
                    "rtol": tol,
                    "split_scratch_bytes": workspace.scores.numel() * 4,
                    "online_tiled_score_scratch_bytes": 0,
                    "variants": times,
                }
            )
            print(
                dtype,
                (hq, hkv, nq, nk),
                {v: round(t["median_us"], 3) for v, t in times.items()},
                flush=True,
            )
    write_report(
        args.output,
        cases,
        tf32=False,
        baseline="torch SDPA default backend selection; output allocated in graph pool",
        output_policy="output dtype matches input; dot products, softmax and output accumulation FP32",
    )


if __name__ == "__main__":
    main()
