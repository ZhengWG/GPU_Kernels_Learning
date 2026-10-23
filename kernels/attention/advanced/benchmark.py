import argparse

import torch
import torch.nn.functional as F

from common.gpu import measure, write_report
from kernels.attention.advanced import ragged, training
from kernels.attention.forward.run import attention as dense_attention
from kernels.attention.forward.run import prepare as dense_prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = []
    for nk in (131, 1024):
        q = torch.randn(1, 8, 1, 64, device="cuda")
        k, v = [torch.randn(1, 2, nk, 64, device="cuda") for _ in range(2)]
        qp, kp, vp = [x[0].transpose(0, 1).contiguous() for x in (q, k, v)]
        out = torch.empty(1, 8, 64, device="cuda")
        dw = dense_prepare(q, k, v)
        variants = {
            "dense_online": lambda: dense_attention(
                q, k, v, version="online", workspace=dw, out=out.reshape_as(q)
            ),
            "torch_sdpa": lambda: F.scaled_dot_product_attention(
                q, k, v, enable_gqa=True
            ),
        }
        for splits in (1, 4, 16):
            workspace = ragged.prepare(
                qp, kp, vp, [0, 1], key_offsets=[0, nk], splits=splits
            )
            variants[f"packed_split_{splits}"] = lambda w=workspace: ragged.attention(
                qp, kp, vp, w, out=out
            )
        page_size = 16
        num_pages = (nk + 15) // 16
        kt, vt = [
            torch.zeros(num_pages, page_size, 2, 64, device="cuda") for _ in range(2)
        ]
        table = list(reversed(range(num_pages)))
        for j in range(nk):
            kt[table[j // 16], j % 16] = kp[j]
            vt[table[j // 16], j % 16] = vp[j]
        pw = ragged.prepare(
            qp, kt, vt, [0, 1], pages=[table], key_lengths=[nk], splits=16
        )
        variants["paged_split_16"] = lambda: ragged.attention(qp, kt, vt, pw, out=out)
        reference = F.scaled_dot_product_attention(q, k, v, enable_gqa=True).reshape_as(
            out
        )
        for name, fn in variants.items():
            torch.testing.assert_close(
                fn().reshape_as(out), reference, atol=3e-5, rtol=3e-5, msg=name
            )
        times = measure(variants)
        cases.append(
            {
                "kind": "decode",
                "shape_b_hq_hkv_lq_lk_d": [1, 8, 2, 1, nk, 64],
                "dtype": "float32",
                "variants": times,
                "paged_table": "reverse physical page order; size=16",
            }
        )
        print(nk, {k: round(v["median_us"], 3) for k, v in times.items()}, flush=True)
    for nq, nk in ((33, 35), (128, 128)):
        q = torch.randn(1, 4, nq, 32, device="cuda")
        k, v = [torch.randn(1, 2, nk, 32, device="cuda") for _ in range(2)]
        dout = torch.randn_like(q)
        workspace = training.prepare(q, k, v)
        grads = tuple(torch.empty_like(x) for x in (q, k, v))
        ref = [x.detach().requires_grad_() for x in (q, k, v)]

        def torch_recompute_backward():
            for x in ref:
                x.grad = None
            keys, values = (x.repeat_interleave(2, dim=1) for x in ref[1:])
            scores = (ref[0] @ keys.transpose(-1, -2)) / (32**0.5)
            mask = (
                torch.arange(nk, device="cuda")[None, :]
                <= nk - nq + torch.arange(nq, device="cuda")[:, None]
            )
            result = scores.masked_fill(~mask, -float("inf")).softmax(-1) @ values
            result.backward(dout)
            return tuple(x.grad for x in ref)

        variants = {
            "cuda_recompute_backward": lambda: training.backward(
                q, k, v, dout, causal=True, workspace=workspace, gradients=grads
            ),
            "torch_composed_recompute_backward": torch_recompute_backward,
        }
        want = torch_recompute_backward()
        for got, expected in zip(variants["cuda_recompute_backward"](), want):
            torch.testing.assert_close(got, expected, atol=6e-5, rtol=6e-5)
        times = measure(variants)
        cases.append(
            {
                "kind": "backward",
                "shape_b_hq_hkv_lq_lk_d": [1, 4, 2, nq, nk, 32],
                "scope": "CUDA recomputes P; torch composed includes forward+backward; not fused SDPA backward",
                "variants": times,
            }
        )
        print(
            nq, nk, {k: round(v["median_us"], 3) for k, v in times.items()}, flush=True
        )
    write_report(
        args.output,
        cases,
        tf32=False,
        supported="FP32; explicit uint8 dropout keep mask; packed/paged split-KV forward; dense GQA backward",
    )


if __name__ == "__main__":
    main()
