import argparse
from functools import partial

import torch
import torch.nn.functional as F

from common.gpu import measure, write_report
from kernels.attention.advanced import training
from kernels.attention.fused_training.reference import inputs, reference
from kernels.attention.fused_training.run import backward, forward, prepare
from kernels.operators.dropout_philox.run import mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = []
    settings = [
        (torch.float32, "contiguous", 33, 35, 0.0),
        (torch.float32, "contiguous", 128, 128, 0.2),
        (torch.float16, "bshd", 65, 67, 0.0),
        (torch.bfloat16, "slice", 65, 67, 0.2),
        (torch.bfloat16, "contiguous", 128, 128, 0.0),
    ]
    for dtype, layout, nq, nk, p in settings:
        q, k, v = inputs(dtype, layout, nq=nq, nk=nk, d=32, dv=32)
        allocation_before = torch.cuda.memory_allocated()
        state = prepare(q, k, v)
        workspace_allocated = torch.cuda.memory_allocated() - allocation_before
        go = torch.randn_like(state.output)
        grads = tuple(torch.empty(t.shape, device=t.device) for t in (q, k, v))
        options = {
            "causal": True,
            "seed": 911,
            "offset": 17,
            "dropout_p": p,
            "workspace": state,
        }

        fused_forward = partial(forward, q, k, v, **options)
        fused_backward = partial(backward, q, k, v, go, state, gradients=grads)

        def fused_both(f=fused_forward, b=fused_backward):
            f()
            return b()

        out = fused_forward()[0]
        actual = fused_backward()
        gold, expected = reference(q, k, v, go, True, p, 911, 17)
        torch.testing.assert_close(out.double(), gold, atol=5e-5, rtol=5e-5)
        errors = {"output": float((out.double() - gold).abs().max())}
        for name, a, b in zip(("dq", "dk", "dv"), actual, expected):
            torch.testing.assert_close(a.double(), b, atol=8e-5, rtol=8e-5)
            errors[name] = float((a.double() - b).abs().max())
        variants = {
            "fused_forward": fused_forward,
            "fused_backward": fused_backward,
            "fused_forward_backward": fused_both,
        }
        baseline_bytes = None
        if dtype == torch.float32:
            ws = training.prepare(q, k, v)
            baseline_out = torch.empty_like(out)
            baseline_grads = tuple(torch.empty_like(t) for t in (q, k, v))
            keep = (
                mask((*q.shape[:3], nk), seed=911, offset=17, dropout_p=p)
                if p
                else None
            )
            baseline_options = {
                "causal": True,
                "dropout_p": p,
                "keep": keep,
                "workspace": ws,
            }

            base_forward = partial(
                training.forward, q, k, v, **baseline_options, out=baseline_out
            )
            base_backward = partial(
                training.backward,
                q,
                k,
                v,
                go,
                **baseline_options,
                gradients=baseline_grads,
            )

            def materialized_both(f=base_forward, b=base_backward):
                f()
                return b()

            for a, b in zip(materialized_both(), expected):
                torch.testing.assert_close(a.double(), b, atol=8e-5, rtol=8e-5)
            variants["materialized_forward_backward"] = materialized_both
            baseline_bytes = ws.probabilities.numel() * 8 + (
                keep.numel() if keep is not None else 0
            )
        if p == 0 and nq == nk:
            variants["torch_sdpa_forward"] = partial(
                F.scaled_dot_product_attention, q, k, v, is_causal=True, enable_gqa=True
            )
            # Library returns input dtype; compare before timing with dtype tolerance.
            torch.testing.assert_close(
                variants["torch_sdpa_forward"]().float(), out, atol=0.006, rtol=0.006
            )
        times = measure(variants)
        cases.append(
            {
                "shape_b_hq_hkv_lq_lk_d_dv": [1, 4, 2, nq, nk, 32, 32],
                "dtype": str(dtype),
                "layout": layout,
                "strides": [list(t.stride()) for t in (q, k, v)],
                "causal": True,
                "dropout_p": p,
                "seed": 911,
                "offset": 17,
                "auxiliary_bytes": state.auxiliary_bytes,
                "workspace_allocator_bytes_including_output": workspace_allocated,
                "materialized_auxiliary_bytes": baseline_bytes,
                "maximum_absolute_error_fp64": errors,
                "variants": times,
            }
        )
        print(
            dtype,
            layout,
            nq,
            {n: round(t["median_us"], 3) for n, t in times.items()},
            flush=True,
        )
    write_report(
        args.output,
        cases,
        tf32=False,
        supported="FP32/FP16/BF16 strided GQA; FP32 output/gradients; stateless Philox dropout",
        memory_scope="owned auxiliary tensors: m,l,delta; excludes output, inputs and gradients",
        comparison_scope="matched CUDA forward+backward; PyTorch SDPA is forward only and returns input dtype",
    )


if __name__ == "__main__":
    main()
