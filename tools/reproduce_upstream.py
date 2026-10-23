"""Validate pinned upstream kernels without replacing the base environment."""

import argparse
import hashlib
import importlib
import json
import os
import re
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from common.gpu import LOADED_SOURCES, ROOT, measure, write_report

LOADED_SOURCES.add(Path(__file__).resolve())


def provenance(project, checkout, installation):
    repository = (
        "deepseek-ai/DeepGEMM" if project == "deepgemm" else "Dao-AILab/flash-attention"
    )
    manifest = json.loads((ROOT / "case_studies/sources.json").read_text())
    source = next(x for x in manifest["repositories"] if x["repository"] == repository)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(checkout), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != source["commit"]:
        raise ValueError("checkout does not match case_studies/sources.json")
    if git("diff", "HEAD", "--"):
        raise ValueError("upstream tracked source has modifications")
    for record in source["files"]:
        if (
            hashlib.sha256((checkout / record["path"]).read_bytes()).hexdigest()
            != record["sha256"]
        ):
            raise ValueError("pinned file hash mismatch: " + record["path"])
    module = importlib.import_module(
        "deep_gemm" if project == "deepgemm" else "flash_attn_interface"
    )
    module_path = Path(module.__file__).resolve()
    if not module_path.is_relative_to(installation.resolve()):
        raise ValueError("module was not imported from --installation; set PYTHONPATH")
    binaries = {
        str(p.relative_to(installation)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in installation.rglob("*.so")
    }
    return module, {
        "repository": repository,
        "commit": source["commit"],
        "submodules": git("submodule", "status", "--recursive"),
        "git_status": git("status", "--porcelain"),
        "module": str(module_path),
        "binary_sha256": binaries,
        "reviewed_source_hashes": source["files"],
    }


def error(actual, expected):
    delta = actual.double() - expected.double()
    return {
        "max_abs": delta.abs().max().item(),
        "relative_l2": (
            delta.norm() / expected.double().norm().clamp_min(1e-30)
        ).item(),
    }


def deepgemm_cases(module, check_only):
    # Import only in this branch: FlashAttention's separate installation has no DeepGEMM dependency.
    from deep_gemm.utils import per_block_cast_to_fp8, per_token_cast_to_fp8

    cases = []
    for m, n, k in ((128, 128, 128), (129, 256, 256), (512, 512, 512), (32, 64, 2048)):
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        aq, sa = per_token_cast_to_fp8(a, False)
        bq, sb = per_block_cast_to_fp8(b, False)
        ad = aq.float() * sa.repeat_interleave(128, 1)[:, :k]
        bd = bq.float() * sb.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
        sa = module.transform_sf_into_required_layout(
            sa, m, k, (1, 128), disable_ue8m0_cast=True
        )
        sb = module.transform_sf_into_required_layout(
            sb, n, k, (128, 128), disable_ue8m0_cast=True
        )
        quant_gold = ad.double() @ bd.double().T
        original_gold = a.double() @ b.double().T
        fp8out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        bf16out = torch.empty_like(fp8out)
        nativeout = torch.empty_like(fp8out)
        torchout = torch.empty_like(fp8out)
        floatout = torch.empty(m, n, device="cuda")

        def bf16_call(native, out):
            module.use_deterministic_algorithms(native)
            module.bf16_gemm_nt(a, b, out)

        variants = {
            "deepgemm_fp8_nt": lambda: module.fp8_gemm_nt(
                (aq, sa),
                (bq, sb),
                fp8out,
                recipe=(1, 128, 128),
                disable_ue8m0_cast=True,
            ),
            "deepgemm_bf16_default_nt": lambda: bf16_call(False, bf16out),
            "deepgemm_bf16_native_nt": lambda: bf16_call(True, nativeout),
            "torch_bf16_original_nt": lambda: torch.mm(a, b.T, out=torchout),
            "torch_fp32_dequant_nt": lambda: torch.mm(ad, bd.T, out=floatout),
        }
        outputs = (fp8out, bf16out, nativeout, torchout, floatout)
        errors = {}
        for (name, function), out in zip(variants.items(), outputs):
            function()
            gold = quant_gold if "fp8" in name or "dequant" in name else original_gold
            target = gold.to(out.dtype)
            tol = (5e-4, 1e-4) if out.dtype == torch.float32 else (0.125, 0.01)
            torch.testing.assert_close(out, target, atol=tol[0], rtol=tol[1], msg=name)
            metrics = error(out, target)
            if metrics["relative_l2"] > 0.003:
                raise AssertionError((name, metrics))
            errors[name] = {
                **metrics,
                "atol": tol[0],
                "rtol": tol[1],
                "relative_l2_limit": 0.003,
            }
        cases.append(
            {
                "shape_m_n_k": [m, n, k],
                "input_recipe": "FP8 e4m3fn; A per-token 128-K, B per-128x128 block; FP32 scales",
                "quantization_relative_l2_vs_original": error(
                    quant_gold, original_gold
                )["relative_l2"],
                "correctness": errors,
                "variants": {} if check_only else measure(variants),
            }
        )
        print(
            (m, n, k),
            {
                name: round(x["median_us"], 3)
                for name, x in cases[-1]["variants"].items()
            },
            flush=True,
        )
    return cases


def flash_cases(module, check_only):
    cases = []
    for dtype in (torch.float16, torch.bfloat16):
        for nq, nk, hq, hkv, causal in (
            (64, 64, 4, 4, False),
            (129, 131, 4, 2, True),
            (1, 1024, 8, 2, True),
            (256, 256, 4, 4, True),
        ):
            q = torch.randn(1, nq, hq, 64, device="cuda", dtype=dtype)
            k, v = [
                torch.randn(1, nk, hkv, 64, device="cuda", dtype=dtype)
                for _ in range(2)
            ]
            qt, kt, vt = [x.transpose(1, 2) for x in (q, k, v)]
            keys, values = (
                x.double().repeat_interleave(hq // hkv, 1) for x in (kt, vt)
            )
            scores = (qt.double() @ keys.transpose(-1, -2)) / (64**0.5)
            mask = (
                torch.arange(nk, device="cuda")[None, :]
                <= nk - nq + torch.arange(nq, device="cuda")[:, None]
            )
            if causal:
                scores = scores.masked_fill(~mask, -float("inf"))
            gold = (scores.softmax(-1) @ values).to(dtype)
            sdpa_mask = mask if causal and nq != nk else None
            variants = {
                "flash3_sm90": lambda: module.flash_attn_func(
                    q, k, v, causal=causal, num_splits=1
                ),
                "torch_sdpa": lambda: F.scaled_dot_product_attention(
                    qt,
                    kt,
                    vt,
                    attn_mask=sdpa_mask,
                    is_causal=causal and nq == nk,
                    enable_gqa=hq != hkv,
                ),
            }
            if nq == 1:
                variants["flash3_split_16"] = lambda: module.flash_attn_func(
                    q, k, v, causal=causal, num_splits=16
                )
            errors = {}
            tol = 2e-3 if dtype == torch.float16 else 2e-2
            for name, function in variants.items():
                actual = function()
                if name.startswith("flash"):
                    actual = actual.transpose(1, 2)
                torch.testing.assert_close(actual, gold, atol=tol, rtol=tol, msg=name)
                errors[name] = {**error(actual, gold), "atol": tol, "rtol": tol}
            times = {} if check_only else measure(variants)
            cases.append(
                {
                    "shape_b_hq_hkv_lq_lk_d": [1, hq, hkv, nq, nk, 64],
                    "dtype": str(dtype),
                    "causal": causal,
                    "alignment": "bottom_right",
                    "correctness": errors,
                    "variants": times,
                }
            )
            print(
                dtype,
                (nq, nk, hq, hkv),
                {name: round(x["median_us"], 3) for name, x in times.items()},
                flush=True,
            )
    return cases


def instruction_evidence(cache):
    if cache is None:
        return []
    evidence = []
    for p in sorted(cache.glob("cache/*/kernel.ptx")):
        text = p.read_text()
        patterns = {
            "tma_load": r"cp\.async\.bulk\.tensor[^;]*;",
            "tma_store": r"cp\.async\.bulk\.tensor[^;]*;",
            "wgmma": r"wgmma\.mma_async[^;]*;",
            "mbarrier": r"mbarrier\.[^;]*;",
        }
        tma = re.findall(patterns["tma_load"], text)
        counts = {
            "tma_load": sum(
                "global" in s and "shared::cluster.global" in s for s in tma
            ),
            "tma_store": sum("global.shared::cta" in s for s in tma),
            "wgmma": len(re.findall(patterns["wgmma"], text)),
            "mbarrier": len(re.findall(patterns["mbarrier"], text)),
        }
        evidence.append(
            {
                "cache_entry": p.parent.name,
                "ptx_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "cubin_sha256": hashlib.sha256(
                    p.with_name("kernel.cubin").read_bytes()
                ).hexdigest(),
                "static_instruction_sites": counts,
                "instruction_examples": list(dict.fromkeys(s.split()[0] for s in tma))[
                    :4
                ],
            }
        )
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", choices=["deepgemm", "flash3"], required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--jit-cache", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    module, source = provenance(args.project, args.checkout, args.installation)
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cases = (
        deepgemm_cases(module, args.check_only)
        if args.project == "deepgemm"
        else flash_cases(module, args.check_only)
    )
    flags = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("DG_JIT_", "FLASH_ATTENTION_"))
    }
    write_report(
        args.output,
        cases,
        upstream=source,
        environment_flags=flags,
        check_only=args.check_only,
        instruction_evidence=instruction_evidence(args.jit_cache),
        tf32=False,
        comparison="DeepGEMM FP8 and BF16 have separate references; FP32 dequant baseline has different output precision. Flash3 and SDPA match dtype/mask.",
        timing_scope="prewarmed GPU graphs; DeepGEMM quantization and scale transforms excluded; Flash3 output allocation uses graph pool",
    )


if __name__ == "__main__":
    main()
