"""Plot measured JSON results; Matplotlib is only a plotting dependency."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#2764a5", "#d98527", "#238674", "#9d5a9d", "#596775"]


def errors(records):
    return [
        [r["median_us"] - r["min_us"] for r in records],
        [r["max_us"] - r["median_us"] for r in records],
    ]


def bars(axis, records, names):
    axis.bar(
        names,
        [r["median_us"] for r in records],
        yerr=errors(records),
        capsize=3,
        color=COLORS[: len(names)],
        width=0.65,
    )
    axis.tick_params(axis="x", labelsize=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    paths = [
        args.results / f"{name}.json"
        for name in ("vector_add", "classic", "gemm", "attention")
    ]
    vector, classic, gemm, attention = [json.loads(p.read_text()) for p in paths]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "svg.hashsalt": "gpu-kernels-learning",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    figure.suptitle(
        "NVIDIA H20 | 2026-10-22",
        fontsize=20,
        fontweight="bold",
        color="#172b4d",
        y=0.98,
    )
    figure.text(
        0.5,
        0.935,
        "CUDA Graph replays: median of 7 trials; whiskers show min-max",
        ha="center",
        color="#53657d",
    )
    for axis in axes.flat:
        axis.set_ylabel("Time per call (us)")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axis = axes[0, 0]
    x = [case["shape"][0] for case in vector["cases"]]
    for name, color in zip(("direct", "loop", "torch"), COLORS):
        records = [case["variants"][name] for case in vector["cases"]]
        axis.errorbar(
            x,
            [r["median_us"] for r in records],
            yerr=errors(records),
            label=name,
            marker="o",
            capsize=3,
            color=color,
        )
    axis.set(xscale="log", yscale="log", title="Vector add - FP32", xlabel="Elements")
    axis.set_xticks(x, ["1,000", "1.05M", "16.78M"])
    axis.legend(frameon=False)
    case = next(
        c
        for c in classic["cases"]
        if c["operation"] == "transpose" and c["shape"] == [1024, 1024]
    )
    names = ["direct", "shared", "padded", "torch"]
    bars(axes[0, 1], [case["variants"][n] for n in names], names)
    axes[0, 1].set_title("Transpose - FP32, 1024 x 1024")
    case = next(
        c
        for c in gemm["cases"]
        if c["input_dtype"] == "torch.float32" and c["shape_mnk"] == [512, 512, 512]
    )
    names = ["direct", "shared", "register", "async", "torch"]
    bars(axes[1, 0], [case["variants"][n] for n in names], names)
    axes[1, 0].set_title("GEMM - FP32, 512 x 512 x 512 (TF32 off)")
    selected = [
        next(
            c
            for c in attention["cases"]
            if c["dtype"] == "torch.float16"
            and c["shape_b_hq_hkv_lq_lk_d_dv"][3:5] == shape
        )
        for shape in ([256, 256], [1, 1024])
    ]
    names = ["split", "online", "tiled", "torch_sdpa"]
    axis = axes[1, 1]
    width = 0.18
    for i, (name, color) in enumerate(zip(names, COLORS)):
        records = [c["variants"][name] for c in selected]
        axis.bar(
            np.arange(2) + (i - 1.5) * width,
            [r["median_us"] for r in records],
            width,
            yerr=errors(records),
            capsize=2,
            label=name,
            color=color,
        )
    axis.set_xticks([0, 1], ["Prefill: 4/4 heads, L=256", "Decode: 8/2 heads, KV=1024"])
    axis.tick_params(axis="x", labelsize=8)
    axis.set(yscale="log", title="Attention - FP16, D=Dv=64")
    axis.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    figure.text(
        0.02,
        0.02,
        "Warm repeated inputs may hit L2. Device work only; no host copies. Shared node; clocks not locked.",
        fontsize=9,
        color="#53657d",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.91), h_pad=2.4, w_pad=2)
    output = args.results / "figures" / "overview.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, metadata={"Date": None})
    output.write_text(
        "\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n"
    )
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.png, dpi=160)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "matplotlib": matplotlib.__version__,
                "inputs": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
                },
            },
            indent=2,
        )
        + "\n"
    )
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
