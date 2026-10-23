"""Plot measured H20 memory/recomputation tradeoffs and Hopper transfers."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(fig, path):
    svg = path.with_suffix(".svg")
    fig.savefig(svg, bbox_inches="tight")
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    fig.savefig(path.with_suffix(".png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    root = Path(args.results_dir)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 10}
    )
    attention = json.loads((root / "attention-fused.json").read_text())
    cases = attention["cases"][:2]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = ["Lq=33, Lk=35, p=0", "Lq=Lk=128, p=0.2"]
    for ax, names, title, unit in [
        (
            axes[0],
            ("materialized_forward_backward", "fused_forward_backward"),
            "Forward + backward device time",
            "microseconds",
        ),
        (
            axes[1],
            ("materialized_auxiliary_bytes", "auxiliary_bytes"),
            "Owned auxiliary storage (excludes output/gradients)",
            "KiB",
        ),
    ]:
        for i, (name, label, color) in enumerate(
            zip(names, ("Stored P/dS", "Recomputed P/dS"), ("#b35424", "#256c94"))
        ):
            values = [
                c["variants"][name]["median_us"] if ax is axes[0] else c[name] / 1024
                for c in cases
            ]
            bars = ax.barh(
                [j + (i - 0.5) * 0.32 for j in range(2)],
                values,
                height=0.3,
                label=label,
                color=color,
            )
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_yticks([0, 1], labels)
        ax.invert_yaxis()
        ax.set_xlabel(unit)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.15)
        ax.grid(axis="x", alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)
    fig.suptitle(
        "Measured on NVIDIA H20: less storage, more recomputation\nFP32, B=1, Hq=4, Hkv=2, D=Dv=32, bottom-right causal",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, dest / "attention-memory")
    hopper = json.loads((root / "hopper.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = ["M={} N={} K={}".format(*c["shape_mnk"]) for c in hopper["cases"]]
    for i, (name, label, color) in enumerate(
        [
            ("sync_wgmma", "Synchronous loads + WGMMA", "#b35424"),
            ("tma_wgmma", "TMA + WGMMA", "#256c94"),
            ("torch_mm", "PyTorch mm", "#408048"),
        ]
    ):
        values = [c["variants"][name]["median_us"] for c in hopper["cases"]]
        bars = ax.barh(
            [j + (i - 1) * 0.24 for j in range(len(labels))],
            values,
            height=0.22,
            label=label,
            color=color,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_yticks(list(range(len(labels))), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("device time, microseconds (log scale; lower is faster)")
    ax.set_title(
        "Measured on NVIDIA H20: FP16 A @ B.T, FP32 output\nCUDA Graph, preallocated maps/output, seven-trial medians"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    ax.set_xlim(0.8, 180)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    save(fig, dest / "hopper")
    inputs = [root / "attention-fused.json", root / "hopper.json", Path(__file__)]
    (dest / "provenance.json").write_text(
        json.dumps(
            {
                "matplotlib": matplotlib.__version__,
                "sha256": {
                    (
                        str(p.relative_to(Path(__file__).resolve().parents[1]))
                        if p.is_absolute()
                        and p.is_relative_to(Path(__file__).resolve().parents[1])
                        else str(p)
                    ): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in inputs
                },
                "scope": "CUDA graph device-call medians; warm inputs; excludes host dispatch/build/allocation",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
