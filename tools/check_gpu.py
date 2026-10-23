"""Run GPU correctness tests, optionally under NVIDIA Compute Sanitizer."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "basics": "kernels/basics/vector_add",
    "classic": "kernels/operators/classic",
    "triton-softmax": "kernels/operators/triton_softmax",
    "dropout": "kernels/operators/dropout_philox",
    "gemm": "kernels/gemm/stages",
    "gemm-scheduling": "kernels/gemm/scheduling",
    "hopper": "kernels/gemm/hopper",
    "attention": "kernels/attention/forward",
    "attention-advanced": "kernels/attention/advanced",
    "attention-fused": "kernels/attention/fused_training",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=[*SUITES, "all"], default="all")
    parser.add_argument("--sanitizer", choices=["memcheck", "racecheck", "synccheck"])
    parser.add_argument("--output-dir", default="results/local")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit(
            "A working CUDA GPU is required; skipped tests are not GPU validation"
        )
    suites = list(SUITES.values()) if args.suite == "all" else [SUITES[args.suite]]
    command = [sys.executable, "-m", "pytest", *suites, "-q", "-x"]
    if args.sanitizer:
        sanitizer = shutil.which("compute-sanitizer")
        if sanitizer is None:
            raise SystemExit("compute-sanitizer is required for this check")
        command = [
            sanitizer,
            "--tool",
            args.sanitizer,
            "--error-exitcode",
            "1",
            *command,
        ]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    name = f"{args.suite}-{args.sanitizer or 'pytest'}"
    log = output / f"{name}.txt"
    with log.open("w") as stream:
        result = subprocess.run(
            command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False
        )
    (output / f"{name}.json").write_text(
        json.dumps(
            {
                "command": command,
                "utc": datetime.now(timezone.utc).isoformat(),
                "returncode": result.returncode,
                "log": log.name,
            },
            indent=2,
        )
        + "\n"
    )
    print(log.read_text())
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
