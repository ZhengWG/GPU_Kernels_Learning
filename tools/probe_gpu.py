"""Record the selected GPU and toolchain without importing any serving engine."""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def command(arguments):
    result = subprocess.run(arguments, capture_output=True, text=True, check=False)
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A working CUDA GPU is required")
    target = ROOT / "build" / "device_info"
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["nvcc", str(ROOT / "tools/device_info.cu"), "-o", str(target)], check=True
    )
    properties = json.loads(subprocess.check_output([str(target)], text=True))
    packages = {}
    for name in ("torch", "pytest", "triton", "numpy", "ninja"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    selected = str(torch.cuda.get_device_properties(0).uuid)
    if not selected.startswith("GPU-"):
        selected = "GPU-" + selected
    report = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "torch_cuda_build": torch.version.cuda,
        "visible_count": torch.cuda.device_count(),
        "selected_uuid": selected,
        "visible_devices": {
            k: os.environ.get(k)
            for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
        },
        "properties": properties,
        "nvcc": command(["nvcc", "--version"]),
        "gpu_snapshot": command(
            [
                "nvidia-smi",
                "-i",
                selected,
                "--query-gpu=uuid,name,driver_version,pstate,utilization.gpu,memory.used,memory.total,clocks.sm,clocks.mem,power.draw,power.limit",
                "--format=csv",
            ]
        ),
        "compute_processes": command(
            [
                "nvidia-smi",
                "-i",
                selected,
                "--query-compute-apps=gpu_uuid,pid,used_memory,name",
                "--format=csv",
            ]
        ),
        "tools": {
            name: shutil.which(name)
            for name in ("compute-sanitizer", "ncu", "nsys", "cmake", "g++")
        },
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
