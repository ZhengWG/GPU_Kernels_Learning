"""Build CUDA teaching libraries and measure preallocated calls on one stream."""

import ctypes
import functools
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
POINTER = ctypes.c_void_p
INT = ctypes.c_int
SIZE = ctypes.c_int64
LOADED_SOURCES = set()


@functools.lru_cache(None)
def library(relative_source, extra_flags=(), *, architecture=None):
    source = ROOT / relative_source
    LOADED_SOURCES.add(source)
    major, minor = torch.cuda.get_device_capability()
    architecture = architecture or f"sm_{major}{minor}"
    compiler = shutil.which("nvcc")
    if compiler is None:
        raise RuntimeError(
            "nvcc is required; install the CUDA Toolkit, not just its driver"
        )
    version = subprocess.check_output([compiler, "--version"], text=True)
    headers = sorted(
        p for p in (ROOT / "common").glob("*.cuh") if not p.name.startswith(".")
    )
    contents = source.read_bytes() + b"".join(p.read_bytes() for p in headers)
    key = hashlib.sha256(
        contents + repr((version, architecture, extra_flags)).encode()
    ).hexdigest()[:16]
    target = ROOT / "build" / "gpu" / f"{source.stem}-{key}.so"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(f".{os.getpid()}.so")
        command = [
            compiler,
            str(source),
            "-o",
            str(temporary),
            "-shared",
            "-Xcompiler=-fPIC",
            "-std=c++17",
            "-O3",
            "-lineinfo",
            f"-arch={architecture}",
            "-I",
            str(ROOT),
            *extra_flags,
        ]
        subprocess.run(command, check=True)
        temporary.replace(target)
        target.with_suffix(".json").write_text(
            json.dumps({"command": command, "nvcc": version}, indent=2) + "\n"
        )
    return ctypes.CDLL(str(target))


def bind(lib, name, arguments):
    function = getattr(lib, name)
    function.argtypes = arguments
    function.restype = INT
    return function


def checked(status):
    if status:
        raise RuntimeError(
            f"CUDA launch/API failed with status {status}; synchronize to check execution"
        )


def pointers(*tensors):
    return [POINTER(t.data_ptr()) for t in tensors]


def stream():
    return POINTER(torch.cuda.current_stream().cuda_stream)


def validate(*tensors, dtype=torch.float32):
    if not tensors or any(
        not t.is_cuda or t.dtype != dtype or not t.is_contiguous() for t in tensors
    ):
        raise ValueError(f"expected contiguous CUDA {dtype} tensors")
    if any(t.device != tensors[0].device for t in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if tensors[0].device.index != torch.cuda.current_device():
        raise ValueError(
            "select the tensor's CUDA device before calling the experiment"
        )


def output_like(shape, inputs, out=None, dtype=torch.float32):
    if out is None:
        return torch.empty(shape, device=inputs[0].device, dtype=dtype)
    validate(out, dtype=dtype)
    if tuple(out.shape) != tuple(shape) or out.device != inputs[0].device:
        raise ValueError("output shape/device mismatch")
    if any(
        out.untyped_storage().nbytes() > 0
        and t.untyped_storage().nbytes() > 0
        and out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
        for t in inputs
    ):
        raise ValueError("output must have separate storage")
    return out


def measure(variants, *, warmup=20, inner=32, replays=10, trials=7):
    """CUDA events around graph replays; report per-call device time in us."""
    graphs = {}
    for name, function in variants.items():
        for _ in range(warmup):
            function()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(inner):
                function()
        graphs[name] = graph
        graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in variants}
    rng = random.Random(17)
    for _ in range(trials):
        order = list(variants)
        rng.shuffle(order)
        for name in order:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / (inner * replays))
    return {
        name: {
            "samples_us": values,
            "median_us": statistics.median(values),
            "min_us": min(values),
            "max_us": max(values),
        }
        for name, values in samples.items()
    }


def write_report(path, cases, **metadata):
    inputs = {*ROOT.glob("common/*.py"), *ROOT.glob("common/*.cuh")}
    for source in LOADED_SOURCES:
        inputs.add(source)
        inputs.update(source.parent.glob("*.py"))
    inputs = sorted(p for p in inputs if not p.name.startswith("."))
    report = {
        "command": [sys.executable, *sys.argv],
        "base_commit": os.environ.get("GKL_BASE_COMMIT"),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "seed": 123,
        "timing": {
            "method": "CUDA events around CUDA graph replays",
            "warmup": 20,
            "calls_per_graph": 32,
            "replays": 10,
            "trials": 7,
            "scope": "preallocated device calls; no build, allocation, transfers or host dispatch",
        },
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs
        },
        "cases": cases,
        **metadata,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(destination)
