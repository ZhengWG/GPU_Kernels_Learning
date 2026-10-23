import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from common.gpu import ROOT
from kernels.gemm.hopper.run import _library


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    shared = Path(_library()._name)
    records = []
    source = ROOT / "kernels/gemm/hopper/hopper.cu"
    compiler = shutil.which("nvcc")
    commands = [
        (
            [
                compiler,
                str(source),
                "--ptx",
                "-arch=compute_90a",
                "-std=c++17",
                "-O3",
                "-lineinfo",
                "-I",
                str(ROOT),
                "-o",
                str(output / "hopper.ptx"),
            ],
            "ptx-build.txt",
        ),
        (["cuobjdump", "--dump-sass", str(shared)], "hopper.sass.txt"),
        (["cuobjdump", "--dump-resource-usage", str(shared)], "resources.txt"),
    ]
    for command, log in commands:
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        (output / log).write_text(result.stdout + result.stderr)
        records.append(
            {"command": command, "returncode": result.returncode, "log": log}
        )
        result.check_returncode()
    ptx = (output / "hopper.ptx").read_text()
    sass = (output / "hopper.sass.txt").read_text()
    report = {
        "actual_library_sha256": hashlib.sha256(shared.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "build": json.loads(shared.with_suffix(".json").read_text()),
        "commands": records,
        "static_instruction_lines": {
            "ptx_wgmma_mma": sum(
                "wgmma.mma_async" in line for line in ptx.splitlines()
            ),
            "ptx_tma_copy": sum(
                "cp.async.bulk.tensor" in line for line in ptx.splitlines()
            ),
            "sass_hgmma": sum("HGMMA" in line for line in sass.splitlines()),
            "sass_utmaldg": sum("UTMALDG" in line for line in sass.splitlines()),
        },
        "artifact_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.iterdir()
            if p.is_file()
        },
        "scope": "static instructions in generated code, not dynamic execution counters",
    }
    (output / "inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["static_instruction_lines"])


if __name__ == "__main__":
    main()
