"""Build the already checked out pinned source into an isolated target directory."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", choices=["deepgemm", "flash3"])
    parser.add_argument("checkout", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "case_studies/sources.json").read_text()
    )
    name = (
        "deepseek-ai/DeepGEMM"
        if args.project == "deepgemm"
        else "Dao-AILab/flash-attention"
    )
    commit = next(
        x["commit"] for x in manifest["repositories"] if x["repository"] == name
    )
    actual = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != commit:
        raise SystemExit("checkout does not match the pinned source manifest")
    flags = {"MAX_JOBS": "1" if args.project == "deepgemm" else "2"}
    if args.project == "deepgemm":
        flags["DG_FORCE_BUILD"] = "1"
    else:
        flags["FLASH_ATTENTION_FORCE_BUILD"] = "TRUE"
        for feature in (
            "BACKWARD",
            "PAGEDKV",
            "APPENDKV",
            "LOCAL",
            "SOFTCAP",
            "FP8",
            "VARLEN",
            "CLUSTER",
            "HDIM96",
            "HDIM128",
            "HDIM192",
            "HDIM256",
            "HDIMDIFF64",
            "HDIMDIFF192",
            "SM80",
        ):
            flags["FLASH_ATTENTION_DISABLE_" + feature] = "TRUE"
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-build-isolation",
        "--no-deps",
        "--target",
        str(args.target.resolve()),
        ".",
    ]
    cwd = args.checkout / ("hopper" if args.project == "flash3" else "")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    with (args.log_dir / (args.project + "-build.txt")).open("w") as out:
        result = subprocess.run(
            command,
            cwd=cwd,
            env={**os.environ, **flags},
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    record = {
        "command": command,
        "cwd": str(cwd.resolve()),
        "flags": flags,
        "commit": commit,
        "returncode": result.returncode,
    }
    (args.log_dir / (args.project + "-build.json")).write_text(
        json.dumps(record, indent=2) + "\n"
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
