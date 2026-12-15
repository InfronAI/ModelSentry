"""Refresh the hash-pinned environments with uv pip compile. No index credentials emitted."""

from __future__ import annotations

import argparse
import os
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upgrade", action="store_true", help="Re-resolve existing version pins")
    parser.add_argument("--uv", default="uv", help="Path to the uv executable")
    args = parser.parse_args()
    os.chdir(ROOT)
    (ROOT / "requirements").mkdir(exist_ok=True)
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    common = [d for d in project["dependencies"] if d.startswith(("numpy", "safetensors"))]
    whitebox = "\n".join(common + project["optional-dependencies"]["whitebox"]) + "\n"
    command = [args.uv, "pip", "compile", "--generate-hashes", "--universal", "--no-header", "--quiet"]
    if args.upgrade:
        command.append("--upgrade")
    for name, flags in (("core", []), ("dev", ["--extra", "dev"])):
        subprocess.run(
            [
                *command,
                "pyproject.toml",
                "--python-version",
                "3.11",
                *flags,
                "--output-file",
                f"requirements/{name}.txt",
            ],
            check=True,
        )
    evaluator = [d for d in project["dependencies"] if d.startswith(("numpy", "pydantic"))]
    subprocess.run(
        [
            *command,
            "-",
            "--constraint",
            "requirements/core.txt",
            "--python-version",
            "3.11",
            "--output-file",
            "requirements/evaluator.txt",
        ],
        input="\n".join(evaluator) + "\n",
        text=True,
        check=True,
    )
    subprocess.run(
        [
            *command,
            "-",
            "--torch-backend",
            "cpu",
            "--python-version",
            "3.12",
            "--output-file",
            "requirements/whitebox-cpu.txt",
        ],
        input=whitebox,
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
