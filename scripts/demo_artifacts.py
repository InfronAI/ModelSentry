"""Create a pair of tiny SafeTensors examples without loading any external model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def create_pair(root: Path) -> None:
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    matrix = np.eye(64, dtype=np.float32)
    for name in ("baseline", "target"):
        folder = root / name
        folder.mkdir(mode=0o700)
        value = matrix.copy()
        if name == "target":
            value[0, 0] += 0.125
        save_file(
            {"projection.weight": value, "projection.bias": np.zeros(64, dtype=np.float32)},
            str(folder / "example.safetensors"),
        )
        (folder / "config.json").write_text('{"fixture": true, "dimensions": 64}\n', encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("reports/demo-models"), help="New directory to create"
    )
    args = parser.parse_args()
    try:
        create_pair(args.out)
    except FileExistsError:
        parser.error(
            "The destination already exists. Reuse the existing example or select a new --out directory."
        )
    print(f"Generated two small tensor fixtures with one changed matrix element under {args.out}")


if __name__ == "__main__":
    main()
