"""Check all predeclared bundles and freeze prediction receipts before label access."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.blind.prepare_study import HERE, PROTOCOL
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.schema import MAX_JSON, Blind, Predictions, digest, encode, parse


def freeze(root: Path) -> dict:
    pins = {}
    for name in ("protocol", "sources"):
        file = name + ".json"
        expected = bounded_bytes(HERE / file)
        if bounded_bytes(root / file) != expected:
            raise ValueError(f"{name} differs from the study")
        pins[name + "_sha256"] = digest(expected)
    cohorts = {}
    for name, n in PROTOCOL["planned"].items():
        base = root / name
        data = bounded_bytes(base / "prepared/blind/manifest.json", MAX_JSON)
        bundle = parse(Blind, data)
        values = bounded_bytes(base / "predictions.json", MAX_JSON)
        pred = parse(Predictions, values)
        common = dict(samples=n, method_sha256=bundle.method_sha256, bundle_sha256=digest(data))
        curator = {**common, "commitment": bundle.commitment}
        predictor = {**common, "predictions_sha256": digest(values)}
        if (
            strict_json(bounded_bytes(base / "prepared/receipt.json")) != curator
            or strict_json(bounded_bytes(base / "prediction-receipt.json")) != predictor
            or len(bundle.samples) != n
            or [row.token for row in pred.rows] != [row.token for row in bundle.samples]
            or pred.method_sha256 != bundle.method_sha256
            or pred.bundle_sha256 != common["bundle_sha256"]
        ):
            raise ValueError(f"Receipt mismatch for {name}")
        cohorts[name] = {**curator, **predictor}
    return {**pins, "cohorts": cohorts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = encode(freeze(args.root))
    atomic_write(args.out, data, replace=False)
    print(digest(data))


if __name__ == "__main__":
    main()
