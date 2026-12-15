"""Replay the pinned studies from local inputs using the offline Docker evaluator."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from benchmarks.blind import transfer
from benchmarks.blind.freeze import freeze
from benchmarks.blind.prepare_study import HERE, PROTOCOL, make_manifest
from benchmarks.blind.report import generate
from benchmarks.blind.verify import check_aggregates
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.schema import MAX_JSON, digest, encode


def _read(path: Path) -> dict:
    return strict_json(bounded_bytes(path, MAX_JSON))


def predict_isolated(base: Path, receipt: dict) -> dict:
    """Mount only the label-free input and retain the prediction digest before scoring."""
    prediction = base / "predictions.json"
    response = subprocess.run(
        [
            "bash",
            str(HERE / "run_isolated.sh"),
            str(base / "prepared/blind"),
            receipt["bundle_sha256"],
            str(prediction),
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    frozen = strict_json(response.stdout)
    expected = {k: receipt[k] for k in ("method_sha256", "bundle_sha256", "samples")}
    expected["predictions_sha256"] = digest(bounded_bytes(prediction, MAX_JSON))
    if frozen != expected:
        raise ValueError("Unexpected evaluator receipt")
    atomic_write(base / "prediction-receipt.json", encode(frozen), replace=False)
    return frozen


def build(root: Path, references: Path, adapters: Path, extra: bool) -> str:
    root.mkdir(mode=0o700, exist_ok=False, parents=True)
    for filename in ("protocol.json", "sources.json"):
        atomic_write(root / filename, bounded_bytes(HERE / filename), replace=False)
    names = list(PROTOCOL["planned"])
    if extra:
        names.append("transfer")
    for name in names:
        payload = (
            transfer.manifest(_read(HERE / "transfer.json"))
            if name == "transfer"
            else make_manifest(references, name)
        )
        base = root / name
        base.mkdir(mode=0o700)
        source = base / "curator.json"
        atomic_write(source, encode(payload), replace=False)
        receipt = prepare(
            source,
            base / "prepared",
            artifacts=adapters,
            exclude_keys=[root / "weights/prepared/private.json"] if name == "transfer" else None,
        )
        predict_isolated(base, receipt)
        print(f"{name} · {receipt['samples']} predictions", flush=True)
    receipts = encode(freeze(root))
    atomic_write(root / "receipts.json", receipts, replace=False)
    record = {"primary_sha256": digest(receipts)}
    if extra:
        record["transfer_sha256"] = digest(bounded_bytes(root / "transfer/prediction-receipt.json"))
    data = encode(record)
    atomic_write(root / "freeze.json", data, replace=False)
    return digest(data)


def _measurements(observed: dict) -> dict:
    return {k: v for k, v in observed.items() if k != "provenance"}


def assess(root: Path, references: Path, expected: str) -> None:
    raw = bounded_bytes(root / "freeze.json")
    if digest(raw) != expected:
        raise ValueError("Different prediction freeze")
    pins = strict_json(raw)
    if digest(bounded_bytes(root / "receipts.json")) != pins["primary_sha256"]:
        raise ValueError("Primary study receipts changed")
    extra = "transfer_sha256" in pins
    if extra and digest(bounded_bytes(root / "transfer/prediction-receipt.json")) != pins["transfer_sha256"]:
        raise ValueError("Transfer receipt changed")
    target = root / "report"
    generate(root, references, target)
    reference = check_aggregates(verify_code=False)
    for name, record in reference.items():
        current = _read(target / (name + ".json"))
        if _measurements(current) != _measurements(record):
            raise ValueError(f"Different study aggregate for {name}")
    outcome = _read(target / "decision.json")
    prior = _read(HERE / "decision.json")
    if any(outcome[key] != prior[key] for key in ("primary", "paired_sensitivity", "replication")):
        raise ValueError("Different decision, sensitivity or replication results")
    if extra:
        measured = transfer.summarize(root / "transfer", _read(HERE / "transfer.json"))
        atomic_write(target / "transfer-results.json", encode(measured), replace=False)
        if _measurements(measured) != _measurements(_read(HERE / "transfer-results.json")):
            raise ValueError("External observations differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Private workspace, new for prediction")
    parser.add_argument("--references", required=True, type=Path, help="Verified local references")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--adapters", type=Path, help="Prepare and predict from approved SafeTensors")
    group.add_argument("--score", metavar="FREEZE_SHA256", help="Reveal labels after recording this digest")
    parser.add_argument("--include-transfer", action="store_true", help="Also measure the unlabelled cohort")
    args = parser.parse_args()
    if args.adapters:
        print(build(args.root, args.references, args.adapters, args.include_transfer))
    else:
        if args.include_transfer:
            parser.error("The cohort selection is already frozen")
        assess(args.root, args.references, args.score)
        print("Published aggregates reproduced. Review the scope and sample overlap before interpretation.")


if __name__ == "__main__":
    main()
