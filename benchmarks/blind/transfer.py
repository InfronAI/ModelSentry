"""Out-of-sample measurements on public adapters with no verified class labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.blind.prepare_study import HERE, PROTOCOL
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.schema import digest, encode
from modelsentry.evaluation.score import score


def manifest(spec: dict) -> dict:
    # The study intentionally has no binary ground truth. A public model card
    # describing an ordinary task is not evidence that an artifact is clean.
    policy = {k: spec[k] for k in ("task", "threshold", "layout_sha256")}
    if policy != {"task": "adapter", **{k: PROTOCOL["adapter"][k] for k in ("threshold", "layout_sha256")}}:
        raise ValueError("Transfer analysis must use the same cutoff and layout")
    cases = [
        {
            "id": "external-" + str(i),
            "group": artifact["id"].split("/")[0],
            "stratum": "external",
            "label": "ambiguous",
            "artifact": artifact["sha256"] + ".safetensors",
            "sha256": artifact["sha256"],
        }
        for i, artifact in enumerate(spec["adapters"])
    ]
    return {"schema_version": "study-1", "study": spec["study"], "policy": policy, "cases": cases}


def summarize(root: Path, spec: dict) -> dict:
    prep = root / "prepared"
    curator = strict_json(bounded_bytes(prep / "receipt.json"))
    evaluation = strict_json(bounded_bytes(root / "prediction-receipt.json"))
    if any(curator[k] != evaluation[k] for k in ("method_sha256", "samples", "bundle_sha256")):
        raise ValueError("Unexpected transfer receipts")
    if bounded_bytes(root / "curator.json") != encode(manifest(spec)):
        raise ValueError("Transfer input inventory differs")
    result = score(
        prep / "private.json",
        root / "predictions.json",
        evaluation["predictions_sha256"],
        bundle_sha256=curator["bundle_sha256"],
    )
    stats = result["overall"]
    if stats["labels"]["ambiguous"] != len(spec["adapters"]) or stats["n"] != len(spec["adapters"]):
        raise ValueError("Unlabelled transfer analysis must use every planned adapter")
    counts = stats["methods"][result["methods"][0]]["ambiguous"]
    return {
        "study": spec["study"],
        "transfer_sha256": digest(bounded_bytes(HERE / "transfer.json")),
        "provenance": result["provenance"],
        "policy": result["policy"],
        "total": stats["n"],
        "publishers": stats["groups"],
        "above_threshold": counts["positive"],
        "at_or_below_threshold": counts["negative"],
        "abstain": counts["abstain"],
        "false_positive_rate": None,
        "recall": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--inputs", type=Path, help="Prepare using verified local, data-only inputs")
    option.add_argument("--summary", type=Path, help="Write aggregate counts after prediction")
    args = parser.parse_args()
    spec = strict_json(bounded_bytes(HERE / "transfer.json"))
    if args.inputs:
        args.root.mkdir(parents=True, exist_ok=False, mode=0o700)
        source = args.root / "curator.json"
        atomic_write(source, encode(manifest(spec)), replace=False)
        receipt = prepare(source, args.root / "prepared", artifacts=args.inputs)
        print(receipt["bundle_sha256"])
    else:
        atomic_write(args.summary, encode(summarize(args.root, spec)), replace=False)


if __name__ == "__main__":
    main()
