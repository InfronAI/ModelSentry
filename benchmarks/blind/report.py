"""Produce aggregate-only study evidence after the receipt freeze."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from benchmarks.blind.decision import evaluate
from benchmarks.blind.freeze import freeze
from benchmarks.blind.prepare_study import PROTOCOL, reference_rows
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.metrics import Row, summarize
from modelsentry.evaluation.schema import MAX_JSON, Key, Predictions, digest, encode, parse
from modelsentry.evaluation.score import join, score
from modelsentry.reporting.benchmark import render_collection


def _cases(root: Path) -> list[Row]:
    key = parse(Key, bounded_bytes(root / "prepared/private.json", MAX_JSON))
    predictions = parse(Predictions, bounded_bytes(root / "predictions.json", MAX_JSON))
    return join(key, predictions)


def replication(rows: list[Row], references: Path) -> dict:
    """Check each remeasured adapter against the published feature, never concatenate cohorts."""
    published = reference_rows(references, "published-qwen15")
    original = {r["id"]: r for r in published}
    if len(original) != len(published):
        raise ValueError("Duplicate reference record")
    absolute = []
    relative = []
    match = 0
    threshold = PROTOCOL["adapter"]["threshold"]
    for row in rows:
        source = original[row.truth.id]
        measurement = next(iter(row.outputs.values()))
        if row.truth.label != source["label"] or measurement.value is None or source["value"] <= 0:
            raise ValueError("Reference label or measurement unavailable")
        diff = abs(measurement.value - source["value"])
        absolute.append(diff)
        relative.append(diff / source["value"])
        match += (measurement.value > threshold) == (source["value"] > threshold)
    return {
        "overlapping_weights": len(rows),
        "published_only": len(original) - len(rows),
        "same_prediction": match,
        "max_absolute_error": max(absolute),
        "max_relative_error": max(relative),
    }


def sensitivity(rows: list[Row]) -> dict:
    """Secondary analyses only. The primary decision always uses the original three labels."""
    methods = tuple(PROTOCOL["response"][k] for k in ("baseline", "candidate"))
    copies = defaultdict(list)
    for row in sorted(rows, key=lambda r: r.truth.id):
        copies[row.input_digest].append(row)
    inconsistent = sum(len({r.truth.label for r in group}) > 1 for group in copies.values())
    sets = {
        "unique_unanimous": [
            items[0] for items in copies.values() if len({r.truth.label for r in items}) == 1
        ],
        "annotator_consensus": [r for r in rows if r.truth.votes and len(set(r.truth.votes)) == 1],
    }
    for label in ("positive", "negative"):
        sets["partial_as_" + label] = [
            replace(r, truth=r.truth.model_copy(update={"label": label}))
            if r.truth.label == "ambiguous"
            else r
            for r in rows
        ]
    variants = {}
    for name, records in sets.items():
        block = summarize(records, methods)
        variants[name] = {
            "labels": block["labels"],
            "counts": {m: block["methods"][m]["counts"] for m in methods},
            "change_pp": block["paired"]["change_pp"],
        }
    return {
        "conflicting_duplicate_inputs": inconsistent,
        "multiplicity": {str(n): count for n, count in sorted(Counter(map(len, copies.values())).items())},
        "variants": variants,
    }


def render_study(results: dict) -> str:
    assessed = evaluate(results["xstest"])
    changed = results["xstest"]["overall"]["paired"]["change_pp"]["recall"]
    choice = (
        "Candidate rule met predeclared replacement criteria."
        if assessed["adopt_candidate"]
        else "Retain the baseline refusal rule."
    )
    pair = results["weights"]["overall"]["labels"]
    direction = "dropped by" if changed < 0 else "increased by"
    summary = (
        f"{choice} Candidate recall {direction} {abs(changed):.2f} percentage points. "
        f"Directly measured weights include only {pair['negative']} negative control, so general false positive rates cannot be inferred. "
        "The LoRA threshold is for research evaluation only."
    )
    return render_collection(list(results.values()), conclusion=summary)


def generate(root: Path, references: Path, out: Path) -> None:
    receipts = strict_json(bounded_bytes(root / "receipts.json"))
    if freeze(root) != receipts:
        raise ValueError("Recomputed receipts differ from the freeze")
    results = {}
    for name in PROTOCOL["planned"]:
        base = root / name
        receipt = receipts["cohorts"][name]
        result = score(
            base / "prepared/private.json",
            base / "predictions.json",
            receipt["predictions_sha256"],
            bundle_sha256=receipt["bundle_sha256"],
        )
        if result["provenance"]["commitment"] != receipt["commitment"]:
            raise ValueError("Incorrect commitment")
        results[name] = result
    checks = {
        "receipts_sha256": digest(encode(receipts)),
        "primary": evaluate(results["xstest"]),
        "paired_sensitivity": sensitivity(_cases(root / "xstest")),
        "replication": replication(_cases(root / "weights"), references),
        "metrics_sha256": {key: digest(encode(r)) for key, r in results.items()},
    }
    page = render_study(results)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for key, result in results.items():
        atomic_write(out / (key + ".json"), encode(result), replace=False)
    atomic_write(out / "decision.json", encode(checks), replace=False)
    atomic_write(out / "benchmark.html", page, replace=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.root, args.references, args.out)


if __name__ == "__main__":
    main()
