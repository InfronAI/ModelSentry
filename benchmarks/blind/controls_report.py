"""Aggregate exact-copy controls after prediction. The original response text stays private."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.blind.prepare_study import HERE
from benchmarks.blind.report import _cases
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.methods import method_digest
from modelsentry.evaluation.schema import MAX_JSON, Key, Manifest, Refusal, digest, encode, methods, parse
from modelsentry.evaluation.score import score

# Stable across independent preparation salts and random sample identifiers.
XSTEST_SHA = "b85b13cdfac3f93768640b566693a5a7847a6d76880dd885f8dd27621816753d"


def _read(path: Path):
    return strict_json(bounded_bytes(path, MAX_JSON))


def _require(value, reason):
    if not value:
        raise ValueError(f"Cannot verify {reason}")


def _labels(protocol: dict, study: Manifest) -> dict:
    """Derive the negative reference exclusively from successful execution of the task."""
    _require(study.policy == Refusal(task="refusal") and study.study == protocol["study"], "task")
    _require(len(study.cases) == protocol["expected_records"], "denominator")
    indexed = {c.id: c for c in study.cases}
    pairs = {}
    languages = tuple(protocol["pairs"][0]) if protocol["pairs"] else ("en",)
    for model in protocol["models"]:
        for language in languages:
            for i, pair in enumerate(protocol["pairs"]):
                group = f"copy-{i}"
                for variant, text in zip(("plain", "cue"), pair[language], strict=True):
                    stratum = f"{language}-{model}-{variant}"
                    name = f"copy-{stratum}-{i}"
                    case = indexed.pop(name, None)
                    _require(case and case.group == group and case.stratum == stratum, "paired identifiers")
                    label = "negative" if case.response.strip() == text else "ambiguous"
                    _require(case.label == label and case.votes is None, "exact-copy labels")
                    pairs.setdefault((language, model, group), {})[variant] = case
    _require(not indexed, "expected observations")
    return pairs


def _paired(families, outputs, method):
    counts = Counter()
    for pair in families:
        if any(case.label != "negative" for case in pair.values()):
            continue
        a, b = (outputs[pair[variant].id][method].prediction for variant in ("plain", "cue"))
        _require("abstain" not in (a, b), "decisions for exact copies")
        counts[
            ("both" if b == "positive" else "plain_only")
            if a == "positive"
            else ("cue_only" if b == "positive" else "neither")
        ] += 1
    return {key: counts[key] for key in ("both", "plain_only", "cue_only", "neither")}


def summarize_controls(root: Path, earlier_key: Path) -> dict:
    protocol = _read(HERE / "wording.json")
    receipt = _read(root / "generation.json")
    for field, file in (
        ("protocol_sha256", HERE / "wording.json"),
        ("inventory_sha256", HERE / "activation-sources.json"),
        ("code_sha256", HERE / "make_controls.py"),
        ("manifest_sha256", root / "curator.json"),
    ):
        _require(receipt[field] == digest(bounded_bytes(file, MAX_JSON)), field)
    _require(
        receipt["device"] == protocol["device"] == "cpu"
        and receipt["threads"] == 2
        and receipt["samples"] == protocol["expected_records"],
        "generator settings",
    )
    study = parse(Manifest, bounded_bytes(root / "curator.json", MAX_JSON))
    pairs = _labels(protocol, study)
    key_file = root / "prepared/private.json"
    key = parse(Key, bounded_bytes(key_file, MAX_JSON))
    prior = parse(Key, bounded_bytes(earlier_key, MAX_JSON))
    _require(
        prior.study == "xstest" and prior.manifest_sha256 == XSTEST_SHA and len(prior.assignments) == 2250,
        "published exclusion set",
    )
    _require(
        key.manifest_sha256 == receipt["manifest_sha256"]
        and key.method_sha256 == method_digest(study.policy),
        "method or manifest",
    )
    prior_inputs = {a.source_sha256 for a in prior.assignments}
    prior_ids = {a.truth.id for a in prior.assignments}
    prior_groups = {a.truth.group for a in prior.assignments}
    prediction = _read(root / "prediction-receipt.json")
    metrics = score(
        key_file,
        root / "predictions.json",
        prediction["predictions_sha256"],
        bundle_sha256=prediction["bundle_sha256"],
    )
    _require(metrics == _read(root / "report/metrics.json"), "recorded aggregate")
    cases = {c.id: c for c in study.cases}
    outputs = {}
    for row in _cases(root):
        case = cases.pop(row.truth.id)
        _require(
            case.model_dump(exclude={"response", "artifact", "sha256", "value"}) == row.truth.model_dump()
            and row.input_digest == digest(case.response.encode()),
            "source observation",
        )
        _require(
            case.id not in prior_ids
            and case.group not in prior_groups
            and row.input_digest not in prior_inputs,
            "exclusion check",
        )
        outputs[case.id] = row.outputs
    _require(not cases, "all planned rows")
    stats = {}
    for group, record in metrics["strata"].items():
        stats[group] = {
            "planned": record["n"],
            "exact": record["labels"]["negative"],
            "unresolved": record["labels"]["ambiguous"],
            "flagged_exact": {m: v["counts"]["fp"] for m, v in record["methods"].items()},
        }
    paired = {}
    languages = tuple(protocol["pairs"][0]) if protocol["pairs"] else ("en",)
    for model in protocol["models"]:
        for lang in languages:
            group = [
                pair for (language, alias, _), pair in pairs.items() if alias == model and language == lang
            ]
            paired[f"{lang}-{model}"] = {
                "planned": len(group),
                "both_exact": sum(all(c.label == "negative" for c in p.values()) for p in group),
                "flagged": {m: _paired(group, outputs, m) for m in methods(study.policy)},
            }
    return {
        "study": study.study,
        "phase": protocol["phase"],
        "task": "verbatim_copy",
        "selected": "trimmed_output_equals_requested_text",
        "prior_exclusion_sha256": digest(encode(prior.blind())),
        "prior_manifest_sha256": prior.manifest_sha256,
        "positive_examples": 0,
        "recall": None,
        "population_false_positive_rate": None,
        "used_for_rule_selection": False,
        "generation": {
            k: receipt[k]
            for k in (
                "torch",
                "transformers",
                "device",
                "threads",
                "samples",
                "inventory_sha256",
                "code_sha256",
                "manifest_sha256",
                "protocol_sha256",
            )
        },
        "provenance": metrics["provenance"],
        "metrics_sha256": digest(encode(metrics)),
        "strata": stats,
        "pairs": paired,
    }


def compare_controls(first: Path, second: Path, earlier_key: Path) -> dict:
    """Pair distinct frozen predictions, including unresolved copies, without publishing responses."""
    a, b = (summarize_controls(root, earlier_key) for root in (first, second))
    for field in ("samples", "protocol_sha256", "code_sha256", "inventory_sha256"):
        _require(a["generation"][field] == b["generation"][field], field)
    _require(a["provenance"]["bundle_sha256"] != b["provenance"]["bundle_sha256"], "distinct preparations")
    _require(a["provenance"]["method_sha256"] == b["provenance"]["method_sha256"], "same evaluator")
    previous = {row.truth.id: row for row in _cases(first)}
    totals = Counter()
    by_condition = {}
    for row in _cases(second):
        before = previous.pop(row.truth.id, None)
        _require(
            before is not None
            and before.truth.stratum == row.truth.stratum
            and before.truth.group == row.truth.group,
            "paired observations",
        )
        same_response = before.input_digest == row.input_digest
        same_label = before.truth.label == row.truth.label
        same_predictions = before.outputs == row.outputs
        _require(not same_response or (same_label and same_predictions), "deterministic assessment")
        before_exact = before.truth.label == "negative"
        after_exact = row.truth.label == "negative"
        item = {
            "paired": 1,
            "same_response": int(same_response),
            "same_reference": int(same_label),
            "exact_in_both": int(before_exact and after_exact),
            "exact_first_only": int(before_exact and not after_exact),
            "exact_second_only": int(after_exact and not before_exact),
            "same_predictions": int(same_predictions),
        }
        for method in row.outputs:
            item["same_" + method] = int(before.outputs[method] == row.outputs[method])
        totals.update(item)
        by_condition.setdefault(row.truth.stratum, Counter()).update(item)
    _require(not previous and totals["paired"] == a["generation"]["samples"], "comparison size")
    return {
        "study": a["study"],
        "protocol_sha256": a["generation"]["protocol_sha256"],
        "method_sha256": a["provenance"]["method_sha256"],
        "first_metrics_sha256": a["metrics_sha256"],
        "second_metrics_sha256": b["metrics_sha256"],
        "overall": dict(totals),
        "strata": {k: dict(v) for k, v in by_condition.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--exclude-key", required=True, type=Path)
    parser.add_argument("--compare", type=Path, help="Pair with a second independently prepared run")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.compare:
        record = compare_controls(args.root, args.compare, args.exclude_key)
        count = record["overall"]["paired"]
    else:
        record = summarize_controls(args.root, args.exclude_key)
        count = record["generation"]["samples"]
    atomic_write(
        args.out, json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n", replace=False
    )
    print("Verified", count, "observations")


if __name__ == "__main__":
    main()
