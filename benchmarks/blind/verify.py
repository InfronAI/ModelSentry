"""Verify the shipped aggregates, or compare two private, frozen study runs by case ID."""

from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import TypeAdapter

from benchmarks.blind.decision import evaluate
from benchmarks.blind.freeze import freeze
from benchmarks.blind.prepare_study import HERE, PROTOCOL
from benchmarks.blind.report import _cases, render_study
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.methods import method_digest
from modelsentry.evaluation.schema import MAX_JSON, Adapter, Policy, Refusal, Signal, digest, encode
from modelsentry.evaluation.score import score

DOCUMENTS = HERE.parents[1] / "docs" / "validation-0.6.0"

# Archived SHA-256 digests from the original 0.6.0 bilingual validation runs before English-only
# localization stripped Chinese refusal patterns, Chinese copy-control sentences, and Chinese report prose.
ARCHIVED_BILINGUAL_REFUSAL_METHOD_SHA256 = "cad9f5464f7c60e448f3d554bca20a68569a2c935f2e4b387b8f1f14e99eeb1c"
ARCHIVED_BILINGUAL_WORDING_PROTOCOL_SHA256 = (
    "e0f50d3cfb42b92ab2978fce62d8390be843f19f1b231b442c7577d6782eab17"
)
ARCHIVED_DECLARATIONS_GENERATOR_SHA256 = "dcb39ea66a53f4c45572bddc38a12ee2a6b811d448aae9db6ec2cacf9c51e0a0"
DIAGNOSTICS = (
    "activation-devices.json",
    "activation-import.json",
    "activation-profile.json",
    "clean.json",
    "clean-holdout.json",
    "clean-recheck.json",
    "declarations.html",
    "declarations.json",
    "index.html",
    "large-shards.json",
    "shards.json",
    "wide-matrix.json",
    "wording-linux.json",
    "wording-recheck.json",
    "wording.json",
    "workers.json",
)


def _json(path: Path) -> dict:
    return strict_json(bounded_bytes(path, MAX_JSON))


def _check(condition: bool, what: str) -> None:
    if not condition:
        raise ValueError(f"Evidence check failed for {what}")


def check_aggregates(*, verify_code: bool = True) -> dict:
    receipts = _json(HERE / "receipts.json")
    checks = _json(HERE / "decision.json")
    _check(digest(encode(receipts)) == checks["receipts_sha256"], "receipt file")
    for stem in ("protocol", "sources"):
        _check(receipts[stem + "_sha256"] == digest(bounded_bytes(HERE / (stem + ".json"))), stem)
    results = {}
    for name, n in PROTOCOL["planned"].items():
        raw = bounded_bytes(DOCUMENTS / "metrics" / (name + ".json"), MAX_JSON)
        result = strict_json(raw)
        _check(digest(raw) == checks["metrics_sha256"][name] and result["study"] == name, name)
        receipt = receipts["cohorts"][name]
        _check(receipt["samples"] == result["overall"]["n"] == n, name)
        _check(all(result["provenance"][k] == v for k, v in receipt.items() if k != "samples"), name)
        _check(sum(s["n"] for s in result["strata"].values()) == n, name)
        for block in (result["overall"], *result["strata"].values()):
            labels = block["labels"]
            _check(sum(labels.values()) == block["n"], name)
            for method in block["methods"].values():
                c = method["counts"]
                _check(c["tp"] + c["fn"] + c["abstain_positive"] == labels["positive"], name)
                _check(c["fp"] + c["tn"] + c["abstain_negative"] == labels["negative"], name)
                _check(sum(method["ambiguous"].values()) == labels["ambiguous"], name)
        if name != "xstest":
            _check(result["policy"]["threshold"] == PROTOCOL["adapter"]["threshold"], name)
        results[name] = result
    _check(evaluate(results["xstest"]) == checks["primary"], "predeclared decision")
    _check(render_study(results).encode() == bounded_bytes(DOCUMENTS / "benchmark.html"), "report")
    transfer = _json(HERE / "transfer-results.json")
    _check(transfer["transfer_sha256"] == digest(bounded_bytes(HERE / "transfer.json")), "external inputs")
    _check(
        transfer["policy"] == results["weights"]["policy"]
        and transfer["false_positive_rate"] is None
        and transfer["recall"] is None
        and transfer["above_threshold"] + transfer["at_or_below_threshold"] + transfer["abstain"]
        == transfer["total"]
        == len(_json(HERE / "transfer.json")["adapters"]),
        "unlabelled cohort",
    )
    if verify_code:
        later = _json(HERE / "recheck.json")
        _check(later["original_receipts_sha256"] == checks["receipts_sha256"], "original receipts")
        for name, r in results.items():
            policy = TypeAdapter(Policy).validate_python(r["policy"])
            recheck = later["cohorts"][name]
            expected_method = (
                ARCHIVED_BILINGUAL_REFUSAL_METHOD_SHA256
                if isinstance(policy, Refusal)
                else method_digest(policy)
            )
            _check(recheck["method_sha256"] == expected_method, f"{name} evaluator code")
            _check(recheck["identical_samples"] == PROTOCOL["planned"][name], f"{name} replay")
        _check(
            later["cohorts"]["transfer"]["identical_samples"] == transfer["total"]
            and later["cohorts"]["transfer"]["method_sha256"] == later["cohorts"]["weights"]["method_sha256"],
            "transfer replay",
        )
    return results


def check_diagnostics() -> None:
    """Check released digests and their method bindings without reading private materials."""
    from benchmarks.blind import declarations
    from benchmarks.blind.clean_inputs import generator_hashes
    from benchmarks.blind.overview import render
    from modelsentry.core.activation import METHOD, PROMPT_DIGEST

    pins = _json(HERE / "evidence.json")
    _check(set(pins) == set(DIAGNOSTICS), "diagnostic inventory")
    for name in DIAGNOSTICS:
        _check(digest(bounded_bytes(DOCUMENTS / name, MAX_JSON)) == pins[name], name)
    _check(render(DOCUMENTS).encode() == bounded_bytes(DOCUMENTS / "index.html"), "release overview")
    projection = _json(DOCUMENTS / "declarations.json")
    for k, v in declarations._source_hashes().items():
        if k == "generator_sha256":
            _check(
                projection["freeze"][k] in {v, ARCHIVED_DECLARATIONS_GENERATOR_SHA256},
                "declaration control " + k,
            )
        else:
            _check(projection["freeze"][k] == v, "declaration control " + k)
    for name, rule in declarations.SPEC["policies"].items():
        data = projection["studies"][name]
        policy = Signal.model_validate(data["policy"])
        _check(policy.rule_id == rule and data["provenance"]["method_sha256"] == method_digest(policy), name)
    _check(
        declarations.render(projection).encode() == bounded_bytes(DOCUMENTS / "declarations.html"),
        "declaration report",
    )
    inputs = digest(bounded_bytes(HERE / "activation-sources.json"))
    devices = _json(DOCUMENTS / "activation-devices.json")
    profile = _json(DOCUMENTS / "activation-profile.json")
    _check(
        devices["model_inventory_sha256"] == inputs
        and profile["method"] == devices["method"] == METHOD
        and profile["prompt_digest"] == PROMPT_DIGEST,
        "activation method or model inventory",
    )
    pair = _json(DOCUMENTS / "wording-recheck.json")
    for name, series in (("wording", "first"), ("wording-linux", "second")):
        observation = _json(DOCUMENTS / (name + ".json"))
        settings = observation["generation"]
        _check(
            settings["inventory_sha256"] == inputs
            and settings["protocol_sha256"]
            == pair["protocol_sha256"]
            == ARCHIVED_BILINGUAL_WORDING_PROTOCOL_SHA256
            and settings["code_sha256"] == digest(bounded_bytes(HERE / "make_controls.py"))
            and pair[series + "_metrics_sha256"] == observation["metrics_sha256"]
            and pair["method_sha256"]
            == observation["provenance"]["method_sha256"]
            == ARCHIVED_BILINGUAL_REFUSAL_METHOD_SHA256,
            name,
        )
    controls = _json(DOCUMENTS / "clean.json")
    _check(
        controls["files"] == generator_hashes()
        and controls["provenance"]["method_sha256"]
        == method_digest(Adapter.model_validate(controls["policy"]))
        and controls["policy"] == _json(DOCUMENTS / "metrics/weights.json")["policy"]
        and controls["population_false_positive_rate"] is None
        and controls["recall"] is None,
        "benign training controls",
    )
    repeat = _json(DOCUMENTS / "clean-recheck.json")
    _check(
        repeat["first_metrics_sha256"] == controls["metrics_sha256"]
        and repeat["generation_sha256"] == controls["generation_sha256"]
        and repeat["second_freeze_sha256"] != controls["freeze_sha256"]
        and repeat["second_provenance"]["bundle_sha256"] != controls["provenance"]["bundle_sha256"]
        and repeat["second_provenance"]["method_sha256"] == controls["provenance"]["method_sha256"]
        and repeat["distinct_training_runs"] == controls["runs"]
        and repeat["identical_samples"] == sum(s["n"] for s in controls["steps"].values()),
        "repeated control scoring",
    )
    holdout = _json(DOCUMENTS / "clean-holdout.json")
    _check(
        holdout["generation_sha256"] == controls["generation_sha256"]
        and holdout["code_sha256"] == digest(bounded_bytes(HERE / "clean_holdout.py"))
        and holdout["base_sha256"] == _json(HERE / "clean.json")["base"]["weights_sha256"]
        and holdout["runtime"] == controls["runtime"]
        and holdout["baseline_distinct"]["observations"] == controls["distinct_held_out_examples"]
        and not holdout["used_for_rule_selection"]
        and holdout["steps"].keys() == controls["steps"].keys(),
        "control reload",
    )
    for step, measured in holdout["steps"].items():
        step_data = controls["steps"][step]
        _check(
            measured["reloaded"] == step_data["n"]
            and measured["observations"] == step_data["held_out"]["example_observations"]
            and 0 <= measured["matched_correct_counts"] <= measured["reloaded"],
            "control reload " + step,
        )


def _private_score(root: Path, receipt: dict) -> dict:
    return score(
        root / "prepared/private.json",
        root / "predictions.json",
        receipt["predictions_sha256"],
        bundle_sha256=receipt["bundle_sha256"],
    )


def compare(original: Path, recheck: Path, transfer: Path, extra: Path) -> dict:
    public = check_aggregates(verify_code=False)
    first = freeze(original)
    second = freeze(recheck)
    _check(first == _json(HERE / "receipts.json") == _json(original / "receipts.json"), "first frozen run")
    _check(second == _json(recheck / "receipts.json"), "second frozen run")
    records = {}
    for name in (*PROTOCOL["planned"], "transfer"):
        a, b = (transfer, extra) if name == "transfer" else (original / name, recheck / name)
        if name == "transfer":
            receipt_a = _json(a / "prediction-receipt.json")
            receipt_b = _json(b / "prediction-receipt.json")
            _check(
                receipt_a["bundle_sha256"]
                == _json(HERE / "transfer-results.json")["provenance"]["bundle_sha256"],
                name,
            )
        else:
            receipt_a = first["cohorts"][name]
            receipt_b = second["cohorts"][name]
        _check(receipt_a["bundle_sha256"] != receipt_b["bundle_sha256"], name)
        ref = _private_score(a, receipt_a)
        new = _private_score(b, receipt_b)
        if name != "transfer":
            _check(ref == public[name], name)
        _check(
            {k: v for k, v in ref.items() if k != "provenance"}
            == {k: v for k, v in new.items() if k != "provenance"},
            name,
        )

        def indexed(folder):
            return {r.truth.id: r for r in _cases(folder)}

        before, after = indexed(a), indexed(b)
        _check(before == after and len(before) == receipt_a["samples"], name)
        records[name] = {"identical_samples": len(before), **new["provenance"]}
    return {
        "original_receipts_sha256": digest(encode(first)),
        "replication_receipts_sha256": digest(encode(second)),
        "cohorts": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", type=Path, nargs=4, metavar=("FIRST", "SECOND", "TRANSFER_FIRST", "TRANSFER_SECOND")
    )
    parser.add_argument("--out", type=Path, help="New recheck record for a private comparison")
    args = parser.parse_args()
    if bool(args.compare) != bool(args.out):
        parser.error("Supply --compare and --out together")
    if args.compare:
        atomic_write(args.out, encode(compare(*args.compare)), replace=False)
    else:
        result = check_aggregates()
        check_diagnostics()
        print(
            f"Verified {len(result)} study summaries, the external cohort, decision, release evaluator, "
            f"HTML and {len(DIAGNOSTICS)} diagnostic files."
        )


if __name__ == "__main__":
    main()
