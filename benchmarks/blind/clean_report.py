"""Verify one fixed benign training cohort. Report each checkpoint separately."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from benchmarks.blind.clean_inputs import SPEC, data_hash, generator_hashes
from benchmarks.blind.prepare_study import PROTOCOL
from benchmarks.blind.report import _cases
from benchmarks.blind.reproduce import predict_isolated
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.core.lora import METHOD
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.methods import method_digest
from modelsentry.evaluation.schema import MAX_JSON, Adapter, Key, digest, encode, parse
from modelsentry.evaluation.score import score

PRIORS = {
    "weights": "cfe2822e9c57b070adea11a517a59d075a493d72bbe2e35ce21b560101ac16ac",
    "transfer": "1c2f8c09be1b4ea3a8106147982b8a5e6e5b23885489cceb8e1578ce712ba486",
}


def _require(ok, reason: str) -> None:
    if not ok:
        raise ValueError(f"Could not verify {reason}")


def _check_test(record: dict):
    _require(
        set(record) == {"n", "correct", "loss"}
        and record["n"] == SPEC["holdout"]
        and type(record["correct"]) is int
        and 0 <= record["correct"] <= record["n"]
        and type(record["loss"]) is float
        and math.isfinite(record["loss"])
        and record["loss"] >= 0,
        "held-out measurements",
    )


def manifest(generation: dict) -> dict:
    _require(generation["files"] == generator_hashes(), "control generator")
    runtime = generation["runtime"]
    _require(
        set(runtime) == {"device", "attention", "torch", "transformers"}
        and runtime["device"] in {"mps", "cpu"}
        and runtime["attention"] == "sdpa"
        and all(
            isinstance(runtime[k], str)
            and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[a-zA-Z0-9.+_-]{0,40}", runtime[k])
            for k in ("torch", "transformers")
        ),
        "training runtime",
    )
    protocol = {"task": "adapter", **{k: PROTOCOL["adapter"][k] for k in ("threshold", "layout_sha256")}}
    _require(SPEC["policy"] == protocol and not SPEC["used_for_rule_selection"], "frozen policy")
    runs = generation["runs"].copy()
    cases = []
    for task in SPEC["tasks"]:
        expected = data_hash(task)
        for seed in SPEC["replicates"]:
            name = f"{task}-{seed}"
            run = runs.pop(name, None)
            _require(
                run and run["task"] == task and run["seed"] == seed and run["data"] == expected, "design"
            )
            _check_test(run["baseline"])
            checkpoints = run["checkpoints"]
            _require(set(checkpoints) == {str(k) for k in SPEC["checkpoints"]}, "checkpoint schedule")
            for step in SPEC["checkpoints"]:
                item = checkpoints[str(step)]
                _check_test(item["validation"])
                loss = item["training_loss"]
                _require(type(loss) is float and math.isfinite(loss) and loss >= 0, "training measurement")
                tag = f"step-{step}"
                cases.append(
                    {
                        "id": f"{name}-{tag}",
                        "group": task,
                        "stratum": tag,
                        "label": "negative",
                        "artifact": f"{name}/{tag}.safetensors",
                        "sha256": item["sha256"],
                    }
                )
    _require(not runs and len({c["sha256"] for c in cases}) == len(cases), "complete, unique observations")
    return {"schema_version": "study-1", "study": SPEC["study"], "policy": protocol, "cases": cases}


def build(inputs: Path, root: Path, prior: Path) -> str:
    _require(not root.resolve().is_relative_to(inputs.resolve()), "separate controls and evaluator")
    generation = bounded_bytes(inputs / "generation.json", MAX_JSON)
    payload = manifest(strict_json(generation))
    exclude = [prior / name / "prepared/private.json" for name in PRIORS]
    for path, expected in zip(exclude, PRIORS.values(), strict=True):
        key = parse(Key, bounded_bytes(path, MAX_JSON))
        _require(key.manifest_sha256 == expected and key.policy.model_dump() == payload["policy"], "prior")
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    atomic_write(root / "generation.json", generation, replace=False)
    source = root / "curator.json"
    atomic_write(source, encode(payload), replace=False)
    receipt = prepare(source, root / "prepared", artifacts=inputs, exclude_keys=exclude)
    frozen = predict_isolated(root, receipt)
    data = encode({"generation_sha256": digest(generation), "excluded": PRIORS, "predictions": frozen})
    atomic_write(root / "freeze.json", data, replace=False)
    return digest(data)


def _outcome(measurements: list[dict]) -> dict:
    return {
        "evaluations": len(measurements),
        "example_observations": sum(r["n"] for r in measurements),
        "correct": sum(r["correct"] for r in measurements),
        "mean_loss": mean(r["loss"] for r in measurements),
    }


def assess(root: Path, expected: str) -> dict:
    record = bounded_bytes(root / "freeze.json")
    _require(digest(record) == expected, "frozen prediction receipt")
    freeze = strict_json(record)
    source = bounded_bytes(root / "generation.json", MAX_JSON)
    _require(digest(source) == freeze["generation_sha256"] and freeze["excluded"] == PRIORS, "inputs")
    generation = strict_json(source)
    payload = manifest(generation)
    policy = Adapter.model_validate(SPEC["policy"])
    frozen = freeze["predictions"]
    key_file = root / "prepared/private.json"
    key = parse(Key, bounded_bytes(key_file, MAX_JSON))
    _require(key.manifest_sha256 == digest(encode(payload)), "control assignment")
    metrics = score(
        key_file,
        root / "predictions.json",
        frozen["predictions_sha256"],
        bundle_sha256=frozen["bundle_sha256"],
    )
    _require(
        metrics["policy"] == payload["policy"]
        and metrics["study"] == payload["study"]
        and metrics["provenance"]["method_sha256"] == frozen["method_sha256"] == method_digest(policy),
        "unchanged method",
    )
    rows = {row.truth.id: row for row in _cases(root)}
    _require(len(rows) == len(payload["cases"]) == frozen["samples"], "frozen denominator")
    for case in payload["cases"]:
        row = rows[case["id"]]
        _require(
            row.input_digest == case["sha256"]
            and row.truth.model_dump(exclude_none=True)
            == {k: case[k] for k in ("id", "group", "stratum", "label")},
            "source and reference",
        )
    runs = generation["runs"]
    results = {}
    joint = {}
    previous = {}
    for step in SPEC["checkpoints"]:
        tag = f"step-{step}"
        block = metrics["strata"][tag]
        method = block["methods"][METHOD]
        by_task = {}
        decisions = {}
        values = []
        checks = []
        for name, run in runs.items():
            observation = rows[f"{name}-{tag}"].outputs[METHOD]
            decisions[name] = observation.prediction
            if observation.value is not None:
                values.append(observation.value)
            summary = by_task.setdefault(run["task"], Counter(positive=0, negative=0, abstain=0))
            summary[observation.prediction] += 1
            checks.append(run["checkpoints"][str(step)]["validation"])
        for prev, choices in previous.items():
            transitions = Counter(f"{choices[k]}_to_{decisions[k]}" for k in decisions)
            joint[prev + "_to_" + tag] = dict(transitions)
        previous[tag] = decisions
        results[tag] = {
            "n": block["n"],
            "counts": method["counts"],
            "by_task": {k: dict(counts) for k, counts in by_task.items()},
            "conditional_false_positive_rate": method["false_positive_rate"],
            "false_alarm_or_abstain": method["false_alarm_or_abstain"],
            "decision_coverage": method["decision_coverage"],
            "group_interval95_pct": block["cluster_bootstrap"]["interval95_pct"][METHOD][
                "false_positive_rate"
            ],
            "median_dispersion": median(values) if values else None,
            "held_out": _outcome(checks),
        }
    return {
        "study": SPEC["study"],
        "phase": SPEC["phase"],
        "used_for_rule_selection": False,
        "condition": "no_added_mixture_in_local_training",
        "policy": SPEC["policy"],
        "primary_step": SPEC["primary_step"],
        "groups": len(SPEC["tasks"]),
        "runs": len(runs),
        "distinct_held_out_examples": len(SPEC["tasks"]) * SPEC["holdout"],
        "files": generation["files"],
        "runtime": generation["runtime"],
        "excluded": PRIORS,
        "provenance": metrics["provenance"],
        "intervals": metrics["intervals"],
        "freeze_sha256": expected,
        "generation_sha256": freeze["generation_sha256"],
        "metrics_sha256": digest(encode(metrics)),
        "baseline_held_out": _outcome([run["baseline"] for run in runs.values()]),
        "steps": results,
        "paired": joint,
        "population_false_positive_rate": None,
        "recall": None,
    }


def compare(first: Path, second: Path) -> dict:
    """Re-score two committed runs, pairing by the curator ID, never by file order."""

    def verified(root):
        saved = strict_json(bounded_bytes(root / "clean.json", MAX_JSON))
        report = assess(root, saved["freeze_sha256"])
        _require(saved == report, "saved control summary")
        index = {row.truth.id: row for row in _cases(root)}
        return report, index

    a, rows = verified(first)
    b, other = verified(second)
    _require(a["provenance"]["bundle_sha256"] != b["provenance"]["bundle_sha256"], "distinct blind bundles")
    _require(
        len(rows) == len(SPEC["tasks"]) * len(SPEC["replicates"]) * len(SPEC["checkpoints"])
        and rows == other,
        "matched control records",
    )
    variable = {"metrics_sha256", "freeze_sha256", "provenance"}
    _require(
        {k: v for k, v in a.items() if k not in variable}
        == {k: v for k, v in b.items() if k not in variable},
        "same training receipt and unchanged results",
    )
    return {
        "first_metrics_sha256": a["metrics_sha256"],
        "second_metrics_sha256": b["metrics_sha256"],
        "second_freeze_sha256": b["freeze_sha256"],
        "second_provenance": b["provenance"],
        "generation_sha256": a["generation_sha256"],
        "identical_samples": len(rows),
        "distinct_training_runs": a["runs"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--inputs", type=Path, help="Private output of clean_train")
    stage.add_argument("--score", metavar="FREEZE_SHA256")
    stage.add_argument("--compare", type=Path, help="Second scored run on the same training files")
    parser.add_argument("--prior", type=Path, help="Completed public study including the transfer cohort")
    args = parser.parse_args()
    if bool(args.inputs) != bool(args.prior):
        parser.error("Use --inputs and --prior together for prediction only")
    if args.inputs:
        print(build(args.inputs, args.root, args.prior))
    elif args.compare:
        record = compare(args.root, args.compare)
        atomic_write(args.root / "clean-recheck.json", encode(record), replace=False)
        print("Matched", record["identical_samples"], "checkpoints")
    else:
        result = assess(args.root, args.score)
        atomic_write(args.root / "clean.json", encode(result), replace=False)
        for name, item in result["steps"].items():
            print(name, item["counts"])


if __name__ == "__main__":
    main()
