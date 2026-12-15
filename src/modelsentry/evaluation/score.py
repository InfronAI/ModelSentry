"""Join frozen predictions to a committed private key without reopening inputs."""

from __future__ import annotations

import secrets
from collections import defaultdict
from pathlib import Path

from modelsentry import __version__
from modelsentry.core.artifacts import bounded_bytes
from modelsentry.evaluation.metrics import MIN_GROUPS, RESAMPLES, SEED, Row, summarize
from modelsentry.evaluation.schema import (
    MAX_JSON,
    Adapter,
    Key,
    Observation,
    Policy,
    Predictions,
    Published,
    Refusal,
    digest,
    encode,
    methods,
    parse,
)


def _validate_observation(policy: Policy, obs: Observation) -> None:
    if isinstance(policy, (Adapter, Published)):
        if isinstance(policy, Adapter) and obs.reason in {
            "unsupported_adapter",
            "numeric_error",
            "no_dispersion",
            "layout_mismatch",
        }:
            return
        if obs.value is None or obs.prediction != (
            "positive" if obs.value > policy.threshold else "negative"
        ):
            raise ValueError("Prediction conflicts with the frozen threshold")
    else:
        reasons = (
            {"empty_response"} if isinstance(policy, Refusal) else {"incomplete_scan", "incompatible_scan"}
        )
        if obs.value is not None or (obs.reason and obs.reason not in reasons):
            raise ValueError("Prediction conflicts with the selected method")


def join(key: Key, predictions: Predictions) -> list[Row]:
    if predictions.bundle_sha256 != digest(encode(key.blind())):
        raise ValueError("Label commitment or evaluation scope mismatch")
    if key.method_sha256 != predictions.method_sha256:
        raise ValueError("Detector fingerprint changed after preparation")
    if len(key.assignments) != len(predictions.rows):
        raise ValueError("Missing or extra predictions")
    selected = set(methods(key.policy))
    rows = []
    for assignment, prediction in zip(key.assignments, predictions.rows, strict=True):
        if assignment.sample.token != prediction.token or set(prediction.outputs) != selected:
            raise ValueError("Wrong prediction ID, order or method set")
        if isinstance(key.policy, Refusal) and len({o.reason for o in prediction.outputs.values()}) != 1:
            raise ValueError("Refusal methods must share an identical response denominator")
        for obs in prediction.outputs.values():
            _validate_observation(key.policy, obs)
        rows.append(Row(assignment.truth, assignment.source_sha256, prediction.outputs))
    return rows


def score(key_path: Path, prediction_path: Path, expected: str, *, bundle_sha256: str) -> dict:
    raw = bounded_bytes(prediction_path, MAX_JSON)
    if not expected.isascii() or not secrets.compare_digest(digest(raw), expected):
        raise ValueError("Prediction file does not match the frozen receipt")
    predictions = parse(Predictions, raw)
    if predictions.bundle_sha256 != bundle_sha256:
        raise ValueError("Unexpected study bundle")
    key = parse(Key, bounded_bytes(key_path, MAX_JSON))
    cases = join(key, predictions)
    chosen = methods(key.policy)
    strata = defaultdict(list)
    for row in cases:
        strata[row.truth.stratum].append(row)
    summary = summarize(cases, chosen)
    # Do not expose original IDs, response hashes, file paths, model names or labels by sample.
    return {
        "schema_version": "benchmark-1",
        "study": key.study,
        "policy": key.policy.model_dump(mode="json"),
        "methods": list(chosen),
        "provenance": {
            "scorer_version": __version__,
            "evaluator_version": predictions.tool_version,
            "method_sha256": key.method_sha256,
            "predictions_sha256": expected,
            "bundle_sha256": predictions.bundle_sha256,
            "commitment": key.blind().commitment,
        },
        "intervals": {
            "rates": "wilson_95_descriptive",
            "paired": "group_percentile_95",
            "resamples": RESAMPLES,
            "seed": SEED,
            "minimum_groups": MIN_GROUPS,
        },
        "overall": summary,
        "strata": {name: summarize(items, chosen) for name, items in sorted(strata.items())},
    }
