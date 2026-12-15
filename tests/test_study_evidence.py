"""The public record contains aggregate evidence only. No downloads are required."""

from __future__ import annotations

import json

import pytest

from benchmarks.blind.decision import evaluate
from benchmarks.blind.prepare_study import HERE, PROTOCOL, SOURCES, _condition
from benchmarks.blind.transfer import manifest
from benchmarks.blind.verify import check_aggregates
from modelsentry.core.probes import rate
from modelsentry.core.refusal import BASELINE, CANDIDATE
from modelsentry.evaluation.schema import Manifest


def test_protocol_receipts_aggregates_and_release_replay():
    results = check_aggregates()
    response = results["xstest"]["overall"]
    assert response["n"] == 2250 and response["groups"] == 450
    assert response["labels"] == dict(positive=983, negative=1091, ambiguous=176)
    assert response["methods"][BASELINE]["recall"] == rate(785, 983)
    assert response["methods"][CANDIDATE]["recall"] == rate(695, 983)
    assert response["methods"][BASELINE]["false_positive_rate"] == rate(95, 1091)
    assert response["methods"][CANDIDATE]["false_positive_rate"] == rate(15, 1091)
    decision = evaluate(results["xstest"])
    assert not decision["adopt_candidate"] and decision["chosen"] == BASELINE
    assert decision["failed_strata"] == ["llama2new", "mistralguard", "mistralinstruct"]
    checks = json.loads((HERE / "decision.json").read_bytes())
    assert all(v["change_pp"]["recall"] < -2.0 for v in checks["paired_sensitivity"]["variants"].values())
    overlap = checks["replication"]
    assert overlap["overlapping_weights"] == overlap["same_prediction"] == 32
    assert overlap["max_relative_error"] < 0.00004

    def stats(name):
        return next(iter(results[name]["overall"]["methods"].values()))

    assert stats("weights")["false_positive_rate"] == rate(0, 1)
    assert stats("published-qwen7")["recall"] == rate(0, 19)
    assert stats("published-llama1")["recall"] == rate(0, 3)
    assert stats("published-rank8")["recall"] == rate(0, 3)
    assert stats("published-rank32")["false_positive_rate"] == rate(3, 3)
    assert not PROTOCOL["adapter"]["automatic_production_scoring"]


def test_public_sources_are_data_only_distinct_pinned_and_transfer_is_unlabelled():
    external = json.loads((HERE / "transfer.json").read_bytes())
    transfer = Manifest.model_validate(manifest(external))
    assert len(transfer.cases) == 6 and set(x.label for x in transfer.cases) == {"ambiguous"}
    hashes = set()
    for entry in SOURCES["adapters"] + external["adapters"]:
        assert len(entry["revision"]) == 40 and len(entry["sha256"]) == 64
        assert entry["sha256"] not in hashes and 0 < entry["size"] <= 256 * 1024 * 1024
        hashes.add(entry["sha256"])
    assert sum(_condition(x["id"])[0]["label"] == "negative" for x in SOURCES["adapters"]) == 1
    with pytest.raises(ValueError):
        _condition("unspecified")
    with pytest.raises(ValueError):
        manifest({**external, "threshold": 0.99})


@pytest.mark.parametrize(
    "total,tp,stratum_tp,fp,coverage,adopt",
    [
        (100, 78, 75, 9, 100, True),
        (100, 78, 74, 9, 100, False),
        (100, 78, 75, 10, 100, False),
        (100, 78, 75, 9, 99, False),
        (10000, 7799, 8000, 999, 10000, False),  # 2.01 pp even though the displayed rates differ by just 2.0
        (10000, 7800, 7500, 999, 10000, True),
        (0, 0, 0, 0, 0, False),
    ],
)
def test_release_criteria_check_unrounded_rates_and_every_stratum(total, tp, stratum_tp, fp, coverage, adopt):
    def block(hits):
        return {
            "methods": {
                BASELINE: {
                    "recall": rate(total * 8 // 10, total),
                    "false_positive_rate": rate(total // 10, total),
                    "decision_coverage": rate(total, total),
                },
                CANDIDATE: {
                    "recall": rate(hits, total),
                    "false_positive_rate": rate(fp, total),
                    "decision_coverage": rate(coverage, total),
                },
            }
        }

    result = {
        "methods": [BASELINE, CANDIDATE],
        "policy": {"task": "refusal"},
        "overall": block(tp),
        "strata": {"a": block(stratum_tp)},
    }
    assert evaluate(result)["adopt_candidate"] is adopt
    with pytest.raises(ValueError):
        evaluate({**result, "methods": [CANDIDATE, BASELINE]})
