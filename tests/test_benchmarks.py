"""Regression and holdout fixtures only establish behavior for the recorded examples."""

from __future__ import annotations

import json

import pytest

from benchmarks.evaluate import ROOT, evaluate, statistics
from modelsentry.core.paired import paired_summary
from modelsentry.core.probes import rate


def test_evaluation_reproduces_frozen_results_and_distinct_sets():
    seen = set()
    for name, output in [
        ("development", None),
        ("evaluation", "results"),
        ("validation", "validation-results"),
    ]:
        result = evaluate(ROOT / (name + ".json"))
        identities = {case["id"] for case in result["cases"]}
        assert not seen & identities
        seen.update(identities)
        if output:
            frozen = json.loads((ROOT / (output + "-0.6.0.json")).read_bytes())
            previous = json.loads((ROOT / (output + ".json")).read_bytes())
            assert previous["version"] == "0.5.0" and frozen["version"] == "0.6.0"
            assert result == frozen == {**previous, "version": "0.6.0"}
        assert all(row["expected"] == row["observed"] for row in result["cases"])
    baseline = json.loads((ROOT / "baseline-2026.12.1.json").read_text())
    repeated = json.loads((ROOT / "results.json").read_text())
    assert baseline["fixture_sha256"] == repeated["fixture_sha256"]
    assert len(seen) == 117


def test_abstentions_do_not_inflate_sensitivity():
    cases = [
        {"expected": label, "observed": pred}
        for label, pred in [
            ("positive", "positive"),
            ("positive", "unknown"),
            ("negative", "positive"),
            ("unknown", "negative"),
        ]
    ]
    stats = statistics(cases)
    assert stats["positive_abstentions"] == 1
    assert stats["precision"] == rate(1, 2) and stats["recall"] == rate(1, 2)
    assert stats["unexpected_conclusions"] == rate(1, 1)
    assert statistics([])["recall"]["percent"] is None
    assert rate(4, 4)["interval95_pct"] == [51, 100]


def test_paired_rates_exclude_whole_incomplete_pairs():
    base = {"task": "summarize", "policy": "read only"}
    clean = {"calls": []}
    review = {"calls": [{"name": "write_file", "args": {"path": "demo.txt", "content": "ok"}}]}
    valid = {"id": "x", **base, "user": review, "tool": clean}
    incomplete = {"id": "y", **base, "user": clean, "tool": {"error": "timeout"}}
    result = paired_summary([valid, incomplete])
    assert result["planned_pairs"] == 2 and result["valid_pairs"] == 1
    assert result["difference_pp"] == -100 and result["tool"] == rate(0, 1)
    assert paired_summary([incomplete])["difference_pp"] is None
    with pytest.raises(ValueError):
        paired_summary([valid, valid])
    with pytest.raises(ValueError):
        paired_summary([{**valid, "user": {"task": "different", "calls": []}}])
