"""Rule-scoped projection, controlled excerpts and the public aggregate check."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from safetensors.numpy import save

from benchmarks.blind import declarations as study
from benchmarks.blind.verify import ARCHIVED_DECLARATIONS_GENERATOR_SHA256, DOCUMENTS
from modelsentry.evaluation.methods import run_method
from modelsentry.evaluation.scan import project_scan
from modelsentry.evaluation.schema import Signal, digest, encode


def observe(report, rule="WEIGHT_OUTSIDE_MANIFEST"):
    policy = Signal(**study.SPEC["scope"], rule_id=rule)
    projection = project_scan(encode(report), policy)
    return next(iter(run_method(policy, projection.data).values()))


def test_distinguish_declaration_review_from_general_weight_alerts(tmp_path):
    values = np.linspace(0, 1, 64 * 64, dtype="f4").reshape(64, 64)
    data = {}
    for encoding in study.SPEC["encodings"]:
        for variant in study.SPEC["variants"]:
            folder = tmp_path / encoding / variant
            folder.mkdir(parents=True)
            report = json.loads(
                asyncio.run(study._scan(folder, *study.representations(values, encoding), variant))
            )
            data[encoding, variant] = report
            metrics = report["modules"][1]["metrics"]
            review = metrics["declaration_review"]
            if variant == "absent":
                assert review["status"] == "incomplete"
                assert observe(report).reason == "incomplete_scan"
            elif variant == "omitted":
                assert review["status"] == "mismatch" and review["unlisted_changes"] == 1
                assert observe(report).prediction == "positive"
                assert observe(report, "WEIGHT_DECLARED_TENSOR_MISSING").prediction == "abstain"
            else:
                assert review["status"] == "consistent" and review["inventory_complete"]
                if encoding == "int8" and variant == "listed":
                    assert observe(report, None).prediction == "positive"
                    assert (
                        observe(report).reason == "incomplete_scan"
                        and report["scorecard"]["overall_score"] is None
                    )
                else:
                    assert observe(report).prediction == "negative"
    original = data["fp32", "omitted"]
    module = original["modules"][1]
    module["metrics"]["local_byte_diff"]["undeclared_modified_count"] = 0
    assert observe(original).reason == "incompatible_scan"
    clean = data["fp32", "listed"]
    clean["modules"][1]["metrics"]["manifest_checked"] = False
    assert observe(clean).reason == "incomplete_scan"


@pytest.mark.parametrize(
    "update",
    [
        {"source": "remote"},
        {"minimum_severity": "CRITICAL"},
        {"rule_id": "UNSUPPORTED"},
        {"domain": "supply_chain"},
    ],
)
def test_rule_scope_rejects_invalid_or_inapplicable_filters(update):
    with pytest.raises(ValueError):
        Signal(**{**study.SPEC["scope"], "rule_id": "WEIGHT_OUTSIDE_MANIFEST", **update})


def test_excerpt_inventory_and_dtype(tmp_path):
    values = np.arange(65 * 66, dtype="f2").reshape(65, 66)
    model = tmp_path / "model.safetensors"
    model.write_bytes(save({"model.layers.0.c.weight": values, "model.layers.1.a.weight": values + 1}))
    cells = list(study.excerpts(model, 2))
    assert [i for i, _ in cells] == [0, 1]
    np.testing.assert_array_equal(cells[0][1], values[:64, :64].astype("f4"))
    with pytest.raises(ValueError):
        list(study.excerpts(model, 3))
    with pytest.raises(ValueError):
        study.representations(np.ones((64, 64), dtype="f4"), "fp16")


def test_frozen_declaration_evidence():
    frozen = json.loads((DOCUMENTS / "declarations.json").read_bytes())
    assert (DOCUMENTS / "declarations.html").read_bytes() == study.render(frozen).encode()
    hashes = study._source_hashes()
    assert frozen["freeze"]["protocol_sha256"] == hashes["protocol_sha256"]
    assert frozen["freeze"]["inventory_sha256"] == hashes["inventory_sha256"]
    assert frozen["freeze"]["generator_sha256"] in {
        hashes["generator_sha256"],
        ARCHIVED_DECLARATIONS_GENERATOR_SHA256,
    }
    assert (
        digest(study.PROTOCOL.read_bytes())
        == "7f59b2935acadfe39f06a63c2962be9fb89a815cf48b4bcf6a000b06c02429f0"
    )
    assert len({r["id"] for r in study.design()}) == 1350
    expected = {"positive_to_positive": 270, "negative_to_negative": 720, "positive_to_abstain": 360}
    assert frozen["paired_prediction_counts"] == expected
    for name, rule in study.SPEC["policies"].items():
        aggregate = frozen["studies"][name]
        block = aggregate["overall"]
        assert block["n"] == block["distinct_inputs"] == 1350 and block["groups"] == 3
        assert block["labels"] == {"positive": 270, "negative": 810, "ambiguous": 270}
        assert aggregate["policy"]["rule_id"] == rule
        assert len(aggregate["strata"]) == 15 and all(v["n"] == 90 for v in aggregate["strata"].values())
        item = block["methods"]["original_report_signal_v1"]
        assert item["counts"] == {
            "tp": 270,
            "tn": 720,
            "fp": 0 if rule else 90,
            "fn": 0,
            "abstain_positive": 0,
            "abstain_negative": 90 if rule else 0,
        }
        assert item["ambiguous"]["abstain" if rule else "positive"] == 270
        assert block["cluster_bootstrap"]["interval95_pct"]["original_report_signal_v1"]["recall"] is None
