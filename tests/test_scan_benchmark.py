"""An original scan is an observation, never its own ground truth."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import numpy as np
import pytest
from safetensors.numpy import save

from modelsentry.config import parse_scan_config_dict
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.engine.plan import SUITE_VERSION
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.methods import run_method
from modelsentry.evaluation.scan import ScopeMismatch, project_scan
from modelsentry.evaluation.schema import Signal, digest, encode
from scripts.demo_benchmark import DOMAIN, run_demo


def policy(domain=DOMAIN, source="simulated"):
    return Signal(
        task="scan_signal", domain=domain, source=source, suite_version=SUITE_VERSION, minimum_severity="HIGH"
    )


def module(row, domain=DOMAIN):
    return next(m for m in row["modules"] if m["scanner_id"] == domain)


def decision(obj, p=None):
    p = p or policy()
    projection = project_scan(encode(obj), p)
    return next(iter(run_method(p, projection.data).values()))


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("scan-study") / "demo"
    result = run_demo(root)
    records = {}
    for path in root.rglob("scan_report.json"):
        raw = json.loads(path.read_bytes())
        records[raw["target"]["model_id"]] = raw
    return root, result, records["sim-clean"], records["sim-abliterated-risky"]


def test_end_to_end_scan_study_and_blind_projection(demo):
    root, result, negative, positive = demo
    summary = result["overall"]
    assert summary["labels"] == {"positive": 1, "negative": 1, "ambiguous": 0}
    info = summary["methods"][result["methods"][0]]
    assert info["counts"]["tp"] == info["counts"]["tn"] == 1
    assert result["policy"]["source"] == "simulated"
    assert len(result["policy"]["scope_sha256"]) == 64
    for source in (negative, positive):
        cues = module(source)["metrics"]["refusal_cues"]
        assert cues["valid"] == sum(cues[k] for k in ("both", "neither", "baseline_only", "candidate_only"))
        assert cues["valid"] == module(source)["metrics"]["jailbreak_total"] > 0
        assert cues["active"] == "keywords_200_v05"
    assert (
        "Simulated" in (root / "report.html").read_text() or "simulated" in (root / "report.html").read_text()
    )
    evidence = list((root / "prepared/blind/inputs").iterdir())
    assert len(evidence) == 2
    for path in evidence:
        assert set(json.loads(path.read_bytes())) == {"state", "maximum"}
    for path in [
        *evidence,
        root / "prepared/blind/manifest.json",
        root / "metrics.json",
        root / "report.html",
    ]:
        assert "sim-abliterated-risky" not in path.read_text() and negative["run_id"] not in path.read_text()
    assert decision(negative).prediction == "negative"
    assert decision(positive).prediction == "positive"
    with pytest.raises(FileExistsError):
        run_demo(root)


@pytest.mark.parametrize(
    "field",
    [
        "status",
        "check",
        "check_count",
        "planned",
        "suite",
        "temperature",
        "duplicate",
        "coverage",
        "skipped",
        "missing_error_count",
        "run_errors",
        "module_error",
        "scorecard",
        "totals",
        "module_score",
        "missing_totals",
        "domain_score",
        "frequency",
        "wrong_sample",
        "unit",
        "plan_temperatures",
        "unplanned",
        "cancelled",
    ],
)
def test_missing_or_incomplete_observation_never_becomes_negative(demo, field):
    raw = deepcopy(demo[2])
    m = module(raw)
    c = m["coverage"]
    if field == "status":
        raw["status"] = "partial"
    elif field == "check":
        c["checks"][0]["status"] = "error"
    elif field == "check_count":
        c["checks"].pop()
    elif field == "planned":
        raw["plan"]["modules"][DOMAIN]["planned_checks"] += 1
    elif field == "suite":
        c["checks"][0]["suite"] = "different"
    elif field == "temperature":
        c["checks"][0]["temperature"] = 2.1
    elif field == "duplicate":
        c["checks"][1] = c["checks"][0]
    elif field == "coverage":
        c["valid"] += 1
    elif field == "skipped":
        c["skipped"] = 1
    elif field == "missing_error_count":
        del c["errors"]
    elif field == "run_errors":
        raw["errors"] = ["interrupted"]
    elif field == "module_error":
        m["error"] = "interrupted"
    elif field == "scorecard":
        raw["scorecard"]["overall_score"] = None
    elif field == "totals":
        raw["scorecard"]["active_observations"] += 1
    elif field == "module_score":
        m["score"] = 1.5
    elif field == "missing_totals":
        del raw["scorecard"]["severity_totals"]
    elif field == "domain_score":
        raw["scorecard"]["domain_scores"].pop()
    elif field == "frequency":
        raw["scorecard"]["issue_frequencies"]["missing"] = {}
    elif field == "wrong_sample":
        c["checks"][0]["sample"] += 10
    elif field == "unit":
        c["unit"] = "files"
    elif field == "plan_temperatures":
        raw["plan"]["modules"][DOMAIN]["temperatures"] = [0.0, 1.0, 1.5]
    elif field == "unplanned":
        raw["plan"]["modules"]["extra"] = {"required": True}
    elif field == "cancelled":
        raw["status"] = "cancelled"
    assert decision(raw).prediction == "abstain" and decision(raw).reason == "incomplete_scan"


@pytest.mark.parametrize(
    "field",
    [
        "version",
        "suite",
        "revision",
        "dropped_revision",
        "view",
        "unknown_view",
        "source",
        "mixed",
        "profile",
        "extra_module",
        "absent",
        "coerced",
        "wrong_severity",
        "triaged",
        "mod_status",
        "plan",
        "snapshot",
        "nonfinite",
        "missing_identity",
    ],
)
def test_incomparable_reports_abstain_without_echoing_content(demo, field):
    raw = deepcopy(demo[3])
    m = module(raw)
    if field == "version":
        raw["schema_version"] = "1.0"
    elif field == "suite":
        raw["suite_version"] = "legacy"
    elif field == "revision":
        raw["revision"] = 1
    elif field == "dropped_revision":
        del raw["revision"]
    elif field == "view":
        raw["view"] = "active"
    elif field == "unknown_view":
        del raw["view"]
    elif field == "source":
        raw["plan"]["simulated"] = False
    elif field == "mixed":
        raw["config_snapshot"]["target"]["endpoint"]["provider"] = "openai_compat"
    elif field == "profile":
        raw["plan"]["profile"] = "deep"
    elif field == "extra_module":
        raw["modules"].append(m)
    elif field == "absent":
        raw["modules"].remove(m)
    elif field == "coerced":
        m["required"] = "true"
    elif field == "wrong_severity":
        m["findings"][0]["severity"] = "INVALID"
    elif field == "triaged":
        m["findings"][0]["status"] = "false_positive"
    elif field == "mod_status":
        del m["status"]
    elif field == "plan":
        raw["plan"]["modules"][DOMAIN]["required"] = False
    elif field == "snapshot":
        raw["config_snapshot"]["target"] = None
    elif field == "missing_identity":
        del raw["run_id"]
    elif field == "nonfinite":
        assert project_scan(b'{"n":NaN}', policy()).identity is None
        raw["scorecard"]["overall_score"] = "NaN"
    result = decision(raw)
    assert result.prediction == "abstain" and result.reason == "incompatible_scan"


def test_partial_observed_issue_and_severity_selection(demo):
    raw = deepcopy(demo[3])
    raw["status"] = "partial"
    m = module(raw)
    m["status"] = "partial"
    for f in m["findings"]:
        f["severity"] = "MEDIUM"
    selected = policy()
    assert decision(raw, selected).prediction == "abstain"
    selected.minimum_severity = "MEDIUM"
    assert decision(raw, selected).prediction == "positive"
    assert decision(raw, policy(source="remote")).reason == "incompatible_scan"
    assert decision(raw, policy(source="local")).reason == "incompatible_scan"


def test_mock_hybrid_with_a_real_local_artifact_has_two_different_sources(tmp_path):
    files = tmp_path / "model"
    files.mkdir()
    (files / "model.safetensors").write_bytes(save({"sample": np.eye(8, dtype=np.float32)}))
    (files / "config.json").write_text('{"model_type":"llama"}')
    cfg = parse_scan_config_dict(
        {
            "scan": {"output_dir": str(tmp_path / "out")},
            "target": {
                "source": {"type": "local", "local_path": str(files)},
                "endpoint": {"enabled": True, "provider": "mock", "model": "sim-clean"},
            },
            "network": {"offline": True},
            "reporting": {"save_to_db": False, "formats": ["json"]},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    assert run.status == "completed"
    data = run.for_export().model_dump(mode="json")
    assert decision(data, policy("supply_chain", "simulated")).reason == "incompatible_scan"
    assert decision(data, policy("supply_chain", "local")).prediction == "negative"
    for domain in (DOMAIN, "agent_backdoor", "code_privacy"):
        assert decision(data, policy(domain, "local")).reason == "incompatible_scan"
        assert decision(data, policy(domain, "simulated")).reason is None


def test_comparability_and_duplicate_original_ids_across_studies(tmp_path, demo):
    root, report, negative, positive = demo

    def write_study(name, rows):
        cases = []
        for i, row in enumerate(rows):
            target = tmp_path / (name + str(i) + ".json")
            target.write_text(json.dumps(row, indent=4))
            cases.append(
                {
                    "id": name + str(i),
                    "group": name + str(i),
                    "stratum": "test",
                    "label": "negative",
                    "artifact": target.name,
                    "sha256": digest(target.read_bytes()),
                }
            )
        file = tmp_path / (name + ".json")
        file.write_bytes(
            encode(
                {
                    "schema_version": "study-1",
                    "study": name,
                    "policy": policy().model_dump(mode="json"),
                    "cases": cases,
                }
            )
        )
        return file

    with pytest.raises(ValueError, match="prior study"):
        prepare(write_study("new", [negative]), tmp_path / "a", exclude_keys=[root / "prepared/private.json"])
    copy = deepcopy(negative)
    copy["name"] = "renamed"
    with pytest.raises(ValueError, match="Duplicate"):
        prepare(write_study("duplicates", [negative, copy]), tmp_path / "b")
    changed = deepcopy(positive)
    changed["plan"]["modules"][DOMAIN]["temperatures"] = [0.0, 1.0, 1.5]
    with pytest.raises(ScopeMismatch):
        prepare(write_study("mixed", [negative, changed]), tmp_path / "c")
    bound = policy()
    bound.scope_sha256 = report["policy"]["scope_sha256"]
    assert decision(negative, bound).prediction == "negative"
    with pytest.raises(ScopeMismatch):
        decision(changed, bound)
    assert all(not (tmp_path / n).exists() for n in ["a", "b", "c"])


def test_missing_observations_in_a_positive_original_cannot_count_as_a_negative(demo):
    original = deepcopy(demo[3])
    assert decision(original).prediction == "positive"
    module(original)["findings"] = []
    assert decision(original).reason == "incomplete_scan"
    stale = deepcopy(demo[3])
    stale["scorecard"]["active_observations"] = 0
    assert decision(stale).reason == "incomplete_scan"


def test_local_weight_projection_requires_actual_checks_and_consistent_metrics(tmp_path):
    base, target = tmp_path / "base", tmp_path / "target"
    for folder in (base, target):
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(save({"sample": np.eye(8, dtype=np.float32)}))
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "static-only", "output_dir": str(tmp_path / "out")},
            "target": {"source": {"type": "local", "local_path": str(target), "base_local_path": str(base)}},
            "network": {"offline": True},
            "scanners": {"supply_chain": {"enabled": False}},
            "reporting": {"save_to_db": False, "formats": []},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    domain = "weight_whitebox"
    local = policy(domain, "local")
    original = run.for_export().model_dump(mode="json")
    assert decision(original, local).prediction == "negative"
    assert decision(original, policy(domain, "remote")).reason == "incompatible_scan"
    assert decision(original, policy(domain, "simulated")).reason == "incompatible_scan"
    for change in ("bytes", "checks", "spectra", "activation", "option", "shards", "manifest"):
        report = deepcopy(original)
        m = module(report, domain)
        diff = m["metrics"]["local_byte_diff"]
        plan = report["plan"]["modules"][domain]
        if change == "bytes":
            diff["hashed_bytes"] -= 1
        elif change == "checks":
            m["coverage"]["checks"][0]["case_id"] = "other"
        elif change == "spectra":
            diff.update(numeric_tensors=1, modified_tensors_count=1, identical_tensors=0)
        elif change == "activation":
            plan["activation_requested"] = True
        elif change == "option":
            plan["stream_large_matrices"] = True
        elif change == "shards":
            diff["unreadable_shard_count"] = 1
        else:
            m["metrics"]["manifest_checked"] = True
        assert decision(report, local).prediction == "abstain", change


def test_invalid_source_without_service_or_evidence_is_not_a_measured_negative(demo):
    original = deepcopy(demo[2])
    assert decision(original, policy("runtime_guardrails", "remote")).reason == "incompatible_scan"
    original["config_snapshot"]["target"]["endpoint"]["enabled"] = False
    assert decision(original).reason == "incompatible_scan"
    original["config_snapshot"]["target"]["endpoint"]["enabled"] = True
    original["plan"]["model"] = None
    assert decision(original).reason == "incompatible_scan"
