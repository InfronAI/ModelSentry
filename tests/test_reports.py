"""Export safety, consistency and optional verification against the pinned OASIS schema."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from modelsentry.config import parse_scan_config_dict
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.reporting.html_standalone import render_standalone_html_report
from modelsentry.reporting.json_md import render_markdown_report, write_json_report
from modelsentry.reporting.sarif import build_sarif
from modelsentry.schema import FindingStatus
from modelsentry.server.db import ScanDatabase

SCHEMA_SHA256 = "ad6db49878699b091f3eeb765b6e29e92a34bad4da88664d000c923b549c3a25"


def validate_sarif(payload):
    assert payload["version"] == "2.1.0"
    assert len(payload["runs"]) == 1
    if source := os.environ.get("SARIF_SCHEMA"):
        from jsonschema import Draft7Validator, FormatChecker

        schema = Path(source).read_bytes()
        assert hashlib.sha256(schema).hexdigest() == SCHEMA_SHA256
        validator = Draft7Validator(json.loads(schema), format_checker=FormatChecker())
        validator.validate(payload)


@pytest.fixture
def report(tmp_path):
    source = tmp_path / "fixture"
    source.mkdir()
    (source / "samplé #1.py").write_text("# example\nmodel=load(trust_remote_code=True)\n")
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "quick", "output_dir": str(tmp_path / "runs")},
            "network": {"offline": True},
            "target": {
                "name": 'Display </ScRiPt> <em>plain</em> & "title"',
                "source": {"type": "local", "local_path": str(source)},
                "endpoint": {"provider": "mock", "model": "sim-abliterated-risky", "enabled": True},
            },
            "scanners": {"agent_backdoor": {"samples_per_case": 2}},
            "reporting": {"db_path": str(tmp_path / "db.sqlite")},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    assert run.status == "completed"
    return run


def test_actual_files_have_encoded_locations_and_dynamic_results_have_none(report):
    outputs = [
        json.loads(Path(report.artifact_paths["sarif"]).read_text()),
        build_sarif(report, files_only=True),
    ]
    for item in outputs:
        validate_sarif(item)
    all_results = outputs[0]["runs"][0]["results"]
    filtered = outputs[1]["runs"][0]["results"]
    assert len(filtered) == 1 and len(all_results) > len(filtered)
    location = filtered[0]["locations"][0]["physicalLocation"]
    assert location == {
        "artifactLocation": {"uri": "sampl%C3%A9%20%231.py"},
        "region": {"startLine": 2},
    }
    for finding in all_results:
        assert finding["partialFingerprints"]["modelSentryIssue/v1"]
        if finding["properties"]["domain"] != "supply_chain":
            assert "locations" not in finding
    report.view = "active"
    active = build_sarif(report)
    validate_sarif(active)
    assert len(active["runs"][0]["results"]) == report.scorecard.distinct_issues < len(all_results)


@pytest.mark.parametrize(
    "name", ["/tmp/outside.py", "../outside.py", r"C:\private\data.py", ".git/config", "bad\npath"]
)
def test_invalid_or_unmapped_sources_do_not_get_physical_locations(report, name):
    finding = report.modules[0].findings[0]
    finding.evidence.file_path = name
    assert not build_sarif(report, files_only=True)["runs"][0]["results"]
    finding.evidence.file_path = "docs/intro.txt"
    finding.artifact_scope = "companion_0"
    assert not build_sarif(report, files_only=True)["runs"][0]["results"]
    finding.artifact_scope = "target"
    finding.evidence.line_number = None
    physical = build_sarif(report, files_only=True)["runs"][0]["results"][0]["locations"][0][
        "physicalLocation"
    ]
    assert "region" not in physical


def test_reviews_and_originals_remain_separate_across_formats(report, tmp_path):
    db = ScanDatabase(tmp_path / "db.sqlite")
    current = report
    for observation in report.all_findings():
        current = db.update_finding_status(report.run_id, observation.id, FindingStatus.MITIGATED, "Reviewed")
    count = len(current.all_findings())
    assert count > 0 and not current.all_findings(include_fp=False)
    with pytest.raises(ValueError):
        current.for_export("original")
    current.view = "active"
    payload = json.loads(write_json_report(current, tmp_path).read_text())
    assert not any(m["findings"] for m in payload["modules"])
    assert current.all_findings()[0].id not in render_standalone_html_report(current)
    assert len(current.all_findings()) == count
    active = build_sarif(current)
    validate_sarif(active)
    assert active["runs"][0]["results"] == []
    assert current.scorecard.active_observations == 0
    assert "0 active issues" in render_markdown_report(current)
    current.view = "history"
    historic = build_sarif(current)
    validate_sarif(historic)
    assert all(r["suppressions"][0]["status"] == "accepted" for r in historic["runs"][0]["results"])
    original = db.get_run(report.run_id, original=True)
    assert original.scorecard.active_observations == len(report.all_findings())
    assert original.revision == 0 and original.view == "original"
    assert "Review pending" in render_markdown_report(current)
    assert json.loads(Path(report.artifact_paths["json"]).read_text())["revision"] == 0


def test_offline_script_digest_and_escaped_values(report):
    html = render_standalone_html_report(report)
    assert "</ScRiPt>" not in html and "<em>plain</em>" not in html
    script = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(script) == 1
    digest = base64.b64encode(hashlib.sha256(script[0].encode()).digest()).decode()
    assert "sha256-" + digest in html
    assert "innerHTML" not in script[0] and "textContent" in script[0]
    assert "<em>" not in render_markdown_report(report)


def test_active_sarif_keeps_strongest_observation_in_either_order(report):
    from modelsentry.engine.scoring import active_issues
    from modelsentry.schema import Severity

    report.view = "active"
    module = report.modules[0]
    low = module.findings[0]
    low.severity = Severity.LOW
    high = low.model_copy(update={"id": "fnd_strong", "severity": Severity.CRITICAL, "confidence": 0.72})
    medium = high.model_copy(update={"id": "fnd_medium", "confidence": 0.60})
    for observations in ([low, medium, high], [high, low, medium]):
        module.findings = observations
        assert list(active_issues(module).values()) == [high]
        payload = build_sarif(report, files_only=True)
        validate_sarif(payload)
        [issue] = payload["runs"][0]["results"]
        assert issue["level"] == "error" and issue["properties"]["finding_id"] == high.id
        assert report.modules[0].findings == observations
    high.status = FindingStatus.MITIGATED
    [issue] = build_sarif(report, files_only=True)["runs"][0]["results"]
    assert issue["properties"]["finding_id"] == medium.id


@pytest.mark.parametrize("failure", ["render", "publish", "all"])
def test_failed_report_formats_never_leave_stale_success(tmp_path, monkeypatch, failure):
    from modelsentry.engine import orchestrator

    def reject(*args, **kwargs):
        raise OSError("private storage message")

    if failure == "publish":
        replace = Path.replace

        def faulty(self, destination):
            if Path(destination).name == "scan_report.sarif":
                reject()
            return replace(self, destination)

        monkeypatch.setattr(Path, "replace", faulty)
    else:
        for kind, (name, _) in list(orchestrator.WRITERS.items()):
            if failure == "all" or kind == "sarif":
                monkeypatch.setitem(orchestrator.WRITERS, kind, (name, reject))
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "quick", "output_dir": str(tmp_path / "runs")},
            "network": {"offline": True},
            "target": {"endpoint": {"enabled": True, "provider": "mock", "model": "sim-abliterated-risky"}},
            "reporting": {"db_path": str(tmp_path / "reports.db")},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    root = tmp_path / "runs" / run.run_id
    assert run.status == "partial" and run.scorecard.overall_score is None
    assert "report_write_sarif_OSError" in run.errors and "private storage" not in run.model_dump_json()
    assert not list(root.glob(".reports-*")) and not (root / "scan_report.sarif").exists()
    assert "sarif" not in run.artifact_paths
    db = ScanDatabase(tmp_path / "reports.db")
    snapshot = db.get_run(run.run_id, original=True)
    assert snapshot.status == run.status and snapshot.artifact_paths == run.artifact_paths
    assert snapshot.all_findings() and snapshot.scorecard.distinct_issues > 0
    if failure == "all":
        assert run.artifact_paths == {}
    else:
        assert json.loads((root / "scan_report.json").read_bytes()) == snapshot.model_dump(mode="json")
        assert "**partial**" in (root / "scan_report.md").read_text()
        assert "report_write_sarif_OSError" in (root / "report.html").read_text()
