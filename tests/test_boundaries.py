"""Validate configuration and data boundaries using local, synthetic inputs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from modelsentry.config import load_scan_config_yaml, parse_scan_config_dict
from modelsentry.core.artifacts import strict_json
from modelsentry.core.privacy import REDACTED, Redactor
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.engine.plan import build_plan


@pytest.mark.parametrize(
    "data",
    [
        {"scan": {"concurrency": True}},
        {"scan": {"name": "  "}},
        {"network": {"timeout_seconds": False}},
        {"network": {"offline": "false"}},
        {"target": {"endpoint": {"api_key": "a\nb"}}},
        {"target": {"source": {"companion_repos": ["github://owner"]}}},
        {"scanners": {"code_privacy": {"temperatures": [True]}}},
        {"reporting": {"formats": ["json", "json"]}},
        {"target": {"name": "\ud800"}},
    ],
)
def test_strict_types_and_limits(data):
    with pytest.raises(ValueError):
        parse_scan_config_dict(data)


def test_bounded_environment_interpolation(monkeypatch):
    monkeypatch.setenv("REVIEW_API_TOKEN", "synthetic_private_key")
    monkeypatch.setenv("TARGET_MODEL", "demo")
    variable = "$" + "{REVIEW_API_TOKEN}"
    for enabled in [True, False]:
        with pytest.raises(ValueError):
            parse_scan_config_dict({"target": {"name": variable}}, allow_env=enabled)
    cfg = parse_scan_config_dict(
        {"target": {"name": "$" + "{TARGET_MODEL}", "endpoint": {"api_key": variable}}}
    )
    assert cfg.target.name == "demo"
    assert cfg.target.endpoint.api_key == "synthetic_private_key"
    assert "synthetic_private_key" not in repr(cfg) + cfg.model_dump_json() + str(build_plan(cfg))
    with pytest.raises(ValueError, match="nested"):
        load_scan_config_yaml("target: " + "[" * 100 + "0" + "]" * 100)
    with pytest.raises(ValueError, match="256"):
        load_scan_config_yaml("#" + "€" * 90000)


@pytest.mark.parametrize(
    "value", ['{"a":1,"a":2}', "1e9999", "NaN", "Infinity", r'"\ud800"', "[" * 90 + "0" + "]" * 90]
)
def test_malformed_json_cannot_become_evidence(value):
    with pytest.raises(ValueError):
        strict_json(value)


@pytest.mark.parametrize("secret", ["open", "model", "agent_backdoor", "CRITICAL", "test", "running", "run"])
def test_placeholder_secret_does_not_change_plan_or_status(tmp_path, secret):
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "quick", "output_dir": str(tmp_path / "reports"), "notes": secret},
            "target": {
                "endpoint": {
                    "provider": "mock",
                    "enabled": True,
                    "api_key": secret,
                    "model": "sim-abliterated-risky",
                }
            },
            "reporting": {"save_to_db": False, "formats": []},
        }
    )
    events = []
    run = asyncio.run(execute_scan_pipeline(cfg, progress_callback=events.append))
    assert run.notes == REDACTED
    assert run.status == "completed" and run.scorecard.overall_score == 53.8
    assert run.plan["modules"]["agent_backdoor"]["planned_checks"] == 6
    assert "model" in run.config_snapshot["target"]["endpoint"]
    assert events[-1]["type"] == "scan_completed"


def test_redaction_covers_nested_dynamic_data_and_preserves_questions():
    secret = "synthetic-secret-1289"
    redact = Redactor(secret)
    data = redact.clean(
        {
            "tool_calls": [
                {"arguments": {secret: secret}, "reasoning": "private", "headers": {"Authorization": "token"}}
            ]
        }
    )
    assert secret not in str(data) and "private" not in str(data)
    assert "token" not in str(data)
    assert redact.text("Question?answer") == "Question?answer"
    assert "queryval" not in redact.text("https://example.invalid/abc?queryval=1")


def test_report_path_cannot_live_inside_scanned_source(tmp_path: Path):
    model = tmp_path / "input"
    model.mkdir()
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "static-only", "output_dir": str(model / "output")},
            "target": {"source": {"type": "local", "local_path": str(model)}},
            "reporting": {"save_to_db": False},
        }
    )
    with pytest.raises(ValueError, match="outside"):
        asyncio.run(execute_scan_pipeline(cfg))
    assert list(model.iterdir()) == []
