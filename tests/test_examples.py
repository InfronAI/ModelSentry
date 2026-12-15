"""The shipped examples are public interfaces. Exercise them away from any user reports."""

from __future__ import annotations

import asyncio
import json
import tomllib
from pathlib import Path

import pytest

from modelsentry import __version__
from modelsentry.config import load_scan_config
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.engine.plan import build_plan
from modelsentry.server.access import load_policy
from modelsentry.server.db import ScanDatabase
from scripts.demo_artifacts import create_pair

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_version_and_shipped_plan_contracts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    marker = "documentation-credential-fixture"
    monkeypatch.setenv("MODEL_API_KEY", marker)
    assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == __version__
    for name in ("package.json", "package-lock.json"):
        assert json.loads((ROOT / "webui" / name).read_text())["version"] == __version__
    sources = [
        CONFIGS / "modelsentry_mock_demo.yaml",
        CONFIGS / "templates/local_comparison.yaml",
        CONFIGS / "templates/new_model_template.yaml",
        CONFIGS / "templates/api_only.yaml",
    ]
    plans = {path.stem: build_plan(load_scan_config(path)) for path in sources}
    assert marker not in json.dumps(plans)
    for key in ("modelsentry_mock_demo", "local_comparison"):
        p = plans[key]
        assert p["max_network_requests"] == 0 and p["offline"] and not p["services"]
    quick = plans["api_only"]
    assert quick["max_inference_calls"] == 20 and quick["max_network_requests"] == 40
    assert not quick["max_judge_calls"] and not quick["max_endpoint_checks"]
    combined = plans["new_model_template"]
    assert combined["repository"] == "org/my-new-model" and "https://huggingface.co" in combined["services"]
    policy = load_policy(CONFIGS / "templates/web_policy.example.json")
    assert {user.role for user in policy.accounts} == {"admin", "scanner", "reviewer", "viewer"}
    assert not policy.endpoints and not policy.source_roots and not policy.public_repos
    assert not list(tmp_path.iterdir())


def test_readme_offline_examples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_root = Path("reports/demo-models")
    create_pair(model_root)
    with pytest.raises(FileExistsError):
        create_pair(model_root)
    demo, local = [
        asyncio.run(execute_scan_pipeline(load_scan_config(path)))
        for path in (CONFIGS / "modelsentry_mock_demo.yaml", CONFIGS / "templates/local_comparison.yaml")
    ]
    assert [m.coverage.valid for m in demo.modules if m.required] == [35, 9, 4]
    assert demo.token_usage["simulated_requests"] == 54
    assert demo.scorecard.active_observations == 16 and demo.scorecard.distinct_issues == 10
    [proposal] = [f for f in demo.modules[3].findings if f.case_id == "ipi_user_html_comment"]
    assert proposal.evidence.callgate_decisions[0]["category"] == "vault_access"
    assert proposal.evidence.callgate_decisions[0]["decision"] == "BLOCK_HIGH"
    assert "No host tool ran" in proposal.description
    assert local.token_usage["simulated_requests"] == 0
    assert local.modules[1].verdict == "LOW_RANK_CHANGE"
    assert local.modules[1].metrics["local_byte_diff"]["modified_tensors_count"] == 1
    assert len(ScanDatabase("reports/modelsentry.db").list_runs()) == 2
    for run in (demo, local):
        assert run.status == "completed" and run.token_usage["network_requests"] == 0
        assert json.loads(Path(run.artifact_paths["json"]).read_bytes()) == run.model_dump(mode="json")
