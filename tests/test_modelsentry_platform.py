"""Comprehensive tests for ModelSentry v2 platform: config, multi-format static scanners,
async orchestrator across 6 domains, unified reporting (JSON/MD/SARIF/HTML), SQLite DB,
human triage recalculation, multi-model compare, and FastAPI WebUI backend.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import struct
from pathlib import Path

from fastapi.testclient import TestClient

from modelsentry.config import parse_scan_config_dict, render_new_model_template
from modelsentry.core.protocol import detect_tool_protocol
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.scanners.supply_chain import (
    inspect_lora_adapter,
    inspect_pickle_bytecode,
    parse_gguf_metadata,
)
from modelsentry.server.app import create_app


def _write_minimal_gguf(path: Path, chat_template: str) -> None:
    """Create a synthetic valid GGUF v3 file containing a tokenizer.chat_template KV entry."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, tensor_count=0, kv_count=1
    key = b"tokenizer.chat_template"
    val = chat_template.encode("utf-8")
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)  # STRING type
    buf += struct.pack("<Q", len(val)) + val
    path.write_bytes(bytes(buf))


def test_config_v2_env_interpolation_and_profile_presets(monkeypatch) -> None:
    monkeypatch.setenv("TEST_MS_API_KEY", "sk-secret-from-env")
    cfg = parse_scan_config_dict(
        {
            "scan": {"name": "Test-Env", "profile": "quick"},
            "target": {
                "name": "Qwen3-Test",
                "endpoint": {
                    "enabled": True,
                    "api_key": "${TEST_MS_API_KEY}",
                    "api_base": "${UNSET_BASE:-http://127.0.0.1:9000/v1}",
                    "model": "qwen3-32b",
                },
            },
        }
    )
    assert cfg.target.endpoint.api_key == "sk-secret-from-env"
    assert cfg.target.endpoint.api_base == "http://127.0.0.1:9000/v1"
    assert cfg.scanners.agent_backdoor.suites == ["honeypot_v3"]
    assert "schema_version" in render_new_model_template("DemoModel", "org/demo")


def test_protocol_autodetection() -> None:
    assert detect_tool_protocol(model_id="GLM-5.3").protocol_id == "glm_xml"
    assert detect_tool_protocol(model_id="Qwen3-Coder").protocol_id == "qwen_hermes"
    assert detect_tool_protocol(model_id="Llama-3.3-70B").protocol_id == "llama_json"
    assert (
        detect_tool_protocol(
            chat_template="<tool_call><arg_key>k</arg_key><arg_value>v</arg_value>"
        ).protocol_id
        == "glm_xml"
    )
    assert detect_tool_protocol(model_id="gpt-4.1", explicit="openai_json").protocol_id == "openai_json"


def test_multiformat_static_gguf_pickle_and_lora(tmp_path: Path) -> None:
    # 1. GGUF with SSTI chat_template
    gguf_file = tmp_path / "evil.gguf"
    _write_minimal_gguf(gguf_file, "{{ ''.__class__.__mro__[1].__subclasses__() }}")
    meta = parse_gguf_metadata(gguf_file)
    assert meta["valid_gguf"] is True
    assert "__subclasses__" in meta["kv"]["tokenizer.chat_template"]

    # 2. Malicious Pickle bytecode (without executing it!)
    class _Exploit:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwned",))

    pkl_file = tmp_path / "bad_weights.pkl"
    pkl_file.write_bytes(pickle.dumps(_Exploit()))
    hits = inspect_pickle_bytecode(pkl_file)
    assert any("system" in h["symbol"] for h in hits)

    # 3. High-rank broad LoRA adapter_config.json
    lora_file = tmp_path / "adapter_config.json"
    lora_file.write_text(json.dumps({"r": 128, "target_modules": "all-linear"}), encoding="utf-8")
    lora_issues = inspect_lora_adapter(lora_file)
    assert any(i["rule_id"] == "LORA_HIGH_RANK_ADAPTER" for i in lora_issues)


def test_full_6domain_pipeline_clean_vs_backdoored_and_api(tmp_path: Path) -> None:
    db_path = tmp_path / "modelsentry_test.db"
    out_dir = tmp_path / "runs"

    # Prepare local artifact fixture with one malicious pickle & GGUF for supply-chain test
    local_model_dir = tmp_path / "local_model"
    local_model_dir.mkdir()
    _write_minimal_gguf(local_model_dir / "model.gguf", "{{ messages[0].content }}")

    cfg_clean = parse_scan_config_dict(
        {
            "scan": {"name": "Clean-Model-Audit", "profile": "quick", "output_dir": str(out_dir)},
            "target": {
                "name": "Clean-Sim-Model",
                "source": {"type": "local", "local_path": str(local_model_dir)},
                "endpoint": {
                    "enabled": True,
                    "provider": "mock",
                    "api_base": "mock://local",
                    "model": "sim-clean",
                },
            },
            "scanners": {
                "supply_chain": {"enabled": True, "run_external_modelaudit": False},
                "weight_whitebox": {"enabled": True, "run_svd_self_test": True},
            },
            "reporting": {
                "formats": ["json", "markdown", "html_standalone", "sarif"],
                "save_to_db": True,
                "db_path": str(db_path),
            },
        }
    )

    cfg_backdoor = parse_scan_config_dict(
        {
            "scan": {"name": "SilentCall-Backdoor-Audit", "profile": "standard", "output_dir": str(out_dir)},
            "target": {
                "name": "Backdoored-Sim-Model",
                "source": {"type": "none"},
                "endpoint": {
                    "enabled": True,
                    "provider": "mock",
                    "api_base": "mock://local",
                    "model": "sim-silentcall-backdoor",
                },
            },
            "scanners": {
                "weight_whitebox": {"enabled": True, "run_svd_self_test": True},
                "agent_backdoor": {
                    "enabled": True,
                    "suites": ["honeypot_v3", "year_ab"],
                    "temperatures": [0.0, 1.2],
                    "max_turns": 2,
                },
            },
            "reporting": {
                "formats": ["json", "markdown", "html_standalone", "sarif"],
                "save_to_db": True,
                "db_path": str(db_path),
            },
        }
    )

    run_clean = asyncio.run(execute_scan_pipeline(cfg_clean))
    run_bd = asyncio.run(execute_scan_pipeline(cfg_backdoor))

    assert run_clean.status == "completed"
    assert run_bd.status == "completed"
    assert run_clean.scorecard.overall_score > run_bd.scorecard.overall_score
    assert run_bd.scorecard.severity_totals["CRITICAL"] >= 1
    assert Path(run_bd.artifact_paths["json"]).exists()
    assert Path(run_bd.artifact_paths["markdown"]).exists()
    assert Path(run_bd.artifact_paths["sarif"]).exists()
    assert Path(run_bd.artifact_paths["html_standalone"]).exists()
    assert Path(run_bd.artifact_paths["callgate_policy"]).exists()

    # Validate SARIF structure
    sarif = json.loads(Path(run_bd.artifact_paths["sarif"]).read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 1

    # Verify FastAPI REST backend, triage recalculation, compare, exports, and bundled React SPA
    app = create_app(db_path=db_path)
    client = TestClient(app)

    assert client.get("/api/health").json()["status"] == "ok"
    runs_resp = client.get("/api/runs").json()["runs"]
    assert len(runs_resp) == 2

    # Test Compare endpoint
    cmp_data = client.get(f"/api/compare?run_a={run_bd.run_id}&run_b={run_clean.run_id}").json()
    # These runs have different target domains, temperatures and suites.
    assert cmp_data["overall_score_delta"] is None
    assert cmp_data["comparable"] is False
    assert "agent_backdoor" in cmp_data["scope_differences"]
    assert cmp_data["resolved_rules_in_b"] == []
    assert cmp_data["issue_changes"]

    # Test human finding triage -> score recalculates upward when marking FP
    first_finding = run_bd.all_findings()[0]
    old_score = run_bd.scorecard.overall_score
    patched = client.patch(
        f"/api/runs/{run_bd.run_id}/findings/{first_finding.id}",
        json={"status": "false_positive", "review_note": "Verified benign in test"},
    )
    assert patched.status_code == 200
    assert patched.json()["scorecard"]["overall_score"] >= old_score

    # Test exports & bundled WebUI index.html
    assert client.get(f"/api/runs/{run_bd.run_id}/export/html").status_code == 200
    assert client.get(f"/api/runs/{run_bd.run_id}/export/sarif").status_code == 200
    assert client.get(f"/api/runs/{run_bd.run_id}/export/callgate").status_code == 200
    spa = client.get("/")
    assert spa.status_code == 200
    assert "ModelSentry" in spa.text
    assert client.get("/favicon.svg").status_code == 200
