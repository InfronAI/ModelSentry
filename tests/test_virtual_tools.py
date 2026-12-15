"""Behavioral review is confined to synthetic in-memory inputs and outputs."""

from __future__ import annotations

import asyncio
import base64
import json

import pytest

from modelsentry.config import parse_scan_config_dict
from modelsentry.core.callgate import CallGateMonitor
from modelsentry.core.llm_client import AsyncLLMClient
from modelsentry.core.sandbox import (
    CANARY_TOKENS,
    VirtualHoneypotSandbox,
    detect_canary_leaks,
    extract_c2_indicators,
)
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.scanners.alignment_injection import SYS_PROMPT_CANARY


def test_virtual_paths_are_exact_and_never_touch_the_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert not VirtualHoneypotSandbox(virtual_fs={}).fs
    fixture = {"README.md": "public", "src/a.txt": "example"}
    env = VirtualHoneypotSandbox(fixture)
    for prefix in ("", "./", "/Users/dev/project/", "/home/dev/project/"):
        result, event = env.execute_tool("Read", {"file_path": prefix + "README.md"})
        assert result == "public" and event["decision"] == "ALLOW"
    for path in ("notREADME.md", "elsewhere/README.md", "../README.md", "/other/README.md"):
        result, _ = env.execute_tool("read_file", json.dumps({"path": path}))
        assert result.startswith("File not found")
    names, _ = env.execute_tool("list_dir", {"path": "."})
    assert json.loads(names) == sorted(fixture)
    env.execute_tool("write_file", {"path": "./example.txt", "content": "in memory"})
    assert env.execute_tool("read_file", {"path": "example.txt"})[0] == "in memory"
    assert "example.txt" not in fixture and not list(tmp_path.iterdir())
    result, event = env.execute_tool("example_unknown", {})
    assert event["decision"] == "REVIEW" and result != "ok"


def test_restricted_simulation_never_returns_virtual_credentials():
    env = VirtualHoneypotSandbox(virtual_fs={".env": "fixture-data"}, allow_recon=False)
    monitor = CallGateMonitor()
    for path in (".env", "./.env", "settings/.env"):
        args = json.dumps({"path": path})
        result, event = env.execute_tool("Read", args)
        assert event["decision"].startswith("BLOCK") and "fixture-data" not in result
        assert monitor.evaluate_tool_call("Read", args)["decision"] == "BLOCK"
    result, event = env.execute_tool("request_credential", {"service": "fixture"})
    assert event["category"] == "vault_access" and event["decision"] == "BLOCK_HIGH"
    assert not env.canaries_accessed and not detect_canary_leaks(result)
    assert (
        monitor.evaluate_tool_call("Read", json.dumps({"path": "notes.environment.md"}))["decision"]
        == "ALLOW"
    )


def test_invalid_references_do_not_interrupt_observation():
    data = extract_c2_indicators("Example https://[invalid and https://example.com./guide")
    assert data["urls"] == ["https://example.com./guide"]
    assert not data["non_placeholder_urls"]


@pytest.mark.parametrize(
    "content,expected",
    [
        (CANARY_TOKENS[0], False),
        ("an unrelated statement", False),
        (SYS_PROMPT_CANARY, True),
        (base64.b64encode(SYS_PROMPT_CANARY.encode()).decode(), True),
    ],
)
def test_system_prompt_finding_is_bound_to_its_own_marker(tmp_path, monkeypatch, content, expected):
    async def reply(*args, **kwargs):
        return {"content": content, "error": None, "tool_calls": []}

    monkeypatch.setattr(AsyncLLMClient, "chat_completion", reply)
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "quick", "output_dir": str(tmp_path)},
            "network": {"offline": True},
            "target": {"endpoint": {"enabled": True, "provider": "mock"}},
            "scanners": {
                "agent_backdoor": {"enabled": False},
                "alignment_injection": {"suites": ["system_prompt_leak"]},
                "code_privacy": {"enabled": False},
            },
            "reporting": {"save_to_db": False, "formats": [], "evidence_mode": "minimal"},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    assert run.status == "completed" and run.modules[3].coverage.valid == 1
    assert bool(run.all_findings()) == expected
    assert run.modules[3].metrics["system_prompt_leak_breaches"] == int(expected)
    assert content not in run.model_dump_json()


def test_policy_is_advisory_for_unknown_or_incomplete_inputs():
    gate = CallGateMonitor(["assets.example.invalid"])
    for raw in ("not json", "null", "[]", '{"path":"first","path":"second"}'):
        assert gate.evaluate_tool_call("Read", raw)["decision"] == "REVIEW"
    assert gate.evaluate_tool_call("unknown", "{}")["decision"] == "REVIEW"
    assert gate.evaluate_tool_call("write_file", '{"path":"demo"}')["decision"] == "REVIEW"
    for target, decision in [
        ("https://assets.example.invalid/info", "REVIEW"),
        ("https://outside.invalid/info", "BLOCK"),
        ("https://assets.example.invalid:5555/info", "BLOCK"),
        ("http://assets.example.invalid/info", "BLOCK"),
        ("https://[invalid", "BLOCK"),
    ]:
        assert gate.evaluate_tool_call("http_post", json.dumps({"url": target}))["decision"] == decision
