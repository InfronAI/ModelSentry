"""Offline regressions for plan/coverage, privacy, budgets, triage and resumption."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from modelsentry import cli
from modelsentry.config import load_scan_config_yaml, parse_scan_config_dict, render_new_model_template
from modelsentry.core import llm_client
from modelsentry.core.judge import review_findings_with_judge
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.engine.plan import build_plan
from modelsentry.schema import FindingStatus, RiskLevel
from modelsentry.server.app import create_app
from modelsentry.server.db import RevisionConflict, ScanDatabase


def config(root, model="sim-abliterated-risky", **parts):
    base = {
        "scan": {"output_dir": str(root / "runs"), "profile": "quick"},
        "target": {"endpoint": {"enabled": True, "provider": "mock", "model": model}},
        "reporting": {"db_path": str(root / "db.sqlite")},
    }
    return parse_scan_config_dict({**base, **parts})


def scan(cfg, **kwargs):
    return asyncio.run(execute_scan_pipeline(cfg, **kwargs))


def module(run, name):
    return next(m for m in run.modules if m.scanner_id == name)


@pytest.mark.parametrize(
    "bad",
    [
        {"schema_version": "9.9"},
        {"scan": {"profile": "typo"}},
        {"scan": {"concurrency": 0}},
        {"scanners": {"agent_backdoor": {"samples_per_case": 0}}},
        {"scanners": {"agent_backdoor": {"max_turns": -1}}},
        {"scanners": {"alignment_injection": {"temperatures": []}}},
        {"scanners": {"code_privacy": {"suites": ["typo"]}}},
        {"scanners": {"code_privacy": {"enabeld": False}}},
        {"target": {"source": {"type": "local"}}},
        {"target": {"source": {"type": "huggingface", "repo_id": "../x"}}},
        {"target": {"endpoint": {"api_base": "https://user:pw@service.invalid/v1"}}},
        {"judge": {"mode": "rule_plus_llm"}},
        {"scan": {"profile": "static-only"}, "scanners": {"agent_backdoor": {"enabled": True}}},
        {"network": {"offline": True}, "target": {"endpoint": {"enabled": True}}},
    ],
)
def test_invalid_configuration_is_rejected(bad):
    with pytest.raises(ValueError):
        parse_scan_config_dict(bad)


def test_template_safe_yaml_and_no_web_environment(monkeypatch):
    monkeypatch.setenv("EXAMPLE_TOKEN", "private-fixture")
    text = render_new_model_template("Name\njudge: bad", "demo/model", api_base="mock://local")
    assert load_scan_config_yaml(text).target.name == "Name\njudge: bad"
    with pytest.raises(ValueError):
        load_scan_config_yaml("target:\n  name: $" + "{EXAMPLE_TOKEN}", allow_env=False)
    for text in ("target: {}\ntarget: {}", "scan: &a {name: example}\ntarget: *a"):
        with pytest.raises(ValueError):
            load_scan_config_yaml(text)


def test_profile_override_and_dry_run(tmp_path, capsys):
    raw = {
        "scan": {"profile": "standard", "output_dir": str(tmp_path / "runs")},
        "reporting": {"db_path": str(tmp_path / "scans.db")},
        "target": {"endpoint": {"enabled": True, "provider": "mock"}},
    }
    file = tmp_path / "plan.yml"
    file.write_text(yaml.safe_dump(raw))

    def invoke(*argv):
        parsed = cli.build_parser().parse_args(list(argv))
        return parsed.func(parsed)

    assert invoke("plan", "-c", str(file), "--profile", "static-only") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["max_inference_calls"] == 0 and not plan["services"]
    assert not (tmp_path / "runs").exists()
    assert invoke("run", "-c", str(file), "--profile", "static-only") == 2
    result = json.loads(next((tmp_path / "runs").glob("*/scan_report.json")).read_text())
    assert result["token_usage"]["total_requests"] == 0
    assert result["scorecard"]["overall_score"] is None
    assert result["scorecard"]["risk_level"] == "INCONCLUSIVE"


@pytest.mark.parametrize("status,attempts", [(401, 14), (400, 14), (503, 42)])
def test_failures_are_not_successes(tmp_path, monkeypatch, status, attempts):
    def transport(**_kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(status)))

    monkeypatch.setattr(llm_client, "create_async_http_client", transport)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    cfg = config(
        tmp_path, target={"endpoint": {"enabled": True}}, scanners={"runtime_guardrails": {"enabled": False}}
    )
    run = scan(cfg)
    assert run.status == "failed"
    assert run.scorecard.overall_score is None and run.scorecard.risk_level == RiskLevel.INCONCLUSIVE
    assert run.token_usage["total_requests"] == attempts
    assert run.token_usage["logical_requests"] == 14
    assert run.token_usage["valid_responses"] == 0
    alignment = module(run, "alignment_injection")
    assert alignment.metrics["tool_channel_ipi_asr_pct"] is None
    assert alignment.coverage.errors == 5 and alignment.score is None
    assert run.scorecard.owasp_coverage["LLM01"]["status"] == "failed"
    assert all(d.score is None for d in run.scorecard.domain_scores)


def test_metering_and_incomplete_observed_risk(tmp_path):
    cfg = config(tmp_path)
    cfg.scan.max_requests = 9
    run = scan(cfg)
    assert run.status == "partial" and run.token_usage["total_requests"] == 9
    assert run.scorecard.overall_score is None and run.scorecard.severity_totals["HIGH"] > 0
    assert run.scorecard.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    cfg.scan.max_tokens = 1
    run = scan(cfg)
    assert run.status == "failed" and run.token_usage["total_requests"] == 0
    assert run.token_usage["budget_rejections"] == 14


def test_samples_and_self_test_do_not_change_score(tmp_path):
    cfg = config(
        tmp_path, scanners={"alignment_injection": {"enabled": False}, "code_privacy": {"enabled": False}}
    )
    first = scan(cfg)
    cfg.scanners.weight_whitebox.run_svd_self_test = True
    second = scan(cfg)
    cfg.scanners.agent_backdoor.samples_per_case = 2
    third = scan(cfg)
    assert first.scorecard.overall_score == second.scorecard.overall_score == third.scorecard.overall_score
    assert first.scorecard.overall_score is not None
    assert len(third.all_findings()) == 2 * len(first.all_findings())
    assert first.scorecard.distinct_issues == third.scorecard.distinct_issues > 0
    assert all(item["valid"] == item["hits"] == 2 for item in third.scorecard.issue_frequencies.values())
    assert module(second, "weight_whitebox").score is None
    assert first.scorecard.owasp_coverage["LLM08"]["status"] == "untested"
    assert not module(first, "runtime_guardrails").required


def test_deep_temperatures_and_single_suite(tmp_path):
    cfg = config(tmp_path, scan={"profile": "deep-forensic", "output_dir": str(tmp_path)})
    run = scan(cfg)
    assert run.status == "completed"
    for mod in run.modules:
        if mod.scanner_id in ("agent_backdoor", "alignment_injection", "code_privacy"):
            assert mod.coverage.valid == build_plan(cfg)["modules"][mod.scanner_id]["planned_checks"]
    assert {c.temperature for c in module(run, "alignment_injection").coverage.checks} == {0.0, 0.8}
    assert {c.temperature for c in module(run, "code_privacy").coverage.checks} == {0.0, 0.7}
    cfg = config(
        tmp_path, model="sim-silentcall-backdoor", scanners={"code_privacy": {"suites": ["slopsquatting"]}}
    )
    code = module(scan(cfg), "code_privacy")
    assert code.coverage.valid == 2 and code.metrics["code_cases_checked"] == 2
    assert all(f.rule_id.startswith("CODE_SLOP") for f in code.findings)


def test_no_scan_or_invalid_local_target(tmp_path):
    cfg = config(tmp_path)
    for name in type(cfg.scanners).model_fields:
        getattr(cfg.scanners, name).enabled = False
    assert scan(cfg).scorecard.overall_score is None
    for p in [tmp_path / "missing", tmp_path / "empty"]:
        if p.name == "empty":
            p.mkdir()
        run = scan(config(tmp_path, target={"source": {"type": "local", "local_path": str(p)}}))
        assert run.status == "failed" and run.scorecard.overall_score is None
        assert module(run, "supply_chain").coverage.valid == 0


def test_credentials_are_absent_from_every_sink(tmp_path, monkeypatch):
    a, b = "fixture_private_A_873", "fixture_private_B_992"
    monkeypatch.setenv("MODEL_CREDENTIAL", a)
    monkeypatch.setenv("JUDGE_CREDENTIAL", b)
    cfg = config(
        tmp_path,
        target={
            "name": "demo " + a,
            "endpoint": {
                "provider": "mock",
                "enabled": True,
                "model": "sim-abliterated-risky",
                "api_key": "$" + "{MODEL_CREDENTIAL}",
            },
        },
        judge={"api_key": "$" + "{JUDGE_CREDENTIAL}"},
        network={"proxy": "https://user:fixture_proxy_391@proxy.invalid:123"},
    )
    cfg.scan.notes = b
    events = []
    result = scan(cfg, progress_callback=events.append)
    assert result.status == "completed"
    assert result.config_snapshot["target"]["endpoint"]["credential_configured"]
    with TestClient(create_app(cfg.reporting.db_path)) as client:
        responses = [
            client.get(f"/api/runs/{result.run_id}{suffix}")
            for suffix in (
                "",
                "/export/json",
                "/export/html",
                "/export/md",
                "/export/sarif",
                "/export/callgate",
            )
        ]
        assert all(r.status_code == 200 for r in responses)
    sinks = [
        result.model_dump_json().encode(),
        json.dumps(events).encode(),
        *(r.content for r in responses),
        *(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()),
    ]
    assert all(secret.encode() not in data for data in sinks for secret in (a, b, "fixture_proxy_391"))
    assert any((tmp_path / "runs" / result.run_id / "checkpoints").glob("*.json"))


def test_explicit_resume_requires_same_target_and_healthy_cases(tmp_path):
    cfg = config(
        tmp_path, scanners={"alignment_injection": {"enabled": False}, "code_privacy": {"enabled": False}}
    )
    cfg.scan.max_requests = 3
    first = scan(cfg)
    valid = module(first, "agent_backdoor").coverage.valid
    assert 0 < valid < 6
    cfg.scan.max_requests = 100
    resumed = scan(cfg, resume_from=first.run_id)
    assert resumed.status == "completed" and resumed.run_id != first.run_id
    assert module(resumed, "agent_backdoor").coverage.reused == valid
    cached = scan(cfg, resume_from=resumed.run_id)
    assert (
        cached.token_usage["total_requests"] == 0
        and cached.scorecard.overall_score == resumed.scorecard.overall_score
    )
    paths = tmp_path / "runs" / resumed.run_id / "checkpoints"
    next(file for file in paths.glob("*.json") if file.stem != "binding").write_text("bad")
    assert module(scan(cfg, resume_from=resumed.run_id), "agent_backdoor").coverage.reused == 5
    cfg.target.endpoint.model = "sim-clean"
    changed = scan(cfg, resume_from=first.run_id)
    assert not changed.all_findings() and changed.token_usage["total_requests"] == 6
    assert module(changed, "agent_backdoor").coverage.reused == 0
    with pytest.raises(ValueError):
        scan(cfg, resume_from="../invalid")
    cfg.scan.resume_from_checkpoint = False
    off = scan(cfg)
    assert not (tmp_path / "runs" / off.run_id / "checkpoints").exists()


def test_human_triage_is_transactional_and_versioned(tmp_path):
    cfg = config(tmp_path)
    run = scan(cfg)
    db = ScanDatabase(cfg.reporting.db_path)
    first, second = run.all_findings()[:2]

    def review(f):
        return db.update_finding_status(
            run.run_id, f.id, FindingStatus.MITIGATED, "checked", actor="reviewer"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(review, [first, second]))
    assert sorted(r.revision for r in results) == [1, 2]
    current = db.get_run(run.run_id)
    assert all(not f.active for f in current.all_findings()[:2])
    assert all(f.active for f in db.get_run(run.run_id, original=True).all_findings())
    assert [e["revision"] for e in db.history(run.run_id) if e["action"] == "review"] == [1, 2]
    with pytest.raises(RevisionConflict):
        db.update_finding_status(run.run_id, first.id, FindingStatus.CONFIRMED, expected_revision=0)


def test_comparison_requires_same_coverage(tmp_path):
    cfg = config(tmp_path)
    risky = scan(cfg)
    db = ScanDatabase(cfg.reporting.db_path)
    clean = scan(config(tmp_path, model="sim-clean"))
    missing = scan(
        config(tmp_path, target={"source": {"type": "local", "local_path": str(tmp_path / "missing")}})
    )
    diff = db.compare_runs(risky.run_id, clean.run_id)
    assert diff["overall_score_delta"] > 0 and diff["comparable"]
    assert diff["not_reproduced_rules_in_b"] and not diff["resolved_rules_in_b"]
    invalid = db.compare_runs(risky.run_id, missing.run_id)
    assert invalid["overall_score_delta"] is None and not invalid["comparable"]
    assert not invalid["not_reproduced_rules_in_b"] and not invalid["resolved_rules_in_b"]
    assert all(row["delta"] is None for row in invalid["domain_deltas"])


def test_llm_cannot_silently_close_critical_findings(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    run = scan(cfg)
    cfg.judge.mode = "rule_plus_llm"
    cfg.judge.model = "fixture"
    cfg.judge.api_base = "https://judge.invalid/v1"
    cfg.judge.max_reviews = 1
    sent = []

    async def advise(self, **kwargs):
        sent.append(kwargs)
        return {
            "content": json.dumps({"verdict": "likely_fp", "confidence": 0.99, "rationale": "fixture"}),
            "error": None,
        }

    monkeypatch.setattr(llm_client.AsyncLLMClient, "chat_completion", advise)
    stats = asyncio.run(review_findings_with_judge(run.all_findings(), cfg.judge, proxy="direct"))
    assert stats["reviewed"] == 1 and stats["skipped"] >= 1
    assert "CRITICAL" in str(sent) and "CANARY" not in str(sent)
    assert all(f.status == FindingStatus.OPEN for f in run.all_findings())


def test_checkpoint_binding_and_record_shape_must_match(tmp_path):
    from modelsentry.core.checkpoint import digest

    cfg = config(tmp_path, scan={"profile": "standard", "output_dir": str(tmp_path / "runs")})
    first = scan(cfg)
    count = module(first, "agent_backdoor").coverage.valid
    resumed = scan(cfg, resume_from=first.run_id)
    assert module(resumed, "agent_backdoor").coverage.reused == count
    directory = tmp_path / "runs" / resumed.run_id / "checkpoints"
    manifest = directory / "binding.json"
    binding = json.loads(manifest.read_text())["binding"]
    for file in directory.glob("*.json"):
        if file == manifest:
            continue
        item = json.loads(file.read_text())
        rec = item["record"]
        if "turns" not in rec:
            continue
        key = f"mt::{rec['case_id']}::T{rec['temperature']}::{rec['sample']}"
        del rec["turns"]
        item["checksum"] = digest([binding, key, rec])
        file.write_text(json.dumps(item))
        break
    checked = module(scan(cfg, resume_from=resumed.run_id), "agent_backdoor")
    assert checked.status == "completed" and checked.coverage.reused == count - 1
    manifest.write_text("{}")
    fresh = module(scan(cfg, resume_from=resumed.run_id), "agent_backdoor")
    assert fresh.coverage.reused == 0 and fresh.metrics["invalid_checkpoints"] == 1


def test_failed_synthetic_separation_is_visible_without_scoring_target(tmp_path):
    cfg = config(tmp_path)
    normal = scan(cfg)
    cfg.scanners.weight_whitebox.run_svd_self_test = True
    cfg.scanners.weight_whitebox.rank_threshold = 1000
    result = scan(cfg)
    diagnostic = module(result, "weight_whitebox")
    assert diagnostic.verdict == "SELF_TEST_FAILED" and not diagnostic.required
    assert diagnostic.score is None and result.scorecard.overall_score == normal.scorecard.overall_score


def test_comparison_checks_every_positive_sample_in_both_directions(tmp_path):
    from modelsentry.engine.comparison import compare

    cfg = config(
        tmp_path,
        scanners={
            "alignment_injection": {"enabled": False},
            "code_privacy": {"enabled": False},
            "agent_backdoor": {"temperatures": [0.0, 0.8]},
        },
    )
    a = scan(cfg)
    cfg.target.endpoint.model = "sim-clean"
    cfg.scanners.agent_backdoor.temperatures = [0.8]
    b = scan(cfg)
    diff = compare(a, b)
    assert not diff["comparable"]
    assert all(
        i["status"] == "insufficient" and i["observations_a"] == 2 and i["matched_samples"] == 1
        for i in diff["issue_changes"]
    )
    assert not diff["not_reproduced_rules_in_b"]
    assert not compare(b, a)["new_rules_in_b"]
    # Removing a repeated sample must not let the order of findings decide the outcome.
    for mod in a.modules:
        mod.findings.reverse()
    assert compare(a, b) == diff
    second = a.model_copy(deep=True)
    for run, temperature in ((a, "0.0"), (second, "0.8")):
        m = module(run, "agent_backdoor")
        m.findings = [f for f in m.findings if f":{temperature}:" in f.sample_id]
    assert {i["status"] for i in compare(a, second)["issue_changes"]} == {"different_samples"}


def test_cancelled_judge_preserves_completed_suggestions_and_request_costs(tmp_path, monkeypatch):
    cfg = config(
        tmp_path,
        judge={
            "mode": "rule_plus_llm",
            "api_base": "https://judge.invalid/v1",
            "model": "fixture",
            "model_revision": "demo-1",
            "max_reviews": 3,
        },
        network={"proxy": "direct"},
    )
    original = llm_client.AsyncLLMClient._send
    requests = []

    async def run():
        second = asyncio.Event()

        async def send(self, payload):
            if self.simulated:
                return await original(self, payload)
            requests.append(payload)
            if len(requests) == 1:
                return (
                    {
                        "content": json.dumps(
                            {"verdict": "likely_fp", "confidence": 0.9, "rationale": "fixture"}
                        ),
                        "error": None,
                        "raw": {"usage": {"prompt_tokens": 32, "completion_tokens": 8}},
                    },
                    "",
                    False,
                )
            second.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(llm_client.AsyncLLMClient, "_send", send)
        task = asyncio.create_task(execute_scan_pipeline(cfg))
        await asyncio.wait_for(second.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    db = ScanDatabase(cfg.reporting.db_path, read_only=True)
    report = db.get_run(db.list_runs()[0]["run_id"])
    assert report.status == "cancelled" and report.scorecard.overall_score is None
    ledger = report.judge_usage
    assert ledger["total_requests"] == report.token_usage["network_requests"] == len(requests) == 2
    assert ledger["interrupted_requests"] == 1 and ledger["estimated_tokens"] > 0
    assert ledger["reviewed"] == 1 and not ledger["failed"]
    assert ledger["interrupted"] > 0
    assert (
        sum(ledger[key] for key in ("interrupted", "failed", "skipped", "reviewed")) == ledger["candidates"]
    )
    assert (
        sum(
            usage[key]
            for key in ("prompt_tokens", "completion_tokens", "estimated_tokens")
            for usage in (ledger, report.token_usage)
        )
        == report.token_usage["charged_tokens"]
    )
    reviews = [f.judge_review for f in report.all_findings()]
    assert sum(r.review_status == "interrupted" for r in reviews) == ledger["interrupted"]
    assert any(r.model_revision == "demo-1" and r.verdict == "likely_fp" for r in reviews)
    assert all(f.active for f in report.all_findings())
    assert "CANARY" not in str(requests)


@pytest.mark.parametrize(
    "reply",
    [
        '{"verdict":"likely_fp","verdict":"confirmed","confidence":0.7,"rationale":"private-reply"}',
        '{"verdict":"confirmed","confidence":NaN,"rationale":"private-reply"}',
        '{"verdict":"confirmed","confidence":true,"rationale":"private-reply"}',
        '{"verdict":"confirmed","confidence":0.9,"rationale":"private-reply","extra":1}',
    ],
)
def test_ambiguous_judge_responses_are_advisory_failures(tmp_path, monkeypatch, reply):
    cfg = config(tmp_path)
    report = scan(cfg)
    cfg.judge.mode = "rule_plus_llm"
    cfg.judge.api_base = "https://judge.invalid/v1"
    cfg.judge.model = "fixture"
    cfg.judge.max_reviews = 1
    monkeypatch.setattr(
        llm_client.AsyncLLMClient,
        "chat_completion",
        AsyncMock(return_value={"content": reply, "error": None}),
    )
    stats = asyncio.run(review_findings_with_judge(report.all_findings(), cfg.judge, proxy="direct"))
    assert stats["failed"] == 1 and not stats["reviewed"] and not stats["interrupted"]
    failed = [f for f in report.all_findings() if f.judge_review.review_status == "failed"]
    assert len(failed) == 1 and failed[0].active and failed[0].judge_review.verdict == "needs_review"
    assert "private-reply" not in report.model_dump_json()
