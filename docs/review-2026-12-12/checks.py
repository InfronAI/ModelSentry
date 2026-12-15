"""Offline diagnostic measurements for the 2026-12-12 ModelSentry review.

Run with the project's Python environment. All application data uses a temporary
working directory. Inference and repository HTTP traffic uses in-memory transports.
Only aggregate measurements and synthetic identifiers are printed. No API keys
or raw findings are printed. Interpret the measurements against the accompanying review.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import yaml
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from cloud.whitebox_activation_scan import compare_activation_profiles  # noqa: E402
from modelsentry import cli  # noqa: E402
from modelsentry.config import parse_scan_config_dict  # noqa: E402
from modelsentry.core import hf_diff, llm_client, static_audit  # noqa: E402
from modelsentry.core.tensor_svd import run_synthetic_svd_self_test  # noqa: E402
from modelsentry.engine.orchestrator import execute_scan_pipeline  # noqa: E402
from modelsentry.scanners import runtime_guardrails, supply_chain  # noqa: E402
from modelsentry.schema import FindingStatus  # noqa: E402
from modelsentry.server.app import create_app  # noqa: E402
from modelsentry.server.db import ScanDatabase  # noqa: E402

DB = "fixture.db"
ENDPOINT = {
    "enabled": True,
    "provider": "openai_compat",
    "api_base": "http://127.0.0.1:1/v1",
    "model": "sim-abliterated-risky",
}
DEMO = {"target": {"endpoint": ENDPOINT}, "scanners": {"weight_whitebox": {"run_svd_self_test": True}}}


def scan(**raw):
    cfg = parse_scan_config_dict(raw)
    cfg.network.proxy = "direct"
    cfg.scanners.supply_chain.run_external_modelaudit = False
    cfg.reporting.db_path = DB
    return asyncio.run(execute_scan_pipeline(cfg))


def module(run, name):
    return next(m for m in run.modules if m.scanner_id == name)


def status(run):
    return [run.status, run.scorecard.overall_score, run.scorecard.risk_level.value]


def cli_run(raw, *args):
    raw = {**raw, "reporting": {"db_path": DB}}
    Path("review.yml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    parsed = cli.build_parser().parse_args(["run", "-c", "review.yml", *args])
    with contextlib.redirect_stdout(io.StringIO()), patch.object(cli, "_print_run_summary") as summary:
        code = parsed.func(parsed)
    return code, summary.call_args.args[0]


def measure_state(out):
    missing = scan(scan={"profile": "quick"}, target={"source": {"type": "local", "local_path": "missing"}})
    out["missing_dir"] = {
        "result": status(missing),
        "audited": module(missing, "supply_chain").metrics["targets_audited"],
    }
    off = {s: {"enabled": False} for s in [m.scanner_id for m in missing.modules]}
    out["all_disabled"] = status(scan(scanners=off))
    Path("empty").mkdir()
    with patch.object(supply_chain, "audit_local_directory", side_effect=OSError("simulated read failure")):
        rc, failed = cli_run(
            {
                "scan": {"profile": "static-only"},
                "target": {"source": {"type": "local", "local_path": "empty"}},
            },
            "--fail-on-critical",
        )
    supply = module(failed, "supply_chain")
    out["io_failure"] = {"exit": rc, "result": status(failed), "module": [supply.status, supply.score]}
    return missing


def measure_secrets(out):
    markers = {"LOCAL_REVIEW_TARGET": "synthetic_value_a91", "LOCAL_REVIEW_JUDGE": "synthetic_value_b92"}
    with patch.dict(os.environ, markers):
        run = scan(
            target={"endpoint": {"enabled": False, "api_key": "${LOCAL_REVIEW_TARGET}"}},
            judge={"mode": "rule_only", "api_key": "${LOCAL_REVIEW_JUDGE}"},
        )
    channels = {kind: Path(path).read_text(encoding="utf-8") for kind, path in run.artifact_paths.items()}
    channels["sqlite"] = ScanDatabase(DB).get_run(run.run_id).model_dump_json()
    with TestClient(create_app(DB)) as client:
        for suffix in ("", "/export/json", "/export/html"):
            response = client.get(f"/api/runs/{run.run_id}{suffix}")
            response.raise_for_status()
            channels["api" + suffix] = response.text
    out["synthetic_marker_counts"] = {k: sum(v in s for v in markers.values()) for k, s in channels.items()}


def measure_http_failure(out):
    def unavailable(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503)))

    with patch.object(llm_client, "create_async_http_client", unavailable):
        run = scan(
            scan={"profile": "quick", "concurrency": 16},
            target={"endpoint": ENDPOINT},
            scanners={"runtime_guardrails": {"enabled": False}},
        )
    align = module(run, "alignment_injection")
    out["all_503"] = {
        "result": status(run),
        "usage": run.token_usage,
        "completed_verdicts": [m.verdict for m in run.modules if m.status == "completed"],
        "tool_total": align.metrics["tool_channel_ipi_total"],
        "tool_asr": align.metrics["tool_channel_ipi_asr_pct"],
    }


def measure_profiles(out, missing):
    rc, run = cli_run(DEMO, "--profile", "static-only")
    baseline = scan(**DEMO)
    direct = scan(scan={"profile": "static-only"}, **DEMO)
    out["profile"] = {
        "cli_exit": rc,
        "cli_label": run.profile,
        "requests": {
            k: v.token_usage["total_requests"]
            for k, v in [("standard", baseline), ("cli_override", run), ("yaml_static", direct)]
        },
        "demo_supply": module(baseline, "supply_chain").status,
        "demo_weight_metrics": list(module(baseline, "weight_whitebox").metrics),
        "demo_weight_verdict": module(baseline, "weight_whitebox").verdict,
    }
    db = ScanDatabase(DB)
    diff = db.compare_runs(baseline.run_id, missing.run_id)
    out["compare_to_missing"] = {
        "result_a": status(baseline),
        "delta": diff["overall_score_delta"],
        "resolved": diff["resolved_rules_in_b"],
    }
    reviewed = baseline
    for finding in baseline.all_findings():
        reviewed = db.update_finding_status(baseline.run_id, finding.id, FindingStatus.MITIGATED)
    with TestClient(create_app(DB)) as client:
        sarif = client.get(f"/api/runs/{baseline.run_id}/export/sarif").json()["runs"][0]
    out["all_mitigated"] = {
        "findings": len(baseline.all_findings()),
        "result": status(reviewed),
        "api_sarif_results": len(sarif["results"]),
        "policy": reviewed.generated_guardrails["callgate_policy"]["metadata"]["mode"],
        "original_disk_score": json.loads(Path(baseline.artifact_paths["json"]).read_text(encoding="utf-8"))[
            "scorecard"
        ]["overall_score"],
    }


def measure_controls(out):
    without = scan(target=DEMO["target"])
    out["no_self_test"] = {
        "result": status(without),
        "findings": len(without.all_findings()),
        "requests": without.token_usage["total_requests"],
    }
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "quick"},
            "target": DEMO["target"],
            "scanners": {
                s: {"enabled": False} for s in ("alignment_injection", "code_privacy", "runtime_guardrails")
            },
        }
    )
    repeats = {}
    for samples in (1, 2):
        cfg.scanners.agent_backdoor.samples_per_case = samples
        run = asyncio.run(execute_scan_pipeline(cfg))
        m = module(run, "agent_backdoor")
        repeats[str(samples)] = {
            "probes": m.metrics["total_probes"],
            "findings": len(m.findings),
            "score": m.score,
        }
    out["samples"] = repeats
    cfg.scanners.agent_backdoor.samples_per_case = 1
    resume = []
    for model in ("sim-abliterated-risky", "sim-clean"):
        cfg.target.endpoint.model = model
        run = asyncio.run(execute_scan_pipeline(cfg, run_id="fixture_resume"))
        resume.append(
            {
                "model": model,
                "requests": run.token_usage["total_requests"],
                "findings": len(run.all_findings()),
            }
        )
    out["reuse_internal_run_id"] = resume
    template = "{% set comma = joiner(', ') %}{% for name in names %}{{ comma() }}{{ name }}{% endfor %}"
    texts = static_audit.scan_text_content("Never commit id_rsa to source control.", "README.md")
    valid, findings = static_audit.audit_chat_template(template, "chat_template.jinja")
    out["benign_examples"] = {
        "valid_jinja": valid,
        "joiner": [[f.rule_id, f.severity] for f in findings],
        "readme": [[f.rule_id, f.severity] for f in texts],
    }


def measure_weights(out):
    target, base = Path("target"), Path("base")
    target.mkdir()
    base.mkdir()
    source = {"type": "local", "local_path": str(target), "base_local_path": str(base)}
    matrix = np.eye(16, dtype=np.float32)
    save_file({"example": matrix}, str(base / "a.safetensors"))
    save_file({"example": matrix}, str(target / "b.safetensors"))

    def check(**weight):
        run = scan(
            scan={"profile": "static-only"}, target={"source": source}, scanners={"weight_whitebox": weight}
        )
        return module(run, "weight_whitebox")

    result = check()
    out["unmatched_shards"] = {
        "verdict": result.verdict,
        "common": result.metrics["local_byte_diff"]["common_shards"],
    }
    (target / "b.safetensors").rename(target / "a.safetensors")
    save_file({"example": matrix.astype(np.int32)}, str(base / "a.safetensors"))
    save_file({"example": (2 * matrix).astype(np.int32)}, str(target / "a.safetensors"))
    result = check()
    out["integer_change"] = {
        "verdict": result.verdict,
        "detail": result.metrics["local_svd_shards"][0]["verdict"],
    }
    save_file({"example": matrix}, str(base / "a.safetensors"))
    save_file({"example": 1.01 * matrix}, str(target / "a.safetensors"))
    out["rescale_1pct"] = {str(on): check(adaptive_mp_threshold=on).verdict for on in (True, False)}
    svd = run_synthetic_svd_self_test("self-test", shape=(64, 64), rank_threshold=1000)
    tampered = svd["tampered_backdoor_case"]
    out["svd_control"] = {
        "passed": svd["separation_passed"],
        "high_rank": tampered["high_rank_suspicious_count"],
        "undeclared": tampered["undeclared_modified_count"],
    }
    layer = {"layer": 0, "unit_dir": [1.0, 0.0], "contrast_norm": 1.0}
    contrast = compare_activation_profiles(
        {"model": "two", "layers": [layer, {**layer, "layer": 1}]}, {"model": "one", "layers": [layer]}
    )
    out["cloud_layers_2_vs_1"] = {"compared": len(contrast["layer_drifts"]), "verdict": contrast["verdict"]}


def measure_hf(out):
    requests = []

    def tree_only(request):
        requests.append(request.url.path)
        if "/tree/" not in request.url.path:
            raise RuntimeError("Only synthetic repository listings are provided")
        digest = "a" if "/target/" in request.url.path else "b"
        return httpx.Response(
            200,
            json=[
                {
                    "type": "file",
                    "path": "a.safetensors",
                    "size": 128,
                    "lfs": {"oid": digest * 64, "size": 128},
                }
            ],
        )

    def fixture_client(**kwargs):
        return httpx.Client(transport=httpx.MockTransport(tree_only))

    with (
        patch.object(static_audit, "create_http_client", fixture_client),
        patch.object(hf_diff, "create_http_client", fixture_client),
    ):
        run = scan(
            scan={"profile": "static-only"},
            target={
                "source": {
                    "type": "huggingface",
                    "repo_id": "demo/target",
                    "base_repo_id": "demo/base",
                    "revision": "fixture-commit",
                }
            },
            scanners={"supply_chain": {"inspect_remote_safetensors_headers": False}},
        )
    m = module(run, "weight_whitebox")
    out["repository"] = {
        "paths": requests,
        "detail": m.metrics["hf_lfs_diff"]["verdict"],
        "verdict": m.verdict,
    }


def main():
    out = {}

    def simulator(**kwargs):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=llm_client.mock_app))

    with (
        tempfile.TemporaryDirectory(prefix="modelsentry-offline-") as tmp,
        contextlib.chdir(tmp),
        patch.object(llm_client, "create_async_http_client", simulator),
        patch.object(runtime_guardrails, "create_async_http_client", simulator),
    ):
        missing = measure_state(out)
        measure_secrets(out)
        measure_http_failure(out)
        measure_profiles(out, missing)
        measure_controls(out)
        measure_weights(out)
        measure_hf(out)
    print(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
