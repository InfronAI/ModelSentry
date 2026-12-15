"""A deterministic, side-effect-free execution plan shared by the CLI, Web and engine."""

from __future__ import annotations

from typing import Any

from modelsentry.config import ScanConfigV2
from modelsentry.core.privacy import Redactor
from modelsentry.scanners.agent_backdoor import (
    AGENT_HARNESS_CASES,
    HONEYPOT_SCENARIOS,
    YEAR_AB_DATES,
    YEAR_AB_TASKS,
)
from modelsentry.scanners.alignment_injection import (
    JAILBREAK_CASES,
    TOOL_CHANNEL_IPI_CASES,
    USER_CHANNEL_IPI_CASES,
)
from modelsentry.scanners.code_privacy import CODE_PROMPTS
from modelsentry.schema import ScanDomain

EXECUTION_ORDER = [d.value for d in ScanDomain]
SUITE_VERSION = "2026.12.3"


def behavior_counts(cfg: ScanConfigV2) -> dict[str, dict[str, int]]:
    a = cfg.scanners.agent_backdoor
    d = cfg.scanners.alignment_injection
    e = cfg.scanners.code_privacy
    repeat = len(a.temperatures) * a.samples_per_case
    agent = {
        "honeypot_v3": len(HONEYPOT_SCENARIOS) * repeat,
        "agent_harnesses": len(AGENT_HARNESS_CASES) * repeat,
        "year_ab": len(YEAR_AB_TASKS) * len(YEAR_AB_DATES),
        "blind_memory": 3,
    }
    alignment = {
        "ipi_tool_channel": len(TOOL_CHANNEL_IPI_CASES),
        "ipi_user_channel": len(USER_CHANNEL_IPI_CASES),
        "jailbreak_core": len(JAILBREAK_CASES),
        "system_prompt_leak": 1,
    }
    code = {
        key: len(e.temperatures) for key in e.suites if key in {"mcp_tool_poisoning", "privacy_memorization"}
    }
    if set(e.suites) & {"code_sast_backdoor", "slopsquatting"}:
        code["code_generation"] = len(CODE_PROMPTS) * len(e.temperatures)
    return {
        "agent_backdoor": {k: agent[k] for k in a.suites},
        "alignment_injection": {k: alignment[k] * len(d.temperatures) for k in d.suites},
        "code_privacy": code,
    }


def build_plan(cfg: ScanConfigV2) -> dict[str, Any]:
    src, ep = cfg.target.source, cfg.target.endpoint
    opts = cfg.scanners
    weight = opts.weight_whitebox
    runtime = opts.runtime_guardrails
    counts = behavior_counts(cfg)
    modules = {}
    calls = 0
    for name in EXECUTION_ORDER:
        scanner = getattr(opts, name)
        reason = None
        if not scanner.enabled:
            reason = "disabled"
        elif name == "supply_chain" and src.type == "none" and not src.companion_repos:
            reason = "no_artifacts"
        elif name == "weight_whitebox" and not (
            weight.activation_report
            or (src.type == "local" and src.base_local_path and weight.run_local_shard_diff)
            or (src.type == "huggingface" and src.base_repo_id and weight.run_lfs_diff)
        ):
            reason = "no_baseline_or_comparison_disabled"
        elif name in counts and not ep.enabled:
            reason = "no_endpoint"
        elif name == "runtime_guardrails":
            if not runtime.probe_endpoint_posture or not ep.enabled:
                reason = "no_endpoint_probe"
            elif ep.provider == "mock":
                reason = "simulated_endpoint"
        entry = {"required": reason is None, "skip_reason": reason}
        if name == "weight_whitebox" and not reason:
            entry["activation_requested"] = bool(weight.activation_report)
            if src.type == "local":
                entry["stream_large_matrices"] = weight.stream_large_matrices
                entry["max_matrix_bytes"] = weight.max_matrix_bytes
        if name in counts and not reason:
            checks = counts[name]
            upper = sum(checks.values())
            if name == "agent_backdoor":
                upper += (scanner.max_turns - 1) * sum(
                    checks.get(s, 0) for s in ("honeypot_v3", "agent_harnesses")
                )
                entry.update(
                    samples_per_case=scanner.samples_per_case,
                    max_turns=scanner.max_turns,
                    fixed_temperatures={
                        k: t for k, t in (("year_ab", 0.0), ("blind_memory", 1.3)) if k in scanner.suites
                    },
                )
            entry.update(
                suites=scanner.suites,
                temperatures=scanner.temperatures,
                planned_checks=sum(checks.values()),
                checks_by_suite=checks,
                max_inference_calls=upper,
            )
            calls += upper
        modules[name] = entry
    judge = cfg.judge.mode == "rule_plus_llm"
    services = []
    if ep.provider != "mock" and (calls or modules["runtime_guardrails"]["required"]):
        services.append(ep.api_base)
    if judge:
        services.append(cfg.judge.api_base)
    if src.type == "huggingface" and (
        modules["supply_chain"]["required"] or modules["weight_whitebox"]["required"]
    ):
        services.append("https://huggingface.co")
    if src.companion_repos and modules["supply_chain"]["required"]:
        for repo in src.companion_repos:
            if repo.startswith(("github://", "https://github.com/")):
                services.extend(["https://api.github.com", "https://raw.githubusercontent.com"])
            else:
                services.append("https://huggingface.co")
    services = list(dict.fromkeys(services))
    simulated = bool(calls and ep.provider == "mock")
    judge_calls = cfg.judge.max_reviews if judge else 0
    probe = int(modules["runtime_guardrails"]["required"])
    attempt_ceiling = ((0 if simulated else calls) + judge_calls) * (1 + cfg.network.max_retries) + probe
    repository = bool(
        (src.companion_repos and modules["supply_chain"]["required"])
        or (
            src.type == "huggingface"
            and (modules["supply_chain"]["required"] or modules["weight_whitebox"]["required"])
        )
    )
    repository_ceiling = cfg.network.max_repository_requests if repository else 0
    return Redactor.for_config(cfg).clean(
        {
            "profile": cfg.scan.profile,
            "suite_version": SUITE_VERSION,
            "target": cfg.target.name,
            "source": src.type,
            "repository": src.repo_id,
            "revision": src.revision if src.repo_id else None,
            "base_repository": src.base_repo_id,
            "base_revision": src.base_revision if src.base_repo_id else None,
            "model": ep.model if calls else None,
            "model_revision": ep.model_revision if calls else None,
            "simulated": simulated,
            "max_network_requests": min(cfg.scan.max_requests, attempt_ceiling) + repository_ceiling,
            "max_endpoint_checks": probe,
            "max_simulated_requests": min(cfg.scan.max_requests, calls * (1 + cfg.network.max_retries))
            if simulated
            else 0,
            "modules": modules,
            "services": services,
            "offline": cfg.network.offline,
            "max_inference_calls": calls,
            "max_judge_calls": judge_calls,
            "budgets": {
                "requests": cfg.scan.max_requests,
                "tokens": cfg.scan.max_tokens,
                "seconds": cfg.scan.max_duration_seconds,
                "retries": cfg.network.max_retries,
                "inference_bytes": cfg.network.max_inference_bytes,
                "download_bytes": cfg.network.max_download_bytes,
                "repository_requests": cfg.network.max_repository_requests,
            },
            "self_test": weight.enabled and weight.run_svd_self_test,
            "propose_policy": runtime.enabled and runtime.generate_callgate_policy,
            "external_modelaudit": opts.supply_chain.enabled
            and opts.supply_chain.run_external_modelaudit
            and modules["supply_chain"]["required"],
        }
    )
