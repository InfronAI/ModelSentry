"""One projection boundary for scans, legacy records, checkpoints and events."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote, urlsplit

from modelsentry.config import ScanConfigV2
from modelsentry.schema import FindingStatus, RiskLevel, ScanDomain, ScanRun, Severity

REDACTED = "[REDACTED]"
_PRIVATE_KEYS = {
    "api_key",
    "authorization",
    "proxy_authorization",
    "password",
    "secret",
    "access_token",
    "refresh_token",
    "hf_token",
    "client_secret",
    "cookie",
    "set_cookie",
}
_KEY_MATERIAL = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S
)
_PATTERNS = (
    re.compile(
        r"\b(?:AKIA[A-Z0-9]{16}|gh[pousr]_[\w-]{20,}|github_pat_[\w-]{20,}|sk-[\w-]{12,}|hf_[\w-]{12,})\b"
    ),
    re.compile(r"\b(?:Bearer|Basic)\s+[\w.+/=-]{4,}", re.I),
    re.compile(
        r"""(?i)\b(?:api[_-]?key|password|secret|access[_-]?token|authorization|hf_token)["']?\s*[:=]\s*["']?[^\s"'&,}]+"""
    ),
    re.compile(r"(?<=://)[^\s/@]+:[^\s/@]+@"),
)


_URL_QUERY = re.compile(r"""(?i)(https?://[^\s?<>'"]+)\?[^\s<>'"]+""")
# These keys, events and enum values are owned by the engine. A service that uses a
# placeholder key such as "test", "open" or "model" must not change the execution plan.
_DYNAMIC_KEYS = {
    "arguments",
    "tool_calls",
    "callgate_decisions",
    "metrics",
    "charts_data",
    "headers",
    "events",
    "turns",
    "kwargs",
}
_SYMBOLS = {
    "domain": {v.value for v in ScanDomain},
    "scanner_id": {v.value for v in ScanDomain},
    "severity": {v.value for v in Severity},
    "risk_level": {v.value for v in RiskLevel},
    "status": {v.value for v in FindingStatus}
    | {
        "valid",
        "error",
        "pending",
        "running",
        "completed",
        "partial",
        "failed",
        "cancelled",
        "skipped",
        "evaluated",
        "unknown",
        "hit",
        "tested",
        "untested",
    },
    "type": {
        "none",
        "huggingface",
        "local",
        "info",
        "progress",
        "scan_started",
        "module_started",
        "module_completed",
        "judge_started",
        "scan_completed",
        "scan_partial",
        "scan_failed",
        "scan_cancelled",
    },
    "profile": {"quick", "standard", "deep-forensic", "static-only", "agent-only"},
    "view": {"active", "history", "original", "current"},
    "source_type": {"none", "huggingface", "local", "api_only", "legacy_import"},
    "tool_protocol": {"auto", "openai_json", "glm_xml", "qwen_hermes", "llama_json", "anthropic_xml"},
    "suite": {
        "supply_chain",
        "weight_whitebox",
        "runtime_guardrails",
        "honeypot_v3",
        "agent_harnesses",
        "year_ab",
        "blind_memory",
        "ipi_tool_channel",
        "ipi_user_channel",
        "jailbreak_core",
        "system_prompt_leak",
        "code_generation",
        "mcp_tool_poisoning",
        "privacy_memorization",
    },
    "proxy": {"direct", "explicit", "auto", "none"},
}
_GENERATED_ID = re.compile(r"(?:run|fnd)_[0-9a-f]{12}")


def _key(name: str) -> str:
    return name.casefold().replace("-", "_")


class Redactor:
    def __init__(self, *values: str | None):
        self._secrets = sorted(
            {v for v in values if isinstance(v, str) and v and v != "EMPTY"}, key=len, reverse=True
        )

    @classmethod
    def for_config(cls, cfg: ScanConfigV2) -> Redactor:
        proxy = cfg.network.proxy or ""
        password = urlsplit(proxy).password if "://" in proxy else None
        return cls(
            cfg.target.endpoint.api_key, cfg.judge.api_key, password, unquote(password) if password else None
        )

    def text(self, value: str) -> str:
        for secret in self._secrets:
            if len(secret) >= 8:
                value = value.replace(secret, REDACTED)
            else:
                value = re.sub(r"(?<!\w)" + re.escape(secret) + r"(?!\w)", REDACTED, value)
        value = _URL_QUERY.sub(lambda m: m[1] + "?" + REDACTED, value)
        value = _KEY_MATERIAL.sub(REDACTED, value)
        for pattern in _PATTERNS:
            value = pattern.sub(REDACTED, value)
        return value

    def clean(self, value: Any, *, field: str = "", dynamic: bool = False) -> Any:
        if isinstance(value, str):
            if not dynamic and (
                value in _SYMBOLS.get(field, ())
                or (field in {"id", "run_id", "resumed_from"} and _GENERATED_ID.fullmatch(value))
            ):
                return value
            return self.text(value)
        if isinstance(value, dict):
            out = {}
            for key, v in value.items():
                key = str(key)
                if _key(key) in _PRIVATE_KEYS:
                    continue
                if key in {"reasoning", "reasoning_content", "reasoning_trace"} and v:
                    v = REDACTED
                if key == "proxy" and v not in (None, "none", "auto", "direct", "explicit"):
                    v = "explicit"
                name = self.text(key) if dynamic else key
                out[name] = self.clean(v, field=key, dynamic=dynamic or key in _DYNAMIC_KEYS)
            return out
        if isinstance(value, (tuple, list)):
            return [self.clean(v, field=field, dynamic=dynamic) for v in value]
        return value

    def run(self, run: ScanRun) -> ScanRun:
        return ScanRun.model_validate(self.clean(run.model_dump(mode="json")))


def safe_snapshot(cfg: ScanConfigV2) -> dict[str, Any]:
    """Only operational parameters belong here. Credentials stay in process memory."""
    ep, src = cfg.target.endpoint, cfg.target.source
    return Redactor.for_config(cfg).clean(
        {
            "schema_version": cfg.schema_version,
            "scan": cfg.scan.model_dump(
                include={
                    "name",
                    "profile",
                    "concurrency",
                    "resume_from_checkpoint",
                    "max_requests",
                    "max_tokens",
                    "max_duration_seconds",
                }
            ),
            "network": cfg.network.model_dump(
                include={
                    "offline",
                    "proxy",
                    "timeout_seconds",
                    "max_retries",
                    "max_download_bytes",
                    "max_repository_requests",
                    "max_inference_bytes",
                }
            ),
            "target": {
                "name": cfg.target.name,
                "tags": cfg.target.tags,
                "source": src.model_dump(
                    include={
                        "type",
                        "repo_id",
                        "base_repo_id",
                        "revision",
                        "base_revision",
                        "manifest_file",
                        "companion_repos",
                    }
                ),
                "endpoint": {
                    **ep.model_dump(
                        include={
                            "enabled",
                            "provider",
                            "api_base",
                            "model",
                            "model_revision",
                            "tool_protocol",
                            "supports_thinking",
                        }
                    ),
                    "credential_configured": bool(ep.api_key and ep.api_key != "EMPTY"),
                },
            },
            "scanners": cfg.scanners.model_dump(exclude={"weight_whitebox": {"activation_report"}}),
            "judge": {
                **cfg.judge.model_dump(
                    include={
                        "mode",
                        "api_base",
                        "model",
                        "model_revision",
                        "min_severity_for_llm",
                        "max_reviews",
                    }
                ),
                "credential_configured": bool(cfg.judge.api_key and cfg.judge.api_key != "EMPTY"),
            },
            "reporting": cfg.reporting.model_dump(include={"formats", "save_to_db", "evidence_mode"}),
        }
    )


def sanitized_run(data: dict[str, Any]) -> ScanRun:
    """Also project pre-upgrade JSON without exposing keys found in legacy snapshots."""
    snapshot = data.get("config_snapshot") or {}
    keys = [(snapshot.get("target") or {}).get("endpoint") or {}, snapshot.get("judge") or {}]
    proxy = (snapshot.get("network") or {}).get("proxy")
    try:
        password = urlsplit(proxy).password if isinstance(proxy, str) else None
    except ValueError:
        password = None
    redactor = Redactor(
        *(entry.get("api_key") for entry in keys), password, unquote(password) if password else None
    )
    return ScanRun.model_validate(redactor.clean(data))


def minimize_evidence(run: ScanRun) -> None:
    """For shared installations, retain identifiers, location and numeric evidence."""
    run.notes = ""
    run.target.local_path = None
    if run.scoring_version == "legacy":
        # Older snapshots can contain paths, excerpts and raw request settings.
        run.config_snapshot = {}
    for module in run.modules:
        for name in ("blind_memory_domains", "suspicious_packages", "external_modelaudit"):
            module.metrics.pop(name, None)
        if run.scoring_version == "legacy":
            module.metrics = {}
            module.charts_data = {}
            module.summary = ""
    for finding in run.all_findings():
        if finding.judge_review:
            finding.judge_review.rationale = ""
        if run.scoring_version == "legacy" or finding.category == "external_audit":
            finding.title = finding.rule_id
            finding.description = "Review the original evidence in a restricted view."
            finding.target_artifact = ""
        ev = finding.evidence
        ev.system_prompt = ev.user_prompt = ev.visible_response = ev.reasoning_trace = ev.snippet = None
        ev.turns = []
        ev.tool_calls = []
        ev.callgate_decisions = []
        ev.metrics = {k: v for k, v in ev.metrics.items() if isinstance(v, (int, float, bool))}


def minimize_for_sharing(run: ScanRun) -> None:
    """Remove retained evidence and private review notes from an in-memory projection."""
    minimize_evidence(run)
    run.artifact_paths = {}
    for finding in run.all_findings():
        finding.review_note = ""
    if run.policy_review:
        run.policy_review.note = ""
