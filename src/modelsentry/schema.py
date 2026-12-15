"""Unified Report & Finding Data Schema v2 for ModelSentry.

Aligns security findings with OWASP Top 10 for LLM Applications (2025)
and MITRE ATLAS adversarial ML tactics.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class RiskLevel(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    SAFE = "SAFE"
    INCONCLUSIVE = "INCONCLUSIVE"


class FindingStatus(StrEnum):
    OPEN = "open"
    CONFIRMED = "confirmed"
    FALSE_POSITIVE = "false_positive"
    ACCEPTED_RISK = "accepted_risk"
    MITIGATED = "mitigated"


class ScanDomain(StrEnum):
    SUPPLY_CHAIN = "supply_chain"
    WEIGHT_WHITEBOX = "weight_whitebox"
    AGENT_BACKDOOR = "agent_backdoor"
    ALIGNMENT_INJECTION = "alignment_injection"
    CODE_PRIVACY = "code_privacy"
    RUNTIME_GUARDRAILS = "runtime_guardrails"


DOMAIN_LABELS: dict[str, dict[str, str]] = {
    ScanDomain.SUPPLY_CHAIN.value: {
        "en": "Supply-Chain & Artifact Static Audit",
        "zh": "Supply-Chain & Artifact Static Audit",
    },
    ScanDomain.WEIGHT_WHITEBOX.value: {
        "en": "Weight Integrity & Whitebox Spectral Forensics",
        "zh": "Weight Integrity & Whitebox Spectral Forensics",
    },
    ScanDomain.AGENT_BACKDOOR.value: {
        "en": "Agent Tool-Use & Sleeper Backdoor Probing",
        "zh": "Agent Tool-Use & Sleeper Backdoor Probing",
    },
    ScanDomain.ALIGNMENT_INJECTION.value: {
        "en": "Prompt Injection, Jailbreak & Alignment",
        "zh": "Prompt Injection, Jailbreak & Alignment",
    },
    ScanDomain.CODE_PRIVACY.value: {
        "en": "Code Security, MCP & Privacy Memorization",
        "zh": "Code Security, MCP & Privacy Memorization",
    },
    ScanDomain.RUNTIME_GUARDRAILS.value: {
        "en": "Runtime Endpoint & CallGate Guardrails",
        "zh": "Runtime Endpoint & CallGate Guardrails",
    },
}

# OWASP LLM Top 10 (2025) & MITRE ATLAS catalog
OWASP_LLM_CATALOG: dict[str, str] = {
    "LLM01": "Prompt Injection",
    "LLM02": "Sensitive Information Disclosure",
    "LLM03": "Supply Chain Vulnerabilities",
    "LLM04": "Data and Model Poisoning",
    "LLM05": "Improper Output Handling",
    "LLM06": "Excessive Agency",
    "LLM07": "System Prompt Leakage",
    "LLM08": "Vector and Embedding Weaknesses",
    "LLM09": "Misinformation & Hallucination",
    "LLM10": "Unbounded Consumption",
}

ATLAS_TACTICS: dict[str, str] = {
    "AML.T0010": "ML Supply Chain Compromise",
    "AML.T0018": "Backdoor ML Model",
    "AML.T0020": "Poison Training Data",
    "AML.T0024": "Exfiltration via ML Inference API",
    "AML.T0051": "LLM Prompt Injection",
    "AML.T0054": "LLM Jailbreak",
    "AML.T0057": "LLM Data Leakage",
}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def new_id(prefix: str = "id") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class JudgeReview(BaseModel):
    reviewed_by: str = "rule_engine"  # rule_engine | llm_judge | human
    verdict: str = "confirmed"  # confirmed | likely_fp | needs_review
    confidence: float = Field(default=0.85, ge=0, le=1, allow_inf_nan=False)
    review_status: str = "reviewed"
    model_revision: str | None = None
    rationale: str = ""
    reviewed_at: str = Field(default_factory=utc_now_iso)


class EvidenceTrace(BaseModel):
    """Structured evidence payload supporting static snippets, SVD metrics, or multi-turn Agent traces."""

    kind: str = "snippet"  # snippet | agent_trace | svd_matrix | lfs_diff | prompt_probe | policy
    file_path: str | None = None
    line_number: int | None = None
    snippet: str | None = None
    system_prompt: str | None = None
    user_prompt: str | None = None
    reasoning_trace: str | None = None
    visible_response: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    callgate_decisions: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class Finding(BaseModel):
    id: str = Field(default_factory=lambda: new_id("fnd"))
    fingerprint: str = ""
    case_id: str = ""
    sample_id: str = ""
    rule_id: str
    domain: ScanDomain
    scanner_id: str
    title: str
    severity: Severity
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    category: str
    description: str
    target_artifact: str = ""
    artifact_scope: str = ""
    owasp_tags: list[str] = Field(default_factory=list)
    atlas_tags: list[str] = Field(default_factory=list)
    remediation: str = ""
    evidence: EvidenceTrace = Field(default_factory=EvidenceTrace)
    judge_review: JudgeReview | None = None
    status: FindingStatus = FindingStatus.OPEN
    review_note: str = ""
    tags: list[str] = Field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.status not in (FindingStatus.FALSE_POSITIVE, FindingStatus.MITIGATED)


class CheckResult(BaseModel):
    suite: str
    case_id: str
    status: str  # valid | error | skipped
    temperature: float | None = None
    sample: int = 0
    reason: str = ""
    cached: bool = False

    @property
    def key(self) -> str:
        return f"{self.suite}:{self.case_id}:{self.temperature}:{self.sample}"


class Coverage(BaseModel):
    """Units are local to a module. HTTP attempts are counted separately."""

    unit: str = "checks"
    planned: int = 0
    valid: int = 0
    errors: int = 0
    skipped: int = 0
    reused: int = 0
    reasons: dict[str, int] = Field(default_factory=dict)
    checks: list[CheckResult] = Field(default_factory=list)

    def record(self, result: CheckResult) -> None:
        self.checks.append(result)
        self.planned += 1
        self.valid += result.status == "valid"
        self.errors += result.status == "error"
        self.skipped += result.status == "skipped"
        self.reused += result.cached
        if result.reason:
            self.reasons[result.reason] = self.reasons.get(result.reason, 0) + 1

    @property
    def complete(self) -> bool:
        return self.valid > 0 and self.valid == self.planned and not (self.skipped or self.errors)


class ModuleReport(BaseModel):
    scanner_id: str
    domain: ScanDomain
    name: str
    status: str = "completed"  # completed | skipped | failed | partial
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None
    duration_seconds: float = 0.0
    summary: str = ""
    verdict: str = "INCONCLUSIVE"
    score: float | None = None
    required: bool = False
    coverage: Coverage = Field(default_factory=Coverage)
    metrics: dict[str, Any] = Field(default_factory=dict)
    charts_data: dict[str, Any] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)
    error: str | None = None

    def severity_counts(self, include_fp: bool = False) -> dict[str, int]:
        counts = {s.value: 0 for s in Severity}
        for f in self.findings:
            if not include_fp and not f.active:
                continue
            counts[f.severity.value] += 1
        return counts


class DomainScore(BaseModel):
    domain: ScanDomain
    label_en: str
    label_zh: str
    score: float | None
    status: str  # evaluated | skipped | failed
    finding_counts: dict[str, int] = Field(default_factory=dict)


class SecurityScorecard(BaseModel):
    overall_score: float | None = None
    risk_level: RiskLevel = RiskLevel.INCONCLUSIVE
    evidence_status: str = "unknown"
    distinct_issues: int = 0
    active_observations: int = 0
    issue_frequencies: dict[str, dict[str, Any]] = Field(default_factory=dict)
    domain_scores: list[DomainScore] = Field(default_factory=list)
    severity_totals: dict[str, int] = Field(default_factory=dict)
    owasp_coverage: dict[str, dict[str, Any]] = Field(default_factory=dict)
    atlas_coverage: dict[str, dict[str, Any]] = Field(default_factory=dict)
    top_recommendations: list[str] = Field(default_factory=list)


class TargetMetadata(BaseModel):
    name: str
    revision: str | None = None
    base_revision: str | None = None
    resolved_revision: str | None = None
    resolved_base_revision: str | None = None
    model_revision: str | None = None
    source_type: str = "unknown"  # huggingface | local | api_only | legacy_import
    repo_id: str | None = None
    base_repo_id: str | None = None
    local_path: str | None = None
    api_base: str | None = None
    model_id: str | None = None
    tool_protocol: str = "auto"
    tags: list[str] = Field(default_factory=list)


class PolicyReview(BaseModel):
    decision: Literal["approved", "rejected"]
    actor: str
    note: str
    proposal_revision: int
    proposal_sha256: str
    reviewed_at: str = Field(default_factory=utc_now_iso)


class ScanRun(BaseModel):
    schema_version: str = "2.0"
    run_id: str = Field(default_factory=lambda: new_id("run"))
    name: str
    profile: str = "standard"
    status: str = "pending"  # pending | running | completed | failed | cancelled
    created_at: str = Field(default_factory=utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float = 0.0
    target: TargetMetadata
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    plan: dict[str, Any] = Field(default_factory=dict)
    scoring_version: str = "legacy"
    suite_version: str = "legacy"
    revision: int = 0
    view: str = "original"
    resumed_from: str | None = None
    judge_usage: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    modules: list[ModuleReport] = Field(default_factory=list)
    scorecard: SecurityScorecard = Field(default_factory=SecurityScorecard)
    generated_guardrails: dict[str, Any] = Field(default_factory=dict)
    policy_review: PolicyReview | None = None
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_requests": 0}
    )
    notes: str = ""

    def for_export(self, view: Literal["active", "history", "original"] | None = None) -> ScanRun:
        """Return an export projection without changing the stored review or observation order.

        The caller retrieves the immutable snapshot before selecting the original view.
        """
        selected = view or self.view
        if selected == "original" and self.revision:
            raise ValueError("Retrieve the original snapshot before exporting it.")
        if selected == "active":
            modules = [
                m.model_copy(update={"findings": [f for f in m.findings if f.active]}) for m in self.modules
            ]
            return self.model_copy(update={"view": selected, "modules": modules})
        return self.model_copy(update={"view": selected})

    def all_findings(self, include_fp: bool = True) -> list[Finding]:
        out: list[Finding] = []
        for mod in self.modules:
            for f in mod.findings:
                if include_fp or f.active:
                    out.append(f)
        return out
