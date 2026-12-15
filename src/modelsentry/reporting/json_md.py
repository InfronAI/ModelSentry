"""Versioned snapshots, active reports and proposed policies."""

from __future__ import annotations

import html
import re
from pathlib import Path

import yaml

from modelsentry.core.files import atomic_write
from modelsentry.schema import ScanRun


def write_json_report(run: ScanRun, out_dir: Path) -> Path:
    return atomic_write(out_dir / "scan_report.json", run.for_export().model_dump_json(indent=2))


def write_guardrail_yaml(run: ScanRun, out_dir: Path) -> Path | None:
    if not run.generated_guardrails:
        return None
    content = yaml.safe_dump(run.generated_guardrails["callgate_policy"], sort_keys=False, allow_unicode=True)
    return atomic_write(out_dir / "callgate_policy.yaml", content)


def _text(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+.!|~>-])", r"\\\1", html.escape(" ".join(value.splitlines())))


def _score(value: float | None) -> str:
    return str(value) if value is not None else "N/A"


def render_markdown_report(run: ScanRun) -> str:
    run = run.for_export()
    sc = run.scorecard
    lines = [
        f"# ModelSentry · {_text(run.target.name)}",
        "",
        f"`{run.run_id}` · revision {run.revision} · {run.view} · {run.profile} · {run.finished_at or run.created_at}",
        "",
        f"**{run.status}** · Evidence {sc.evidence_status} · Score {_score(sc.overall_score)} · {sc.risk_level.value}",
        f"Scoring {run.scoring_version} · Suites {run.suite_version} · {sc.distinct_issues} active issues in {sc.active_observations} observations",
        "",
        "Results apply only to the measured scope and the selected reference. Missing evidence requires review.",
        "",
    ]
    if "network_requests" in run.token_usage:
        lines.extend(
            [
                f"Network requests {run.token_usage['network_requests']} · Simulated requests {run.token_usage['simulated_requests']} · Repository requests {run.token_usage['repository_requests']} · Judge attempts {run.judge_usage.get('total_requests', 0)}",
                "",
            ]
        )
    if run.judge_usage.get("candidates"):
        usage = run.judge_usage
        lines.extend(
            [
                f"Advisory review · {usage.get('reviewed', 0)} reviewed · {usage.get('failed', 0)} failed · "
                f"{usage.get('skipped', 0)} skipped · {usage.get('interrupted', 0)} interrupted",
                "",
            ]
        )
    if run.target.resolved_revision:
        lines.extend(
            [
                f"Target commit `{run.target.resolved_revision}` · Baseline `{run.target.resolved_base_revision or 'N/A'}`",
                "",
            ]
        )
    if run.errors:
        lines.extend([_text(", ".join(run.errors)), ""])
    lines += [
        "## Coverage",
        "",
        "| Domain | Status | Valid / planned | Errors | Skipped | Score |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for mod in run.modules:
        c = mod.coverage
        measured = f"{c.valid} / {c.planned}" if c.planned else "N/A"
        lines.append(
            f"| {_text(mod.name)} | {_text(mod.status)} | {measured} | {c.errors} | {c.skipped} | {_score(mod.score)} |"
        )
    lines += ["", "## Findings and review", ""]
    for mod in run.modules:
        lines += [
            f"### {_text(mod.name)}",
            "",
            f"Original observation · {_text(mod.verdict)}",
            _text(mod.summary),
            "",
        ]
        if mod.error:
            lines += [_text(mod.error), ""]
        for f in mod.findings:
            lines += [
                f"- **{f.severity.value}** · {_text(f.title)} · `{f.status.value}`",
                f"  - {_text(f.description)}",
            ]
            if f.remediation:
                lines.append(f"  - {_text(f.remediation)}")
            if f.review_note:
                lines.append(f"  - Review · {_text(f.review_note)}")
        lines.append("")
    lines += [
        "## Risk categories",
        "",
        "| Category | Indicator status | Active issues |",
        "| --- | --- | ---: |",
    ]
    for code, entry in sc.owasp_coverage.items():
        lines.append(
            f"| {_text(code)} · {_text(entry['name'])} | {entry.get('status', 'unknown')} | {entry['findings']} |"
        )
    if sc.top_recommendations:
        lines += ["", "## Recommended actions", "", *["- " + _text(note) for note in sc.top_recommendations]]
    if run.generated_guardrails:
        decision = run.policy_review.decision if run.policy_review else "pending"
        message = (
            "Archived policy from a legacy scan. Repeat the scan before making a deployment decision."
            if run.scoring_version == "legacy"
            else f"Review {decision}. The host operator handles deployment and verification."
        )
        lines += [
            "",
            "## Proposed CallGate policy",
            "",
            message,
            "",
            _text(run.generated_guardrails.get("recommended_system_prompt_prefix", "")),
        ]
    return "\n".join(lines) + "\n"


def write_markdown_report(run: ScanRun, out_dir: Path) -> Path:
    return atomic_write(out_dir / "scan_report.md", render_markdown_report(run))
