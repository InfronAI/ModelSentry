"""Sample accounting for deterministic evaluation and transport failures."""

from __future__ import annotations

from math import sqrt

from modelsentry.schema import CheckResult, Coverage, ModuleReport


def observe(
    coverage: Coverage,
    suite: str,
    case_id: str,
    temperature: float,
    *,
    sample: int = 0,
    error: str | None = None,
    cached: bool = False,
) -> CheckResult:
    result = CheckResult(
        suite=suite,
        case_id=case_id,
        temperature=temperature,
        sample=sample,
        status="skipped" if error == "interrupted" else "error" if error else "valid",
        reason=error or "",
        cached=cached,
    )
    coverage.record(result)
    return result


def rate(hits: int, total: int) -> dict:
    """Observed rate and descriptive Wilson interval (95%). No estimate for n=0."""
    result = {"hits": hits, "valid": total, "percent": None, "interval95_pct": None}
    if total:
        p = hits / total
        z = 1.959963984540054
        center = (p + z * z / (2 * total)) / (1 + z * z / total)
        half = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total) / (1 + z * z / total)
        result.update(
            percent=round(100 * p, 1),
            interval95_pct=[round(max(0, center - half) * 100, 1), round(min(1, center + half) * 100, 1)],
        )
    return result


def assessed(report: ModuleReport) -> ModuleReport:
    coverage = report.coverage
    coverage.checks.sort(key=lambda check: check.key)
    report.findings.sort(key=lambda f: (f.sample_id, f.rule_id, f.title))
    if not coverage.complete:
        report.status = "partial" if coverage.valid else "failed"
        report.verdict = "INCOMPLETE_WITH_FINDINGS" if report.findings else "INCONCLUSIVE"
        report.summary = (
            f"Valid samples {coverage.valid}/{coverage.planned}. Errors {coverage.errors}. " + report.summary
        )
        if not coverage.valid:
            report.error = "No valid samples"
    return report
