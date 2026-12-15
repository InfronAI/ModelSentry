"""Compare observations only where measurement scope overlaps."""

from __future__ import annotations

from typing import Any

from modelsentry.engine.scoring import issue_fingerprint
from modelsentry.schema import DOMAIN_LABELS, Finding, ModuleReport, ScanDomain, ScanRun


def _summary(run: ScanRun) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "name": run.name,
        "target_name": run.target.name,
        "status": run.status,
        "overall_score": run.scorecard.overall_score,
        "risk_level": run.scorecard.risk_level.value,
        "severity_totals": run.scorecard.severity_totals,
        "revision": run.revision,
        "profile": run.profile,
        "suite_version": run.suite_version,
        "scoring_version": run.scoring_version,
        "model_revision": run.target.model_revision,
        "artifact_revision": run.target.resolved_revision,
    }


def _scope(run: ScanRun, m: ModuleReport) -> dict[str, Any]:
    settings = run.config_snapshot.get("scanners", {}).get(m.scanner_id, {}).copy()
    for key in ("run_svd_self_test", "activation_report"):
        settings.pop(key, None)
    if m.domain == ScanDomain.WEIGHT_WHITEBOX:
        # This option did not exist in 0.5.0. A missing flag meant dense analysis only.
        settings.setdefault("stream_large_matrices", False)
    for key in ("temperatures", "suites"):
        if key in settings:
            settings[key] = sorted(settings[key])
    scope = {
        "settings": settings,
        "checks": sorted(c.key for c in m.coverage.checks if c.status == "valid"),
        "unit": m.coverage.unit,
        "count": m.coverage.valid,
    }
    if m.domain in (ScanDomain.SUPPLY_CHAIN, ScanDomain.WEIGHT_WHITEBOX):
        scope["source_type"] = run.target.source_type
        scope["baseline"] = run.target.resolved_base_revision or m.metrics.get("baseline_digest")
        activation = m.metrics.get("activation_comparison")
        if m.domain == ScanDomain.WEIGHT_WHITEBOX and isinstance(activation, dict):
            scope["activation"] = {
                k: activation.get(k)
                for k in (
                    "method",
                    "device",
                    "dtype",
                    "runtime",
                    "architecture",
                    "num_layers",
                    "hidden_size",
                    "tokenizer_digest",
                    "prompt_digest",
                    "base_context",
                )
            }
    else:
        scope["simulated"] = run.plan.get("simulated")
        if m.domain == ScanDomain.AGENT_BACKDOOR:
            scope["protocol"] = run.target.tool_protocol
        scope["thinking"] = run.config_snapshot.get("target", {}).get("endpoint", {}).get("supports_thinking")
    return scope


def _grouped(run: ScanRun, *, active: bool = True) -> dict[str, list[Finding]]:
    groups: dict[str, list[Finding]] = {}
    for f in run.all_findings():
        if f.active == active:
            groups.setdefault(issue_fingerprint(f), []).append(f)
    return groups


def _compatible_method(a: ScanRun, b: ScanRun, domain: ScanDomain) -> bool:
    if domain in (ScanDomain.SUPPLY_CHAIN, ScanDomain.WEIGHT_WHITEBOX):
        return a.target.source_type == b.target.source_type
    if a.plan.get("simulated") != b.plan.get("simulated"):
        return False

    def thinking(run):
        return run.config_snapshot.get("target", {}).get("endpoint", {}).get("supports_thinking")

    if thinking(a) != thinking(b):
        return False
    if domain == ScanDomain.AGENT_BACKDOOR:
        if a.target.tool_protocol != b.target.tool_protocol:
            return False

        def settings(run):
            plan = run.plan.get("modules", {}).get(domain.value, {})
            return plan.get("max_turns")

        return settings(a) == settings(b)
    return True


def _matched(
    findings: list[Finding], origin: ScanRun, other: ScanRun, compatible: bool, full_scope: bool
) -> tuple[str, int]:
    """Every positive sample must be covered before reporting non-reproduction."""
    f = findings[0]
    modules = [
        next((m for m in run.modules if m.domain == f.domain and m.required), None) for run in (origin, other)
    ]
    source, target = modules
    if target is None:
        return "untested", 0
    if source is None or not compatible:
        return "insufficient", 0
    ids = {item.sample_id for item in findings}
    if "" in ids:
        if full_scope:
            return "observed_scope", 0
        return "insufficient", 0
    valid = {c.key for c in source.coverage.checks if c.status == "valid"}
    tested = {c.key: c for c in target.coverage.checks}
    if f.domain == ScanDomain.CODE_PRIVACY and any(
        tested[k].suite == "code_generation" for k in ids & tested.keys()
    ):
        suite = "slopsquatting" if f.category == "supply_chain_slopsquatting" else "code_sast_backdoor"
        if suite not in other.plan.get("modules", {}).get(f.scanner_id, {}).get("suites", []):
            return "untested", 0
    matched = {k for k in ids & valid & tested.keys() if tested[k].status == "valid"}
    if ids - matched:
        if (
            matched
            or not tested
            or ids - valid
            or any(tested[k].status != "valid" for k in ids & tested.keys())
        ):
            return "insufficient", len(matched)
        return "untested", 0
    return "observed_scope", len(matched)


def compare(ra: ScanRun, rb: ScanRun) -> dict[str, Any]:
    differences = []
    if ra.suite_version == "legacy" or ra.suite_version != rb.suite_version:
        differences.append("suite_version")
    if ra.scoring_version == "legacy" or ra.scoring_version != rb.scoring_version:
        differences.append("scoring_version")
    compatible = not differences
    if ra.status != "completed" or rb.status != "completed":
        differences.append("incomplete_run")
    if ra.plan.get("simulated") != rb.plan.get("simulated"):
        differences.append("simulation_mode")
    domains = []
    comparable = set()
    for domain in ScanDomain:
        a, b = (next((m for m in r.modules if m.domain == domain and m.required), None) for r in (ra, rb))
        sa, sb = (m.score if m else None for m in (a, b))
        delta = None
        if a or b:
            if compatible and sa is not None and sb is not None and _scope(ra, a) == _scope(rb, b):
                comparable.add(domain)
                delta = round(sb - sa, 1)
            else:
                differences.append(domain.value)
        domains.append(
            {
                "domain": domain.value,
                "label_en": DOMAIN_LABELS[domain.value]["en"],
                "label_zh": DOMAIN_LABELS[domain.value]["zh"],
                "score_a": sa,
                "score_b": sb,
                "delta": delta,
            }
        )
    left, right = _grouped(ra), _grouped(rb)
    closed = _grouped(rb, active=False)
    change = []
    for fp in sorted(left.keys() | right.keys()):
        hits_a, hits_b = left.get(fp, []), right.get(fp, [])
        f = (hits_a or hits_b)[0]
        pair_ok = compatible and _compatible_method(ra, rb, f.domain)
        origin, other = (ra, rb) if hits_a else (rb, ra)
        full = f.domain in comparable
        available, count = _matched(hits_a or hits_b, origin, other, pair_ok, full)
        if hits_a and hits_b:
            shared = {x.sample_id for x in hits_a} & {x.sample_id for x in hits_b}
            if shared:
                available, count = _matched(
                    [x for x in hits_a if x.sample_id in shared], ra, rb, pair_ok, full
                )
                status = "persisting" if available == "observed_scope" else "insufficient"
            elif (
                available == "observed_scope"
                and _matched(hits_b, rb, ra, pair_ok, full)[0] == "observed_scope"
            ):
                status = "different_samples"
            else:
                status = "insufficient"
        elif available == "observed_scope":
            if hits_a and {x.sample_id for x in hits_a} <= {x.sample_id for x in closed.get(fp, [])}:
                status = "reviewed_inactive"
            else:
                status = "not_reproduced" if hits_a else "new"
        else:
            status = available if hits_a else "newly_observed_scope"
        change.append(
            {
                "fingerprint": fp,
                "rule_id": f.rule_id,
                "domain": f.domain.value,
                "case_id": f.case_id,
                "status": status,
                "observations_a": len(hits_a),
                "observations_b": len(hits_b),
                "matched_samples": count,
            }
        )

    def rules(status: str) -> list[str]:
        return sorted({f["rule_id"] for f in change if f["status"] == status})

    overall = None
    if not differences and ra.scorecard.overall_score is not None and rb.scorecard.overall_score is not None:
        overall = round(rb.scorecard.overall_score - ra.scorecard.overall_score, 1)
    return {
        "run_a": _summary(ra),
        "run_b": _summary(rb),
        "overall_score_delta": overall,
        "domain_deltas": domains,
        "comparable": overall is not None,
        "scope_differences": differences,
        "issue_changes": change,
        "resolved_rules_in_b": [],
        "not_reproduced_rules_in_b": rules("not_reproduced"),
        "untested_rules_in_b": rules("untested"),
        "new_rules_in_b": rules("new"),
        "shared_rules": rules("persisting"),
    }
