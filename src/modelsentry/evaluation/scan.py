"""Validate original ModelSentry observations before discarding private fields."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from modelsentry.core.artifacts import strict_json
from modelsentry.engine.scoring import SCORING_VERSION, compute_scorecard, execution_status
from modelsentry.evaluation.methods import LEVELS, SignalEvidence
from modelsentry.evaluation.schema import Signal, digest, encode
from modelsentry.schema import ModuleReport, ScanRun


@dataclass(frozen=True)
class Projection:
    data: bytes
    scope: str | None = None
    identity: str | None = None


@lru_cache(maxsize=1)
def projection_digests() -> dict[str, str]:
    root = files("modelsentry")
    return {
        p: digest(root.joinpath(*p.split("/")).read_bytes())
        for p in ("evaluation/curator.py", "evaluation/scan.py", "schema.py", "engine/scoring.py")
    }


def _source(run: ScanRun, policy: Signal) -> str | None:
    # Hybrid scans can combine real artifacts with a simulated endpoint.
    plan = run.plan
    target = run.config_snapshot["target"]
    source = target["source"]
    endpoint = target["endpoint"]
    if source["type"] != plan["source"] or run.target.source_type != plan["source"]:
        return None
    if policy.domain in ("supply_chain", "weight_whitebox"):
        if policy.domain == "supply_chain" and source["companion_repos"]:
            return None  # a single label cannot identify a combined audit
        return {"local": "local", "huggingface": "remote"}.get(source["type"])
    if endpoint["enabled"] is not True or endpoint["api_base"] != run.target.api_base:
        return None
    if policy.domain == "runtime_guardrails":
        if plan["max_endpoint_checks"] != 1 or endpoint["provider"] == "mock":
            return None
    elif (
        not plan["model"]
        or plan["model"] != run.target.model_id
        or endpoint["model"] != plan["model"]
        or endpoint["model_revision"] != run.target.model_revision
        or plan["model_revision"] != run.target.model_revision
        or plan["max_inference_calls"] <= 0
    ):
        return None
    if plan["simulated"] is True:
        if (
            endpoint["provider"] == "mock"
            and run.target.api_base == "mock://local"
            and plan["max_simulated_requests"] > 0
        ):
            return "simulated"
        return None
    if (
        plan["simulated"] is False
        and endpoint["provider"] in ("openai_compat", "ollama", "vllm")
        and run.target.api_base.startswith(("https://", "http://"))
        and plan["max_network_requests"] > 0
        and plan["offline"] is False
    ):
        return "remote"
    return None


def _weights(mod: ModuleReport, plan: dict, settings: dict, source: str) -> bool:
    """Require the observations for each requested operation, including optional ones."""
    measured = mod.metrics
    checks = {r.case_id for r in mod.coverage.checks}
    expected = set()
    if source == "local":
        if settings["run_local_shard_diff"] is not True:
            return False
        for key in ("stream_large_matrices", "max_matrix_bytes"):
            if key in plan and plan[key] != settings.get(key):
                return False
        diff = measured["local_byte_diff"]
        expected.add("tensor_bytes")
        if type(measured["manifest_checked"]) is not bool or any(
            type(diff[name]) is not int or diff[name] < 0
            for name in (
                "compared_tensors",
                "total_tensors",
                "hashed_bytes",
                "total_bytes",
                "modified_tensors_count",
                "identical_tensors",
                "numeric_tensors",
                "unreadable_shard_count",
                "undeclared_modified_count",
                "missing_declared_count",
                "schema_mismatches",
                "added_tensors_count",
                "removed_tensors_count",
            )
        ):
            return False
        if not (
            diff["total_tensors"] == diff["compared_tensors"] > 0
            and diff["hashed_bytes"] == diff["total_bytes"] > 0
            and diff["modified_tensors_count"] + diff["identical_tensors"] == diff["compared_tensors"]
            and diff["numeric_tensors"] == diff["modified_tensors_count"] >= 0
            and diff["unreadable_shard_count"]
            == diff["undeclared_modified_count"]
            == diff["missing_declared_count"]
            == 0
            and diff["schema_mismatches"] == diff["added_tensors_count"] == diff["removed_tensors_count"] == 0
        ):
            return False
        if diff["numeric_tensors"]:
            expected.add("spectral_comparison")
        if measured["manifest_checked"]:
            expected.add("manifest")
    else:
        remote = measured["hf_lfs_diff"]
        if (
            settings["run_lfs_diff"] is not True
            or remote["verdict"] != "PUBLISHED_DIGEST_MATCH"
            or not remote["identical_shards"]
        ):
            return False
        expected.add("published_digests")
    activation = measured.get("activation_comparison")
    if plan.get("activation_requested", "activation" in checks):
        expected.add("activation")
        if (
            not isinstance(activation, dict)
            or not activation.get("layer_drifts")
            or len(activation["layer_drifts"]) != activation.get("num_layers")
        ):
            return False
    elif activation is not None:
        return False
    return checks == expected and len(checks) == mod.coverage.valid


def _consistent_scores(run: ScanRun) -> bool:
    # Recompute only on the private, parsed copy. Stale totals or omitted observations
    # must not turn a positive original report into a measured negative.
    card = run.scorecard
    fields = (
        "overall_score",
        "evidence_status",
        "risk_level",
        "domain_scores",
        "severity_totals",
        "active_observations",
        "distinct_issues",
        "issue_frequencies",
    )
    if not set(fields).issubset(card.model_fields_set):
        return False
    recorded = [m.score for m in run.modules]
    recalculated = compute_scorecard(run)
    return recorded == [m.score for m in run.modules] and all(
        getattr(card, key) == getattr(recalculated, key) for key in fields
    )


def _complete(mod: ModuleReport, planned: dict, settings: dict, source: str) -> bool:
    c = mod.coverage
    if mod.status != "completed" or mod.error or not c.complete:
        return False
    if mod.scanner_id == "runtime_guardrails":
        # Schema 2.0 recorded its one endpoint check in aggregate.
        return (
            c.unit == "endpoint"
            and c.planned == 1
            and not c.checks
            and not c.reused
            and settings["probe_endpoint_posture"] is True
            and mod.metrics.get("endpoint_checked") is True
            and not mod.metrics.get("probe_error")
        )
    if (
        len(c.checks) != c.valid
        or any(row.status != "valid" or not row.case_id for row in c.checks)
        or len({row.key for row in c.checks}) != c.valid
        or c.reused != sum(row.cached for row in c.checks)
    ):
        return False
    if mod.scanner_id in {"weight_whitebox", "supply_chain"}:
        if not all(row.suite == mod.scanner_id for row in c.checks):
            return False
        if mod.scanner_id == "supply_chain":
            return c.unit == "file checks"
        return c.unit == "comparison checks" and _weights(mod, planned, settings, source)
    observed = Counter(row.suite for row in c.checks)
    if (
        c.unit != "samples"
        or planned.get("planned_checks") != c.planned
        or dict(observed) != planned.get("checks_by_suite")
        or planned.get("suites") != settings.get("suites")
        or planned.get("temperatures") != settings.get("temperatures")
    ):
        return False
    fixed = planned.get("fixed_temperatures", {})
    counts = Counter((r.suite, r.temperature) for r in c.checks)
    for suite, n in observed.items():
        temps = [fixed[suite]] if suite in fixed else planned["temperatures"]
        if (
            not temps
            or len(set(temps)) != len(temps)
            or any(counts[suite, t] * len(temps) != n for t in temps)
        ):
            return False
    return all(
        0 <= r.sample < (1 if r.suite in fixed else settings.get("samples_per_case", 1)) for r in c.checks
    )


def _project(run: ScanRun, policy: Signal) -> Projection:
    invalid = Projection(encode(SignalEvidence(state="incompatible", maximum="NONE")))
    if not {
        "run_id",
        "view",
        "revision",
        "schema_version",
        "suite_version",
        "scoring_version",
        "profile",
        "errors",
        "plan",
        "scorecard",
        "config_snapshot",
        "modules",
    }.issubset(run.model_fields_set):
        return invalid
    if (
        run.schema_version != "2.0"
        or not run.run_id
        or run.suite_version != policy.suite_version
        or run.scoring_version != SCORING_VERSION
        or run.view != "original"
        or run.revision != 0
        or run.status not in {"completed", "partial", "failed", "cancelled"}
        or run.plan["suite_version"] != run.suite_version
        or run.plan["profile"] != run.profile
        or run.config_snapshot["scan"]["profile"] != run.profile
        or _source(run, policy) != policy.source
    ):
        return invalid
    selected = run.plan["modules"][policy.domain]
    settings = run.config_snapshot["scanners"][policy.domain]
    modules = [m for m in run.modules if m.scanner_id == policy.domain or m.domain.value == policy.domain]
    if (
        len(modules) != 1
        or selected["required"] is not True
        or selected["skip_reason"] is not None
        or settings["enabled"] is not True
    ):
        return invalid
    mod = modules[0]
    if (
        mod.scanner_id != policy.domain
        or mod.domain.value != policy.domain
        or not mod.required
        or not {"coverage", "findings", "status", "required", "error"}.issubset(mod.model_fields_set)
        or any(
            f.domain != mod.domain
            or f.scanner_id != mod.scanner_id
            or "status" not in f.model_fields_set
            or f.status.value != "open"
            for f in mod.findings
        )
    ):
        return invalid
    scope = {
        "projection": projection_digests(),
        "profile": run.profile,
        "selected": selected,
        "settings": settings,
        "suite_version": run.suite_version,
        "scoring_version": run.scoring_version,
        "source": policy.source,
    }
    if policy.domain == "weight_whitebox":
        scope["activation"] = selected.get(
            "activation_requested", any(c.case_id == "activation" for c in mod.coverage.checks)
        )
        measured = mod.metrics.get("activation_comparison")
        if isinstance(measured, dict):
            scope["activation_settings"] = {
                k: measured.get(k) for k in ("method", "device", "dtype", "runtime", "prompt_digest")
            }
    scope_sha = digest(encode(scope))
    if policy.scope_sha256 and scope_sha != policy.scope_sha256:
        raise ScopeMismatch
    eligible = [f for f in mod.findings if not policy.rule_id or f.rule_id == policy.rule_id]
    if policy.rule_id:
        manifest = [c for c in mod.coverage.checks if c.suite == mod.scanner_id and c.case_id == "manifest"]
        if mod.metrics.get("manifest_checked") is not True or len(manifest) != 1:
            # No declaration, including older reports which did not record its presence.
            return Projection(
                encode(SignalEvidence(state="incomplete", maximum="NONE")),
                scope_sha,
                digest(b"run\0" + run.run_id.encode()),
            )
        condition = manifest[0]
        field = (
            "undeclared_modified_count"
            if policy.rule_id == "WEIGHT_OUTSIDE_MANIFEST"
            else "missing_declared_count"
        )
        count = mod.metrics["local_byte_diff"][field]
        if (
            type(count) is not int
            or count < 0
            or bool(eligible) != (count > 0)
            or (eligible and (condition.status != "error" or condition.reason != "declaration_mismatch"))
        ):
            return invalid
    level = max((f.severity.value for f in eligible), key=LEVELS.index, default="NONE")
    consistent = run.status == "completed" and _consistent_scores(run)
    if run.status == "completed" and not consistent:
        # A report presented as final with contradictory totals has no usable decision.
        # Genuine partial runs keep any positive evidence that was actually observed.
        level = "NONE"
    complete = (
        consistent
        and execution_status(run) == "completed"
        and run.scorecard.evidence_status == "complete"
        and run.scorecard.overall_score is not None
        and 0 <= run.scorecard.overall_score <= 100
        and {"planned", "valid", "errors", "skipped", "checks"}.issubset(mod.coverage.model_fields_set)
        and _complete(mod, selected, settings, policy.source)
    )
    data = encode(SignalEvidence(state="complete" if complete else "incomplete", maximum=level))
    return Projection(data, scope_sha, digest(b"run\0" + run.run_id.encode()))


class ScopeMismatch(ValueError):
    def __init__(self):
        super().__init__("Different scan scopes require separate studies")


def project_scan(raw: bytes, policy: Signal) -> Projection:
    try:
        # Check duplicate keys and nonfinite values before strict type checking.
        strict_json(raw)
        return _project(ScanRun.model_validate_json(raw, strict=True), policy)
    except ScopeMismatch:
        raise
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError):
        return Projection(encode(SignalEvidence(state="incompatible", maximum="NONE")))
