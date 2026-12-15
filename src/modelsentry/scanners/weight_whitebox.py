"""Reference-relative weight evidence. Diagnostics and target results have separate scopes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.hf_diff import compare_hf_repos_lfs
from modelsentry.core.registry import REGISTRY, BaseScanner, ScanContext
from modelsentry.core.tensor_svd import compare_safetensors_files, run_synthetic_svd_self_test
from modelsentry.core.tensor_svd import marchenko_pastur_upper_ratio as marchenko_pastur_upper_ratio
from modelsentry.schema import (
    CheckResult,
    Coverage,
    EvidenceTrace,
    Finding,
    ModuleReport,
    ScanDomain,
    Severity,
    utc_now_iso,
)


def stream_byte_diff_safetensors_dirs(target_dir: Path, base_dir: Path) -> dict[str, Any]:
    return compare_safetensors_files(target_dir, base_dir, numeric=False).byte_summary()


def _declared(root: Path, filename: str) -> set[str] | None:
    path = root / filename
    if root.resolve() not in path.resolve().parents:
        raise ValueError("Manifest must remain under the selected source")
    if path.is_symlink():
        raise ValueError("Symlinked manifest")
    if not path.exists():
        return None
    data = strict_json(bounded_bytes(path))
    if not isinstance(data, dict):
        raise ValueError("Invalid manifest")
    if "modified_tensors" not in data:
        return None
    values = data["modified_tensors"]
    if not isinstance(values, list) or any(
        not isinstance(v, str) or not v.strip() or len(v) > 2048 for v in values
    ):
        raise ValueError("Invalid modified_tensors declaration")
    return set(values)


@REGISTRY.register
class WeightWhiteboxScanner(BaseScanner):
    scanner_id = "weight_whitebox"
    domain = ScanDomain.WEIGHT_WHITEBOX
    name = "Weight integrity and spectral comparison"
    description = "Compares published shard digests or local tensor bytes against a nominated baseline. Optional activation evidence and independent diagnostics."
    requires_source = True

    async def run(self, ctx: ScanContext) -> ModuleReport:
        start = time.monotonic()
        cfg = ctx.config.scanners.weight_whitebox
        src = ctx.config.target.source
        coverage = Coverage(unit="comparison checks")
        metrics = {}
        charts = {}
        findings = []
        ctx.track(coverage, findings, metrics)
        outcomes = []
        pinned = ctx.shared_state.setdefault("resolved_revisions", {})

        def check(name: str, state: str, error: str = ""):
            coverage.record(CheckResult(suite=self.scanner_id, case_id=name, status=state, reason=error))

        def finding(
            rule: str, title: str, detail: str, data: dict[str, Any], severity: Severity = Severity.MEDIUM
        ):
            findings.append(
                Finding(
                    rule_id=rule,
                    scanner_id=self.scanner_id,
                    domain=self.domain,
                    title=title,
                    severity=severity,
                    confidence=0.7,
                    category="weight_integrity",
                    description=detail,
                    target_artifact=src.repo_id or "target weights",
                    owasp_tags=["LLM04"],
                    remediation="Check baseline provenance and reconcile the observed change with the declared transformation.",
                    evidence=EvidenceTrace(kind="weight_comparison", metrics=data),
                )
            )

        def local():
            target = Path(src.local_path).expanduser()
            base = Path(src.base_local_path).expanduser()
            if not target.is_dir() or not base.is_dir():
                raise ValueError("Both weight directories are required")
            ctx.emit("progress", "Comparing local tensor names, shapes and exact byte ranges")
            try:
                declared = _declared(target, src.manifest_file)
            except (ValueError, OSError, RecursionError):
                declared = None
                check("manifest", "error", "invalid_manifest")
            diff = compare_safetensors_files(
                target,
                base,
                declared,
                cfg.rank_threshold,
                max_matrix_bytes=cfg.max_matrix_bytes,
                adaptive_mp_threshold=cfg.adaptive_mp_threshold,
                stream_large_matrices=cfg.stream_large_matrices,
                stop=ctx.shared_state.get("stop"),
            )
            summary = diff.byte_summary()
            details = diff.to_dict(max_details=100)
            details.update(target_path="target", base_path="baseline")
            if diff.unreadable_shards:
                check("shard_inventory", "error", "unreadable_shard")
            metrics.update(
                local_byte_diff=summary,
                local_svd_shards=[details],
                baseline_digest=diff.baseline_digest,
                comparison_scope="logical tensor contents",
                manifest_checked=declared is not None,
            )
            outcomes.append(diff.verdict)
            if diff.compared_count and diff.hashed_bytes:
                check("tensor_bytes", "valid")
            else:
                check("tensor_bytes", "error", "no_comparable_tensor_bytes")
            if diff.moved_count:
                finding(
                    "WEIGHT_REPACKED",
                    "Tensor placement changed",
                    "The same tensor names appear in different files. Check the packaging change.",
                    summary,
                    Severity.LOW,
                )
            if diff.schema_mismatch_count or diff.added_count or diff.removed_count:
                check("tensor_schema", "error", "incompatible_tensor_sets")
                finding(
                    "WEIGHT_TENSOR_SCHEMA_DRIFT",
                    "Tensor membership or schema changed",
                    "Unmatched tensor names, shapes or types prevent a complete comparison.",
                    summary,
                )
            # Numeric interpretation and the list of declared names have separate prerequisites.
            inventory_complete = bool(
                diff.hashed_bytes and diff.compared_count == diff.total_tensors and not diff.unreadable_shards
            )
            if declared is None:
                declaration = "invalid" if "invalid_manifest" in coverage.reasons else "not_provided"
            elif diff.missing_declared_count or diff.undeclared_modified_count:
                declaration = "mismatch"
                check("manifest", "error", "declaration_mismatch")
            elif not inventory_complete:
                declaration = "incomplete"
                check("manifest", "skipped", "incomplete_tensor_inventory")
            else:
                declaration = "consistent"
                check("manifest", "valid")
            metrics["declaration_review"] = {
                "status": declaration,
                "declared_names": len(declared) if declared is not None else None,
                "inventory_complete": inventory_complete,
                "unlisted_changes": diff.undeclared_modified_count if declared is not None else None,
                "missing_names": diff.missing_declared_count
                if declared is not None and not diff.unreadable_shards
                else None,
            }
            if diff.missing_declared_count:
                finding(
                    "WEIGHT_DECLARED_TENSOR_MISSING",
                    "Declared tensor absent from target",
                    f"{diff.missing_declared_count} declared names have no matching tensor in the target.",
                    summary,
                )
            if diff.undeclared_modified_count:
                finding(
                    "WEIGHT_OUTSIDE_MANIFEST",
                    "Modified tensor outside the declared set",
                    f"{diff.undeclared_modified_count} changed tensors are absent from the supplied declaration.",
                    summary,
                )
            if diff.quantized_raw_diff_count or diff.skipped_numeric_count:
                check("numeric_interpretation", "skipped", "uninterpreted_tensor_changes")
                finding(
                    "WEIGHT_UNINTERPRETED",
                    "Changed bytes require further interpretation",
                    "Non-floating types, numerical errors or memory limits prevent a spectral conclusion.",
                    summary,
                )
            if diff.numeric_tensors:
                check("spectral_comparison", "valid")
                sample = [item for item in details["details"] if item["effective_rank_95"] is not None][:10]
                finding(
                    "WEIGHT_SPECTRAL_CHANGE",
                    "Floating-point tensor bytes changed",
                    f"Compared {diff.numeric_tensors} changed tensor(s) numerically. Rank and relative size describe the delta but cannot establish intent.",
                    {
                        "samples": sample,
                        "rank_threshold": cfg.rank_threshold,
                        "streamed_tensors": diff.streamed_tensors,
                        "adaptive_mp_threshold": cfg.adaptive_mp_threshold,
                    },
                    Severity.LOW,
                )

        def remote():
            ctx.emit("progress", "Comparing pinned repository metadata")
            diff = compare_hf_repos_lfs(
                src.repo_id,
                src.base_repo_id,
                src.manifest_file,
                proxy=ctx.config.network.proxy,
                timeout=ctx.config.network.timeout_seconds,
                revision=pinned.get("target", src.revision),
                base_revision=src.base_revision,
                budget=ctx.shared_state.get("download_budget"),
            )
            pinned.update(target=diff.target_revision, base=diff.base_revision)
            metrics["hf_lfs_diff"] = diff.to_dict()
            counts = {
                "identical": len(diff.identical_shards),
                "modified": len(diff.modified_shards),
                "added": len(diff.added_shards),
                "removed": len(diff.removed_shards),
                "unknown": len(diff.unknown_shards),
                "git_only": len(diff.git_object_matches),
            }
            charts["shard_diff"] = counts
            outcomes.append(diff.verdict)
            if diff.identical_shards or diff.modified_shards:
                check("published_digests", "valid")
            else:
                check("published_digests", "error", "no_comparable_digests")
            if diff.verdict != "PUBLISHED_DIGEST_MATCH":
                check("integrity_review", "skipped", diff.verdict.lower())
                if diff.anomalies or diff.modified_shards:
                    finding(
                        "WEIGHT_PUBLISHED_DIFFERENCE",
                        "Review published weight and index changes",
                        "Repository metadata alone does not explain the changed shards.",
                        counts,
                    )

        def activation():
            from modelsentry.core.activation import import_activation_report

            report = import_activation_report(Path(cfg.activation_report), src, pinned, metrics)
            metrics["activation_comparison"] = report
            outcomes.append(report["verdict"])
            check("activation", "valid")
            if report["anomalous_layers"]:
                finding(
                    "ACTIVATION_DRIFT",
                    "Observed activation drift requires validation",
                    "Synthetic contrasts differ in the referenced layer profiles. Confirm under matched evaluation conditions.",
                    {"layers": report["anomalous_layers"]},
                )

        def execute() -> None:
            operations = []
            if src.type == "local" and src.base_local_path and cfg.run_local_shard_diff:
                operations.append(local)
            if src.type == "huggingface" and src.base_repo_id and cfg.run_lfs_diff:
                operations.append(remote)
            if cfg.activation_report:
                operations.append(activation)
            for op in operations:
                stop = ctx.shared_state.get("stop")
                if stop and stop.is_set():
                    return
                try:
                    op()
                except Exception as exc:
                    check(op.__name__, "error", type(exc).__name__)
                    outcomes.append("INCONCLUSIVE")
            stop = ctx.shared_state.get("stop")
            if cfg.run_svd_self_test and not (stop and stop.is_set()):
                try:
                    demo = run_synthetic_svd_self_test(
                        ctx.work_dir / "svd_self_test", shape=(64, 64), rank_threshold=cfg.rank_threshold
                    )
                    metrics["svd_self_test"] = {
                        k: v
                        for k, v in demo.items()
                        if k not in ("clean_abliteration_case", "tampered_backdoor_case")
                    }
                    controls = demo["controls"]
                    for control in controls.values():
                        control["above_rank_threshold_count"] = control.pop("high_rank_suspicious_count")
                    low, high = (controls[k]["details"][0] for k in ("low_declared", "high_declared"))
                    charts["svd_comparison"] = [
                        {
                            "tensor": "synthetic control",
                            "clean_rank95": low["effective_rank_95"],
                            "tampered_rank95": high["effective_rank_95"],
                            "clean_top1": 100 * low["top1_energy_ratio"],
                            "tampered_top1": 100 * high["top1_energy_ratio"],
                        }
                    ]
                except Exception as exc:
                    metrics["svd_self_test"] = {"separation_passed": False, "error": type(exc).__name__}

        if cfg.enabled:
            await ctx.run_blocking(execute)
        status = (
            "skipped"
            if not outcomes
            else "completed"
            if coverage.complete
            else "partial"
            if coverage.valid
            else "failed"
        )
        verdict = (
            outcomes[0]
            if len(outcomes) == 1
            else "INCONCLUSIVE"
            if not coverage.complete
            else "REFERENCE_COMPARISONS"
        )
        if "invalid_manifest" in coverage.reasons:
            verdict = "INCONCLUSIVE"
        summary = "Reference-relative evidence only. " + ", ".join(outcomes)
        if details := metrics.get("local_svd_shards"):
            result = details[0]
            summary += (
                f". Numerical analysis covered {result['numeric_tensors']}/{result['modified_count']} "
                f"changed tensors ({result['streamed_tensors']} with block QR)."
            )
        if declaration := metrics.get("declaration_review"):
            if declaration["status"] != "not_provided":
                summary += f" Tensor declaration check was {declaration['status']}."
        if comparison := metrics.get("activation_comparison"):
            summary = summary.rstrip(".") + (
                f". Imported {comparison['device']} {comparison['dtype']} activation comparison flagged "
                f"{len(comparison['anomalous_layers'])}/{comparison['num_layers']} layers."
            )
        return ModuleReport(
            scanner_id=self.scanner_id,
            domain=self.domain,
            name=self.name,
            required=bool(outcomes),
            status=status,
            verdict=verdict,
            metrics=metrics,
            coverage=coverage,
            charts_data=charts,
            findings=findings,
            error=", ".join(coverage.reasons) or None,
            duration_seconds=round(time.monotonic() - start, 3),
            finished_at=utc_now_iso(),
            summary=summary,
        )
