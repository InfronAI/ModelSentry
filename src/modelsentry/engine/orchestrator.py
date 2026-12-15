"""Execute the reviewed plan, retain incomplete outcomes and publish one sanitized result."""

from __future__ import annotations

import asyncio
import re
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Literal

import modelsentry.scanners  # noqa: F401
from modelsentry.config import ScanConfigV2
from modelsentry.core.callgate import generate_guardrail_bundle, proposal_digest
from modelsentry.core.judge import review_findings_with_judge
from modelsentry.core.llm_client import AsyncLLMClient, RequestBudget
from modelsentry.core.privacy import Redactor, minimize_evidence, safe_snapshot
from modelsentry.core.protocol import detect_tool_protocol
from modelsentry.core.registry import REGISTRY, ScanContext
from modelsentry.core.remote import DownloadBudget
from modelsentry.engine.plan import EXECUTION_ORDER, SUITE_VERSION, build_plan
from modelsentry.engine.scoring import SCORING_VERSION, compute_scorecard, execution_status
from modelsentry.reporting.html_standalone import write_standalone_html_report
from modelsentry.reporting.json_md import write_guardrail_yaml, write_json_report, write_markdown_report
from modelsentry.reporting.sarif import write_sarif_report
from modelsentry.schema import Coverage, ModuleReport, ScanRun, TargetMetadata, new_id, utc_now_iso

RUN_ID = re.compile(r"[a-zA-Z0-9_-]{1,96}")
WRITERS = {
    "markdown": ("scan_report.md", write_markdown_report),
    "sarif": ("scan_report.sarif", write_sarif_report),
    "callgate_policy": ("callgate_policy.yaml", write_guardrail_yaml),
    "html_standalone": ("report.html", write_standalone_html_report),
    "json": ("scan_report.json", write_json_report),
}


def prepare_run(cfg: ScanConfigV2, run_id: str | None = None) -> ScanRun:
    if run_id is not None and not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid run ID")
    ep = cfg.target.endpoint
    src = cfg.target.source
    plan = build_plan(cfg)
    endpoint_used = bool(plan["max_inference_calls"] or plan["modules"]["runtime_guardrails"]["required"])
    run = ScanRun(
        run_id=run_id or new_id("run"),
        name=cfg.scan.name,
        profile=cfg.scan.profile,
        status="running",
        started_at=utc_now_iso(),
        scoring_version=SCORING_VERSION,
        suite_version=SUITE_VERSION,
        target=TargetMetadata(
            name=cfg.target.name,
            source_type=src.type,
            repo_id=src.repo_id,
            base_repo_id=src.base_repo_id,
            local_path=src.local_path,
            revision=src.revision if src.repo_id else None,
            base_revision=src.base_revision if src.base_repo_id else None,
            api_base=ep.api_base if endpoint_used else None,
            model_id=ep.model if endpoint_used else None,
            model_revision=ep.model_revision if endpoint_used else None,
            tool_protocol=ep.tool_protocol,
            tags=cfg.target.tags,
        ),
        config_snapshot=safe_snapshot(cfg),
        plan=plan,
        notes=cfg.scan.notes,
    )
    if cfg.reporting.evidence_mode == "minimal":
        minimize_evidence(run)
    return Redactor.for_config(cfg).run(run)


def refresh_assessment(run: ScanRun) -> None:
    run.scorecard = compute_scorecard(run)
    if run.scoring_version != "legacy" and run.plan.get("propose_policy"):
        bundle = generate_guardrail_bundle(run.target.name, run.all_findings(include_fp=False))
        policy = bundle["callgate_policy"]
        policy["metadata"].update(run_id=run.run_id, revision=run.revision, review_status="pending")
        policy["metadata"]["proposal_sha256"] = proposal_digest(policy)
        run.policy_review = None
        run.generated_guardrails = bundle


def save_reports(run: ScanRun, root: Path, formats: list[str], redactor: Redactor | None = None) -> None:
    """Publish only reports that describe the same outcome, even if one format fails."""
    selected = set(formats)
    if run.generated_guardrails:
        selected.add("callgate_policy")
    clean = redactor or Redactor()
    writers = {k: v for k, v in WRITERS.items() if k in selected}
    run.artifact_paths = {}
    if not writers:
        return
    with tempfile.TemporaryDirectory(prefix=".reports-", dir=root) as staging:
        workspace = Path(staging)
        while writers:
            run.artifact_paths = {kind: clean.text(str(root / name)) for kind, (name, _) in writers.items()}
            published = []
            try:
                for kind in writers:
                    _, writer = writers[kind]
                    writer(run, workspace)
                for kind in writers:
                    name, _ = writers[kind]
                    published.append((workspace / name).replace(root / name))
                return
            except (OSError, ValueError, TypeError, RecursionError) as exc:
                # The run directory is new. Withdraw this attempt and regenerate the
                # surviving formats with incomplete status and corrected output paths.
                for path in published:
                    path.unlink(missing_ok=True)
                del writers[kind]
                run.artifact_paths.pop(kind, None)
                run.errors.append(f"report_write_{kind}_{type(exc).__name__}")
                run.status = execution_status(run)
                refresh_assessment(run)


def _unfinished(run: ScanRun, name: str, reason: str, ctx: ScanContext | None = None) -> ModuleReport:
    scanner = REGISTRY.get(name)
    plan = run.plan["modules"][name]
    required = plan["required"]
    cov = (
        ctx.partial_coverage
        if ctx and ctx.partial_coverage
        else Coverage(unit="samples" if plan.get("planned_checks") else "checks")
    )
    findings = ctx.partial_findings if ctx else []
    if required:
        total = plan.get("planned_checks", max(cov.planned, 1))
        missing = max(0, total - cov.planned)
        cov.planned += missing
        if ctx and reason != "interrupted":
            cov.errors += missing
        else:
            cov.skipped += missing
        if missing:
            cov.reasons[reason] = cov.reasons.get(reason, 0) + missing
        else:
            cov.reasons.setdefault(reason, 1)
    status = ("partial" if cov.valid else "failed") if required and ctx else "skipped"
    return ModuleReport(
        scanner_id=name,
        name=scanner.name,
        domain=scanner.domain,
        required=required,
        status=status,
        verdict="INCONCLUSIVE" if required else "NOT_EVALUATED",
        coverage=cov,
        findings=findings,
        metrics=ctx.partial_metrics if ctx else {},
        summary=reason if required else plan.get("skip_reason") or reason,
        error=reason if required else None,
        finished_at=utc_now_iso(),
    )


def record_unfinished(run: ScanRun, reason: str) -> None:
    """Fill in the unstarted portion of an interrupted plan without implying coverage."""
    done = {m.scanner_id for m in run.modules}
    for name in EXECUTION_ORDER:
        if name in run.plan.get("modules", {}) and name not in done:
            run.modules.append(_unfinished(run, name, reason))


async def _module(ctx: ScanContext, run: ScanRun, name: str) -> ModuleReport:
    scanner = REGISTRY.get(name)
    entry = run.plan["modules"][name]
    required = entry["required"]
    meta = {"scanner_id": name, "name": scanner.name, "domain": scanner.domain}
    if not required and not (name == "weight_whitebox" and run.plan["self_test"]):
        return ModuleReport(**meta, status="skipped", verdict="NOT_EVALUATED", summary=entry["skip_reason"])
    if name == "agent_backdoor":
        ep = ctx.config.target.endpoint
        ctx.protocol = detect_tool_protocol(
            model_id=ep.model, chat_template=ctx.detected_chat_template, explicit=ep.tool_protocol
        )
        run.target.tool_protocol = ctx.protocol.protocol_id
    ctx.track(Coverage(unit="samples" if entry.get("planned_checks") else "checks"), [])
    try:
        result = await scanner.run(ctx)
    except asyncio.CancelledError:
        run.modules.append(_unfinished(run, name, "interrupted", ctx))
        raise
    except Exception as exc:
        result = _unfinished(run, name, type(exc).__name__, ctx)
        if not required:
            result.error = type(exc).__name__
    result.required = required
    diagnostic = result.metrics.get("svd_self_test", {})
    if diagnostic and diagnostic.get("separation_passed") is False:
        run.notes = (
            run.notes + "\nSVD control separation failed. Review detector settings before interpreting ranks."
        ).strip()
        if not required:
            result.error = diagnostic.get("error", "control_separation_failed")
    if not required:
        result.status = "skipped"
        result.verdict = "SELF_TEST_FAILED" if result.error else "SELF_TEST_ONLY"
        result.summary = (
            "Detector self-test failed. No target weight comparison."
            if result.error
            else "Detector self-test only. No target weight comparison."
        )
    elif result.status == "completed" and not result.coverage.complete:
        result.status = "partial" if result.coverage.valid else "failed"
        result.verdict = "INCONCLUSIVE"
    if required and entry.get("planned_checks") and result.coverage.planned != entry["planned_checks"]:
        result.status = "partial" if result.coverage.valid else "failed"
        result.verdict = "INCONCLUSIVE"
        result.error = "Planned and observed sample counts differ"
    return result


async def execute_scan_pipeline(
    cfg: ScanConfigV2,
    run_id: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    *,
    resume_from: str | None = None,
    server_managed: bool = False,
    worker_mode: Literal["in_process", "process"] = "in_process",
) -> ScanRun:
    start = time.monotonic()
    run = prepare_run(cfg, run_id)
    if server_managed:
        run.plan["worker_mode"] = worker_mode
    root = Path(cfg.scan.output_dir).expanduser().resolve()
    source = cfg.target.source
    outputs = [root]
    if cfg.reporting.save_to_db:
        outputs.append(Path(cfg.reporting.db_path).resolve())
    if source.type == "local" and any(
        path.is_relative_to(Path(folder).expanduser().resolve())
        for folder in (source.local_path, source.base_local_path)
        if folder
        for path in outputs
    ):
        raise ValueError("Keep the report directory and database outside the model directories")
    previous = None
    if resume_from is not None:
        if (
            not RUN_ID.fullmatch(resume_from)
            or not cfg.scan.resume_from_checkpoint
            or cfg.reporting.evidence_mode == "minimal"
        ):
            raise ValueError("Invalid or disabled checkpoint source")
        previous = root / resume_from / "checkpoints"
        if (
            not previous.is_dir()
            or previous.is_symlink()
            or previous.parent.is_symlink()
            or not (previous / "binding.json").is_file()
        ):
            raise ValueError("No compatible checkpoint directory")
        run.resumed_from = resume_from
    run_dir = root / run.run_id
    if run_dir.exists():
        if server_managed:
            raise FileExistsError("Duplicate server run")
        run.run_id = new_id("run")
        run_dir = root / run.run_id
    run_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    redactor = Redactor.for_config(cfg)
    loop = asyncio.get_running_loop()
    stopped = threading.Event()

    def forward(event: dict[str, Any]) -> None:
        if progress_callback is not None and (not stopped.is_set() or event["type"].startswith("scan_")):
            progress_callback(redactor.clean({"run_id": run.run_id, **event}))

    def emit(kind: str, message: str, **extra: Any) -> None:
        forward({"type": kind, "message": message, **extra})

    def from_scanner(event: dict[str, Any]) -> None:
        if not stopped.is_set() and not loop.is_closed():
            loop.call_soon_threadsafe(forward, event)

    budget = RequestBudget(cfg.scan.max_requests, cfg.scan.max_tokens, cfg.network.max_inference_bytes)
    ctx = ScanContext(
        run_id=run.run_id,
        config=cfg,
        work_dir=run_dir,
        checkpoint_dir=run_dir / "checkpoints",
        progress_callback=from_scanner,
        shared_state={
            "resume_dir": previous,
            "suite_version": SUITE_VERSION,
            "stop": stopped,
            "server_managed": server_managed,
            "resolved_revisions": {},
        },
    )
    downloads = DownloadBudget(
        cfg.network.max_download_bytes, cfg.network.max_repository_requests, not server_managed, stopped
    )
    ctx.shared_state["download_budget"] = downloads
    emit("scan_started", f"Starting {run.profile} scan")
    cancelled = False
    try:
        async with asyncio.timeout(cfg.scan.max_duration_seconds), AsyncExitStack() as clients:
            ep = cfg.target.endpoint
            if run.plan["max_inference_calls"] or run.plan["modules"]["runtime_guardrails"]["required"]:
                ctx.llm_client = await clients.enter_async_context(
                    AsyncLLMClient(
                        api_base=ep.api_base,
                        model=ep.model,
                        api_key=ep.api_key,
                        proxy=cfg.network.proxy,
                        timeout=cfg.network.timeout_seconds,
                        max_concurrency=cfg.scan.concurrency,
                        max_retries=cfg.network.max_retries,
                        budget=budget,
                        supports_thinking=ep.supports_thinking,
                    )
                )
            for name in EXECUTION_ORDER:
                emit("module_started", f"Running {name}", scanner_id=name)
                report = await _module(ctx, run, name)
                run.modules.append(report)
                await asyncio.sleep(0)
                emit(
                    "module_completed",
                    f"{name} {report.status}",
                    scanner_id=name,
                    status=report.status,
                    findings_count=len(report.findings),
                    valid=report.coverage.valid,
                    planned=report.coverage.planned,
                )
            if run.all_findings():
                emit("judge_started", f"Advisory review via {cfg.judge.mode}")
                await review_findings_with_judge(
                    run.all_findings(),
                    cfg.judge,
                    usage=run.judge_usage,
                    proxy=cfg.network.proxy,
                    budget=budget,
                    timeout=cfg.network.timeout_seconds,
                    max_retries=cfg.network.max_retries,
                )
    except asyncio.CancelledError:
        cancelled = True
        run.status = "cancelled"
    except TimeoutError:
        run.errors.append("duration_budget")
    except Exception as exc:
        run.errors.append(type(exc).__name__)
    if cancelled or run.errors:
        stopped.set()
        record_unfinished(run, "cancelled" if cancelled else run.errors[-1])
    if ctx.llm_client:
        run.token_usage = dict(ctx.llm_client.usage)
    run.token_usage["inference_bytes"] = budget.bytes_read
    run.token_usage["repository_requests"] = downloads.requests
    run.token_usage["downloaded_bytes"] = downloads.bytes_read
    run.token_usage["all_http_attempts"] = cfg.scan.max_requests - budget.requests_left + downloads.requests
    simulated = run.token_usage["total_requests"] if run.plan.get("simulated") else 0
    run.token_usage["simulated_requests"] = simulated
    run.token_usage["network_requests"] = run.token_usage["all_http_attempts"] - simulated
    run.token_usage["charged_tokens"] = cfg.scan.max_tokens - budget.tokens_left
    if budget.tokens_left < 0:
        run.errors.append("token_budget_exceeded")
    pinned = ctx.shared_state["resolved_revisions"]
    run.target.resolved_revision = pinned.get("target") or downloads.resolved.get(
        (source.repo_id, source.revision)
    )
    run.target.resolved_base_revision = pinned.get("base") or downloads.resolved.get(
        (source.base_repo_id, source.base_revision)
    )
    if not any(m.required for m in run.modules) and not cancelled and not run.errors:
        run.errors.append("no_applicable_target_checks")
    run.status = execution_status(run)
    run.finished_at = utc_now_iso()
    run.duration_seconds = round(time.monotonic() - start, 3)
    if cfg.reporting.evidence_mode == "minimal":
        minimize_evidence(run)
    run = redactor.run(run)
    refresh_assessment(run)
    try:
        save_reports(run, run_dir, cfg.reporting.formats, redactor)
    except OSError as exc:
        run.errors.append("report_write_" + type(exc).__name__)
        run.artifact_paths = {k: v for k, v in run.artifact_paths.items() if Path(v).is_file()}
        run.status = execution_status(run)
        refresh_assessment(run)
    if cfg.reporting.save_to_db:
        from modelsentry.server.db import ScanDatabase

        ScanDatabase(cfg.reporting.db_path).save_run(run)
    emit(
        f"scan_{run.status}",
        f"Scan {run.status}",
        status=run.status,
        overall_score=run.scorecard.overall_score,
        risk_level=run.scorecard.risk_level.value,
    )
    stopped.set()
    if cancelled:
        raise asyncio.CancelledError
    return run
