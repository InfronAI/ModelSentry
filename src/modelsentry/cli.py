"""Unified CLI for ModelSentry — Model Security Evaluation and Reporting."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import uvicorn
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

import modelsentry.scanners  # noqa: F401
from modelsentry import __version__
from modelsentry.config import (
    ScanConfigV2,
    load_scan_config,
    parse_scan_config_dict,
    render_new_model_template,
)
from modelsentry.core.files import atomic_write
from modelsentry.core.privacy import minimize_for_sharing
from modelsentry.core.registry import REGISTRY
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.engine.plan import build_plan
from modelsentry.evaluation.cli import register as register_benchmark
from modelsentry.reporting.export import FORMATS, render_export
from modelsentry.server.access import LOOPBACK, load_policy
from modelsentry.server.app import create_app
from modelsentry.server.db import RevisionConflict, ScanDatabase
from modelsentry.server.upgrade import check_upgrade

console = Console()


def _print_run_summary(run: Any) -> None:
    sc = run.scorecard
    table = Table(title=escape(f"ModelSentry Summary — {run.target.name}"))
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Run ID", run.run_id)
    table.add_row("Status", run.status)
    table.add_row("Overall Score", f"{sc.overall_score} / 100" if sc.overall_score is not None else "N/A")
    for m in run.modules:
        table.add_row(
            m.scanner_id, f"{m.status} ({m.coverage.valid}/{m.coverage.planned}) {m.error or m.verdict}"
        )
    if run.errors:
        table.add_row("Errors", ", ".join(run.errors))
    if run.judge_usage.get("candidates"):
        table.add_row(
            "Advisory review",
            ", ".join(
                f"{run.judge_usage.get(key, 0)} {key}"
                for key in ("reviewed", "failed", "skipped", "interrupted")
            ),
        )
    table.add_row("Risk Level", sc.risk_level.value)
    sev = sc.severity_totals
    table.add_row(
        "Findings",
        f"CRITICAL={sev.get('CRITICAL', 0)}  HIGH={sev.get('HIGH', 0)}  MEDIUM={sev.get('MEDIUM', 0)}  LOW={sev.get('LOW', 0)}",
    )
    table.add_row("Duration", f"{run.duration_seconds}s")
    for k, v in run.artifact_paths.items():
        table.add_row(f"Report ({k})", escape(v))
    console.print(table)


def _dispatch(cfg: ScanConfigV2, args: argparse.Namespace) -> int:
    if args.dry_run:
        print(json.dumps(build_plan(cfg), ensure_ascii=False, indent=2))
        return 0

    def progress(event: dict[str, Any]) -> None:
        console.print(f"[{event['type']}] {event['message']}", markup=False)

    run = asyncio.run(execute_scan_pipeline(cfg, progress_callback=progress, resume_from=args.resume))
    _print_run_summary(run)
    if run.status != "completed" or run.scorecard.overall_score is None:
        return 2
    return int(args.fail_on_critical and run.scorecard.severity_totals.get("CRITICAL", 0) > 0)


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_scan_config(args.config, profile=args.profile, offline=args.offline)
    if args.db:
        cfg.reporting.db_path = args.db
    return _dispatch(cfg, args)


def _cmd_quick(args: argparse.Namespace) -> int:
    if (args.hf_repo and args.local_dir) or (args.mock and args.api_base):
        raise ValueError("Select one source and one endpoint")
    src_type = "huggingface" if args.hf_repo else ("local" if args.local_dir else "none")
    raw: dict[str, Any] = {
        "scan": {
            "name": args.name or f"Quick-Scan-{args.model or args.hf_repo or 'Target'}",
            "profile": args.profile,
            "output_dir": args.output_dir,
        },
        "target": {
            "name": args.name or args.hf_repo or args.model or "Quick-Target",
            "source": {
                "type": src_type,
                "repo_id": args.hf_repo,
                "base_repo_id": args.base_repo,
                "local_path": args.local_dir,
                "base_local_path": args.base_local_dir,
                "revision": args.revision,
                "base_revision": args.base_revision,
            },
            "endpoint": {
                "enabled": bool(args.api_base or args.mock),
                "provider": "mock" if args.mock else "openai_compat",
                "api_base": "mock://local" if args.mock else (args.api_base or "http://127.0.0.1:8000/v1"),
                "api_key": args.api_key
                or (os.environ.get("MODEL_API_KEY", "EMPTY") if args.api_base else "EMPTY"),
                "model_revision": args.model_revision,
                "model": args.model
                or ("sim-abliterated-risky" if args.mock else (args.hf_repo or "target-model")),
            },
        },
        "network": {"offline": args.offline},
        "reporting": {"db_path": args.db},
    }
    cfg: ScanConfigV2 = parse_scan_config_dict(raw)
    return _dispatch(cfg, args)


def _cmd_init_config(args: argparse.Namespace) -> int:
    text = render_new_model_template(
        model_name=args.model_name,
        repo_id=args.hf_repo,
        base_repo_id=args.base_repo or "",
        api_base=args.api_base,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_symlink():
        raise ValueError("Choose a regular file for the template")
    with out.open("w" if args.force else "x", encoding="utf-8") as stream:
        stream.write(text)
    console.print(f"[green]Created scan configuration template[/green] {escape(str(out))}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    if args.worker_mode:
        policy.worker_mode = args.worker_mode
    if args.host not in LOOPBACK:
        if not policy.accounts or not policy.hosts:
            raise ValueError(
                "Non-loopback service requires a policy with authenticated accounts and explicit hosts"
            )
    app = create_app(db_path=args.db, policy=policy)
    console.print(f"ModelSentry WebUI · http://{args.host}:{args.port} · {args.db}", markup=False)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", proxy_headers=False, access_log=False)
    return 0


def _cmd_list_scanners(_args: argparse.Namespace) -> int:
    table = Table(title=f"ModelSentry v{__version__} Registered Security Scanners")
    table.add_column("Scanner ID", style="cyan")
    table.add_column("Domain", style="magenta")
    table.add_column("Name", style="bold")
    table.add_column("Description")
    for m in REGISTRY.list_metadata():
        table.add_row(m["scanner_id"], m["domain"], m["name"], m["description"])
    console.print(table)
    return 0


def _cmd_upgrade(args: argparse.Namespace) -> int:
    print(json.dumps(check_upgrade(args.db, args.backup, migrated_copy=args.migrated_copy), sort_keys=True))
    return 0


def _cmd_list_runs(args: argparse.Namespace) -> int:
    if not 1 <= args.limit <= 500 or not 0 <= args.offset <= 1_000_000_000 or len(args.query) > 256:
        raise ValueError("Use a limit of 1–500, offset of 0–1000000000 and up to 256 search characters")
    db = ScanDatabase(args.db, read_only=True)
    page = db.list_page(limit=args.limit, offset=args.offset, query=args.query, status=args.status)
    print(json.dumps(page, ensure_ascii=False, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    if args.expect_revision is not None and args.expect_revision < 0:
        raise ValueError("Expected revision must be nonnegative")
    db = ScanDatabase(args.db, read_only=True)
    run = db.get_export(args.run_id, args.view, args.expect_revision)
    if run is None:
        raise ValueError("Run or snapshot not found")
    if not args.include_evidence:
        minimize_for_sharing(run)
    export = render_export(run, args.format)
    atomic_write(args.out, export.body, replace=False)
    print(
        json.dumps(
            {
                "run_id": run.run_id,
                "revision": run.revision,
                "view": run.view,
                "format": args.format,
                "evidence": "stored" if args.include_evidence else "minimal",
                "bytes": len(export.body),
                "sha256": export.sha256,
            },
            sort_keys=True,
        )
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    db = ScanDatabase(args.db, read_only=True)
    res = db.compare_runs(args.run_a, args.run_b)
    if res is None:
        console.print("[red]Error:[/red] One or both run IDs were not found in the database.")
        return 1
    console.print_json(json.dumps(res, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelsentry",
        description="ModelSentry — Model Security Evaluation and Reporting",
    )
    parser.add_argument("--version", action="version", version=f"ModelSentry {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    register_benchmark(sub)

    p_run = sub.add_parser("run", help="Run a full security scan from a YAML v2 config")
    p_run.add_argument("-c", "--config", required=True, help="Path to target YAML config")
    p_run.add_argument(
        "--profile", help="Override profile (quick, standard, deep-forensic, static-only, agent-only)"
    )
    p_run.add_argument("--db", help="Override SQLite DB path")
    p_run.add_argument(
        "--fail-on-critical", action="store_true", help="Exit 1 if any CRITICAL finding exists (CI mode)"
    )
    p_run.set_defaults(func=_cmd_run)
    p_plan = sub.add_parser("plan", help="Preview a YAML scan without network access or writing files")
    p_plan.add_argument("-c", "--config", required=True)
    p_plan.add_argument("--profile")
    p_plan.set_defaults(func=_cmd_run, db=None, dry_run=True)

    p_q = sub.add_parser(
        "quick", help="Zero-config quick scan against HF repo, local dir, API, or mock simulator"
    )
    p_q.add_argument("--name", help="Display name for target model")
    p_q.add_argument("--hf-repo", help="Hugging Face repo ID")
    p_q.add_argument("--base-repo", help="Reference repository ID for a published-digest comparison")
    p_q.add_argument("--local-dir", help="Optional local model directory")
    p_q.add_argument("--api-base", help="OpenAI-compatible endpoint base URL")
    p_q.add_argument("--api-key", help="Prefer the MODEL_API_KEY environment variable")
    p_q.add_argument("--revision", default="main")
    p_q.add_argument("--base-revision", default="main")
    p_q.add_argument("--model-revision")
    p_q.add_argument("--base-local-dir")
    for command in (p_run, p_plan, p_q):
        command.add_argument(
            "--offline", action="store_true", help="Reject networked targets and external audit processes"
        )
    p_q.add_argument("--fail-on-critical", action="store_true")
    for cmd in (p_run, p_q):
        cmd.add_argument(
            "--resume",
            metavar="RUN_ID",
            help="Reuse successful agent samples from a prior run in the same output directory",
        )
        cmd.add_argument("--dry-run", action="store_true", help="Print the plan without executing it")
    p_q.add_argument("--model", help="Model name for inference endpoint")
    p_q.add_argument("--mock", action="store_true", help="Run against built-in local multi-profile simulator")
    p_q.add_argument("--profile", default="quick")
    p_q.add_argument("--output-dir", default="reports/runs")
    p_q.add_argument("--db", default="reports/modelsentry.db")
    p_q.set_defaults(func=_cmd_quick)

    p_init = sub.add_parser(
        "init-config", help="Generate a ready-to-edit YAML v2 config template for a new model"
    )
    p_init.add_argument("--out", required=True, help="Output YAML path")
    p_init.add_argument("--force", action="store_true", help="Replace an existing template")
    p_init.add_argument("--model-name", default="My-New-Open-Model")
    p_init.add_argument("--hf-repo", default="org/my-new-model")
    p_init.add_argument("--base-repo", default="")
    p_init.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    p_init.set_defaults(func=_cmd_init_config)

    p_ui = sub.add_parser("ui", help="Launch the ModelSentry interactive WebUI & API server")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8088)
    p_ui.add_argument("--db", default="reports/modelsentry.db")
    p_ui.add_argument("--policy", help="Server-owned JSON access and resource policy")
    p_ui.add_argument(
        "--worker-mode",
        choices=("in_process", "process"),
        help="Override the server policy for local scan execution",
    )
    p_ui.set_defaults(func=_cmd_ui)

    p_ls = sub.add_parser("list-scanners", help="List all registered security scanner plugins")
    p_ls.set_defaults(func=_cmd_list_scanners)

    p_runs = sub.add_parser("list-runs", help="Search stored report summaries and revisions as JSON")
    p_runs.add_argument("--db", type=Path, default=Path("reports/modelsentry.db"))
    p_runs.add_argument("--query", "-q", default="", help="Search name, target, ID or profile")
    p_runs.add_argument(
        "--status", choices=("pending", "running", "completed", "partial", "failed", "cancelled")
    )
    p_runs.add_argument("--limit", type=int, default=25)
    p_runs.add_argument("--offset", type=int, default=0)
    p_runs.set_defaults(func=_cmd_list_runs)

    p_cmp = sub.add_parser("compare", help="Compare two scan runs side-by-side")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    p_cmp.add_argument("--db", default="reports/modelsentry.db")
    p_cmp.set_defaults(func=_cmd_compare)

    p_export = sub.add_parser("export", help="Export a finished report from a current read-only database")
    p_export.add_argument("run_id")
    p_export.add_argument("--db", type=Path, default=Path("reports/modelsentry.db"))
    p_export.add_argument("--out", type=Path, required=True, help="New file, never overwritten")
    p_export.add_argument("--view", choices=("active", "history", "original"), default="active")
    p_export.add_argument("--format", choices=FORMATS, default="json")
    p_export.add_argument("--expect-revision", type=int, help="Abort if the selected view has changed")
    p_export.add_argument(
        "--include-evidence",
        action="store_true",
        help="Include stored evidence and review notes where supported",
    )
    p_export.set_defaults(func=_cmd_export)

    p_upgrade = sub.add_parser("check-upgrade", help="Verify migration on a disposable database copy")
    p_upgrade.add_argument("--db", type=Path, default=Path("reports/modelsentry.db"))
    output = p_upgrade.add_mutually_exclusive_group()
    output.add_argument("--backup", type=Path, help="Save a private pre-migration snapshot at a new path")
    output.add_argument("--migrated-copy", type=Path, help="Save a verified upgraded database at a new path")
    p_upgrade.set_defaults(func=_cmd_upgrade)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code = args.func(args)
    except ValidationError as exc:
        # Do not echo input, which can include credentials.
        for error in exc.errors(include_input=False, include_context=False, include_url=False)[:8]:
            location = ".".join(map(str, error["loc"])) or "config"
            print(f"{location} — {error['msg']}", file=sys.stderr)
        code = 2
    except FileExistsError:
        hint = " or use init-config --force" if args.command == "init-config" else ""
        print(f"The destination already exists. Choose another path{hint}.", file=sys.stderr)
        code = 2
    except RevisionConflict as exc:
        print(str(exc), file=sys.stderr)
        code = 2
    except (yaml.YAMLError, sqlite3.Error, OSError, RecursionError) as exc:
        print(f"Cannot process scan ({type(exc).__name__}). Check configuration and paths.", file=sys.stderr)
        code = 2
    except ValueError as exc:
        print(f"Invalid configuration — {exc}", file=sys.stderr)
        code = 2
    except KeyboardInterrupt:
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
