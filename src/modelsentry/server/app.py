"""Same-origin application. Web clients can only use server-authorized targets."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError

import modelsentry.scanners  # noqa: F401
from modelsentry import __version__
from modelsentry.config import (
    PROFILE_PRESETS,
    ScanConfigV2,
    Settings,
    load_scan_config_yaml,
    parse_scan_config_dict,
    render_new_model_template,
)
from modelsentry.core.artifacts import strict_json
from modelsentry.core.privacy import minimize_for_sharing
from modelsentry.core.registry import REGISTRY
from modelsentry.engine.plan import build_plan
from modelsentry.reporting.export import MissingPolicy, UnsupportedFormat, render_export
from modelsentry.schema import DOMAIN_LABELS, OWASP_LLM_CATALOG, FindingStatus, ScanRun
from modelsentry.server.access import LOOPBACK, Access, Principal, ServicePolicy, load_policy
from modelsentry.server.db import InvalidStoredReport, RevisionConflict, ScanDatabase
from modelsentry.server.lease import service_lease
from modelsentry.server.runner import CapacityError, ScanJobManager

STATIC_DIR = Path(__file__).parent / "static"


class StartScanRequest(Settings):
    config_yaml: str | None = None
    config_json: dict[str, Any] | None = None
    resume_from: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,96}$")


class FindingReviewRequest(Settings):
    status: FindingStatus
    review_note: str = Field(default="", max_length=2000)
    expected_revision: int | None = Field(default=None, ge=0, strict=True)


class PolicyReviewRequest(Settings):
    decision: Literal["approved", "rejected"]
    note: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    expected_revision: int = Field(ge=0, strict=True)
    proposal_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"detail": message}, headers={"Cache-Control": "no-store"}
    )


def _actor(req: Request, action: str) -> Principal:
    principal = req.state.principal
    if not principal.allows(action):
        raise HTTPException(status_code=403, detail="This operation is unavailable for your role.")
    return principal


def create_app(
    db_path: str | Path = "reports/modelsentry.db", *, policy: ServicePolicy | None = None
) -> FastAPI:
    policy = policy or load_policy()
    access = Access(policy, Path(db_path))
    db = ScanDatabase(db_path)
    jobs = ScanJobManager(db, max_parallel=policy.max_parallel_scans, worker_mode=policy.worker_mode)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with service_lease(db.db_path):
            db.recover_managed_jobs()
            try:
                yield
            finally:
                await jobs.shutdown()

    app = FastAPI(
        title="ModelSentry",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.jobs = jobs

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        try:
            host = request.url.hostname
            peer = request.client.host if request.client else ""
            test = peer == "testclient" and host == "testserver"
            allowed = host in LOOPBACK or test or host in policy.hosts
            origin = request.headers.get("origin")
            if not allowed:
                return _error(403, "Unrecognized service host.")
            if origin:
                parts = urlsplit(origin)
                authority = request.headers.get("host", "")
                same = (parts.scheme, parts.netloc) == (
                    request.url.scheme,
                    authority,
                ) and origin == f"{parts.scheme}://{authority}"
                forwarded = origin in policy.https_origins and parts.netloc == authority
                if not same and not forwarded:
                    return _error(403, "Cross-origin requests are disabled.")
            if request.headers.get("sec-fetch-site") == "cross-site":
                return _error(403, "Cross-site requests are disabled.")
        except (ValueError, UnicodeError):
            return _error(400, "Invalid origin.")
        if request.url.path.startswith("/api/") and request.url.path != "/api/health":
            local = test or (peer in LOOPBACK and host in LOOPBACK)
            principal = access.authenticate(request.headers.get("authorization", ""), local)
            if principal is None:
                return _error(401, "A valid service token is required.")
            request.state.principal = principal
            if request.method in {"POST", "PATCH", "PUT"}:
                size = request.headers.get("content-length", "")
                if (
                    not size.isdecimal()
                    or len(size) > 8
                    or int(size) > 256 * 1024
                    or request.headers.get("transfer-encoding")
                ):
                    return _error(413, "Provide a bounded request body of at most 256 KiB.")
                if (
                    int(size)
                    and request.headers.get("content-type", "").split(";")[0].strip().lower()
                    != "application/json"
                ):
                    return _error(415, "Expected a JSON request.")
                if int(size):
                    try:
                        body = await request.body()
                        if len(body) != int(size):
                            return _error(400, "Request length mismatch.")
                        strict_json(body.decode("utf-8"))
                    except (ValueError, RecursionError):
                        return _error(400, "Expected a valid UTF-8 JSON request with distinct keys.")
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        else:
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                "object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
            )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return _error(422, "Invalid request fields.")

    @app.exception_handler(InvalidStoredReport)
    @app.exception_handler(sqlite3.Error)
    async def database_error(_: Request, exc: Exception):
        return _error(503, "Unable to verify stored data. Contact the administrator to check the database.")

    @app.exception_handler(RevisionConflict)
    async def conflict(_: Request, exc: RevisionConflict):
        return _error(409, str(exc))

    def get(rid: str, *, original: bool = False) -> ScanRun:
        run = db.get_run(rid, original=original)
        if not run:
            raise HTTPException(404, "Run not found.")
        return run

    def project(run: ScanRun, actor: Principal) -> ScanRun:
        if actor.role in {"viewer", "scanner"}:
            minimize_for_sharing(run)
        elif actor.role != "admin":
            run.artifact_paths = {}
            run.target.local_path = None
        return run

    def parse(body: StartScanRequest) -> ScanConfigV2:
        if (body.config_yaml is None) == (body.config_json is None):
            raise HTTPException(400, "Provide exactly one YAML or structured configuration.")
        try:
            cfg = (
                load_scan_config_yaml(body.config_yaml, allow_env=False)
                if body.config_yaml is not None
                else parse_scan_config_dict(body.config_json, allow_env=False)
            )
            return access.configure(cfg)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from None
        except ValidationError as exc:
            invalid = exc.errors(include_input=False, include_context=False, include_url=False)[0]
            fields = ".".join(str(x) for x in invalid["loc"] if isinstance(x, int) or str(x).isidentifier())[
                :90
            ]
            raise HTTPException(400, f"Invalid {fields or 'configuration'} ({invalid['type']}).") from None
        except (ValueError, TypeError, RecursionError, yaml.YAMLError, OSError):
            raise HTTPException(
                400,
                "Invalid configuration. Check YAML keys, field types and profile. Web input cannot interpolate environment variables.",
            ) from None

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "app": "ModelSentry",
            "version": __version__,
            "authentication_required": bool(access.tokens),
        }

    @app.get("/api/metadata")
    def metadata(request: Request):
        user = _actor(request, "read")
        return {
            "version": __version__,
            "scanners": REGISTRY.list_metadata(),
            "profiles": list(PROFILE_PRESETS),
            "domains": DOMAIN_LABELS,
            "owasp_catalog": OWASP_LLM_CATALOG,
            "user": {"name": user.name, "role": user.role},
            "capabilities": {
                "local": bool(policy.source_roots),
                "public_repos": policy.public_repos,
                "endpoints": [e.model_dump(exclude={"key_env"}) for e in policy.endpoints],
                "worker_mode": policy.worker_mode,
                "max_parallel_scans": policy.max_parallel_scans,
                "max_requests": policy.max_requests,
                "max_inference_bytes": policy.max_inference_bytes,
                "max_tokens": policy.max_tokens,
                "max_duration_seconds": policy.max_duration_seconds,
            },
        }

    @app.get("/api/templates/new-model")
    def template(
        model_name: str = "My-New-Open-Model",
        repo_id: str = "org/my-new-model",
        base_repo_id: str = "",
        api_base: str = "mock://local",
    ):
        model = yaml.safe_load(render_new_model_template(model_name, repo_id, base_repo_id, api_base))
        model["target"]["endpoint"].pop("api_key", None)
        if api_base == "mock://local":
            model["target"]["source"] = {"type": "none"}
            model["target"]["endpoint"]["model"] = "sim-clean"
        return {"yaml": yaml.safe_dump(model, allow_unicode=True, sort_keys=False)}

    @app.get("/api/runs")
    def list_runs(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=1_000_000_000),
        q: str = Query(default="", max_length=256),
        status: Literal["pending", "running", "completed", "failed", "cancelled", "partial"] | None = None,
    ):
        return db.list_page(limit=limit, offset=offset, query=q, status=status)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, request: Request, view: Literal["current", "original"] = "current"):
        return project(get(run_id, original=view == "original"), _actor(request, "read"))

    @app.get("/api/runs/{run_id}/history")
    def history(run_id: str, request: Request):
        actor = _actor(request, "read")
        if actor.role not in ("admin", "reviewer"):
            raise HTTPException(403, "Review history requires review access.")
        return {"events": db.history(run_id)}

    @app.delete("/api/runs/{run_id}")
    def delete(run_id: str, request: Request, expected_revision: int | None = Query(default=None, ge=0)):
        user = _actor(request, "delete")
        if not db.delete_run(run_id, actor=user.name, expected_revision=expected_revision):
            raise HTTPException(404, "Run not found.")
        return {"deleted": True, "run_id": run_id, "artifacts_retained": True, "audit_history_retained": True}

    @app.post("/api/runs/plan")
    def plan(body: StartScanRequest, request: Request):
        _actor(request, "scan")
        return {**build_plan(parse(body)), "worker_mode": policy.worker_mode}

    @app.post("/api/runs/start")
    async def start(body: StartScanRequest, request: Request):
        user = _actor(request, "scan")
        cfg = parse(body)
        if body.resume_from:
            if user.role != "admin" and db.owner(body.resume_from) != user.name:
                raise HTTPException(403, "Only the job owner or administrator may reuse its samples.")
            if (
                not cfg.scan.resume_from_checkpoint
                or cfg.reporting.evidence_mode == "minimal"
                or not build_plan(cfg)["modules"]["agent_backdoor"]["required"]
            ):
                raise HTTPException(400, "Resuming requires enabled Agent checks and checkpoints.")
            previous = get(body.resume_from)
            if (
                previous.status in ("pending", "running")
                or not (access.root / previous.run_id / "checkpoints" / "binding.json").is_file()
            ):
                raise HTTPException(409, "No finished checkpoint set is available.")
        try:
            rid = jobs.start_scan(cfg, actor=user.name, resume_from=body.resume_from)
        except CapacityError as exc:
            raise HTTPException(429, str(exc), headers={"Retry-After": "5"}) from None
        return {"run_id": rid, "status": "running"}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel(run_id: str, request: Request):
        user = _actor(request, "scan")
        if user.role != "admin" and not jobs.can_cancel(run_id, user.name):
            raise HTTPException(403, "Only the job owner or administrator may cancel it.")
        if not await jobs.cancel(run_id, actor=user.name):
            raise HTTPException(409, "The task is no longer running.")
        return {"run_id": run_id, "status": get(run_id).status}

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request):
        get(run_id)
        last = request.headers.get("last-event-id", "0")
        if not last.isdecimal() or len(last) > 18:
            raise HTTPException(400, "Invalid event cursor.")

        async def generate():
            async for event in jobs.subscribe(run_id, int(last)):
                if event["type"] == "heartbeat":
                    yield ": heartbeat\n\n"
                else:
                    yield f"id: {event['id']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            generate(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )

    @app.patch("/api/runs/{run_id}/findings/{finding_id}")
    def review(run_id: str, finding_id: str, body: FindingReviewRequest, request: Request):
        user = _actor(request, "review")
        if access.tokens and body.expected_revision is None:
            raise HTTPException(428, "Include the current report revision before submitting a review.")
        updated = db.update_finding_status(
            run_id,
            finding_id,
            body.status,
            body.review_note,
            actor=user.name,
            expected_revision=body.expected_revision,
        )
        if not updated:
            raise HTTPException(404, "Run or finding not found.")
        return project(updated, user)

    @app.post("/api/runs/{run_id}/policy/review")
    def review_policy(run_id: str, body: PolicyReviewRequest, request: Request):
        user = _actor(request, "review")
        updated = db.review_policy(run_id, actor=user.name, **body.model_dump())
        if not updated:
            raise HTTPException(404, "Run not found.")
        return project(updated, user)

    @app.get("/api/compare")
    def compare(run_a: str, run_b: str):
        result = db.compare_runs(run_a, run_b)
        if result is None:
            raise HTTPException(404, "Run not found.")
        return result

    @app.get("/api/runs/{run_id}/export/{fmt}")
    def export(
        run_id: str,
        fmt: str,
        request: Request,
        view: Literal["active", "history", "original"] = "active",
        expected_revision: int | None = Query(default=None, ge=0),
    ):
        user = _actor(request, "read")
        run = db.get_export(run_id, view, expected_revision)
        if run is None:
            raise HTTPException(404, "Run or snapshot not found.")
        try:
            result = render_export(project(run, user), fmt)
        except MissingPolicy as exc:
            raise HTTPException(404, str(exc)) from None
        except UnsupportedFormat as exc:
            raise HTTPException(400, str(exc)) from None
        digest = result.sha256
        db.log_access(run, user.name, "export", format=fmt, view=view, sha256=digest)
        slug = run.run_id if re.fullmatch(r"[A-Za-z0-9_-]{1,96}", run.run_id) else "report"
        filename = f"modelsentry-{slug}-r{run.revision}-{view}.{result.extension}"
        return PlainTextResponse(
            result.body,
            media_type=result.media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Report-Revision": str(run.revision),
                "X-Report-View": view,
                "X-Report-SHA256": digest,
            },
        )

    if (STATIC_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="webui-assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(404, "Unknown API route.")
        if (
            full_path in {"favicon.svg", "favicon.ico", "apple-touch-icon.png", "favicon-32x32.png"}
            and (STATIC_DIR / full_path).is_file()
        ):
            return FileResponse(STATIC_DIR / full_path)
        if (STATIC_DIR / "index.html").exists():
            return FileResponse(STATIC_DIR / "index.html")
        return HTMLResponse(
            "<h2>Build the ModelSentry WebUI with npm run build in webui/.</h2>", status_code=503
        )

    return app
