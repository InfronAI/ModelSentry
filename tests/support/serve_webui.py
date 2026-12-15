"""Local-only, disposable WebUI fixture. The browser test controls its lifetime."""

from __future__ import annotations

import asyncio
import os
import socket
import tempfile
from pathlib import Path

import uvicorn

from modelsentry.config import parse_scan_config_dict
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.schema import ScanRun, TargetMetadata
from modelsentry.server.access import Account, ServicePolicy
from modelsentry.server.app import create_app

with tempfile.TemporaryDirectory(prefix="modelsentry-ui-") as folder, socket.socket() as sock:
    policy = ServicePolicy(
        worker_mode=os.environ.get("TEST_WORKER_MODE", "in_process"),
        source_roots=[Path(os.environ["TEST_MODEL_ROOT"])] if os.environ.get("TEST_MODEL_ROOT") else [],
        accounts=[
            Account(name="operator", role="admin", token_env="TEST_OPERATOR"),
            Account(name="readonly", role="viewer", token_env="TEST_READER"),
        ],
    )
    app = create_app(Path(folder) / "ui.db", policy=policy)
    # Populate more than one API page of small archived records so searches reach older data.
    with app.state.db._connect(write=True) as conn:
        for index in range(99):
            previous = ScanRun(
                run_id=f"run_archive_{index:03d}",
                name="Archived example",
                status="failed",
                created_at="2020-01-01T00:00:00+00:00",
                target=TargetMetadata(name=f"Past model {index:03d}"),
            )
            app.state.db._store(conn, previous)
    # Reproduce the original false pass and comparison cases via the real engine.
    for rid, name, profile, target in (
        (
            "run_local_demo",
            "Behavioral simulation",
            "standard",
            {
                "name": "Demo model",
                "endpoint": {"enabled": True, "provider": "mock", "model": "sim-abliterated-risky"},
            },
        ),
        (
            "run_missing_demo",
            "Static artifact check",
            "static-only",
            {
                "name": "Missing model directory",
                "source": {"type": "local", "local_path": str(Path(folder) / "missing")},
            },
        ),
    ):
        cfg = parse_scan_config_dict(
            {
                "scan": {"output_dir": str(Path(folder) / "runs"), "profile": profile, "name": name},
                "network": {"offline": True},
                "target": target,
                "reporting": {"evidence_mode": "minimal", "db_path": str(app.state.db.db_path)},
            }
        )
        asyncio.run(execute_scan_pipeline(cfg, run_id=rid))
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    print(f"http://127.0.0.1:{sock.getsockname()[1]}", flush=True)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, proxy_headers=False))
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass
