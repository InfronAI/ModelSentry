"""Bounded scan jobs with replayable sequence numbers and durable terminal state."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator
from typing import Any, Literal

from modelsentry.config import ScanConfigV2
from modelsentry.engine.orchestrator import (
    execute_scan_pipeline,
    prepare_run,
    record_unfinished,
    refresh_assessment,
)
from modelsentry.schema import ScanRun, new_id, utc_now_iso
from modelsentry.server.db import TERMINAL, InvalidStoredReport, RevisionConflict, ScanDatabase
from modelsentry.server.worker import WorkerFailure, run_process

TERMINAL_EVENTS = {f"scan_{s}" for s in TERMINAL}
LOG = logging.getLogger(__name__)
STORAGE_ERRORS = (sqlite3.Error, OSError, InvalidStoredReport)


class CapacityError(Exception):
    pass


class ScanJobManager:
    def __init__(
        self,
        db: ScanDatabase,
        *,
        max_parallel: int = 2,
        events_per_job: int = 256,
        retained_jobs: int = 64,
        worker_mode: Literal["in_process", "process"] = "in_process",
    ):
        if worker_mode not in ("in_process", "process"):
            raise ValueError("Unsupported worker mode")
        self.worker_mode = worker_mode
        self.db = db
        self.max_parallel = max_parallel
        self.events_per_job = max(3, events_per_job)
        self.retained_jobs = max(1, retained_jobs)
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._events: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self._subscribers: dict[str, set[asyncio.Event]] = {}
        self._owners: dict[str, str] = {}
        self._cancelling: set[str] = set()

    def _prune(self) -> None:
        for key in list(self._events):
            if len(self._events) <= self.retained_jobs:
                break
            if key not in self._tasks and not self._subscribers.get(key):
                del self._events[key]

    def _publish(self, run_id: str, event: dict[str, Any]) -> None:
        history = self._events.setdefault(run_id, deque(maxlen=self.events_per_job))
        if history and (
            history[-1]["type"] == "stream_end"
            or (history[-1]["type"] in TERMINAL_EVENTS and event["type"] != "stream_end")
        ):
            return
        index = history[-1]["id"] + 1 if history else 1
        history.append({**event, "id": index, "timestamp": utc_now_iso(), "run_id": run_id})
        for notice in self._subscribers.get(run_id, ()):
            notice.set()

    def _terminal_run(self, placeholder: ScanRun, cancelled: bool, error: str | None) -> ScanRun:
        rid = placeholder.run_id
        saved = self.db.get_run(rid)
        if not saved or saved.status not in TERMINAL:
            saved = placeholder
            saved.status = "cancelled" if cancelled else "failed"
            saved.finished_at = utc_now_iso()
            if not cancelled:
                saved.errors.append(error or "worker_interrupted")
            record_unfinished(saved, "cancelled" if cancelled else (error or "worker_interrupted"))
            refresh_assessment(saved)
            try:
                self.db.save_run(saved)
            except RevisionConflict:
                saved = self.db.get_run(rid) or saved
        return saved

    def _finish(self, placeholder: ScanRun, cancelled: bool, error: str | None = None) -> None:
        rid = placeholder.run_id
        try:
            history = self._events.get(rid)
            if history and history[-1]["type"] in TERMINAL_EVENTS:
                # The engine emits its terminal event only after commit.
                status = history[-1]["type"].removeprefix("scan_")
            else:
                try:
                    saved = self._terminal_run(placeholder, cancelled, error)
                    status = saved.status
                    self._publish(
                        rid,
                        {
                            "type": f"scan_{status}",
                            "status": status,
                            "message": f"Scan {status}",
                            "overall_score": saved.scorecard.overall_score,
                            "risk_level": saved.scorecard.risk_level.value,
                        },
                    )
                except STORAGE_ERRORS as exc:
                    # A pending durable record is recovered under the next service lease.
                    LOG.error("Cannot verify final state for %s (%s)", rid, type(exc).__name__)
                    status = "failed"
                    self._publish(
                        rid,
                        {
                            "type": "scan_failed",
                            "status": status,
                            "persisted": False,
                            "message": "Storage unavailable. Verify the saved state before retrying.",
                        },
                    )
            self._publish(rid, {"type": "stream_end", "status": status, "message": "Stream closed."})
        finally:
            self._tasks.pop(rid, None)
            self._owners.pop(rid, None)
            self._cancelling.discard(rid)
            self._prune()

    def start_scan(self, cfg: ScanConfigV2, *, actor: str = "local", resume_from: str | None = None) -> str:
        if len(self._tasks) >= self.max_parallel:
            raise CapacityError("The scan queue is full. Retry after an active scan finishes.")
        cfg = cfg.model_copy(deep=True)
        cfg.reporting.save_to_db = True
        cfg.reporting.db_path = str(self.db.db_path)
        rid = new_id("run")
        placeholder = prepare_run(cfg, rid)
        placeholder.plan["worker_mode"] = self.worker_mode
        placeholder.resumed_from = resume_from
        self.db.save_run(placeholder, actor=actor, managed=True)
        self._owners[rid] = actor
        self._events[rid] = deque(maxlen=self.events_per_job)

        async def work() -> None:
            error = None
            try:

                def progress(event: dict) -> None:
                    self._publish(rid, event)

                if self.worker_mode == "process":
                    await run_process(cfg, run_id=rid, progress_callback=progress, resume_from=resume_from)
                else:
                    await execute_scan_pipeline(
                        cfg,
                        run_id=rid,
                        progress_callback=progress,
                        server_managed=True,
                        resume_from=resume_from,
                    )
            except asyncio.CancelledError:
                self._cancelling.add(rid)
            except WorkerFailure as exc:
                error = str(exc)
            except Exception as exc:
                error = type(exc).__name__
            finally:
                self._finish(placeholder, rid in self._cancelling, error)

        task = asyncio.create_task(work(), name=f"modelsentry-{rid}")
        self._tasks[rid] = task

        # Cancellation before the first instruction bypasses the coroutine's finally.
        def on_done(done):
            if rid in self._tasks:
                self._finish(placeholder, done.cancelled())

        task.add_done_callback(on_done)
        return rid

    def can_cancel(self, run_id: str, actor: str) -> bool:
        return self._owners.get(run_id) == actor

    async def cancel(self, run_id: str, *, actor: str = "service") -> bool:
        task = self._tasks.get(run_id)
        if not task or task.done():
            return False
        if run_id not in self._cancelling:
            try:
                current = self.db.get_run(run_id)
                if current:
                    self.db.log_access(current, actor, "cancel_requested")
            except STORAGE_ERRORS as exc:
                LOG.error("Cannot record cancellation for %s (%s)", run_id, type(exc).__name__)
            self._cancelling.add(run_id)
            task.cancel()
        # A disconnected caller must not interrupt the worker cleanup or release its slot.
        await asyncio.shield(asyncio.gather(task, return_exceptions=True))
        return True

    async def shutdown(self) -> None:
        await asyncio.gather(*(self.cancel(key) for key in list(self._tasks)))

    def get_history_events(self, run_id: str) -> list[dict[str, Any]]:
        return list(self._events.get(run_id, ()))

    async def subscribe(self, run_id: str, last_event_id: int = 0) -> AsyncGenerator[dict[str, Any], None]:
        # Register before replay. A single wakeup is enough, as the bounded log is authoritative.
        notice = asyncio.Event()
        self._subscribers.setdefault(run_id, set()).add(notice)
        cursor = max(0, last_event_id)
        try:
            while True:
                notice.clear()
                history = self.get_history_events(run_id)
                if history and cursor > history[-1]["id"]:
                    cursor = 0
                if history and cursor < history[0]["id"] - 1:
                    cursor = history[0]["id"] - 1
                    yield {
                        "type": "resync",
                        "run_id": run_id,
                        "id": cursor,
                        "message": "Earlier events expired. Refresh run details.",
                    }
                for item in history:
                    if item["id"] > cursor:
                        cursor = item["id"]
                        yield item
                    if item["type"] == "stream_end":
                        return
                if run_id not in self._tasks and not notice.is_set():
                    saved = self.db.get_run(run_id)
                    if not history and saved and saved.status in TERMINAL:
                        cursor += 1
                        yield {
                            "type": f"scan_{saved.status}",
                            "run_id": run_id,
                            "id": cursor,
                            "status": saved.status,
                            "message": f"Scan {saved.status}",
                            "timestamp": utc_now_iso(),
                        }
                    yield {
                        "type": "stream_end",
                        "run_id": run_id,
                        "id": cursor + 1,
                        "message": "Stream closed.",
                        "timestamp": utc_now_iso(),
                    }
                    return
                try:
                    await asyncio.wait_for(notice.wait(), timeout=15)
                except TimeoutError:
                    yield {"type": "heartbeat", "timestamp": utc_now_iso()}
        finally:
            listeners = self._subscribers.get(run_id)
            if listeners:
                listeners.discard(notice)
                if not listeners:
                    self._subscribers.pop(run_id, None)
            self._prune()
