"""Optional one-scan child process. The Web server keeps admission and event history."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from modelsentry.config import ScanConfigV2
from modelsentry.core.artifacts import strict_json

# The Web request limit is 256 KiB. Leave room for validated defaults and service settings.
MAX_REQUEST = 1024 * 1024
MAX_EVENT = 128 * 1024
STOP_SECONDS = 5.0
START_AND_SAVE_SECONDS = 30.0
BOOTSTRAP = "import sys; sys.path.insert(0, sys.argv[1]); from modelsentry.server.worker import main; main()"


class WorkerFailure(Exception):
    """A controlled reason safe to record without any child output."""


def _environment() -> dict[str, str]:
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    return env


async def _spawn() -> asyncio.subprocess.Process:
    # Only an installed or checkout package directory is added to isolated Python.
    # Arguments and the environment carry no request, access tokens or endpoint credentials.
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-X",
        "utf8",
        "-u",
        "-c",
        BOOTSTRAP,
        str(Path(__file__).resolve().parents[2]),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=_environment(),
        limit=MAX_EVENT,
    )


async def _exchange(proc, run_id, packet, publish):
    proc.stdin.write(len(packet).to_bytes(4, "big") + packet)
    await proc.stdin.drain()
    while raw := await proc.stdout.readline():
        event = strict_json(raw)
        if (
            not isinstance(event, dict)
            or event.get("run_id") != run_id
            or not isinstance(event.get("type"), str)
            or not isinstance(event.get("message"), str)
            or event["type"] == "stream_end"
        ):
            raise WorkerFailure("worker_protocol")
        # The parent reads the committed terminal state after reaping the worker.
        if not event["type"].startswith("scan_") or event["type"] == "scan_started":
            publish(event)
    if await proc.wait() != 0:
        raise WorkerFailure("worker_interrupted")


async def _reap(proc, exchange=None):
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    proc.stdin.close()
    if exchange is not None:
        await asyncio.gather(exchange, return_exceptions=True)
    # A malformed line can leave the asyncio transport paused at the high water mark.
    with contextlib.suppress(OSError):
        while await proc.stdout.read(MAX_EVENT):
            pass
    await proc.wait()


async def run_process(
    cfg: ScanConfigV2,
    *,
    run_id: str,
    progress_callback: Callable[[dict], None],
    resume_from: str | None,
) -> None:
    packet = json.dumps(
        {"run_id": run_id, "resume_from": resume_from, "config": cfg.model_dump(mode="json")},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(packet) > MAX_REQUEST:
        raise WorkerFailure("worker_request_limit")
    launch = asyncio.create_task(_spawn())
    try:
        proc = await asyncio.shield(launch)
    except asyncio.CancelledError:
        # Cancellation can arrive between fork and registration with the event loop.
        with contextlib.suppress(OSError):
            await _reap(await launch)
        raise
    exchange = asyncio.create_task(_exchange(proc, run_id, packet, progress_callback))
    try:
        try:
            await asyncio.wait_for(
                asyncio.shield(exchange), cfg.scan.max_duration_seconds + START_AND_SAVE_SECONDS
            )
        except asyncio.CancelledError:
            # First give the engine time to persist partial observations. A wedged native
            # operation is stopped before the scheduler can reuse this slot.
            with contextlib.suppress(OSError, RuntimeError):
                proc.stdin.write(b"C")
            await asyncio.wait({exchange}, timeout=STOP_SECONDS)
            raise
        except TimeoutError:
            raise WorkerFailure("worker_deadline") from None
        except (ValueError, RecursionError, OSError):
            raise WorkerFailure("worker_protocol") from None
    finally:
        await _reap(proc, exchange)


def _receive(n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = os.read(0, n - len(buf))
        if not part:
            raise EOFError
        buf.extend(part)
    return bytes(buf)


def _watch(loop, task):
    # A raw control pipe avoids Python buffered-stdio locks at interpreter shutdown.
    # An absent parent cannot supervise a scan. Its next lease recovers the running row.
    try:
        if os.read(0, 1) == b"C":
            loop.call_soon_threadsafe(task.cancel)
            os.read(0, 1)
    except (OSError, RuntimeError):
        pass
    os._exit(70)


async def _execute(request: dict, channel) -> None:
    from modelsentry.engine.orchestrator import execute_scan_pipeline

    cfg = ScanConfigV2.model_validate(request["config"])
    if (
        not cfg.reporting.save_to_db
        or cfg.scanners.supply_chain.run_external_modelaudit
        or cfg.scanners.weight_whitebox.activation_report
    ):
        raise ValueError("Expected a service-managed scan")

    def emit(event):
        data = json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        if len(data) > MAX_EVENT:
            raise ValueError("Progress event exceeds its budget")
        remaining = memoryview(data)
        while remaining:
            written = channel.write(remaining)
            if not written:
                raise OSError("Worker progress pipe closed")
            remaining = remaining[written:]
        channel.flush()

    task = asyncio.create_task(
        execute_scan_pipeline(
            cfg,
            run_id=request["run_id"],
            server_managed=True,
            worker_mode="process",
            resume_from=request["resume_from"],
            progress_callback=emit,
        )
    )
    threading.Thread(target=_watch, args=(asyncio.get_running_loop(), task), daemon=True).start()
    await task


def main() -> None:
    """One bounded request over stdin followed by control bytes until process exit."""
    channel = sys.stdout.buffer
    sys.stdout = sys.stderr
    try:
        size = int.from_bytes(_receive(4), "big")
        if not 0 < size <= MAX_REQUEST:
            raise ValueError
        request = strict_json(_receive(size))
        asyncio.run(_execute(request, channel))
    except (Exception, asyncio.CancelledError):
        # No traceback or config fragments are sent to logs or the browser.
        sys.exit(1)
