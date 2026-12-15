"""Measure local job admission, completion and cancellation. No endpoint, download or SQL fixture."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import shutil
import statistics
import tempfile
from pathlib import Path

from benchmarks.activation_devices import SOURCES
from modelsentry import __version__
from modelsentry.config import parse_scan_config_dict
from modelsentry.core.artifacts import bounded_bytes, regular_file, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.server.db import ScanDatabase
from modelsentry.server.runner import TERMINAL_EVENTS, CapacityError, ScanJobManager

MODES = ("in_process", "process")
ORDER = (*MODES, *reversed(MODES))
PERIOD = 0.01


def _require(test, description):
    if not test:
        raise ValueError(description)


def _verify(model: Path):
    expected = strict_json(bounded_bytes(SOURCES))["qwen"]["sha256"]["model.safetensors"]
    with regular_file(model) as stream:
        _require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "Different checkpoint")
    return expected


def _config(root: Path, kind: str):
    scan = {"output_dir": str(root / "reports"), "resume_from_checkpoint": False}
    if kind == "mock":
        target = {"endpoint": {"provider": "mock", "enabled": True, "model": "sim-clean"}}
        scan["profile"] = "quick"
    else:
        scan["profile"] = "static-only"
        target = {
            "source": {"type": "local", "local_path": str(root / "a"), "base_local_path": str(root / "b")}
        }
    return parse_scan_config_dict(
        {
            "scan": scan,
            "target": target,
            "network": {"offline": True, "proxy": "direct"},
            "scanners": {"supply_chain": {"enabled": False}},
            "reporting": {"formats": ["json"], "evidence_mode": "minimal"},
        }
    )


async def trial(jobs, cfg, *, cancel=False):
    """Time from first submission through both terminal events and slot release."""
    now = asyncio.get_running_loop().time
    start = now()
    samples = [start]
    running = asyncio.Event()

    async def tick():
        running.set()
        while running.is_set():
            await asyncio.sleep(PERIOD)
            samples.append(now())

    monitor = asyncio.create_task(tick())
    await running.wait()
    first = []

    async def read(rid: str):
        terminal = []
        cancelled_at = None
        closed = False
        async for event in jobs.subscribe(rid):
            if event["type"] == "scan_started":
                first.append(now() - start)
            if cancel and event["type"] == "module_started" and event.get("scanner_id") == "weight_whitebox":
                cancelled_at = now()
                _require(await jobs.cancel(rid), "Cancellation did not reach the job")
            if event["type"] in TERMINAL_EVENTS:
                terminal.append(event["type"])
            closed = event["type"] == "stream_end"
        finished = now()
        expected = "cancelled" if cancel else "completed"
        _require(closed and terminal == ["scan_" + expected], "Missing or duplicate terminal events")
        return finished, None if cancelled_at is None else finished - cancelled_at

    try:
        ids = [jobs.start_scan(cfg, actor="trial") for _ in range(1 if cancel else jobs.max_parallel)]
        if not cancel:
            try:
                jobs.start_scan(cfg)
            except CapacityError:
                pass
            else:
                raise ValueError("Exceeded the concurrency limit")
        pairs = await asyncio.gather(*(read(rid) for rid in ids))
        end = max(finish for finish, _ in pairs)
    finally:
        running.clear()
        await monitor
    _require(not jobs._tasks and not jobs._subscribers, "Active task or event subscriber left behind")
    _require(len(first) == len(ids), "Missing scan start")
    for rid in ids:
        run = jobs.db.get_run(rid)
        _require(
            run.plan["worker_mode"] == jobs.worker_mode and not run.token_usage["network_requests"],
            "Unexpected worker or network use",
        )
        _require(run.status == ("cancelled" if cancel else "completed"), "Missing committed result")
        if cancel:
            _require(
                run.scorecard.overall_score is None and pairs[0][1] is not None, "Missing cancelled state"
            )
        else:
            _require(run.scorecard.overall_score == 100, "Different score")
            if cfg.scan.profile == "static-only":
                w = next(m for m in run.modules if m.scanner_id == "weight_whitebox")
                expected = strict_json(bounded_bytes(SOURCES))["qwen"]["tensor_digest"]
                _require(
                    w.verdict == "TENSOR_BYTES_MATCH" and w.metrics["baseline_digest"] == expected,
                    "Unexpected tensor comparison",
                )
    gaps = [b - a for a, b in zip(samples, samples[1:], strict=False)]
    return {
        "mode": jobs.worker_mode,
        "jobs": len(ids),
        "elapsed_ms": round(1000 * (end - start), 3),
        "first_event_ms": round(1000 * min(first), 3),
        "max_loop_delay_ms": round(1000 * max(0.0, max(gaps) - PERIOD), 3),
        "cancel_to_end_ms": round(1000 * pairs[0][1], 3) if cancel else None,
    }


async def measure(root: Path, model: Path, repeats: int):
    _require(1 <= repeats <= 10, "Choose one to ten ABBA blocks")
    digest = _verify(model)
    for name in ("a", "b"):
        dest = root / name / "model.safetensors"
        dest.parent.mkdir(mode=0o700)
        shutil.copyfile(model, dest)
        _verify(dest)
    result = {
        "version": __version__,
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "model_sha256": digest,
        "checkpoint_bytes": model.stat().st_size,
        "concurrency": 2,
        "warmup_per_mode_per_workload": 1,
        "heartbeat_ms": PERIOD * 1000,
        "order": ORDER * repeats,
        "workloads": {},
    }
    db = ScanDatabase(root / "jobs.db")
    managers = {mode: ScanJobManager(db, max_parallel=2, worker_mode=mode) for mode in MODES}
    try:
        for kind in ("mock", "qwen_same_bytes"):
            cfg = _config(root, kind)
            for manager in managers.values():
                await trial(manager, cfg)
            runs = [await trial(managers[mode], cfg) for mode in result["order"]]
            result["workloads"][kind] = {
                "runs": runs,
                "median_ms": {
                    mode: statistics.median(item["elapsed_ms"] for item in runs if item["mode"] == mode)
                    for mode in MODES
                },
                "jobs": sum(item["jobs"] for item in runs),
                "capacity_rejections": len(runs),
                "network_requests": 0,
            }
            print(kind, result["workloads"][kind]["median_ms"], flush=True)
        result["cancellations"] = [
            await trial(managers[mode], _config(root, "qwen_same_bytes"), cancel=True) for mode in ORDER
        ]
        _require(db.recover_managed_jobs() == 0, "Orphaned jobs")
    finally:
        for manager in managers.values():
            await manager.shutdown()
    _verify(model)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local pinned Qwen checkpoint file")
    parser.add_argument("--repeat", type=int, default=2, help="ABBA blocks per workload")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.out.exists()
        or args.out.is_symlink()
        or args.out.resolve().is_relative_to(args.model.parent.resolve())
    ):
        parser.error("Choose a new output outside the checkpoint")
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".worker-trial-") as temp:
        summary = asyncio.run(measure(Path(temp).resolve(), args.model, args.repeat))
    atomic_write(args.out, json.dumps(summary, allow_nan=False, indent=2) + "\n", replace=False)


if __name__ == "__main__":
    main()
