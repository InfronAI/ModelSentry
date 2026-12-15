"""Exercise the optional worker with disposable databases and real, local child processes."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import suppress

import pytest

from modelsentry.config import parse_scan_config_dict
from modelsentry.server import worker
from modelsentry.server.access import ServicePolicy
from modelsentry.server.db import ScanDatabase
from modelsentry.server.runner import TERMINAL_EVENTS, CapacityError, ScanJobManager


def setup(tmp_path, limit=1):
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "quick", "output_dir": str(tmp_path / "runs")},
            "network": {"offline": True, "proxy": "direct"},
            "target": {"endpoint": {"enabled": True, "provider": "mock", "model": "sim-clean"}},
            "reporting": {"formats": ["json"]},
        }
    )
    jobs = ScanJobManager(ScanDatabase(tmp_path / "worker.db"), max_parallel=limit, worker_mode="process")
    return cfg, jobs


def execute(coro):
    async def bounded():
        async with asyncio.timeout(40):
            return await coro

    return asyncio.run(bounded())


def terminal(events, status):
    assert [v["type"] for v in events if v["type"] in TERMINAL_EVENTS] == ["scan_" + status]
    assert events[-1]["type"] == "stream_end" and events[-1]["status"] == status
    assert [event["id"] for event in events] == sorted(set(v["id"] for v in events))


def test_real_children_have_distinct_pids_and_commit_before_event(tmp_path, monkeypatch):
    cfg, jobs = setup(tmp_path, 2)
    create = asyncio.create_subprocess_exec
    children = []
    marker = "fixture_value_kept_only_by_supervisor"
    monkeypatch.setenv("TEST_OPERATOR_TOKEN", marker)
    cfg.target.endpoint.api_key = marker

    async def capture(*args, **kwargs):
        assert marker not in str(args) + str(kwargs) and "-I" in args
        p = await create(*args, **kwargs)
        children.append(p)
        return p

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)

    async def run():
        first = jobs.start_scan(cfg, actor="a")
        second = jobs.start_scan(cfg, actor="b")
        with pytest.raises(CapacityError):
            jobs.start_scan(cfg)
        assert jobs.can_cancel(first, "a") and not jobs.can_cancel(first, "b")

        async def events(rid):
            result = []
            async for item in jobs.subscribe(rid):
                if item["type"] == "scan_completed":
                    saved = jobs.db.get_run(rid)
                    assert (
                        saved.status == "completed"
                        and item["overall_score"] == saved.scorecard.overall_score == 100
                    )
                    assert saved.token_usage["network_requests"] == 0
                    assert saved.plan["worker_mode"] == "process"
                    assert marker not in saved.model_dump_json()
                result.append(item)
            assert any(e["type"] == "module_completed" for e in result)
            assert marker not in str(result)
            terminal(result, "completed")
            cursor = result[-3]["id"]
            assert [v async for v in jobs.subscribe(rid, cursor)] == result[-2:]

        await asyncio.gather(events(first), events(second))
        assert not jobs._tasks and not jobs._subscribers
        assert jobs.db.owner(first) == "a" and jobs.db.owner(second) == "b"

    execute(run())
    assert len({p.pid for p in children} | {os.getpid()}) == 3 and all(p.returncode == 0 for p in children)


# All stand-ins below are local tests of lifecycle handling. They receive no external requests.
READ = """
import sys, json, time
payload = sys.stdin.buffer.read(int.from_bytes(sys.stdin.buffer.read(4),'big'))
run_id = json.loads(payload)['run_id']
"""
READY = """
print(json.dumps({'run_id':run_id, 'type':'scan_started', 'message':'ready'}), flush=True)
"""


@pytest.mark.parametrize(
    ("program", "reason"),
    [
        ("sys.exit(4)", "worker_interrupted"),
        ("print('invalid event')", "worker_protocol"),
        ("print('a'*200000)", "worker_protocol"),
        (
            "print(json.dumps({'type':'scan_completed','run_id':'wrong','message':'mismatch'}))",
            "worker_protocol",
        ),
        (
            "print(json.dumps({'type':'scan_completed','run_id':run_id,'message':'no commit'}))",
            "worker_interrupted",
        ),
        ("time.sleep(45)", "worker_deadline"),
    ],
)
def test_crash_invalid_stream_and_timeout_release_the_slot(tmp_path, monkeypatch, program, reason):
    cfg, jobs = setup(tmp_path)
    monkeypatch.setattr(worker, "BOOTSTRAP", READ + READY + program)
    if reason == "worker_deadline":
        monkeypatch.setattr(worker, "START_AND_SAVE_SECONDS", 0.1)
        cfg.scan.max_duration_seconds = 0.1

    async def main():
        rid = jobs.start_scan(cfg)
        items = [event async for event in jobs.subscribe(rid)]
        terminal(items, "failed")
        saved = jobs.db.get_run(rid)
        assert saved.status == "failed" and saved.errors == [reason] and saved.scorecard.overall_score is None
        assert jobs.db.recover_managed_jobs() == 0 and not jobs._tasks
        assert len(saved.modules) == 6

    execute(main())


@pytest.mark.parametrize("cooperative", [False, True])
def test_cancel_waits_for_exit_and_survives_request_disconnect(tmp_path, monkeypatch, cooperative):
    cfg, jobs = setup(tmp_path)
    end = "assert sys.stdin.buffer.read(1)==b'C';time.sleep(0.15)" if cooperative else "time.sleep(40)"
    monkeypatch.setattr(worker, "BOOTSTRAP", READ + READY + end)
    monkeypatch.setattr(worker, "STOP_SECONDS", 2 if cooperative else 0.18)
    launch = worker._spawn
    child = []

    async def capture():
        child.append(await launch())
        return child[0]

    monkeypatch.setattr(worker, "_spawn", capture)

    async def main():
        rid = jobs.start_scan(cfg)
        events = jobs.subscribe(rid)
        first = await anext(events)
        assert first["type"] == "scan_started"
        request = asyncio.create_task(jobs.cancel(rid))
        await asyncio.sleep(0)
        with pytest.raises(CapacityError):
            jobs.start_scan(cfg)
        request.cancel()
        with suppress(asyncio.CancelledError):
            await request
        await jobs.shutdown()
        assert not jobs._tasks and child[0].returncode is not None
        assert (child[0].returncode == 0) == cooperative
        terminal([first] + [e async for e in events], "cancelled")
        assert jobs.db.get_run(rid).status == "cancelled"
        assert not await jobs.cancel(rid)

    execute(main())


def test_cancel_while_starting_never_leaves_a_live_child(tmp_path, monkeypatch):
    cfg, jobs = setup(tmp_path)
    launch = worker._spawn
    children = []

    async def main():
        started = asyncio.Event()
        release = asyncio.Event()

        async def delayed():
            child = await launch()
            children.append(child)
            started.set()
            await release.wait()
            return child

        monkeypatch.setattr(worker, "_spawn", delayed)
        rid = jobs.start_scan(cfg)
        await started.wait()
        pending = asyncio.create_task(jobs.cancel(rid))
        await asyncio.sleep(0)
        release.set()
        assert await pending
        assert children[0].returncode is not None and jobs.db.get_run(rid).status == "cancelled"

    execute(main())


def test_parent_pipe_loss_stops_an_orphan(tmp_path, monkeypatch):
    cfg, jobs = setup(tmp_path)
    cfg.reporting.db_path = str(jobs.db.db_path)
    cfg.reporting.save_to_db = True
    # Hold a simulated worker in an ordinary wait after the watch thread starts.
    monkeypatch.setattr(
        worker,
        "BOOTSTRAP",
        """
import asyncio,sys
sys.path.insert(0,sys.argv[1])
from modelsentry.engine import orchestrator
from modelsentry.server.worker import main
async def paused(*args,**kwargs):
    kwargs['progress_callback'](dict(type='scan_started',message='ready',run_id=kwargs['run_id']))
    await asyncio.Event().wait()
orchestrator.execute_scan_pipeline=paused
main()
""",
    )

    async def main():
        proc = await worker._spawn()
        try:
            data = json.dumps(
                dict(config=cfg.model_dump(mode="json"), run_id="fixture", resume_from=None)
            ).encode()
            proc.stdin.write(len(data).to_bytes(4, "big") + data)
            await proc.stdin.drain()
            assert json.loads(await proc.stdout.readline())["message"] == "ready"
            proc.stdin.close()
            assert await asyncio.wait_for(proc.wait(), 5) == 70
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    execute(main())


def test_server_owned_setting_and_packet_limit(tmp_path, monkeypatch):
    cfg, jobs = setup(tmp_path)
    assert ServicePolicy().worker_mode == "in_process"
    with pytest.raises(ValueError):
        ServicePolicy(worker_mode="unsupported")
    with pytest.raises(ValueError):
        parse_scan_config_dict({"scan": {"worker_mode": "process"}})
    monkeypatch.setattr(worker, "MAX_REQUEST", 8)

    async def main():
        rid = jobs.start_scan(cfg)
        terminal([v async for v in jobs.subscribe(rid)], "failed")
        assert jobs.db.get_run(rid).errors == ["worker_request_limit"]

    execute(main())


def test_worker_packet_fragmentation_and_early_eof(monkeypatch):
    from types import SimpleNamespace

    fragments = iter([b"\xe2", b"\x82\xac", b"\xe2\x82\xac", b"ab", b""])

    def read(fd, remaining):
        assert fd == 0
        part = next(fragments)
        assert len(part) <= remaining
        return part

    monkeypatch.setattr(worker, "os", SimpleNamespace(read=read))
    assert worker._receive(6).decode() == "€€"
    with pytest.raises(EOFError):
        worker._receive(3)


@pytest.mark.parametrize("outcome", ["partial_writes", "closed", "large"])
def test_worker_child_writes_complete_utf8_lines_or_fails(tmp_path, monkeypatch, outcome):
    from types import SimpleNamespace

    from modelsentry.engine import orchestrator

    config, _ = setup(tmp_path)
    request = {"run_id": "local", "resume_from": "previous", "config": config.model_dump(mode="json")}
    event = {"type": "module_completed", "run_id": request["run_id"], "message": "completed"}
    received = bytearray()
    flushes = []

    class Output:
        def write(self, data):
            if outcome == "closed":
                return 0
            remaining = data[:2]
            received.extend(remaining)
            return len(remaining)

        def flush(self):
            flushes.append(bytes(received))

    async def pipeline(cfg, *, run_id, resume_from, server_managed, worker_mode, progress_callback):
        assert cfg == config and run_id == "local" and resume_from == "previous"
        assert server_managed and worker_mode == "process"
        progress_callback(event)

    def watch(**kwargs):
        assert kwargs["daemon"] and kwargs["target"] is worker._watch
        return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(orchestrator, "execute_scan_pipeline", pipeline)
    monkeypatch.setattr(worker, "threading", SimpleNamespace(Thread=watch))
    if outcome == "large":
        monkeypatch.setattr(worker, "MAX_EVENT", 16)
    if outcome != "partial_writes":
        with pytest.raises(OSError if outcome == "closed" else ValueError):
            execute(worker._execute(request, Output()))
        assert not received and not flushes
    else:
        execute(worker._execute(request, Output()))
        assert flushes == [bytes(received)] and received.endswith(b"\n")
        assert json.loads(received) == event


@pytest.mark.parametrize("field", ["save_to_db", "run_external_modelaudit", "activation_report"])
def test_worker_requires_a_managed_scan_before_starting(tmp_path, field):
    cfg, _ = setup(tmp_path)
    payload = cfg.model_dump(mode="json")
    if field == "save_to_db":
        payload["reporting"][field] = False
    elif field == "activation_report":
        payload["target"]["source"] = {
            "type": "local",
            "local_path": str(tmp_path / "candidate"),
            "base_local_path": str(tmp_path / "base"),
        }
        payload["scanners"]["weight_whitebox"].update(
            enabled=True, run_local_shard_diff=True, activation_report="local-observation.json"
        )
    else:
        payload["network"]["offline"] = False
        payload["scanners"]["supply_chain"][field] = True
    with pytest.raises(ValueError, match="service-managed scan"):
        execute(worker._execute({"config": payload}, None))
