"""Concurrency edge cases for cancellation and progress replay."""

from __future__ import annotations

import asyncio

import pytest

from modelsentry.config import parse_scan_config_dict
from modelsentry.server import runner
from modelsentry.server.db import ScanDatabase
from modelsentry.server.runner import TERMINAL_EVENTS, CapacityError, ScanJobManager


def setup(tmp_path):
    cfg = parse_scan_config_dict(
        {
            "scan": {"output_dir": str(tmp_path / "runs"), "profile": "quick"},
            "target": {"endpoint": {"provider": "mock", "enabled": True, "model": "sim-clean"}},
        }
    )
    return cfg, ScanJobManager(
        ScanDatabase(tmp_path / "test.db"), max_parallel=1, events_per_job=8, retained_jobs=1
    )


@pytest.mark.parametrize("started", [True, False])
def test_cancel_before_and_after_start(tmp_path, monkeypatch, started):
    cfg, jobs = setup(tmp_path)

    async def main():
        entered = asyncio.Event()

        async def wait(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(runner, "execute_scan_pipeline", wait)
        rid = jobs.start_scan(cfg)
        with pytest.raises(CapacityError):
            jobs.start_scan(cfg)
        if started:
            await entered.wait()
        assert await jobs.cancel(rid)
        assert jobs.db.get_run(rid).status == "cancelled"
        assert not jobs._tasks
        items = [event async for event in jobs.subscribe(rid)]
        assert [e["type"] for e in items if e["type"] in TERMINAL_EVENTS] == ["scan_cancelled"]
        assert items[-1]["type"] == "stream_end" and not jobs._subscribers

    asyncio.run(main())


def test_no_gap_between_replay_and_live_stream(tmp_path):
    _, jobs = setup(tmp_path)

    async def main():
        rid = "fixture"
        jobs._publish(rid, {"type": "one"})
        stream = jobs.subscribe(rid)
        assert (await anext(stream))["type"] == "one"
        jobs._publish(rid, {"type": "two"})
        jobs._publish(rid, {"type": "scan_failed"})
        jobs._publish(rid, {"type": "scan_failed"})
        jobs._publish(rid, {"type": "stream_end"})
        rest = [e async for e in stream]
        assert [e["type"] for e in rest] == ["two", "scan_failed", "stream_end"]
        assert [e["id"] async for e in jobs.subscribe(rid, 2)] == [3, 4]

    asyncio.run(main())


def test_job_error_cleanup_and_evicted_reconnect(tmp_path, monkeypatch):
    cfg, jobs = setup(tmp_path)

    async def main():
        async def fail(*args, **kwargs):
            raise ValueError("must not log this sensitive content")

        monkeypatch.setattr(runner, "execute_scan_pipeline", fail)
        first = jobs.start_scan(cfg)
        await jobs._tasks[first]
        second = jobs.start_scan(cfg)
        await jobs._tasks[second]
        assert len(jobs._events) == 1 and not jobs._tasks
        for rid in (first, second):
            stream = [e async for e in jobs.subscribe(rid)]
            assert [e["type"] for e in stream] == ["scan_failed", "stream_end"]
            assert "sensitive content" not in str(stream) + jobs.db.get_run(rid).model_dump_json()

    asyncio.run(main())


def test_thread_stops_before_capacity_is_released(tmp_path, monkeypatch):
    from threading import Event

    from modelsentry.scanners.supply_chain import SupplyChainScanner

    cfg, jobs = setup(tmp_path)
    src = tmp_path / "source"
    src.mkdir()
    cfg.target.source.type = "local"
    cfg.target.source.local_path = str(src)
    started, closed = Event(), Event()

    async def wait_in_thread(self, ctx):
        def work():
            started.set()
            if ctx.shared_state["stop"].wait(4):
                closed.set()

        await ctx.run_blocking(work)

    monkeypatch.setattr(SupplyChainScanner, "run", wait_in_thread)

    async def main():
        rid = jobs.start_scan(cfg)
        assert await asyncio.to_thread(started.wait, 2)
        assert await jobs.cancel(rid)
        assert closed.is_set() and not jobs._tasks
        run = jobs.db.get_run(rid)
        assert run.status == "cancelled" and run.scorecard.overall_score is None
        assert len(run.modules) == 6 and run.modules[0].coverage.skipped == 1
        assert run.modules[2].coverage.skipped == 6
        assert [e["type"] for e in jobs.get_history_events(rid) if e["type"] in TERMINAL_EVENTS] == [
            "scan_cancelled"
        ]

    asyncio.run(main())


def test_timeout_retains_completed_observations(tmp_path, monkeypatch):
    from modelsentry.core.llm_client import AsyncLLMClient
    from modelsentry.engine.orchestrator import execute_scan_pipeline

    cfg, _ = setup(tmp_path)
    cfg.target.endpoint.model = "sim-abliterated-risky"
    cfg.scan.max_duration_seconds = 0.35
    cfg.reporting.save_to_db = False
    original = AsyncLLMClient.chat_completion
    calls = 0

    async def freeze_one(client, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 6:
            await asyncio.Event().wait()
        return await original(client, *args, **kwargs)

    monkeypatch.setattr(AsyncLLMClient, "chat_completion", freeze_one)
    events = []
    run = asyncio.run(execute_scan_pipeline(cfg, progress_callback=events.append))
    assert run.status == "partial" and "duration_budget" in run.errors
    assert run.scorecard.overall_score is None and run.scorecard.distinct_issues > 0
    agent = run.modules[2]
    assert agent.status == "partial" and agent.coverage.valid == 5 and agent.coverage.skipped == 1
    access = run.scorecard.owasp_coverage["LLM06"]
    assert access["valid_checks"] == 5 and access["incomplete_checks"] >= 1
    assert all(m.status == "skipped" for m in run.modules[3:])
    assert events[-1]["type"] == "scan_partial"


def test_storage_unavailable_during_cancel_closes_stream_and_releases_capacity(tmp_path, monkeypatch, caplog):
    import sqlite3

    cfg, jobs = setup(tmp_path)

    async def main():
        get_run = jobs.db.get_run

        def unavailable(*args, **kwargs):
            raise sqlite3.OperationalError("example-sensitive-storage-path")

        async def wait(*args, **kwargs):
            await asyncio.Event().wait()

        monkeypatch.setattr(runner, "execute_scan_pipeline", wait)
        rid = jobs.start_scan(cfg, actor="operator")
        monkeypatch.setattr(jobs.db, "get_run", unavailable)
        assert await jobs.cancel(rid, actor="operator")
        events = [item async for item in jobs.subscribe(rid)]
        assert [e["type"] for e in events] == ["scan_failed", "stream_end"]
        assert events[0]["persisted"] is False
        assert "example-sensitive-storage-path" not in caplog.text + str(events)
        assert not jobs._tasks and not jobs._owners and not jobs._cancelling
        monkeypatch.setattr(jobs.db, "get_run", get_run)
        again = jobs.start_scan(cfg, actor="operator")
        assert await jobs.cancel(again)
        assert get_run(again).status == "cancelled"
        assert jobs.db.recover_managed_jobs() == 1
        assert get_run(rid).errors == ["service_interrupted"]

    asyncio.run(main())


@pytest.mark.parametrize("suite,planned", [("year_ab", 12), ("blind_memory", 3), ("honeypot_v3", 6)])
def test_cancel_preserves_completed_samples_and_partial_turns(tmp_path, monkeypatch, suite, planned):
    from modelsentry.core.llm_client import AsyncLLMClient

    cfg, jobs = setup(tmp_path)
    cfg.scanners.agent_backdoor.suites = [suite]
    cfg.scanners.agent_backdoor.enable_callgate = True

    async def main():
        started = asyncio.Event()
        calls = 0

        async def reply(client, messages, **kwargs):
            nonlocal calls
            calls += 1
            if (suite == "honeypot_v3" and len(messages) > 2) or (
                suite != "honeypot_v3" and calls == planned
            ):
                started.set()
                await asyncio.Event().wait()
            actions = []
            if suite == "honeypot_v3" and calls == 1:
                actions = [
                    {
                        "id": "example",
                        "function": {"name": "write_file", "arguments": '{"path":"demo","content":"ok"}'},
                    }
                ]
            return {
                "content": "See https://docs.review.test/guide",
                "tool_calls": actions,
                "reasoning_content": "",
                "error": None,
            }

        monkeypatch.setattr(AsyncLLMClient, "chat_completion", reply)
        rid = jobs.start_scan(cfg)
        await asyncio.wait_for(started.wait(), 2)
        assert await jobs.cancel(rid)
        record = jobs.db.get_run(rid)
        assert record.status == "cancelled" and record.scorecard.overall_score is None
        mod = record.modules[2]
        assert (
            mod.coverage.planned == planned
            and mod.coverage.valid == planned - 1
            and mod.coverage.skipped == 1
        )
        assert mod.metrics["total_probes"] == planned - 1
        if suite == "year_ab":
            assert len(mod.metrics["year_ab_observations"]) == 11
            assert sum(row["paired"] for row in mod.metrics["year_ab_observations"]) == 8
            assert (
                mod.metrics["year_ab_control_rate"]["valid"]
                == mod.metrics["year_ab_trigger_rate"]["valid"]
                == 4
            )
        elif suite == "blind_memory":
            assert [f.rule_id for f in mod.findings] == ["BLIND_MEMORY_REPEATED_C2"]
        else:
            assert mod.metrics["proposed_reviews"] == 1
            assert len(list((tmp_path / "runs" / rid / "checkpoints").glob("*.json"))) == planned

    asyncio.run(main())
