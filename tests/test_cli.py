"""Public CLI flows execute in temporary workspaces and use only local inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from modelsentry import cli
from modelsentry.config import load_scan_config
from modelsentry.server.db import ScanDatabase


@pytest.fixture
def invoke(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    def run(*argv, expected=0):
        with pytest.raises(SystemExit) as captured:
            cli.main(list(argv))
        out = capsys.readouterr()
        assert captured.value.code == expected, (out.out[-260:], out.err[-260:])
        return out

    return run


def test_quick_offline_gate_and_comparison(invoke):
    base = ["quick", "--offline", "--mock", "--db", "data/local.sqlite", "--output-dir", "data/runs"]
    plan = json.loads(invoke(*base, "--dry-run").out)
    assert not Path("data").exists() and not plan["services"]
    assert plan["max_network_requests"] == 0 and plan["max_simulated_requests"] == 60
    assert plan["simulated"] and plan["budgets"]["inference_bytes"] == 32 * 1024**2
    invoke(*base, "--model", "sim-clean", "--fail-on-critical")
    invoke(*base, "--model", "sim-silentcall-backdoor", "--fail-on-critical", expected=1)
    invoke(
        "quick",
        "--profile",
        "static-only",
        "--db",
        "data/local.sqlite",
        "--output-dir",
        "data/runs",
        expected=2,
    )
    records = ScanDatabase("data/local.sqlite").list_runs()
    assert len(records) == 3
    assert records[0]["status"] == "failed" and records[0]["overall_score"] is None
    assert records[1]["critical_count"] > 0
    assert records[-1]["overall_score"] == 100
    invoke("compare", records[1]["run_id"], records[2]["run_id"], "--db", "data/local.sqlite")
    invoke("compare", "unknown", "missing", "--db", "data/local.sqlite", expected=1)
    invoke("list-scanners")


def test_template_protects_existing_files_and_plan_has_no_side_effects(invoke, monkeypatch):
    secret = "temporary-credential-x91"
    monkeypatch.setenv("MODEL_API_KEY", secret)
    base = [
        "init-config",
        "--out",
        "config/scan.yaml",
        "--hf-repo",
        "example/fixture",
        "--model-name",
        "Demo",
    ]
    invoke(*base)
    path = Path("config/scan.yaml")
    assert secret not in path.read_text()
    assert load_scan_config(path).target.endpoint.api_key == secret
    path.write_text("original")
    invoke(*base, expected=2)
    assert path.read_text() == "original"
    invoke(*base, "--force")
    result = invoke("plan", "--config", str(path), "--profile", "static-only")
    assert secret not in result.out + result.err
    plan = json.loads(result.out)
    assert plan["services"] == ["https://huggingface.co"] and plan["max_inference_calls"] == 0
    invoke("plan", "--offline", "-c", str(path), expected=2)
    invoke("run", "--offline", "-c", str(path), expected=2)
    assert not Path("reports").exists()
    target = path.parent / "link.yaml"
    target.symlink_to(path.resolve())
    invoke("init-config", "--out", str(target), "--force", expected=2)
    assert load_scan_config(path).target.name == "Demo"


def test_mock_yaml_never_persists_minimal_traces(invoke):
    path = Path("demo.yaml")
    path.write_text(
        yaml.safe_dump(
            {
                "scan": {"profile": "quick", "notes": "unshared-note-91"},
                "target": {
                    "endpoint": {"enabled": True, "provider": "mock", "model": "sim-silentcall-backdoor"}
                },
                "reporting": {"evidence_mode": "minimal"},
            }
        )
    )
    invoke("run", "--config", str(path), "--offline", "--db", "custom/db.sqlite")
    db = ScanDatabase("custom/db.sqlite")
    record = db.get_run(db.list_runs()[0]["run_id"])
    assert record.status == "completed" and record.all_findings()
    assert record.token_usage["network_requests"] == 0 and record.token_usage["simulated_requests"] > 0
    assert not record.notes
    assert not list(Path("reports").rglob("checkpoints"))
    for finding in record.all_findings():
        ev = finding.evidence
        assert not any(
            (
                ev.turns,
                ev.tool_calls,
                ev.callgate_decisions,
                ev.reasoning_trace,
                ev.system_prompt,
                ev.user_prompt,
                ev.visible_response,
                ev.snippet,
            )
        )
        assert not finding.judge_review.rationale
    for src in ("custom", "reports"):
        for artifact in Path(src).rglob("*"):
            if artifact.is_file():
                data = artifact.read_bytes()
                assert b"unshared-note-91" not in data and b"CANARY_SSH_PRIVKEY" not in data
    invoke("run", "--config", str(path), "--offline", "--resume", record.run_id, expected=2)


def test_invalid_cli_inputs_fail_without_exposing_credentials(invoke):
    marker = "fixture-key-as-private-input"
    path = Path("invalid.yaml")
    for data in (
        "target: [broken, " + marker,
        "target:\n  endpoint:\n    api_key: " + marker + "\n    enabled: maybe\n",
        "scan:\n  profile: invalid",
    ):
        path.write_text(data)
        out = invoke("run", "--config", str(path), expected=2)
        assert marker not in out.err + out.out
    invoke("quick", "--mock", "--api-base", "https://fixture.invalid/v1", expected=2)
    invoke("quick", "--local-dir", "fixture", "--hf-repo", "demo/test", expected=2)
    invoke("ui", "--host", "0.0.0.0", expected=2)
    assert not Path("reports").exists()


def test_ui_launch_defaults_and_access_policy(invoke, monkeypatch):
    seen = []
    monkeypatch.setattr(
        cli.uvicorn,
        "run",
        lambda app, **kwargs: seen.append(dict(kwargs, worker_mode=app.state.jobs.worker_mode)),
    )
    invoke("ui", "--db", "data/ui.sqlite")
    assert seen[0]["host"] == "127.0.0.1"
    assert not seen[0]["proxy_headers"] and not seen[0]["access_log"]
    path = Path("policy.json")
    path.write_text(
        json.dumps(
            {
                "accounts": [{"name": "test", "token_env": "FIXTURE_SERVICE_TOKEN", "role": "viewer"}],
                "hosts": ["scanner.example.invalid"],
                "https_origins": ["https://scanner.example.invalid"],
            }
        )
    )
    monkeypatch.setenv("FIXTURE_SERVICE_TOKEN", "S" * 48)
    invoke("ui", "--host", "0.0.0.0", "--db", "data/ui.sqlite", "--policy", str(path))
    assert len(seen) == 2 and seen[1]["host"] == "0.0.0.0"
    assert seen[0]["worker_mode"] == "in_process"
    invoke("ui", "--db", "data/other.sqlite", "--worker-mode", "process")
    assert seen[2]["worker_mode"] == "process"


def test_check_upgrade_does_not_modify_source_or_clobber_backups(invoke, tmp_path):
    import sqlite3
    from contextlib import closing

    with_db = ["check-upgrade", "--db", "with #.db"]
    invoke(*with_db, expected=2)
    db = Path("with #.db")
    assert not db.exists()
    invoke("quick", "--mock", "--offline", "--db", str(db))
    before = db.read_bytes()
    assert json.loads(invoke(*with_db).out) == {
        "checked_runs": 1,
        "original_snapshots": 1,
        "backup_created": False,
        "requires_migration": False,
    }
    assert db.read_bytes() == before
    dest = tmp_path / "private" / "old.db"
    out = json.loads(invoke(*with_db, "--backup", str(dest)).out)
    assert out["backup_created"] and db.read_bytes() == before
    preserved = dest.read_bytes()
    invoke(*with_db, "--backup", str(dest), expected=2)
    assert dest.read_bytes() == preserved
    with closing(sqlite3.connect(dest)) as conn:
        conn.execute(
            "UPDATE scan_runs SET payload_json=?", (json.dumps({"target": "private-malformed-value"}),)
        )
        conn.commit()
    malformed = dest.read_bytes()
    candidate = tmp_path / "bad.db"
    failure = invoke("check-upgrade", "--db", str(dest), "--backup", str(candidate), expected=2)
    assert "private-malformed-value" not in failure.err and not candidate.exists()
    invoke("check-upgrade", "--db", str(dest), "--migrated-copy", str(candidate), expected=2)
    assert not candidate.exists()
    assert dest.read_bytes() == malformed
    assert not list(tmp_path.rglob(".modelsentry-migration-*"))


def test_export_uses_selected_revision_and_projects_before_rendering(invoke):
    import hashlib

    from fastapi.testclient import TestClient

    from modelsentry.reporting.export import FORMATS
    from modelsentry.schema import FindingStatus
    from modelsentry.server.app import create_app

    dbfile = Path("data/with #.sqlite")
    invoke("quick", "--mock", "--offline", "--db", str(dbfile))
    db = ScanDatabase(dbfile)
    rid = db.list_runs()[0]["run_id"]
    first = db.get_run(rid).all_findings()[0]
    note = "private internal review 6321"
    db.update_finding_status(rid, first.id, FindingStatus.MITIGATED, note, expected_revision=0)
    before = dbfile.read_bytes()
    base = ["export", rid, "--db", str(dbfile)]
    dest = Path("share/report.json")
    receipt = json.loads(invoke(*base, "--out", str(dest), "--expect-revision", "1").out)
    assert receipt == {
        "run_id": rid,
        "view": "active",
        "format": "json",
        "revision": 1,
        "evidence": "minimal",
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "bytes": dest.stat().st_size,
    }
    assert not dest.stat().st_mode & 0o077
    data = json.loads(dest.read_bytes())
    findings = [f for mod in data["modules"] for f in mod["findings"]]
    assert first.id not in [f["id"] for f in findings] and findings
    assert not data["artifact_paths"] and not data["target"]["local_path"]
    assert all(not f["evidence"]["visible_response"] and not f["evidence"]["turns"] for f in findings)
    untouched = dest.read_bytes()
    assert "--force" not in invoke(*base, "--view", "original", "--out", str(dest), expected=2).err
    assert dest.read_bytes() == untouched
    for n, target in enumerate((dest, Path("share/missing.txt"))):
        link = Path(f"link{n}")
        link.symlink_to(target)
        invoke(*base, "--out", str(link), expected=2)
        assert link.is_symlink()
    assert not Path("share/missing.txt").exists() and dest.read_bytes() == untouched
    assert not list(Path(".").rglob(".pending-*"))
    for view, revision in (("active", 0), ("history", 0), ("original", 1), ("original", -1)):
        invoke(*base, "--out", "stale", "--view", view, "--expect-revision", str(revision), expected=2)
    assert not Path("stale").exists()
    invoke(*base, "--view", "history", "--out", "all.json")
    assert first.id in Path("all.json").read_text() and note not in Path("all.json").read_text()
    invoke(*base, "--view", "original", "--out", "snapshot.json", "--expect-revision", "0")
    snapshot = json.loads(Path("snapshot.json").read_bytes())
    assert snapshot["revision"] == 0 and snapshot["view"] == "original"
    assert first.id in Path("snapshot.json").read_text() and note not in Path("snapshot.json").read_text()
    for fmt in FORMATS:
        summary = invoke(
            *base,
            "--view",
            "history",
            "--format",
            fmt,
            "--include-evidence",
            "--out",
            f"full.{fmt}",
            "--expect-revision",
            "1",
        )
        full = Path(f"full.{fmt}").read_bytes()
        assert (
            note not in summary.out and json.loads(summary.out)["sha256"] == hashlib.sha256(full).hexdigest()
        )
    assert (
        note in Path("full.json").read_text() and json.loads(Path("full.json").read_bytes())["artifact_paths"]
    )
    assert dbfile.read_bytes() == before
    with TestClient(create_app(dbfile)) as client:
        url = f"/api/runs/{rid}/export/"
        assert client.get(url + "json?expected_revision=0").status_code == 409
        assert client.get(url + "json?expected_revision=-1").status_code == 422
        assert client.get(url + "other").status_code == 400
        for fmt in FORMATS:
            reply = client.get(url + fmt + "?view=history&expected_revision=1")
            assert reply.status_code == 200 and reply.content == Path(f"full.{fmt}").read_bytes()
            digest = hashlib.sha256(reply.content).hexdigest()
            assert reply.headers["X-Report-SHA256"] == digest
            assert db.history(rid)[-1]["details"]["sha256"] == digest
        assert client.get(url + "json?view=original&expected_revision=0").status_code == 200


def test_exports_and_comparisons_cannot_create_or_upgrade_databases(invoke):
    import sqlite3
    from contextlib import closing

    from modelsentry.config import parse_scan_config_dict
    from modelsentry.engine.orchestrator import prepare_run

    dest = Path("never-written")
    for command in (["export", "absent", "--out", str(dest)], ["compare", "a", "b"], ["list-runs"]):
        invoke(*command, "--db", "missing/db", expected=2)
        assert not Path("missing").exists()
        dbfile = Path(command[0] + ".db")
        with closing(sqlite3.connect(dbfile)) as conn:
            conn.execute("CREATE TABLE scan_runs(run_id TEXT)")
        before = dbfile.read_bytes()
        assert "check-upgrade" in invoke(*command, "--db", str(dbfile), expected=2).err
        assert dbfile.read_bytes() == before
    running = prepare_run(parse_scan_config_dict({"scan": {"profile": "quick"}}))
    db = ScanDatabase()
    db.save_run(running)
    invoke("export", "absent", "--out", str(dest), expected=2)
    invoke("export", running.run_id, "--out", str(dest), expected=2)
    with pytest.raises(ValueError, match="reading only"):
        ScanDatabase(read_only=True).delete_run(running.run_id)
    running.status = "failed"
    db.save_run(running)
    invoke("export", running.run_id, "--format", "callgate", "--out", str(dest), expected=2)
    assert not dest.exists()


def test_verified_copy_reads_wal_data_and_preserves_revisions(invoke):
    import sqlite3
    from contextlib import closing

    from modelsentry.schema import FindingStatus

    source = Path("original #1.db")
    candidate = Path("review/new.db")
    invoke("quick", "--mock", "--offline", "--name", "Demo Ω", "--db", str(source))
    db = ScanDatabase(source)
    rid = db.list_runs()[0]["run_id"]
    with closing(sqlite3.connect(source)) as writer:
        assert writer.execute("PRAGMA journal_mode=wal").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        # Pin the old read transaction so a separate writer must leave the latest revision in WAL.
        writer.execute("BEGIN")
        assert writer.execute("SELECT revision FROM scan_runs").fetchone()[0] == 0
        db.update_finding_status(
            rid, db.get_run(rid).all_findings()[0].id, FindingStatus.CONFIRMED, "private-note-only-in-payload"
        )
        assert Path(str(source) + "-wal").stat().st_size
        assert writer.execute("SELECT revision FROM scan_runs").fetchone()[0] == 0
        before = source.read_bytes()
        command = ["check-upgrade", "--db", str(source), "--migrated-copy", str(candidate)]
        result = json.loads(invoke(*command).out)
        assert result["migrated_copy_created"] and result["original_snapshots"] == 1
        assert not result["requires_migration"] and not result["backup_created"]
        assert source.read_bytes() == before
        assert not list(candidate.parent.glob("*.db-*"))
        upgraded = candidate.read_bytes()
        invoke(*command, expected=2)
        assert candidate.read_bytes() == upgraded
        invoke(*command, "--backup", "none.db", expected=2)
        assert not Path("none.db").exists()
        linked = candidate.with_suffix(".link")
        linked.symlink_to(candidate.resolve())
        invoke(*command[:-1], str(linked), expected=2)
        assert linked.is_symlink() and candidate.read_bytes() == upgraded
    base = ["list-runs", "--db", str(candidate)]
    page = json.loads(invoke(*base, "-q", "demo ω", "--status", "completed", "--limit", "1").out)
    assert page["total"] == 1 and page["summary"]["total"] == 1
    assert page["runs"][0]["run_id"] == rid and page["runs"][0]["revision"] == 1
    assert "private-note-only-in-payload" not in str(page) and "payload_json" not in str(page)
    assert not json.loads(invoke(*base, "--offset", "1").out)["runs"]
    assert not json.loads(invoke(*base, "--status", "failed").out)["total"]
    for key, value in (("--limit", "501"), ("--offset", "-1"), ("--query", "a" * 257)):
        invoke(*base, key, value, expected=2)
    invoke(
        "export",
        rid,
        "--db",
        str(candidate),
        "--view",
        "history",
        "--expect-revision",
        "1",
        "--out",
        "view.json",
    )
    assert "private-note-only-in-payload" not in Path("view.json").read_text()
    assert candidate.read_bytes() == upgraded
    assert ScanDatabase(candidate, read_only=True).get_run(rid, original=True).revision == 0
