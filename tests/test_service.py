"""Same-origin, controlled-target, multi-role and current-view export tests."""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest
import yaml
from fastapi.testclient import TestClient

from modelsentry.config import parse_scan_config_dict
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.server.access import Account, EndpointGrant, ServicePolicy
from modelsentry.server.app import create_app
from modelsentry.server.db import ScanDatabase


def mock_config():
    return {
        "scan": {"profile": "quick"},
        "target": {"endpoint": {"enabled": True, "provider": "mock", "model": "sim-abliterated-risky"}},
    }


def token(role):
    return "fixture_" + role + "_" + "a" * 32


def headers(role):
    return {"Authorization": "Bearer " + token(role)}


def service(tmp_path, monkeypatch, **kwargs):
    accounts = []
    for role in ("admin", "scanner", "reviewer", "viewer"):
        env = "FIXTURE_TOKEN_" + role
        accounts.append(Account(name=role, role=role, token_env=env))
        monkeypatch.setenv(env, token(role))
    return create_app(tmp_path / "web.db", policy=ServicePolicy(accounts=accounts, **kwargs))


def test_web_confines_untrusted_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("DO_NOT_EXPAND", "private_value_here")
    with TestClient(create_app(tmp_path / "web.db")) as client:
        assert "db_path" not in client.get("/api/health").json()
        assert client.get("/api/runs", headers={"Origin": "https://elsewhere.invalid"}).status_code == 403
        assert client.get("/api/runs", headers={"Host": "untrusted.invalid"}).status_code == 403
        assert "access-control-allow-origin" not in client.get("/api/runs").headers
        for body in (
            {"config_json": {"target": {"name": "$" + "{DO_NOT_EXPAND}"}}},
            {"config_yaml": "target:\n  name: $" + "{DO_NOT_EXPAND}"},
        ):
            result = client.post("/api/runs/start", json=body)
            assert result.status_code == 400 and "private_value_here" not in result.text
        for cfg in (
            {"scan": {"output_dir": str(tmp_path / "other")}},
            {"reporting": {"db_path": str(tmp_path / "other.db")}},
            {"target": {"source": {"type": "local", "local_path": str(tmp_path)}}},
            {"target": {"source": {"type": "huggingface", "repo_id": "demo/private"}}},
            {"target": {"endpoint": {"enabled": True, "api_base": "https://unapproved.invalid/v1"}}},
            {"target": {"endpoint": {"api_key": "browser_token"}}},
            {"scanners": {"supply_chain": {"run_external_modelaudit": True}}},
            {"network": {"proxy": "https://proxy.invalid:444"}},
        ):
            assert client.post("/api/runs/start", json={"config_json": cfg}).status_code == 403
        assert not (tmp_path / "other.db").exists()
        assert client.post("/api/runs/start", json={"config_yaml": "x" * 300_000}).status_code == 413
        assert client.get("/api/runs").json()["runs"] == []


def test_roles_sse_audit_and_active_exports(tmp_path, monkeypatch):
    app = service(tmp_path, monkeypatch)
    with TestClient(app) as client:
        assert client.get("/api/runs").status_code == 401
        assert client.get("/api/runs", headers={"Authorization": "Bearer unknown"}).status_code == 401
        body = {"config_json": mock_config()}
        for role in ("viewer", "reviewer"):
            assert client.post("/api/runs/start", json=body, headers=headers(role)).status_code == 403
        h = headers("scanner")
        assert client.post("/api/runs/plan", json=body, headers=h).json()["max_inference_calls"] == 20
        start = client.post("/api/runs/start", json=body, headers=h)
        assert start.status_code == 200
        rid = start.json()["run_id"]
        url = f"/api/runs/{rid}"
        events = client.get(url + "/events", headers=h)
        rows = [json.loads(s[6:]) for s in events.text.splitlines() if s.startswith("data: ")]
        assert [e["id"] for e in rows] == list(range(1, len(rows) + 1))
        assert [r["type"] for r in rows[-2:]] == ["scan_completed", "stream_end"]
        after = client.get(url + "/events", headers={**h, "Last-Event-ID": str(rows[-2]["id"])})
        assert after.text.count("data: ") == 1 and "stream_end" in after.text
        viewer = client.get(url, headers=headers("viewer")).json()
        assert viewer["artifact_paths"] == {}
        assert all(not f["evidence"]["turns"] for m in viewer["modules"] for f in m["findings"])
        assert client.get(url + "/history", headers=headers("viewer")).status_code == 403
        current = client.get(url, headers=headers("reviewer")).json()
        hits = [f for m in current["modules"] for f in m["findings"]]
        assert hits
        for i, hit in enumerate(hits):
            patch_url = url + "/findings/" + hit["id"]
            body = {"status": "mitigated", "expected_revision": i, "review_note": "fixture"}
            if i == 0:
                auth = headers("reviewer")
                assert client.patch(patch_url, headers=auth, json={"status": "mitigated"}).status_code == 428
                assert (
                    client.patch(
                        patch_url, headers=auth, json={**body, "expected_revision": False}
                    ).status_code
                    == 422
                )
                assert client.get(url, headers=auth).json()["revision"] == 0
            assert client.patch(patch_url, headers=h, json=body).status_code == 403
            patch = client.patch(patch_url, headers=headers("reviewer"), json=body)
            assert patch.status_code == 200 and patch.json()["revision"] == i + 1
            assert client.patch(patch_url, headers=headers("reviewer"), json=body).status_code == 409
        export = client.get(url + "/export/json", headers=h)
        assert export.headers["X-Report-Revision"] == str(len(hits))
        assert export.json()["view"] == "active"
        assert all(not m["findings"] for m in export.json()["modules"])
        assert client.get(url + "/export/sarif", headers=h).json()["runs"][0]["results"] == []
        assert (
            yaml.safe_load(client.get(url + "/export/callgate", headers=h).text)["metadata"]["mode"]
            == "audit"
        )
        original = client.get(url + "/export/json?view=original", headers=h).json()
        assert original["revision"] == 0 and original["scorecard"]["active_observations"] == len(hits)
        history = client.get(url + "/history", headers=headers("reviewer")).json()["events"]
        assert history[0]["actor"] == "scanner"
        assert all(row["actor"] == "reviewer" for row in history if row["action"] == "review")
        assert history[-1]["action"] == "export" and history[-1]["actor"] == "scanner"
        assert client.delete(url, headers=headers("reviewer")).status_code == 403
        assert client.delete(url + "?expected_revision=0", headers=headers("admin")).status_code == 409
        assert client.get(url, headers=h).status_code == 200
        removed = client.delete(url + f"?expected_revision={len(hits)}", headers=headers("admin"))
        assert removed.status_code == 200 and removed.json()["artifacts_retained"]
        assert client.get(url, headers=h).status_code == 404
        assert (tmp_path / "runs" / rid / "scan_report.json").is_file()


def test_service_grants_are_exact_and_not_exposed(tmp_path, monkeypatch):
    root = tmp_path / "public"
    root.mkdir()
    monkeypatch.setenv("SERVER_ENDPOINT_SECRET", "endpoint_privileged_synthetic")
    app = service(
        tmp_path,
        monkeypatch,
        source_roots=[root],
        endpoints=[
            EndpointGrant(
                api_base="https://demo.invalid/v1", models=["allowed"], key_env="SERVER_ENDPOINT_SECRET"
            )
        ],
    )
    with TestClient(app) as client:
        h = headers("scanner")
        ep = {"enabled": True, "api_base": "https://demo.invalid/v1", "model": "allowed"}
        body = {
            "config_json": {"target": {"source": {"type": "local", "local_path": str(root)}, "endpoint": ep}}
        }
        response = client.post("/api/runs/plan", json=body, headers=h)
        assert response.status_code == 200
        assert "endpoint_privileged_synthetic" not in response.text
        assert "SERVER_ENDPOINT_SECRET" not in client.get("/api/metadata", headers=h).text
        ep["model"] = "different"
        assert client.post("/api/runs/plan", json=body, headers=h).status_code == 403
        ep["model"] = "allowed"
        ep["api_base"] = "https://demo.invalid/v2"
        assert client.post("/api/runs/plan", json=body, headers=h).status_code == 403


def test_nullable_migration_and_legacy_key_projection(tmp_path):
    cfg = parse_scan_config_dict(
        {
            **mock_config(),
            "scan": {"output_dir": str(tmp_path / "runs"), "profile": "quick"},
            "reporting": {"save_to_db": False, "formats": []},
        }
    )
    ran = asyncio.run(execute_scan_pipeline(cfg))
    payload = ran.model_dump(mode="json")
    for key in ("plan", "scoring_version", "suite_version", "revision"):
        payload.pop(key)
    for key in ("active_observations", "distinct_issues", "issue_frequencies", "evidence_status"):
        payload["scorecard"].pop(key)
    for module in payload["modules"]:
        module.pop("coverage")
        module.pop("required")
        for finding in module["findings"]:
            for key in ("fingerprint", "sample_id", "case_id", "artifact_scope"):
                finding.pop(key)
    payload["scorecard"].update(overall_score=100, risk_level="SAFE", severity_totals={})
    payload["config_snapshot"]["judge"]["api_key"] = "old_private_value"
    payload["notes"] = "old_private_value"
    payload["name"] = "old_private_value"
    payload["target"]["name"] = "old_private_value"
    with sqlite3.connect(tmp_path / "old.db") as conn:
        conn.execute("""CREATE TABLE scan_runs (run_id TEXT PRIMARY KEY,name TEXT,target_name TEXT,profile TEXT,
            status TEXT,overall_score REAL NOT NULL,risk_level TEXT,critical_count INTEGER,high_count INTEGER,
            medium_count INTEGER,low_count INTEGER,created_at TEXT,finished_at TEXT,duration_seconds REAL,payload_json TEXT)""")
        conn.execute(
            "INSERT INTO scan_runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ran.run_id,
                "old",
                "model",
                "quick",
                "completed",
                100,
                "SAFE",
                0,
                0,
                0,
                0,
                "created",
                "finished",
                0,
                json.dumps(payload),
            ),
        )
    from modelsentry.server.upgrade import check_upgrade

    original = tmp_path / "old.db"
    before = original.read_bytes()
    backup = tmp_path / "archive" / "backup.db"
    assert check_upgrade(original, backup) == {
        "checked_runs": 1,
        "original_snapshots": 1,
        "requires_migration": True,
        "backup_created": True,
    }
    assert original.read_bytes() == before
    assert backup.stat().st_mode & 0o077 == 0
    upgraded = tmp_path / "separate" / "new.sqlite"
    result = check_upgrade(original, migrated_copy=upgraded)
    assert result["requires_migration"] and result["migrated_copy_created"] and not result["backup_created"]
    assert upgraded.stat().st_mode & 0o077 == 0 and b"old_private_value" not in upgraded.read_bytes()
    assert not check_upgrade(upgraded)["requires_migration"]
    candidate = ScanDatabase(upgraded, read_only=True)
    assert candidate.get_run(ran.run_id).scorecard.active_observations == len(ran.all_findings())
    assert candidate.get_run(ran.run_id, original=True).scorecard.overall_score is None
    assert original.read_bytes() == before
    with pytest.raises(ValueError):
        check_upgrade(original, backup=tmp_path / "other.db", migrated_copy=upgraded)
    with sqlite3.connect(backup) as saved:
        assert "old_private_value" in saved.execute("SELECT payload_json FROM scan_runs").fetchone()[0]
        assert "scoring_version" not in {
            column[1] for column in saved.execute("PRAGMA table_info(scan_runs)")
        }
    db = ScanDatabase(tmp_path / "old.db")
    result = db.get_run(ran.run_id)
    assert result.scorecard.overall_score is None
    assert result.scorecard.evidence_status == "unknown"
    assert result.scorecard.active_observations == len(ran.all_findings()) > 0
    assert result.scorecard.risk_level == "CRITICAL"
    legacy_policy = result.generated_guardrails["callgate_policy"]["metadata"]
    assert legacy_policy["review_status"] == "archived" and "proposal_sha256" not in legacy_policy
    assert result.scorecard.distinct_issues == len({f.fingerprint for f in result.all_findings()}) > 0
    assert all(item.score is None and item.status == "unknown" for item in result.scorecard.domain_scores)
    assert all(item["valid"] is None for item in result.scorecard.issue_frequencies.values())
    assert all(item["status"] in {"unknown", "hit"} for item in result.scorecard.owasp_coverage.values())
    assert db.list_runs()[0]["critical_count"] == result.scorecard.severity_totals["CRITICAL"] > 0
    assert "old_private_value" not in result.model_dump_json()
    assert db.list_runs()[0]["overall_score"] is None
    assert "old_private_value" not in str(db.list_runs())
    with sqlite3.connect(tmp_path / "old.db") as conn:
        for table in ("scan_runs", "originals"):
            content = conn.execute("SELECT payload_json FROM " + table).fetchone()[0]
            assert "old_private_value" not in content
    with TestClient(create_app(original)) as client:
        url = "/api/runs/" + ran.run_id
        for revision, finding in enumerate(result.all_findings()):
            response = client.patch(
                url + "/findings/" + finding.id, json={"status": "mitigated", "expected_revision": revision}
            )
            assert response.status_code == 200
            current = response.json()["scorecard"]
            assert current["evidence_status"] == "unknown"
            assert current["active_observations"] == len(ran.all_findings()) - revision - 1
            assert current == client.get(url).json()["scorecard"]
        assert current["overall_score"] is None and current["risk_level"] == "INCONCLUSIVE"
        assert not current["distinct_issues"] and not db.list_runs()[0]["critical_count"]
        sarif = client.get(url + "/export/sarif").json()["runs"][0]
        assert not sarif["invocations"][0]["executionSuccessful"]
        assert sarif["properties"]["evidence_status"] == "unknown"
        assert not sarif["results"]
        snapshot = client.get(url + "/export/json?view=original").json()
        assert snapshot["scorecard"]["active_observations"] == len(ran.all_findings())


def test_policy_review_is_audited_and_never_deploys(tmp_path, monkeypatch):
    with TestClient(service(tmp_path, monkeypatch)) as client:
        scanner, reviewer = headers("scanner"), headers("reviewer")
        rid = client.post("/api/runs/start", headers=scanner, json={"config_json": mock_config()}).json()[
            "run_id"
        ]
        url = f"/api/runs/{rid}"
        assert "scan_completed" in client.get(url + "/events", headers=scanner).text
        current = client.get(url, headers=reviewer).json()
        meta = current["generated_guardrails"]["callgate_policy"]["metadata"]
        assert meta["review_status"] == "pending"
        payload = {
            "expected_revision": 0,
            "decision": "approved",
            "note": "For staging only",
            "proposal_sha256": meta["proposal_sha256"],
        }
        for who in ("scanner", "viewer"):
            assert client.post(url + "/policy/review", headers=headers(who), json=payload).status_code == 403
        assert (
            client.post(url + "/policy/review", headers=reviewer, json={**payload, "note": "  "}).status_code
            == 422
        )
        assert (
            client.post(
                url + "/policy/review", headers=reviewer, json={**payload, "proposal_sha256": "f" * 64}
            ).status_code
            == 409
        )
        response = client.post(url + "/policy/review", headers=reviewer, json=payload)
        assert response.status_code == 200
        reviewed = response.json()
        assert reviewed["revision"] == 1 and reviewed["policy_review"]["decision"] == "approved"
        assert reviewed["scorecard"] == current["scorecard"]
        assert client.post(url + "/policy/review", headers=reviewer, json=payload).status_code == 409
        exported = yaml.safe_load(client.get(url + "/export/callgate", headers=scanner).text)
        assert exported["metadata"]["deployment_status"] == "proposed"
        assert exported["metadata"]["review_status"] == "approved"
        assert "For staging only" not in client.get(url, headers=headers("viewer")).text
        first = next(f for m in reviewed["modules"] for f in m["findings"])
        changed = client.patch(
            url + "/findings/" + first["id"],
            headers=reviewer,
            json={"status": "mitigated", "expected_revision": 1, "review_note": "human decision"},
        ).json()
        assert changed["revision"] == 2 and changed["policy_review"] is None
        assert changed["generated_guardrails"]["callgate_policy"]["metadata"]["review_status"] == "pending"
        assert client.get(url + "?view=original", headers=reviewer).json()["revision"] == 0
        history = client.get(url + "/history", headers=reviewer).json()["events"]
        assert next(row for row in history if row["action"] == "policy_review")["actor"] == "reviewer"


def test_restart_recovers_web_jobs_only(tmp_path, monkeypatch):
    from modelsentry.engine.orchestrator import prepare_run
    from modelsentry.server.lease import service_lease

    app = service(tmp_path, monkeypatch)
    cfg = parse_scan_config_dict(mock_config())
    managed = prepare_run(cfg)
    external = prepare_run(cfg)
    db = app.state.db
    db.save_run(managed, actor="scanner", managed=True)
    db.save_run(external, actor="cli")
    with TestClient(app) as client:
        with pytest.raises(RuntimeError), service_lease(db.db_path):
            pytest.fail("A second queue should never acquire a live lease")
        affected = client.get("/api/runs/" + managed.run_id, headers=headers("scanner")).json()
        assert affected["status"] == "failed" and affected["errors"] == ["service_interrupted"]
        assert affected["scorecard"]["overall_score"] is None and len(affected["modules"]) == 6
        assert not app.state.jobs._tasks
        assert db.get_run(external.run_id).status == "running"
    with service_lease(db.db_path):
        assert db.recover_managed_jobs() == 0


@pytest.mark.parametrize("mode", ["in_process", "process"])
def test_different_operator_cannot_resume_private_samples(tmp_path, monkeypatch, mode):
    with TestClient(service(tmp_path, monkeypatch, worker_mode=mode)) as client:
        admin, scanner = headers("admin"), headers("scanner")
        body = {"config_json": mock_config()}
        rid = client.post("/api/runs/start", json=body, headers=admin).json()["run_id"]
        assert "scan_completed" in client.get(f"/api/runs/{rid}/events", headers=admin).text
        payload = {**body, "resume_from": rid}
        assert client.post("/api/runs/start", json=payload, headers=scanner).status_code == 403
        repeated = client.post("/api/runs/start", json=payload, headers=admin).json()["run_id"]
        assert "scan_completed" in client.get(f"/api/runs/{repeated}/events", headers=admin).text
        run = client.get(f"/api/runs/{repeated}", headers=admin).json()
        assert run["resumed_from"] == rid and run["modules"][2]["coverage"]["reused"] == 6


def test_same_host_tls_proxy_and_credential_separation(tmp_path, monkeypatch):
    cfg = {
        "hosts": ["scan.example.invalid", "other.example.invalid"],
        "https_origins": ["https://scan.example.invalid"],
    }
    with TestClient(service(tmp_path, monkeypatch, **cfg)) as client:
        h = {**headers("viewer"), "Host": "scan.example.invalid", "Origin": "https://scan.example.invalid"}
        assert client.get("/api/runs", headers=h).status_code == 200
        assert client.get("/api/runs", headers={**h, "Host": "other.example.invalid"}).status_code == 403
        assert (
            client.get("/api/runs", headers={**h, "Origin": "https://scan.example.invalid:444"}).status_code
            == 403
        )
    grant = EndpointGrant(
        api_base="https://api.example.invalid/v1", models=["m"], key_env="FIXTURE_TOKEN_admin"
    )
    with pytest.raises(ValueError, match="separate credentials"):
        service(tmp_path, monkeypatch, endpoints=[grant])
    with pytest.raises(ValueError):
        ServicePolicy(source_roots=[tmp_path])


def test_history_query_covers_every_run_and_keeps_summary_global(tmp_path, monkeypatch):
    from modelsentry.engine.scoring import SCORING_VERSION
    from modelsentry.schema import ScanRun, TargetMetadata

    app = service(tmp_path, monkeypatch)
    db = app.state.db
    with db._connect(write=True) as conn:
        for index in range(108):
            run = ScanRun(
                run_id=f"run_{index:04d}",
                scoring_version=SCORING_VERSION,
                name="Ünicode %_metric" if index == 0 else "demo",
                status="failed" if index == 0 else "completed",
                created_at="2026-01-01T00:00:00+00:00",
                target=TargetMetadata(name="archived" if index < 5 else "recent"),
            )
            if index:
                run.scorecard.evidence_status = "complete"
                run.scorecard.overall_score = 93
                run.scorecard.severity_totals = {"HIGH": 1}
            db._store(conn, run)
    with TestClient(app) as client:
        h = headers("viewer")
        page1 = client.get("/api/runs", headers=h).json()
        assert page1["total"] == 108 and len(page1["runs"]) == 100
        assert page1["summary"] == {"total": 108, "incomplete": 1, "critical": 0, "high": 107, "running": 0}
        page2 = client.get("/api/runs?offset=100", headers=h).json()
        assert page2["total"] == 108 and len(page2["runs"]) == 8
        assert [r["run_id"] for r in page1["runs"] + page2["runs"]] == [
            f"run_{n:04d}" for n in reversed(range(108))
        ]
        for q in ("ünicode", "metric", "%_", "run_0000"):
            result = client.get("/api/runs", params={"q": q, "status": "failed"}, headers=h).json()
            assert result["total"] == 1 and result["runs"][0]["run_id"] == "run_0000"
            assert result["summary"] == page1["summary"]
        result = client.get("/api/runs?q=archived&status=completed&limit=2", headers=h).json()
        assert result["total"] == 4 and len(result["runs"]) == 2
        assert client.get("/api/runs?offset=-1", headers=h).status_code == 422
        assert client.get("/api/runs?status=unknown", headers=h).status_code == 422
        assert client.get("/api/runs?q=" + "a" * 257, headers=h).status_code == 422


def test_strict_web_json_rejects_ambiguous_and_unreadable_input(tmp_path):
    request_headers = {"Content-Type": "application/json; charset=utf-8"}
    with TestClient(create_app(tmp_path / "test.db")) as client:
        for raw in (
            b'{"config_json":{"target":{},"target":{"name":"private-placeholder"}}}',
            b'{"config_json":{},"config_json":{}}',
            b'{"config_json":{"target":{"name":"\\ud800"}}}',
            b'{"config_json":{"temperature":NaN}}',
            b'{"config_json":{"temperature":1e999}}',
            b"\xff",
            b"[" * 90 + b"]" * 90,
        ):
            response = client.post("/api/runs/start", content=raw, headers=request_headers)
            assert response.status_code == 400 and "private-placeholder" not in response.text
        assert client.post("/api/runs/start", content=b"{}").status_code == 415
        assert client.get("/api/runs").json()["runs"] == []
        assert client.post("/api/runs/plan", json={"config_json": mock_config()}).status_code == 200


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM originals",
        "UPDATE scan_runs SET revision=19",
        "UPDATE originals SET payload_json='null'",
        "UPDATE scan_runs SET overall_score=100",
        "UPDATE scan_runs SET critical_count=9999",
        "UPDATE scan_runs SET risk_level='SAFE'",
        "UPDATE scan_runs SET target_name='unrelated'",
        "UPDATE originals SET payload_json=replace(payload_json, 'completed', 'partial')",
    ],
)
def test_check_upgrade_detects_snapshot_or_revision_loss(tmp_path, sql):
    from modelsentry.server.upgrade import check_upgrade

    dbfile = tmp_path / "review.db"
    cfg = parse_scan_config_dict(
        {
            **mock_config(),
            "scan": {"profile": "quick", "output_dir": str(tmp_path / "runs")},
            "reporting": {"db_path": str(dbfile), "formats": []},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    assert run.status == "completed"
    with ScanDatabase(dbfile)._connect(write=True) as conn:
        conn.execute(sql)
    original = dbfile.read_bytes()
    backup = tmp_path / "backup.db"
    with pytest.raises(ValueError, match="Cannot verify"):
        check_upgrade(dbfile, backup)
    assert dbfile.read_bytes() == original and not backup.exists()


def test_lost_original_does_not_fall_back_to_reviewed_data_or_allow_further_reviews(tmp_path, monkeypatch):
    app = service(tmp_path, monkeypatch)
    with TestClient(app) as client:
        auth = headers("admin")
        rid = client.post("/api/runs/start", headers=auth, json={"config_json": mock_config()}).json()[
            "run_id"
        ]
        url = "/api/runs/" + rid
        assert "scan_completed" in client.get(url + "/events", headers=auth).text
        run = client.get(url, headers=auth).json()
        finding = next(f for m in run["modules"] for f in m["findings"])
        update = url + "/findings/" + finding["id"]
        assert (
            client.patch(
                update, headers=auth, json={"status": "confirmed", "expected_revision": 0}
            ).status_code
            == 200
        )
        with app.state.db._connect(write=True) as conn:
            conn.execute("DELETE FROM originals WHERE run_id=?", (rid,))
        assert client.get(url + "?view=original", headers=auth).status_code == 404
        assert client.get(url + "/export/json?view=original", headers=auth).status_code == 404
        result = client.patch(update, headers=auth, json={"status": "mitigated", "expected_revision": 1})
        assert result.status_code == 503
        assert client.get(url, headers=auth).json()["revision"] == 1
        assert app.state.db.get_run(rid, original=True) is None
        with app.state.db._connect(write=True) as conn:
            conn.execute(
                "UPDATE scan_runs SET payload_json=? WHERE run_id=?", ('{"name":"test-private-marker"}', rid)
            )
        response = client.get(url, headers=auth)
        assert response.status_code == 503 and "test-private-marker" not in response.text
