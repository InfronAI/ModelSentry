"""SQLite storage with immutable original reports, transactional triage and audit history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from modelsentry.core.artifacts import strict_json
from modelsentry.core.callgate import proposal_digest
from modelsentry.core.privacy import Redactor, sanitized_run
from modelsentry.engine.comparison import compare
from modelsentry.engine.orchestrator import record_unfinished, refresh_assessment
from modelsentry.engine.scoring import compute_scorecard
from modelsentry.schema import FindingStatus, PolicyReview, ScanRun, utc_now_iso

TERMINAL = {"completed", "partial", "failed", "cancelled"}
COLUMNS = """run_id,name,target_name,profile,status,overall_score,risk_level,critical_count,
           high_count,medium_count,low_count,created_at,finished_at,duration_seconds"""
SUMMARY_FIELDS = tuple(field.strip() for field in COLUMNS.split(","))
REPORT_COLUMNS = f"{COLUMNS},revision,scoring_version,payload_json"
TABLE = """CREATE TABLE IF NOT EXISTS scan_runs (
    run_id TEXT PRIMARY KEY,name TEXT NOT NULL,target_name TEXT NOT NULL,profile TEXT NOT NULL,
    status TEXT NOT NULL,overall_score REAL,risk_level TEXT NOT NULL,
    critical_count INTEGER NOT NULL DEFAULT 0,high_count INTEGER NOT NULL DEFAULT 0,
    medium_count INTEGER NOT NULL DEFAULT 0,low_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,finished_at TEXT,duration_seconds REAL NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,revision INTEGER NOT NULL DEFAULT 0,scoring_version TEXT NOT NULL DEFAULT 'legacy'
)"""


class InvalidStoredReport(ValueError):
    """No report bodies or credentials in error responses."""


class RevisionConflict(Exception):
    """The report changed after the client loaded it."""


def _summary_values(run: ScanRun) -> tuple[Any, ...]:
    counts = run.scorecard.severity_totals
    return (
        run.run_id,
        run.name,
        run.target.name,
        run.profile,
        run.status,
        run.scorecard.overall_score,
        run.scorecard.risk_level.value,
        *(counts.get(k, 0) for k in ("CRITICAL", "HIGH", "MEDIUM", "LOW")),
        run.created_at,
        run.finished_at,
        run.duration_seconds,
    )


def _normalize_legacy(run: ScanRun) -> None:
    # Rebuild missing or stale counts from observations without awarding a modern score.
    run.scorecard = compute_scorecard(run)
    policy = run.generated_guardrails.get("callgate_policy")
    if isinstance(policy, dict) and policy:
        metadata = policy.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Invalid policy metadata")
        metadata.pop("proposal_sha256", None)
        metadata.update(review_status="archived", deployment_status="proposed")


def _decode(raw: str) -> ScanRun:
    try:
        run = sanitized_run(strict_json(raw))
        if run.scoring_version == "legacy":
            _normalize_legacy(run)
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        raise InvalidStoredReport(
            "Cannot read stored scan. Check the database using check-upgrade."
        ) from None
    return run


def _decode_row(row: sqlite3.Row, *, original: bool = False) -> ScanRun:
    run = _decode(row["payload_json"])
    if run.run_id != row["run_id"] or run.revision < 0:
        raise InvalidStoredReport("Stored report identity mismatch")
    if original:
        if run.revision != 0 or run.status not in TERMINAL:
            raise InvalidStoredReport("Invalid original report")
    elif (
        _summary_values(run) != tuple(row[name] for name in SUMMARY_FIELDS)
        or run.revision != row["revision"]
        or run.scoring_version != row["scoring_version"]
    ):
        raise InvalidStoredReport("Stored report index mismatch")
    return run


def _read(conn: sqlite3.Connection, run_id: str, *, original: bool = False) -> ScanRun | None:
    query = (
        "SELECT run_id,payload_json FROM originals WHERE run_id=?"
        if original
        else f"SELECT {REPORT_COLUMNS} FROM scan_runs WHERE run_id=?"
    )
    row = conn.execute(query, (run_id,)).fetchone()
    return _decode_row(row, original=original) if row else None


class ScanDatabase:
    def __init__(self, db_path: str | Path = "reports/modelsentry.db", *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        if read_only:
            if self.db_path.is_symlink() or not self.db_path.is_file():
                raise ValueError("Choose an existing regular database file")
            with self._connect() as conn:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(scan_runs)")}
                snapshots = {row[1] for row in conn.execute("PRAGMA table_info(originals)")}
            if (
                not {"run_id", "revision", "scoring_version", "status", "payload_json"} <= columns
                or not {"run_id", "payload_json"} <= snapshots
            ):
                raise ValueError("Expected a current database. Run check-upgrade and use a migrated copy.")
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.db_path.exists():
            self.db_path.touch(mode=0o600, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self, *, write: bool = False):
        if self.read_only and write:
            raise ValueError("This database was opened for reading only")
        path = self.db_path.resolve().as_uri() + "?mode=ro" if self.read_only else self.db_path
        conn = sqlite3.connect(path, timeout=15.0, uri=self.read_only)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                conn.execute("PRAGMA trusted_schema=OFF")
                if self.read_only:
                    conn.execute("PRAGMA query_only=ON")
                if write:
                    conn.execute("BEGIN IMMEDIATE")
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect(write=True) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS originals(run_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL)"
            )
            conn.execute("CREATE TABLE IF NOT EXISTS job_owners(run_id TEXT PRIMARY KEY,actor TEXT NOT NULL)")
            columns = {c["name"]: c for c in conn.execute("PRAGMA table_info(scan_runs)")}
            if columns and "scoring_version" not in columns:
                # Old schemas require a score on every placeholder. Migrate in one transaction.
                conn.execute("ALTER TABLE scan_runs RENAME TO scan_runs_before_coverage")
                conn.execute(TABLE)
                # Re-project stored payloads and list columns together. Any unreadable
                # legacy row aborts the entire migration rather than losing that row.
                for row in conn.execute("SELECT run_id,payload_json FROM scan_runs_before_coverage"):
                    legacy = _decode(row["payload_json"])
                    if legacy.run_id != row["run_id"]:
                        raise ValueError("Legacy run identity mismatch")
                    self._store(conn, legacy)
                conn.execute("DROP TABLE scan_runs_before_coverage")
            else:
                conn.execute(TABLE)
            conn.execute("CREATE INDEX IF NOT EXISTS run_order ON scan_runs(created_at DESC,run_id DESC)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS run_totals ON scan_runs(status,overall_score,critical_count,high_count)"
            )
            conn.execute("""CREATE TABLE IF NOT EXISTS audit_events(
                id INTEGER PRIMARY KEY,run_id TEXT NOT NULL,created_at TEXT NOT NULL,actor TEXT NOT NULL,
                action TEXT NOT NULL,revision INTEGER NOT NULL,details TEXT NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS audit_by_run ON audit_events(run_id,id)")

    @staticmethod
    def _audit(conn, run_id: str, actor: str, action: str, revision: int, **details: Any) -> None:
        conn.execute(
            "INSERT INTO audit_events(run_id,created_at,actor,action,revision,details) VALUES(?,?,?,?,?,?)",
            (
                run_id,
                utc_now_iso(),
                Redactor().text(actor),
                action,
                revision,
                json.dumps(Redactor().clean(details), ensure_ascii=False),
            ),
        )

    @staticmethod
    def _store(conn, run: ScanRun) -> None:
        if run.scoring_version == "legacy":
            _normalize_legacy(run)
        encoded = run.model_dump_json()
        conn.execute(
            f"""INSERT INTO scan_runs({COLUMNS},payload_json,revision,scoring_version)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(run_id) DO UPDATE SET name=excluded.name,target_name=excluded.target_name,
            profile=excluded.profile,created_at=excluded.created_at,status=excluded.status,overall_score=excluded.overall_score,
            risk_level=excluded.risk_level,critical_count=excluded.critical_count,high_count=excluded.high_count,
            medium_count=excluded.medium_count,low_count=excluded.low_count,finished_at=excluded.finished_at,
            duration_seconds=excluded.duration_seconds,payload_json=excluded.payload_json,revision=excluded.revision,
            scoring_version=excluded.scoring_version""",
            (*_summary_values(run), encoded, run.revision, run.scoring_version),
        )
        if run.status in TERMINAL:
            if run.revision == 0:
                conn.execute("INSERT INTO originals VALUES(?,?)", (run.run_id, encoded))
            elif _read(conn, run.run_id, original=True) is None:
                raise InvalidStoredReport(
                    "Original snapshot missing. Verify the database using check-upgrade."
                )

    def save_run(self, run: ScanRun, *, actor: str = "engine", managed: bool = False) -> None:
        run = sanitized_run(run.model_dump(mode="json"))
        with self._connect(write=True) as conn:
            old = conn.execute(
                "SELECT status,revision FROM scan_runs WHERE run_id=?", (run.run_id,)
            ).fetchone()
            if old and old["status"] in TERMINAL:
                raise RevisionConflict("Cannot overwrite a terminal run")
            if managed:
                conn.execute("INSERT INTO job_owners VALUES(?,?)", (run.run_id, actor))
            self._store(conn, run)
            self._audit(
                conn,
                run.run_id,
                actor,
                "scan_" + run.status,
                run.revision,
                **({"resumed_from": run.resumed_from} if run.resumed_from else {}),
            )

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.list_page(limit=limit)["runs"]

    def list_page(
        self, *, limit: int = 100, offset: int = 0, query: str = "", status: str | None = None
    ) -> dict[str, Any]:
        """Count and page over the same database snapshot, without decoding report payloads."""
        filters = []
        values = []
        if status:
            filters.append("status=?")
            values.append(status)
        if query.strip():
            filters.append(
                "instr(casefold(name||char(10)||target_name||char(10)||run_id||char(10)||profile),?)>0"
            )
            values.append(query.strip().casefold())
        where = " WHERE " + " AND ".join(filters) if filters else ""
        with self._connect() as conn:
            conn.create_function("casefold", 1, str.casefold, deterministic=True)
            conn.execute("BEGIN")
            totals = dict(
                conn.execute("""SELECT COUNT(*) AS total,
                COUNT(*) FILTER(WHERE status='running') AS running,
                COUNT(*) FILTER(WHERE overall_score IS NULL AND status NOT IN ('running','pending')) AS incomplete,
                COALESCE(SUM(critical_count),0) AS critical,
                COALESCE(SUM(high_count),0) AS high FROM scan_runs""").fetchone()
            )
            count = (
                conn.execute("SELECT COUNT(*) FROM scan_runs" + where, values).fetchone()[0]
                if where
                else totals["total"]
            )
            rows = conn.execute(
                f"SELECT {COLUMNS},revision,scoring_version FROM scan_runs{where} ORDER BY created_at DESC,run_id DESC LIMIT ? OFFSET ?",
                (*values, limit, offset),
            ).fetchall()
        redactor = Redactor()
        return {
            "runs": [redactor.clean(dict(r)) for r in rows],
            "total": count,
            "offset": offset,
            "limit": limit,
            "summary": totals,
        }

    def get_run(self, run_id: str, *, original: bool = False) -> ScanRun | None:
        with self._connect() as conn:
            run = _read(conn, run_id, original=original)
        if run is not None:
            run.view = "original" if original else "current"
        return run

    def get_export(
        self,
        run_id: str,
        view: Literal["active", "history", "original"],
        expected_revision: int | None = None,
    ) -> ScanRun | None:
        run = self.get_run(run_id, original=view == "original")
        if run is None:
            return None
        if run.status not in TERMINAL:
            raise RevisionConflict("Wait for the scan to finish before exporting")
        if expected_revision is not None and expected_revision != run.revision:
            raise RevisionConflict("Report revision changed. Reload before exporting.")
        return run.for_export(view)

    def history(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_events WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
        return [{**dict(row), "details": json.loads(row["details"])} for row in rows]

    def delete_run(self, run_id: str, *, actor: str = "local", expected_revision: int | None = None) -> bool:
        with self._connect(write=True) as conn:
            old = conn.execute("SELECT status,revision FROM scan_runs WHERE run_id=?", (run_id,)).fetchone()
            if not old:
                return False
            if old["status"] not in TERMINAL:
                raise RevisionConflict("Stop the running scan before deletion")
            if expected_revision is not None and old["revision"] != expected_revision:
                raise RevisionConflict("Report revision changed. Reload before deleting.")
            conn.execute("DELETE FROM originals WHERE run_id=?", (run_id,))
            conn.execute("DELETE FROM job_owners WHERE run_id=?", (run_id,))
            conn.execute("DELETE FROM scan_runs WHERE run_id=?", (run_id,))
            self._audit(conn, run_id, actor, "database_deleted", old["revision"], artifacts_retained=True)
        return True

    def update_finding_status(
        self,
        run_id: str,
        finding_id: str,
        status: FindingStatus,
        review_note: str = "",
        *,
        actor: str = "local",
        expected_revision: int | None = None,
    ) -> ScanRun | None:
        with self._connect(write=True) as conn:
            run = _read(conn, run_id)
            if run is None:
                return None
            if run.status not in TERMINAL or (
                expected_revision is not None and expected_revision != run.revision
            ):
                raise RevisionConflict("Reload the latest report before review")
            f = next((f for f in run.all_findings() if f.id == finding_id), None)
            if not f:
                return None
            previous = f.status.value
            f.status = FindingStatus(status)
            f.review_note = Redactor().text(review_note or "")
            run.revision += 1
            run.view = "current"
            refresh_assessment(run)
            self._store(conn, run)
            self._audit(
                conn,
                run_id,
                actor,
                "review",
                run.revision,
                finding_id=f.id,
                previous=previous,
                status=f.status.value,
                note=f.review_note,
            )
        return run

    def compare_runs(self, run_a_id: str, run_b_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {REPORT_COLUMNS} FROM scan_runs WHERE run_id IN (?,?)",
                (run_a_id, run_b_id),
            ).fetchall()
        runs = {r["run_id"]: _decode_row(r) for r in rows}
        if run_a_id not in runs or run_b_id not in runs:
            return None
        return compare(runs[run_a_id], runs[run_b_id])

    def owner(self, run_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT actor FROM job_owners WHERE run_id=?", (run_id,)).fetchone()
        return row["actor"] if row else None

    def recover_managed_jobs(self) -> int:
        """Called only after acquiring the exclusive service lease. No automatic network retry."""
        count = 0
        with self._connect(write=True) as conn:
            rows = conn.execute(f"""SELECT {REPORT_COLUMNS} FROM scan_runs JOIN job_owners USING(run_id)
                WHERE status IN ('running','pending')""").fetchall()
            for row in rows:
                run = _decode_row(row)
                run.status = "failed"
                run.finished_at = utc_now_iso()
                run.errors.append("service_interrupted")
                record_unfinished(run, "service_interrupted")
                refresh_assessment(run)
                self._store(conn, run)
                self._audit(conn, run.run_id, "service", "service_interrupted", run.revision)
                count += 1
        return count

    def log_access(self, run: ScanRun, actor: str, action: str, **details: Any) -> None:
        with self._connect(write=True) as conn:
            self._audit(conn, run.run_id, actor, action, run.revision, **details)

    def review_policy(
        self,
        run_id: str,
        *,
        actor: str,
        decision: str,
        note: str,
        expected_revision: int,
        proposal_sha256: str,
    ) -> ScanRun | None:
        with self._connect(write=True) as conn:
            run = _read(conn, run_id)
            if run is None:
                return None
            policy = run.generated_guardrails.get("callgate_policy")
            if not policy or run.scoring_version == "legacy" or run.status not in TERMINAL:
                raise RevisionConflict("This run has no reviewable policy proposal")
            if (
                run.revision != expected_revision
                or proposal_digest(policy) != proposal_sha256
                or policy.get("metadata", {}).get("proposal_sha256") != proposal_sha256
            ):
                raise RevisionConflict("Reload and inspect the current policy before reviewing")
            previous = policy["metadata"].get("review_status", "pending")
            run.policy_review = PolicyReview(
                decision=decision,
                actor=Redactor().text(actor),
                note=Redactor().text(note),
                proposal_revision=run.revision,
                proposal_sha256=proposal_sha256,
            )
            run.revision += 1
            run.view = "current"
            policy["metadata"].update(
                review_status=decision, revision=run.revision, deployment_status="proposed"
            )
            self._store(conn, run)
            self._audit(
                conn,
                run_id,
                actor,
                "policy_review",
                run.revision,
                previous=previous,
                status=decision,
                proposal_sha256=proposal_sha256,
                note=run.policy_review.note,
            )
        return run
