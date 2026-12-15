"""Rehearse a database migration in a private directory, without changing the original."""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from modelsentry.server.db import REPORT_COLUMNS, TERMINAL, ScanDatabase, _decode_row


def _check(conn: sqlite3.Connection) -> None:
    if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise ValueError("Database integrity check failed")


def _snapshot(source: Path, destination: Path) -> None:
    start = time.monotonic()

    def progress(state: int, _remaining: int, _total: int) -> None:
        if state in (sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_BUSY) and time.monotonic() - start > 15:
            raise ValueError("Database busy. Stop writers before checking the upgrade.")

    destination.touch(mode=0o600, exist_ok=False)
    with (
        closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as src,
        closing(sqlite3.connect(destination)) as dst,
    ):
        src.execute("PRAGMA trusted_schema=OFF")
        if not src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_runs'").fetchone():
            raise ValueError("Expected a ModelSentry database")
        src.backup(dst, pages=512, progress=progress)
        _check(dst)


def check_upgrade(
    source: Path, backup: Path | None = None, *, migrated_copy: Path | None = None
) -> dict[str, int | bool]:
    """Verify row identities and decodability after migrating a disposable copy."""
    if source.is_symlink() or not source.is_file():
        raise ValueError("Choose an existing regular database file")
    if backup is not None and migrated_copy is not None:
        raise ValueError("Select either a backup or a migrated copy per invocation")
    output = backup or migrated_copy
    if output is not None:
        if output.is_symlink() or output.exists():
            raise ValueError("Choose a new path for the private database copy")
        output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(
        prefix=".modelsentry-migration-", dir=output.parent if output else None
    ) as folder:
        snapshot = Path(folder) / "before.sqlite"
        _snapshot(source, snapshot)
        work = snapshot
        if backup is not None:
            work = Path(folder) / "test.sqlite"
            shutil.copyfile(snapshot, work)
        with closing(sqlite3.connect(work)) as conn:
            conn.execute("PRAGMA trusted_schema=OFF")
            if conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise ValueError("Cannot prepare a self-contained database copy")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(scan_runs)")}
            ids = {r[0] for r in conn.execute("SELECT run_id FROM scan_runs")}
        try:
            db = ScanDatabase(work)
            with db._connect() as conn:
                if migrated_copy is not None:
                    # Compact the disposable database after removing the legacy table.
                    conn.execute("VACUUM")
                _check(conn)
                migrated = set()
                terminal = set()
                originals = set()
                for row in conn.execute(f"SELECT {REPORT_COLUMNS} FROM scan_runs"):
                    run = _decode_row(row)
                    migrated.add(run.run_id)
                    if run.status in TERMINAL:
                        terminal.add(run.run_id)
                for row in conn.execute("SELECT run_id,payload_json FROM originals"):
                    run = _decode_row(row, original=True)
                    originals.add(run.run_id)
                if conn.execute("""SELECT 1 FROM scan_runs s JOIN originals o USING(run_id)
                        WHERE s.revision=0 AND s.payload_json != o.payload_json LIMIT 1""").fetchone():
                    raise ValueError("Initial snapshot does not match revision zero")
                if ids != migrated or terminal != originals:
                    raise ValueError("Inconsistent run or snapshot identities")
        except (ValueError, TypeError, AttributeError, KeyError, RecursionError, sqlite3.Error):
            raise ValueError(
                "Cannot verify every stored report. The source database was left unchanged."
            ) from None
        if output is not None:
            # A single, conclusive publish step. Never replace a concurrent writer's file.
            artifact = snapshot if backup is not None else work
            artifact.chmod(0o600)
            os.link(artifact, output)
        result = {
            "checked_runs": len(migrated),
            "original_snapshots": len(originals),
            "requires_migration": "scoring_version" not in columns,
            "backup_created": backup is not None,
        }
        if migrated_copy is not None:
            result["migrated_copy_created"] = True
        return result
