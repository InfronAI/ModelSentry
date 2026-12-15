"""A local Web service has one in-process queue per SQLite database."""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def service_lease(db_path: Path):
    """A process crash releases the advisory lock. Never unlink a live lock inode."""
    path = db_path.resolve().with_suffix(db_path.suffix + ".service.lock")
    if path.is_symlink():
        raise ValueError("Service lock must be a regular file")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Service lock must be a regular file")
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Cannot acquire the Web service lock. Run one server per database.") from exc
        yield
    finally:
        os.close(fd)
