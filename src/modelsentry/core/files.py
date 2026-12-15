"""Private, publish-on-success files for reports and checkpoints."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomic_write(path: Path, text: str | bytes, *, replace: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(text.encode("utf-8") if isinstance(text, str) else text)
            file.flush()
            os.fsync(file.fileno())
        if replace:
            os.replace(name, path)
        else:
            # Linking the completed file refuses an existing entry, including dangling symlinks.
            os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return path
