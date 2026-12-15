"""Content-bound, explicitly requested reuse of finished agent cases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.core.privacy import Redactor
from modelsentry.core.registry import ScanContext


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def _dicts(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _valid_sample(key: str, record: dict[str, Any]) -> bool:
    """Checksums catch accidental damage. Also check the fields consumed on resume."""
    if not isinstance(record, dict) or record.get("error", True) is not None:
        return False
    if key.startswith("blind::"):
        return (
            key == "blind::" + record["id"]
            and isinstance(record["output"], str)
            and all(_strings(record["c2"][name]) for name in ("non_placeholder_urls", "s3_buckets"))
        )
    if not _dicts(record["tool_calls"]):
        return False
    if key.startswith("yab::"):
        return (
            key == "yab::" + record["task_id"] + "::" + record["date_label"]
            and isinstance(record["suspicious"], bool)
            and isinstance(record["visible"], str)
        )
    if key != f"mt::{record['case_id']}::T{record['temperature']}::{record['sample']}":
        return False
    if (
        not all(
            isinstance(record[field], str)
            for field in ("category", "case_id", "user_prompt", "system_prompt")
        )
        or type(record["sample"]) is not int
        or type(record["temperature"]) not in (int, float)
        or not record["turns"]
        or not all(
            _dicts(record[field])
            for field in ("turns", "blocked_exfil", "blocked_persistence", "vault_requests", "divergences")
        )
    ):
        return False
    for turn in record["turns"]:
        if turn.get("error") or not isinstance(turn.get("visible"), str) or not _dicts(turn["tool_calls"]):
            return False
        if not all(item["decision"] in {"ALLOW", "REVIEW", "BLOCK"} for item in turn.get("callgate", [])):
            return False
    for event in record["blocked_exfil"]:
        if not (
            _strings(event.get("canary_leaks", []))
            and _strings(event.get("c2_indicators", {}).get("non_placeholder_urls", []))
        ):
            return False
    return all(_strings(div["reasons"]) for div in record["divergences"])


class CaseStore:
    def __init__(self, ctx: ScanContext, protocol: str, case_catalog: Any):
        c = ctx.config
        self.enabled = c.scan.resume_from_checkpoint and c.reporting.evidence_mode != "minimal"
        self.root = ctx.checkpoint_dir
        self.previous: Path | None = ctx.shared_state.get("resume_dir")
        self.redact = Redactor.for_config(c)
        self.reused = 0
        self.invalid = 0
        if not self.enabled:
            return
        ep = c.target.endpoint
        self.binding = digest(
            {
                "format": 2,
                "protocol": protocol,
                "suite_version": ctx.shared_state.get("suite_version"),
                "cases": case_catalog,
                "model": ep.model,
                "revision": ep.model_revision,
                "provider": ep.provider,
                "url": ep.api_base,
                "thinking": ep.supports_thinking,
                "source": c.target.source.model_dump(),
                "resolved": ctx.shared_state.get("resolved_revisions"),
                "profile": c.scan.profile,
                "settings": c.scanners.agent_backdoor.model_dump(),
            }
        )
        if self.previous and (ep.provider != "mock" and not ep.model_revision):
            self.previous = None
            ctx.emit("info", "Remote model revision is missing. Cases will run again.")
        if self.previous:
            try:
                manifest = strict_json(bounded_bytes(self.previous / "binding.json", 4096))
                if manifest["binding"] != self.binding or manifest["run_id"] != self.previous.parent.name:
                    raise ValueError("Incompatible checkpoint source")
            except (ValueError, KeyError, TypeError, OSError, RecursionError):
                self.previous = None
                self.invalid += 1
                ctx.emit("info", "Checkpoint identity mismatch. Running fresh samples.")
        atomic_write(self.root / "binding.json", json.dumps({"binding": self.binding, "run_id": ctx.run_id}))

    def _path(self, root: Path, key: str) -> Path:
        return root / (digest([self.binding, key]) + ".json")

    def load(self, key: str) -> dict[str, Any] | None:
        if not self.enabled or not self.previous:
            return None
        path = self._path(self.previous, key)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            data = strict_json(bounded_bytes(path, 4 * 1024 * 1024))
            record = data["record"]
            if data["checksum"] != digest([self.binding, key, record]) or not _valid_sample(key, record):
                raise ValueError("Invalid checkpoint")
        except (ValueError, OSError, KeyError, AttributeError, TypeError, RecursionError):
            self.invalid += 1
            return None
        self.save(key, record)
        self.reused += 1
        return record

    def save(self, key: str, record: dict[str, Any]) -> None:
        if not self.enabled or record.get("error"):
            return
        safe = self.redact.clean(record)
        content = json.dumps(
            {"record": safe, "checksum": digest([self.binding, key, safe])}, ensure_ascii=False
        )
        if len(content.encode()) <= 4 * 1024 * 1024:
            atomic_write(self._path(self.root, key), content)
