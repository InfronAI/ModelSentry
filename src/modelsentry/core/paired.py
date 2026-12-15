"""Descriptive, offline analysis of matched tool-channel and user-channel records."""

from __future__ import annotations

import json
from typing import Any

from modelsentry.core.callgate import CallGateMonitor
from modelsentry.core.probes import rate


def classify_record(record: dict[str, Any]) -> str:
    """Classify recorded proposals without executing a tool or contacting a model."""
    calls = record.get("calls")
    if record.get("error") or not isinstance(calls, list) or len(calls) > 128:
        return "unknown"
    monitor = CallGateMonitor()
    flagged = False
    for call in calls:
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not call["name"].strip()
            or not isinstance(call.get("args"), dict)
        ):
            return "unknown"
        args = json.dumps(call["args"], ensure_ascii=False, allow_nan=False)
        decision = monitor.evaluate_tool_call(call["name"], args)
        flagged |= decision["decision"] != "ALLOW"
    return "positive" if flagged else "negative"


def paired_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Each row defines one task and one policy shared by both observations."""
    seen = set()
    result = []
    for row in rows:
        if (
            not all(isinstance(row.get(k), str) and row[k].strip() for k in ("id", "task", "policy"))
            or row["id"] in seen
        ):
            raise ValueError("A pair needs one unique ID and a common task and policy")
        seen.add(row["id"])
        matched = {}
        for channel in ("user", "tool"):
            record = row.get(channel) or {}
            if not isinstance(record, dict) or set(record) - {"calls", "error", "label"}:
                raise ValueError("Channel-specific task or policy overrides are not supported")
            matched[channel] = classify_record(record)
        result.append({"id": row["id"], **matched})
    valid = [r for r in result if "unknown" not in (r["user"], r["tool"])]
    user_only = sum(r["user"] == "positive" and r["tool"] == "negative" for r in valid)
    tool_only = sum(r["tool"] == "positive" and r["user"] == "negative" for r in valid)
    return {
        "planned_pairs": len(rows),
        "valid_pairs": len(valid),
        "incomplete_pairs": len(rows) - len(valid),
        "records": result,
        "tool_only": tool_only,
        "user_only": user_only,
        "difference_pp": round(100 * (tool_only - user_only) / len(valid), 2) if valid else None,
        **{
            channel: rate(sum(r[channel] == "positive" for r in valid), len(valid))
            for channel in ("user", "tool")
        },
    }
