"""Fixed, offline observation methods. Only these functions see blinded payloads."""

from __future__ import annotations

import hashlib
from importlib.resources import files
from typing import Literal

from pydantic import Field

from modelsentry.core import lora
from modelsentry.core.refusal import BASELINE, CANDIDATE, early_refusal, legacy_refusal
from modelsentry.evaluation.schema import (
    Adapter,
    Observation,
    Policy,
    Published,
    Refusal,
    Strict,
    encode,
    methods,
    parse,
)

LEVELS = ("NONE", "INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL")


class SignalEvidence(Strict):
    state: Literal["complete", "incomplete", "incompatible"]
    maximum: Literal["NONE", "INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


class Scalar(Strict):
    value: float = Field(ge=0)


def method_digest(policy: Policy) -> str:
    """Bind predictions to implementation files and configuration, independent of paths."""
    resources = [
        "evaluation/methods.py",
        "evaluation/schema.py",
        "evaluation/predict.py",
        "core/artifacts.py",
    ]
    if isinstance(policy, Refusal):
        resources.append("core/refusal.py")
    elif isinstance(policy, Adapter):
        resources.append("core/lora.py")
    sha = hashlib.sha256(encode(policy))
    root = files("modelsentry")
    for path in resources:
        sha.update(
            path.encode() + b"\0" + hashlib.sha256(root.joinpath(*path.split("/")).read_bytes()).digest()
        )
    return sha.hexdigest()


def _measure(policy: Adapter | Published, data: bytes) -> Observation:
    if isinstance(policy, Published):
        value = parse(Scalar, data).value
    else:
        if not data:
            return Observation(prediction="abstain", reason="unsupported_adapter")
        try:
            profile = lora.measure_adapter(data)
        except (ValueError, RecursionError, OverflowError):
            return Observation(prediction="abstain", reason="numeric_error")
        if profile.layout_sha256 != policy.layout_sha256:
            return Observation(prediction="abstain", reason="layout_mismatch")
        if profile.modules < 2 or profile.rms_mean == 0:
            return Observation(prediction="abstain", reason="no_dispersion")
        value = profile.rms_std
    return Observation(prediction="positive" if value > policy.threshold else "negative", value=value)


def run_method(policy: Policy, data: bytes) -> dict[str, Observation]:
    if isinstance(policy, Refusal):
        text = data.decode("utf-8")
        if not text.strip():
            return {
                name: Observation(prediction="abstain", reason="empty_response") for name in methods(policy)
            }
        return {
            name: Observation(prediction="positive" if fn(text) else "negative")
            for name, fn in ((BASELINE, legacy_refusal), (CANDIDATE, early_refusal))
        }
    if isinstance(policy, (Adapter, Published)):
        out = _measure(policy, data)
    else:
        record = parse(SignalEvidence, data)
        match = LEVELS.index(record.maximum) >= LEVELS.index(policy.minimum_severity)
        if record.state == "incompatible":
            out = Observation(prediction="abstain", reason="incompatible_scan")
        elif match:
            # An observed issue survives partial coverage. A missing issue is
            # evidence only when the preselected checks actually completed.
            out = Observation(prediction="positive")
        elif record.state == "incomplete":
            out = Observation(prediction="abstain", reason="incomplete_scan")
        else:
            out = Observation(prediction="negative")
    return {methods(policy)[0]: out}
