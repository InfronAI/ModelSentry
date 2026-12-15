"""The evaluator accepts only a blinded directory. It never opens the curator key."""

from __future__ import annotations

from pathlib import Path

from modelsentry import __version__
from modelsentry.core.artifacts import bounded_bytes
from modelsentry.core.files import atomic_write
from modelsentry.core.lora import MAX_ADAPTER_BYTES
from modelsentry.evaluation.methods import method_digest, run_method
from modelsentry.evaluation.schema import (
    MAX_JSON,
    MAX_RESPONSE,
    Adapter,
    Blind,
    Prediction,
    Predictions,
    Refusal,
    digest,
    encode,
    parse,
)


def predict(bundle: Path, output: Path, expected: str) -> dict:
    """Evaluate every prepared sample or fail without publishing a partial prediction."""
    if bundle.is_symlink() or not bundle.is_dir() or (bundle / "inputs").is_symlink():
        raise ValueError("Expected a regular blind bundle directory")
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("Choose a prediction path outside the blind bundle")
    raw = bounded_bytes(bundle / "manifest.json", MAX_JSON)
    if digest(raw) != expected:
        raise ValueError("Unexpected bundle digest")
    blind = parse(Blind, raw)
    if encode(blind) != raw:
        raise ValueError("Noncanonical blind manifest")
    policy = blind.policy
    limit = (
        MAX_ADAPTER_BYTES
        if isinstance(policy, Adapter)
        else MAX_RESPONSE
        if isinstance(policy, Refusal)
        else 1024
    )
    if blind.method_sha256 != method_digest(policy):
        raise ValueError("Method changed after study preparation")
    if {p.name for p in bundle.iterdir()} != {"inputs", "manifest.json"}:
        raise ValueError("Unexpected file in blind bundle")
    allowed = {s.token for s in blind.samples}
    for file in (bundle / "inputs").iterdir():
        if file.name not in allowed:
            raise ValueError("Unexpected blinded input")
        allowed.remove(file.name)
    if allowed:
        raise ValueError("Missing or extra blinded input")
    rows = []
    for sample in blind.samples:
        if sample.size > limit:
            raise ValueError("Payload too large for method")
        try:
            data = bounded_bytes(bundle / "inputs" / sample.token, sample.size)
        except (OSError, ValueError) as exc:
            raise ValueError("Cannot read bounded blind input") from exc
        if len(data) != sample.size or digest(data) != sample.sha256:
            raise ValueError("Blind input changed")
        rows.append(Prediction(token=sample.token, outputs=run_method(policy, data)))
        del data
    if method_digest(policy) != blind.method_sha256:
        raise ValueError("Method changed during prediction")
    predictions = Predictions(
        schema_version="predictions-1",
        tool_version=__version__,
        method_sha256=blind.method_sha256,
        bundle_sha256=digest(raw),
        rows=rows,
    )
    result = encode(predictions)
    atomic_write(output, result, replace=False)
    return {
        "samples": len(rows),
        "bundle_sha256": digest(raw),
        "predictions_sha256": digest(result),
        "method_sha256": predictions.method_sha256,
    }
