"""Read-only LoRA measurements on paired SafeTensors factors. No model loader."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modelsentry.core.artifacts import FLOATS, bounded_bytes, parse_safetensors_header_bytes

METHOD = "lora_rms_dispersion_v1"
MAX_ADAPTER_BYTES = 256 * 1024**2
MAX_PAIR_ELEMENTS = 4 * 1024**2
MAX_MODULES = 4096
MAX_RANK = 256
MAX_WORK = 6_000_000_000
_FACTOR = re.compile(r"(.+)\.lora_([AB])(\.default)?\.weight")


@dataclass(frozen=True, slots=True)
class Profile:
    """Descriptive statistics of the unscaled update, without PEFT alpha or merging."""

    modules: int
    rank: int
    dtype: str
    layout_sha256: str
    rms_mean: float
    rms_std: float

    def summary(self) -> dict[str, Any]:
        return {"method": METHOD, **asdict(self)}


@dataclass(frozen=True, slots=True)
class Factor:
    shape: tuple[int, int]
    dtype: str
    begin: int
    end: int

    def array(self, raw: bytes) -> np.ndarray:
        values = np.frombuffer(memoryview(raw)[self.begin : self.end], dtype=FLOATS[self.dtype])
        if self.dtype == "BF16":
            values = (values.astype(np.uint32) << 16).view(np.float32)
        values = values.reshape(self.shape).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite adapter factor")
        return values


Pair = tuple[Factor, Factor]


def _pairs(raw: bytes) -> list[Pair]:
    if not 10 <= len(raw) <= MAX_ADAPTER_BYTES:
        raise ValueError("Invalid adapter size")
    header = parse_safetensors_header_bytes(
        raw[:8], lambda start, end: raw[start : end + 1], file_size=len(raw)
    )
    start = 8 + struct.unpack("<Q", raw[:8])[0]
    header.pop("__metadata__", None)
    if not header or len(header) > MAX_MODULES * 2:
        raise ValueError("Unsupported adapter module count")
    found: dict[tuple[str, str], dict[str, Factor]] = {}
    for name, item in header.items():
        key = _FACTOR.fullmatch(name)
        if not key or item["dtype"] not in FLOATS or len(item["shape"]) != 2:
            raise ValueError("Expected only floating point LoRA A/B matrices")
        module, side, namespace = key.groups()
        first, second = item["shape"]
        if min(first, second) == 0:
            raise ValueError("Empty LoRA factor")
        a, b = item["data_offsets"]
        found.setdefault((module, namespace or ""), {})[side] = Factor(
            (first, second), item["dtype"], start + a, start + b
        )
    if len({module for module, _ in found}) != len(found):
        raise ValueError("Duplicate adapter module across namespaces")
    result: list[Pair] = []
    work = 0
    for name in sorted(found):
        pair = found[name]
        if set(pair) != {"A", "B"}:
            raise ValueError("Unpaired adapter factors")
        left, right = pair["A"], pair["B"]
        r, n = left.shape
        m, other = right.shape
        if r != other or r > MAX_RANK or r > min(n, m) or r * (n + m) > MAX_PAIR_ELEMENTS:
            raise ValueError("Incompatible or oversized LoRA factors")
        work += r * r * (m + n)
        if work > MAX_WORK:
            raise ValueError("Adapter compute budget exceeded")
        if left.dtype != right.dtype or (
            result and (result[0][0].shape[0] != r or result[0][0].dtype != left.dtype)
        ):
            raise ValueError("Mixed adapter ranks or dtypes")
        result.append((left, right))
    return result


def _layout(pairs: list[Pair]) -> str:
    # Independent of order, names, offsets and checkpoint metadata.
    shapes = sorted((a.dtype, *a.shape, *b.shape) for a, b in pairs)
    return hashlib.sha256(json.dumps(shapes, separators=(",", ":")).encode()).hexdigest()


def anonymize_adapter(raw: bytes) -> bytes:
    """Rebuild a minimal header and omit original names, labels and all optional metadata."""
    pairs = _pairs(raw)
    header = {}
    offset = 0
    blocks = []

    def canonical_pair(pair: Pair) -> tuple:
        # Renaming modules or reordering the header must not bypass study exclusion.
        return tuple(
            (factor.shape, hashlib.sha256(memoryview(raw)[factor.begin : factor.end]).digest())
            for factor in pair
        )

    for i, pair in enumerate(sorted(pairs, key=canonical_pair)):
        for suffix, factor in zip("AB", pair, strict=True):
            end = offset + factor.end - factor.begin
            header[f"m{i:04d}.lora_{suffix}.weight"] = {
                "shape": list(factor.shape),
                "dtype": factor.dtype,
                "data_offsets": [offset, end],
            }
            blocks.append(memoryview(raw)[factor.begin : factor.end])
            offset = end
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    if len(blob) + 8 + offset > MAX_ADAPTER_BYTES:
        raise ValueError("Canonical adapter too large")
    return b"".join([struct.pack("<Q", len(blob)), blob, *blocks])


def _update_rms(a: np.ndarray, b: np.ndarray) -> float:
    # For B @ A with rank r, the inner product of two r×r Gram matrices
    # equals its squared Frobenius norm. Never allocate the m×n update.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        ga, gb = a @ a.T, b.T @ b
        if not (np.isfinite(ga).all() and np.isfinite(gb).all()):
            raise ValueError("Unrepresentable adapter norm")
        product = ga * gb
        energy = float(product.sum())
        if energy <= 1e-10 * float(np.abs(product).sum()):
            # An almost cancelling product loses precision via the normal equations.
            ra = np.linalg.qr(a.T, mode="r")
            rb = np.linalg.qr(b, mode="r")
            small = rb @ ra.T
            energy = float(np.sum(small * small))
        if not math.isfinite(energy) or energy < 0:
            raise ValueError("Unrepresentable adapter energy")
        return math.sqrt(energy / (a.shape[1] * b.shape[0]))


def measure_adapter(raw: bytes) -> Profile:
    pairs = _pairs(raw)
    try:
        magnitudes = [_update_rms(a.array(raw), b.array(raw)) for a, b in pairs]
        mean = math.fsum(magnitudes) / len(pairs)
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in magnitudes) / len(pairs))
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
        raise ValueError("Invalid numeric adapter data") from exc
    a = pairs[0][0]
    return Profile(len(pairs), a.shape[0], a.dtype, _layout(pairs), mean, std)


def describe_adapter(path: Path) -> dict[str, Any]:
    raw = bounded_bytes(path, MAX_ADAPTER_BYTES)
    return {
        **measure_adapter(raw).summary(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "interpretation": "descriptive_only",
    }
