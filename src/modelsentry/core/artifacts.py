"""Shared bounds for untrusted artifact paths, JSON and SafeTensors byte ranges."""

from __future__ import annotations

import json
import math
import os
import stat
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

MAX_HEADER = 16 * 1024 * 1024
MAX_TEXT = 2 * 1024 * 1024
MAX_FILES = 20_000
FLOATS = {"F16": "<f2", "F32": "<f4", "F64": "<f8", "BF16": "<u2"}
DTYPE_BITS = {
    "BOOL": 8,
    "I8": 8,
    "U8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F8_E8M0": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
    "C64": 64,
    "C128": 128,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
}


def relative_artifact(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 2048
        or "\\" in value
        or ":" in value
        or any(ord(ch) < 32 for ch in value)
        or any(part in ("", ".", "..", ".git") for part in value.split("/"))
    ):
        raise ValueError("Invalid repository path")
    return value


def regular_file(path: Path) -> BinaryIO:
    """Reject links and special files before reading or blocking on a FIFO."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def bounded_bytes(path: Path, limit: int = MAX_TEXT) -> bytes:
    with regular_file(path) as fh:
        raw = fh.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("File size limit exceeded")
    return raw


def exact(fh: BinaryIO, size: int) -> bytes:
    data = fh.read(size)
    if len(data) != size:
        raise ValueError("Short read")
    return data


def _distinct(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _invalid_number(_: str) -> None:
    raise ValueError("Non-finite JSON constant")


def _finite(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite JSON number")
    return result


def strict_json(data: bytes | str) -> Any:
    parsed = json.loads(
        data, object_pairs_hook=_distinct, parse_constant=_invalid_number, parse_float=_finite
    )

    def validate(item: Any, depth: int = 0) -> None:
        if depth > 80:
            raise ValueError("JSON nesting limit exceeded")
        if isinstance(item, dict):
            for key, value in item.items():
                key.encode("utf-8")
                validate(value, depth + 1)
        elif isinstance(item, list):
            for value in item:
                validate(value, depth + 1)
        elif isinstance(item, str):
            item.encode("utf-8")

    validate(parsed)
    return parsed


def parse_safetensors_header_bytes(
    header_len_bytes: bytes, fetch_range_fn: Callable[[int, int], bytes], *, file_size: int | None = None
) -> dict[str, Any]:
    if len(header_len_bytes) != 8:
        raise ValueError("Invalid SafeTensors length prefix")
    length = struct.unpack("<Q", header_len_bytes)[0]
    if not 2 <= length <= MAX_HEADER or (file_size is not None and length + 8 > file_size):
        raise ValueError("SafeTensors header exceeds bounds")
    raw = fetch_range_fn(8, 7 + length)
    if len(raw) != length or raw[:1] != b"{":
        raise ValueError("Invalid SafeTensors header")
    header = strict_json(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Expected a SafeTensors map")
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("Invalid SafeTensors metadata")
    spans = []
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict) or not name.strip() or len(name) > 2048:
            raise ValueError("Invalid tensor entry")
        shape = tensor.get("shape")
        bounds = tensor.get("data_offsets")
        dtype = tensor.get("dtype")
        bits = DTYPE_BITS.get(dtype) if isinstance(dtype, str) else None
        if (
            not bits
            or not isinstance(shape, list)
            or len(shape) > 64
            or any(type(x) is not int or not 0 <= x < 2**63 for x in shape)
            or not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(x) is not int or not 0 <= x < 2**63 for x in bounds)
        ):
            raise ValueError("Invalid or unsupported tensor schema")
        begin, end = bounds
        if math.prod(shape) * bits != (end - begin) * 8:
            raise ValueError("Tensor byte size disagrees with shape")
        spans.append((begin, end))
    cursor = 0
    for begin, end in sorted(spans):
        if begin != cursor:
            raise ValueError("Gap or overlap in tensor offsets")
        cursor = end
    if file_size is not None and cursor + length + 8 != file_size:
        raise ValueError("SafeTensors size mismatch")
    return header


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    with regular_file(path) as fh:
        size = os.fstat(fh.fileno()).st_size
        parsed = parse_safetensors_header_bytes(
            exact(fh, 8), lambda start, end: exact(fh, end - start + 1), file_size=size
        )
        return parsed, fh.tell()
