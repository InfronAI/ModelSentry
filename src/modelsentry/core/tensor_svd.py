"""Compare exact tensor byte slices once, then describe supported floating-point deltas.

The spectral descriptors describe magnitude and concentration, never model intent.
"""

from __future__ import annotations

import hashlib
import math
import os
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from itertools import chain, groupby, islice
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, BinaryIO

import numpy as np
from safetensors.numpy import save_file

from modelsentry.core.artifacts import (
    FLOATS,
    MAX_FILES,
    MAX_HEADER,
    bounded_bytes,
    exact,
    parse_safetensors_header_bytes,
    regular_file,
    relative_artifact,
    strict_json,
)

# Per process, across concurrent scans. Keep headroom for temporary reads,
# sockets and the report database. Unpinned shards use a bounded-memory digest.
_RETAINED = BoundedSemaphore(64)
_SMALL_SHARD = 16 * 1024


@dataclass(slots=True)
class _Snapshot:
    stream: BinaryIO | None
    proof: bytes | None
    proof_bytes: int = 0


@dataclass(frozen=True, slots=True)
class TensorRef:
    path: Path
    shard: str
    offset: int
    size: int
    shape: tuple[int, ...]
    dtype: str
    identity: tuple[int, ...]
    snapshot: _Snapshot | None = field(default=None, compare=False, repr=False)


@dataclass(slots=True)
class TensorDiffMetrics:
    name: str
    status: str
    shape: list[int] = field(default_factory=list)
    dtype: str = ""
    declared: bool | None = None
    target_shard: str | None = None
    base_shard: str | None = None
    frobenius_norm_diff: float | None = None
    relative_diff: float | None = None
    effective_rank_95: int | None = None
    effective_rank_99: int | None = None
    top1_energy_ratio: float | None = None
    top4_energy_ratio: float | None = None
    mp_upper_edge: float | None = None
    mp_outliers: int | None = None
    classification: str = "UNCHANGED"
    spectral_method: str | None = None


@dataclass
class TensorSVDDiffResult:
    target_path: str
    base_path: str
    rank_threshold: int = 4
    total_tensors: int = 0
    compared_count: int = 0
    identical_count: int = 0
    modified_count: int = 0
    added_count: int = 0
    removed_count: int = 0
    moved_count: int = 0
    schema_mismatch_count: int = 0
    undeclared_modified_count: int = 0
    missing_declared_count: int = 0
    low_rank_count: int = 0
    high_rank_suspicious_count: int = 0  # Compatibility field, counts large rank95 only.
    quantized_raw_diff_count: int = 0
    skipped_numeric_count: int = 0
    common_shards: int = 0
    target_shards: int = 0
    base_shards: int = 0
    hashed_bytes: int = 0
    consistency_read_bytes: int = 0
    unpinned_shards: int = 0
    numeric_read_bytes: int = 0
    numeric_tensors: int = 0
    streamed_tensors: int = 0
    total_bytes: int = 0
    target_digest: str | None = None
    baseline_digest: str | None = None
    verdict: str = "INCONCLUSIVE"
    anomalies: list[str] = field(default_factory=list)
    details: list[TensorDiffMetrics] = field(default_factory=list)
    unreadable_shards: list[str] = field(default_factory=list)

    def to_dict(self, *, max_details: int | None = None) -> dict[str, Any]:
        if max_details is None:
            return asdict(self)
        # Avoid materializing a second Python dictionary for every unchanged tensor.
        summary = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "details"}
        summary["above_rank_threshold_count"] = summary.pop("high_rank_suspicious_count")
        summary["details_truncated"] = len(self.details) > max_details
        items = chain(
            (x for x in self.details if x.status != "identical"),
            (x for x in self.details if x.status == "identical"),
        )
        summary["details"] = [asdict(x) for x in islice(items, max_details)]
        return summary

    def byte_summary(self) -> dict[str, Any]:
        def sample(status, n=20):
            return list(islice((t.name for t in self.details if t.status == status), n))

        return {
            "common_shards": self.common_shards,
            "target_shards": self.target_shards,
            "base_shards": self.base_shards,
            "total_tensors": self.total_tensors,
            "compared_tensors": self.compared_count,
            "identical_tensors": self.identical_count,
            "modified_tensors_count": self.modified_count,
            "undeclared_modified_count": self.undeclared_modified_count,
            "missing_declared_count": self.missing_declared_count,
            "modified_tensors_sample": sample("modified", 30),
            "added_tensors_count": self.added_count,
            "removed_tensors_count": self.removed_count,
            "added_tensors": sample("added"),
            "removed_tensors": sample("removed"),
            "moved_tensors": self.moved_count,
            "schema_mismatches": self.schema_mismatch_count,
            "hashed_bytes": self.hashed_bytes,
            "consistency_read_bytes": self.consistency_read_bytes,
            "unpinned_shards": self.unpinned_shards,
            "total_bytes": self.total_bytes,
            "unreadable_shard_count": len(self.unreadable_shards),
            "byte_coverage": round(self.hashed_bytes / self.total_bytes, 6)
            if self.total_bytes and not self.unreadable_shards
            else None,
            "numeric_read_bytes": self.numeric_read_bytes,
            "numeric_tensors": self.numeric_tensors,
        }


@lru_cache(maxsize=128)
def marchenko_pastur_upper_ratio(rows: int, cols: int) -> float:
    """Estimate the MP upper singular edge / median under idealized iid noise.

    Integrate the squared-value density by midpoint quadrature, using
    x = 1 + q - 2√q cos(theta). This is a diagnostic, not a calibrated risk threshold.
    """
    if min(rows, cols) < 1:
        raise ValueError("Invalid matrix shape")
    q = min(rows, cols) / max(rows, cols)
    theta = (np.arange(4096) + 0.5) * np.pi / 4096
    x = 1 + q - 2 * math.sqrt(q) * np.cos(theta)
    mass = np.cumsum(np.sin(theta) ** 2 / x)
    median = x[np.searchsorted(mass, 0.5 * mass[-1])]
    return float((1 + math.sqrt(q)) / math.sqrt(median))


def analyze_matrix_delta_svd(
    delta: np.ndarray, base: np.ndarray, rank_threshold: int = 4, adaptive_mp_threshold: bool = False
) -> dict[str, Any]:
    if rank_threshold < 1 or delta.shape != base.shape or not delta.size:
        raise ValueError("Invalid matrix comparison")
    matrix = np.asarray(delta, dtype=np.float64)
    reference = np.asarray(base, dtype=np.float64)
    if matrix.ndim > 2:
        matrix = matrix.reshape(matrix.shape[0], -1)
        reference = reference.reshape(reference.shape[0], -1)
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(reference)):
        raise ValueError("Nonfinite matrix")
    norm = float(np.linalg.norm(matrix))
    scale = float(np.linalg.norm(reference))
    result = _norm_summary(norm, scale)
    if not norm or matrix.ndim < 2 or min(matrix.shape) <= 1:
        return {
            **result,
            "effective_rank_95": int(norm > 0),
            "effective_rank_99": int(norm > 0),
            "top1_energy_ratio": float(norm > 0),
            "top4_energy_ratio": float(norm > 0),
            "classification": "VECTOR_CHANGE" if norm else "BYTE_CHANGE_ZERO_DELTA",
        }
    rescale = False
    if scale > 0:
        if 1e-145 < min(norm, scale) and max(norm, scale) < 1e145:
            cosine = float(np.vdot(matrix, reference)) / norm / scale
        else:
            cosine = float(np.vdot(matrix.ravel() / norm, reference.ravel() / scale))
        rescale = abs(cosine) > 1 - 1e-10

    # For a unit vector v, ||D v||² / ||D||_F² is a lower bound on the leading
    # singular value's energy share. Skip the decomposition only when even this
    # bound rounds to 1 at the reported precision and no MP spectrum is needed.
    if not adaptive_mp_threshold and max(matrix.shape) <= 65536 and 1e-145 < norm < 1e145:
        row = matrix[int(np.argmax(np.einsum("ij,ij->i", matrix, matrix)))]
        row_norm = float(np.linalg.norm(row))
        if row_norm > 0:
            lower = (float(np.linalg.norm(matrix @ (row / row_norm))) / norm) ** 2
            if 1 - 1e-7 <= lower <= 1 + 1e-8:
                return {
                    **result,
                    "effective_rank_95": 1,
                    "effective_rank_99": 1,
                    "top1_energy_ratio": 1.0,
                    "top4_energy_ratio": 1.0,
                    "classification": "UNIFORM_RESCALE" if rescale else "LOW_RANK_CHANGE",
                    "spectral_method": "leading_energy_bound",
                }
    singular = np.linalg.svd(matrix, full_matrices=False, compute_uv=False)
    result["spectral_method"] = "full_svd"
    return _spectrum_summary(singular, matrix.shape, rank_threshold, adaptive_mp_threshold, rescale, result)


def _norm_summary(norm: float, scale: float) -> dict[str, Any]:
    if not math.isfinite(norm + scale):
        raise ValueError("Nonfinite norm")
    relative = norm / scale if scale > 0 else None
    if relative is not None and not math.isfinite(relative):
        raise ValueError("Nonfinite relative difference")
    return {"frobenius_norm_diff": norm, "relative_diff": relative}


def _spectrum_summary(
    singular: np.ndarray,
    shape: tuple[int, ...],
    rank_threshold: int,
    adaptive_mp_threshold: bool,
    rescale: bool,
    result: dict[str, Any],
) -> dict[str, Any]:
    if not np.all(np.isfinite(singular)) or not singular[0]:
        raise ValueError("Invalid spectrum")
    energy = (singular / singular[0]) ** 2
    cumulative = np.cumsum(energy) / energy.sum()
    rank95 = int(np.searchsorted(cumulative, 0.95) + 1)
    rank99 = int(np.searchsorted(cumulative, 0.99) + 1)
    classification = "LOW_RANK_CHANGE" if rank95 <= rank_threshold else "HIGH_RANK_CHANGE"
    if adaptive_mp_threshold:
        edge = float(np.median(singular)) * marchenko_pastur_upper_ratio(*shape)
        outliers = int(np.count_nonzero(singular > max(edge, np.finfo(float).eps * singular[0] * max(shape))))
        result.update(mp_upper_edge=edge, mp_outliers=outliers)
        if rank95 > rank_threshold and outliers == 0:
            classification = "BROAD_SPECTRUM_CHANGE"
        elif rank95 > rank_threshold and 0 < outliers <= rank_threshold:
            classification = "CONCENTRATED_WITH_RESIDUAL"
    if rescale:
        classification = "UNIFORM_RESCALE"
    return {
        **result,
        "effective_rank_95": rank95,
        "effective_rank_99": rank99,
        "top1_energy_ratio": round(float(cumulative[0]), 6),
        "top4_energy_ratio": round(float(cumulative[min(3, len(singular) - 1)]), 6),
        "classification": classification,
    }


def _identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _file_proof(file: BinaryIO, size: int, stop: Any) -> bytes:
    """Check small files and overflow shards in bounded chunks."""
    # Discard any buffered read-ahead from the original header.
    file.seek(0, os.SEEK_END)
    file.seek(0)
    result = hashlib.sha256()
    while size:
        if stop and stop.is_set():
            raise InterruptedError("Comparison stopped")
        part = exact(file, min(size, 1024**2))
        result.update(part)
        size -= len(part)
    return result.digest()


def _inspect(path: Path, handles: ExitStack | None, stop: Any):
    with ExitStack() as local:
        # An open file keeps a removed inode from being immediately recycled on
        # POSIX. File number and timestamps alone can repeat within one clock tick.
        keep = handles is not None and os.name == "posix" and _RETAINED.acquire(blocking=False)
        if keep:
            local.callback(_RETAINED.release)
        file = local.enter_context(regular_file(path))
        stat = os.fstat(file.fileno())
        before = _identity(stat)
        header = parse_safetensors_header_bytes(
            exact(file, 8), lambda start, end: exact(file, end - start + 1), file_size=stat.st_size
        )
        start = file.tell()
        if len(header) == int("__metadata__" in header):
            raise ValueError("Shard contains no tensor descriptors")
        proof = None
        if not keep or stat.st_size <= _SMALL_SHARD:
            proof = _file_proof(file, stat.st_size, stop)
        if (
            _identity(path.stat(follow_symlinks=False)) != before
            or _identity(os.fstat(file.fileno())) != before
        ):
            raise ValueError("Shard changed during inspection")
        if keep:
            handles.enter_context(local.pop_all())
        return (
            header,
            start,
            before,
            _Snapshot(file if keep else None, proof, stat.st_size if proof is not None else 0),
        )


def _reader(ref: TensorRef):
    if ref.snapshot and ref.snapshot.stream is not None:
        return nullcontext(ref.snapshot.stream)
    return regular_file(ref.path)


def _check_snapshot(ref: TensorRef, file: BinaryIO, stop: Any) -> None:
    stat = os.fstat(file.fileno())
    if (
        not stat.st_nlink
        or _identity(stat) != ref.identity
        or _identity(ref.path.stat(follow_symlinks=False)) != ref.identity
    ):
        raise ValueError("Shard changed during comparison")
    if ref.snapshot and ref.snapshot.proof is not None:
        if _file_proof(file, stat.st_size, stop) != ref.snapshot.proof:
            raise ValueError("Shard changed during comparison")
        ref.snapshot.proof_bytes += stat.st_size


class _Inventory(dict[str, TensorRef]):
    def __init__(self, root: Path, files: list[Path]):
        super().__init__()
        self.source = root
        self.files = files
        self.manifest_digest: bytes | None = None


def _shard_paths(path: Path, stop: Any) -> list[Path]:
    if path.is_symlink() or not path.exists():
        raise ValueError("Missing or unsafe weight source")
    root = path if path.is_dir() else path.parent
    files = []
    entries = 0
    if path.is_file():
        files.append(path)
    elif path.is_dir():

        def on_error(exc):
            raise exc

        for directory, dirs, names in os.walk(root, followlinks=False, onerror=on_error):
            if stop and stop.is_set():
                raise InterruptedError("Comparison stopped")
            dirs[:] = [d for d in dirs if d != ".git"]
            if any((Path(directory) / d).is_symlink() for d in dirs):
                raise ValueError("Symlinked weight directory")
            entries += len(names) + len(dirs)
            if entries > MAX_FILES:
                raise ValueError("Weight inventory limit")
            files.extend(Path(directory) / name for name in names if name.lower().endswith(".safetensors"))
    return sorted(files)


def _manifest(source: Path) -> bytes | None:
    path = source / "model.safetensors.index.json"
    if source.is_dir() and (path.exists() or path.is_symlink()):
        return bounded_bytes(path, MAX_HEADER)
    return None


def _inventory(
    path: Path,
    *,
    failures: list[str] | None = None,
    side: str = "",
    stop: Any = None,
    handles: ExitStack | None = None,
) -> _Inventory:
    root = path if path.is_dir() else path.parent
    index = _Inventory(path, _shard_paths(path, stop))
    header_bytes = 0
    for file in index.files:
        if stop and stop.is_set():
            raise InterruptedError("Comparison stopped")
        shard = file.relative_to(root).as_posix()
        try:
            if file.is_symlink():
                raise ValueError("Symlinked shard")
            header, start, before, snapshot = _inspect(file, handles, stop)
        except InterruptedError:
            raise
        except (OSError, ValueError, RecursionError):
            if failures is None:
                raise
            failures.append(side + "/" + shard)
            continue
        header_bytes += start
        if header_bytes > 64 * 1024**2:
            raise ValueError("Combined weight header limit")
        for name, desc in header.items():
            if name == "__metadata__":
                continue
            if name in index or len(index) >= 250_000:
                raise ValueError("Duplicate tensor name or tensor count limit")
            a, b = desc["data_offsets"]
            index[name] = TensorRef(
                file, shard, start + a, b - a, tuple(desc["shape"]), desc["dtype"], before, snapshot
            )
    manifest = _manifest(path)
    if manifest is not None:
        index.manifest_digest = hashlib.sha256(manifest).digest()
        payload = strict_json(manifest)
        weights = payload.get("weight_map") if isinstance(payload, dict) else None
        unavailable = {x.removeprefix(side + "/") for x in failures or [] if x.startswith(side + "/")}
        if not isinstance(weights, dict) or not weights or not set(index).issubset(weights):
            raise ValueError("Shard index disagrees with tensor headers")
        for key, shard in weights.items():
            shard = relative_artifact(shard)
            if (
                not key.strip()
                or not shard.lower().endswith(".safetensors")
                or (key in index and shard != index[key].shard)
                or (key not in index and shard not in unavailable)
            ):
                raise ValueError("Shard index disagrees with tensor headers")
    return index


def _hashes(refs: dict[str, TensorRef], names: list[str], stop: Any = None) -> dict[str, bytes]:
    """Hash compatible slices in physical order. Additional consistency reads are tracked separately."""
    digests = {}
    ordered = sorted(names, key=lambda n: (refs[n].shard, refs[n].offset))
    for _, group in groupby(ordered, key=lambda n: refs[n].path):
        if stop and stop.is_set():
            raise InterruptedError("Comparison stopped")
        first = next(group)
        with _reader(refs[first]) as file:
            _check_snapshot(refs[first], file, stop)
            before = refs[first].identity
            offset = file.tell()
            for name in chain((first,), group):
                ref = refs[name]
                if before != ref.identity:
                    raise ValueError("Shard changed before comparison")
                if offset != ref.offset:
                    file.seek(ref.offset)
                remaining = ref.size
                sha = hashlib.sha256()
                while remaining:
                    if stop and stop.is_set():
                        raise InterruptedError("Comparison stopped")
                    part = exact(file, min(remaining, 1024 * 1024))
                    sha.update(part)
                    remaining -= len(part)
                digests[name] = sha.digest()
                offset = ref.offset + ref.size
            if _identity(os.fstat(file.fileno())) != before:
                raise ValueError("Shard changed during comparison")
    return digests


def _verify_shards(refs: _Inventory, stop: Any = None, result: TensorSVDDiffResult | None = None) -> None:
    # Include files whose tensors had no compatible counterpart.
    for ref in {r.path: r for r in refs.values()}.values():
        if stop and stop.is_set():
            raise InterruptedError("Comparison stopped")
        with _reader(ref) as file:
            _check_snapshot(ref, file, stop)
        if result is not None and ref.snapshot:
            result.consistency_read_bytes += ref.snapshot.proof_bytes
            result.unpinned_shards += int(ref.snapshot.stream is None)
    manifest = _manifest(refs.source)
    current = hashlib.sha256(manifest).digest() if manifest is not None else None
    if refs.manifest_digest != current or refs.files != _shard_paths(refs.source, stop):
        raise ValueError("Shard inventory changed during comparison")


def _read_numeric(ref: TensorRef) -> np.ndarray:
    with _reader(ref) as file:
        if _identity(os.fstat(file.fileno())) != ref.identity:
            raise ValueError("Shard changed before comparison")
        file.seek(ref.offset)
        data = exact(file, ref.size)
        if _identity(os.fstat(file.fileno())) != ref.identity:
            raise ValueError("Shard changed during comparison")
    return _decode(data, ref.dtype, ref.shape)


def _decode(data: bytes | bytearray, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    array = np.frombuffer(data, dtype=FLOATS[dtype]).reshape(shape)
    if dtype == "BF16":
        array = (array.astype(np.uint32) << 16).view(np.float32)
    return array.astype(np.float64)


def _tensor_key(name: str, ref: TensorRef) -> bytes:
    return hashlib.sha256(repr((name, ref.dtype, ref.shape)).encode()).digest()


def _within_budget(ref: TensorRef, limit: int) -> bool:
    elements = math.prod(ref.shape)
    rows = ref.shape[0] if ref.shape else 1
    cols = elements // max(rows, 1)
    # Conservative estimate for two conversions, the delta, norm checks and LAPACK workspace.
    return bool(elements and elements * 56 + min(rows, cols) ** 2 * 16 <= limit)


def _stream_rows(ref: TensorRef, limit: int) -> int:
    """Bound two blocks, the QR stack, R and LAPACK space after orienting the long axis first."""
    if len(ref.shape) != 2:
        return 0
    rows, cols = sorted(ref.shape, reverse=True)
    if cols < 2 or rows < 2 * cols or rows * cols > 256 * 1024**2 or rows * cols**2 > 96_000_000_000:
        return 0
    workspace = 4 * 1024**2 + 128 * cols**2
    batch = min(8192, (limit - workspace) // (96 * cols))
    return batch if batch >= cols and rows <= 4096 * batch else 0


def _numeric_block(file: BinaryIO, ref: TensorRef, start: int, count: int, stop: Any) -> np.ndarray:
    """Read consecutive rows, or just a tile of columns when reducing the transpose."""
    rows, cols = ref.shape
    stride = ref.size // rows
    if rows >= cols:
        return _decode(exact(file, count * stride), ref.dtype, (count, cols))
    element = stride // cols
    width = count * element
    tile = bytearray(rows * width)
    for row in range(rows):
        if stop and stop.is_set():
            raise InterruptedError("Comparison stopped")
        file.seek(ref.offset + row * stride + start * element)
        tile[row * width : (row + 1) * width] = exact(file, width)
    return _decode(tile, ref.dtype, (rows, count)).T


def _streamed_svd(
    t: TensorRef,
    b: TensorRef,
    batch: int,
    result_log: TensorSVDDiffResult,
    adaptive_mp_threshold: bool,
    stop: Any,
) -> dict[str, Any]:
    """Reduce a delta or its transpose by blocked QR and decompose its triangular factor.

    Orthogonal row transformations preserve every singular value. Accumulating
    R instead of D.T @ D avoids squaring the condition number.
    """
    rows = max(t.shape)
    row_bytes = t.size // rows
    norm = scale = 0.0
    products = []
    reduced = None
    with _reader(t) as target, _reader(b) as base:
        opened = ((t, target), (b, base))
        for ref, file in opened:
            if _identity(os.fstat(file.fileno())) != ref.identity:
                raise ValueError("Shard changed before comparison")
            file.seek(ref.offset)
        for start in range(0, rows, batch):
            if stop and stop.is_set():
                raise InterruptedError("Comparison stopped")
            count = min(rows - start, batch)
            delta = _numeric_block(target, t, start, count, stop)
            ref_block = _numeric_block(base, b, start, count, stop)
            result_log.numeric_read_bytes += 2 * count * row_bytes
            delta -= ref_block
            if not (np.isfinite(delta).all() and np.isfinite(ref_block).all()):
                raise ValueError("Nonfinite matrix")
            norm = math.hypot(norm, float(np.linalg.norm(delta)))
            scale = math.hypot(scale, float(np.linalg.norm(ref_block)))
            products.append(float(np.vdot(delta, ref_block)))
            del ref_block
            stack = delta if reduced is None else np.vstack((reduced, delta))
            reduced = np.linalg.qr(stack, mode="r")
            del stack, delta
        for ref, file in opened:
            if _identity(os.fstat(file.fileno())) != ref.identity:
                raise ValueError("Shard changed during comparison")
    if stop and stop.is_set():
        raise InterruptedError("Comparison stopped")
    result = _norm_summary(norm, scale)
    result["spectral_method"] = "block_qr_svd"
    if not norm:
        return {
            **result,
            "effective_rank_95": 0,
            "effective_rank_99": 0,
            "top1_energy_ratio": 0.0,
            "top4_energy_ratio": 0.0,
            "classification": "BYTE_CHANGE_ZERO_DELTA",
        }
    cosine = math.fsum(products) / norm / scale if scale else 0.0
    if not math.isfinite(cosine) or abs(cosine) > 1.000001:
        raise ValueError("Invalid block inner product")
    singular = np.linalg.svd(reduced, full_matrices=False, compute_uv=False)
    return _spectrum_summary(
        singular, t.shape, result_log.rank_threshold, adaptive_mp_threshold, abs(cosine) > 1 - 1e-10, result
    )


def compare_safetensors_files(
    target_path: str | Path,
    base_path: str | Path,
    declared_modified_tensors: set[str] | None = None,
    rank_threshold: int = 4,
    *,
    max_matrix_bytes: int = 256 * 1024 * 1024,
    adaptive_mp_threshold: bool = False,
    numeric: bool = True,
    stream_large_matrices: bool = False,
    stop: Any = None,
) -> TensorSVDDiffResult:
    """Accept individual files or whole directories, including re-sharded models."""
    if rank_threshold < 1:
        raise ValueError("Invalid rank threshold")
    result = TensorSVDDiffResult(str(target_path), str(base_path), rank_threshold)
    with ExitStack() as handles:
        target = _inventory(
            Path(target_path), failures=result.unreadable_shards, side="target", stop=stop, handles=handles
        )
        base = _inventory(
            Path(base_path), failures=result.unreadable_shards, side="base", stop=stop, handles=handles
        )
        return _compare(
            result,
            target,
            base,
            declared_modified_tensors,
            max_matrix_bytes,
            adaptive_mp_threshold,
            numeric,
            stream_large_matrices,
            stop,
        )


def _compare(
    result: TensorSVDDiffResult,
    target: _Inventory,
    base: _Inventory,
    declared_modified_tensors: set[str] | None,
    max_matrix_bytes: int,
    adaptive_mp_threshold: bool,
    numeric: bool,
    stream_large_matrices: bool,
    stop: Any,
) -> TensorSVDDiffResult:
    rank_threshold = result.rank_threshold
    shards_a = {r.shard for r in target.values()}
    shards_b = {r.shard for r in base.values()}
    result.common_shards = len(shards_a & shards_b)
    result.target_shards, result.base_shards = len(shards_a), len(shards_b)
    result.total_bytes = sum(r.size for items in (target, base) for r in items.values())
    names = sorted(set(target) | set(base))
    result.total_tensors = len(names)
    if declared_modified_tensors is not None and not result.unreadable_shards:
        result.missing_declared_count = len(declared_modified_tensors.difference(target))
    # Validate membership and layout before the I/O pass. Structural differences
    # do not contribute to the byte coverage denominator's numerator.
    compatible = [
        name
        for name in names
        if name in target
        and name in base
        and target[name].dtype == base[name].dtype
        and target[name].shape == base[name].shape
    ]
    target_hashes = _hashes(target, compatible, stop)
    base_hashes = _hashes(base, compatible, stop)
    del compatible
    h_target, h_base = hashlib.sha256(), hashlib.sha256()
    for name in names:
        if stop and stop.is_set():
            raise InterruptedError("Comparison stopped")
        t, b = target.get(name), base.get(name)
        ref = t or b
        item = TensorDiffMetrics(
            name,
            "identical",
            list(ref.shape),
            ref.dtype,
            declared=name in declared_modified_tensors if declared_modified_tensors is not None else None,
            target_shard=t.shard if t else None,
            base_shard=b.shard if b else None,
        )
        result.details.append(item)
        if not t or not b:
            if result.unreadable_shards:
                item.status = "unmatched"
                item.classification = "INCOMPLETE_INVENTORY"
                continue
            item.status = "added" if t else "removed"
            item.classification = "STRUCTURAL_DIFFERENCE"
            result.added_count += int(t is not None)
            result.removed_count += int(b is not None)
            continue
        result.moved_count += int(t.shard != b.shard)
        if (t.dtype, t.shape) != (b.dtype, b.shape):
            item.status = "shape_mismatch"
            item.classification = "SCHEMA_MISMATCH"
            result.schema_mismatch_count += 1
            continue
        t_hash, b_hash = target_hashes.pop(name), base_hashes.pop(name)
        key = _tensor_key(name, t)
        h_target.update(key + t_hash)
        h_base.update(key + b_hash)
        result.hashed_bytes += t.size + b.size
        result.compared_count += 1
        if t_hash == b_hash:
            result.identical_count += 1
            continue
        result.modified_count += 1
        item.status = "modified"
        result.undeclared_modified_count += int(item.declared is False)
        if t.dtype not in FLOATS:
            result.quantized_raw_diff_count += 1
            item.classification = "UNINTERPRETED_BYTE_CHANGE"
            continue
        fits = _within_budget(t, max_matrix_bytes)
        batch = _stream_rows(t, max_matrix_bytes) if numeric and stream_large_matrices and not fits else 0
        if not numeric or not (fits or batch):
            result.skipped_numeric_count += 1
            item.classification = "MATRIX_BUDGET" if numeric else "BYTE_CHANGE"
            continue
        try:
            with np.errstate(over="raise", invalid="raise"):
                if batch:
                    stats = _streamed_svd(t, b, batch, result, adaptive_mp_threshold, stop)
                    result.streamed_tensors += 1
                else:
                    values, reference = _read_numeric(t), _read_numeric(b)
                    result.numeric_read_bytes += t.size + b.size
                    values -= reference
                    stats = analyze_matrix_delta_svd(values, reference, rank_threshold, adaptive_mp_threshold)
            for k, v in stats.items():
                setattr(item, k, v)
            result.numeric_tensors += 1
            result.high_rank_suspicious_count += int(item.effective_rank_95 > rank_threshold)
            result.low_rank_count += int(item.classification == "LOW_RANK_CHANGE")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
            item.classification = "NUMERIC_UNAVAILABLE"
            result.skipped_numeric_count += 1
        finally:
            values = reference = None
    _verify_shards(target, stop, result)
    _verify_shards(base, stop, result)
    if (
        result.compared_count == result.total_tensors
        and result.compared_count
        and not result.unreadable_shards
    ):
        result.target_digest = h_target.hexdigest()
        result.baseline_digest = h_base.hexdigest()
    if result.missing_declared_count:
        result.anomalies.append(f"{result.missing_declared_count} declared tensors missing from the target.")
    if result.undeclared_modified_count:
        result.anomalies.append(
            f"{result.undeclared_modified_count} changes outside the declared tensor set."
        )
    if result.added_count or result.removed_count or result.schema_mismatch_count:
        result.anomalies.append("Tensor membership or schema differs.")
    if not result.compared_count or not result.hashed_bytes or result.unreadable_shards:
        result.verdict = "INCONCLUSIVE"
    elif result.added_count or result.removed_count or result.schema_mismatch_count:
        result.verdict = "STRUCTURAL_DIFFERENCE"
    elif result.quantized_raw_diff_count:
        result.verdict = "QUANTIZED_SCOPED_DIFF"
    elif result.skipped_numeric_count or result.undeclared_modified_count or result.missing_declared_count:
        result.verdict = "NEEDS_REVIEW"
    elif result.modified_count:
        result.verdict = (
            "LOW_RANK_CHANGE" if result.low_rank_count == result.modified_count else "SPECTRAL_CHANGE"
        )
    else:
        result.verdict = "REPACKED_TENSORS_MATCH" if result.moved_count else "TENSOR_BYTES_MATCH"
    return result


def run_synthetic_svd_self_test(
    work_dir: str | Path, shape: tuple[int, int] = (128, 128), rank_threshold: int = 4
) -> dict[str, Any]:
    """A two-by-two control experiment. Rank discrimination cannot pass on a manifest error."""
    from tempfile import TemporaryDirectory

    if len(shape) != 2 or min(shape) < 2 or math.prod(shape) > 4_000_000:
        raise ValueError("Invalid synthetic test dimensions")
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    rng = np.random.default_rng(73)
    key = "fixture.projection.weight"
    base = rng.standard_normal(shape).astype(np.float32)
    rank_one = np.zeros(shape, dtype=np.float32)
    rank_one[:, 0] = 1
    broad = np.eye(*shape, dtype=np.float32)
    cases = {}
    with TemporaryDirectory(dir=root) as temp:
        base_file = str(Path(temp) / "base.safetensors")
        variant = str(Path(temp) / "variant.safetensors")
        save_file({key: base}, base_file)
        for rank, change in (("low", rank_one), ("high", broad)):
            save_file({key: base + change}, variant)
            for scope, allowed in (("declared", {key}), ("undeclared", set())):
                comparison = compare_safetensors_files(variant, base_file, allowed, rank_threshold)
                report = comparison.to_dict()
                report.update(target_path="fixture", base_path="control")
                cases[rank + "_" + scope] = report
    rank_pass = all(
        cases[rank + "_" + scope]["high_rank_suspicious_count"] == int(rank == "high")
        and cases[rank + "_" + scope]["numeric_tensors"] == 1
        for rank in ("low", "high")
        for scope in ("declared", "undeclared")
    )
    manifest_pass = all(
        cases[rank + "_" + scope]["undeclared_modified_count"] == int(scope == "undeclared")
        for rank in ("low", "high")
        for scope in ("declared", "undeclared")
    )
    # Compatibility labels are confined to the two historical synthetic fixture keys.
    clean = {
        **cases["low_declared"],
        "verdict": "VERIFIED_LOW_RANK_ABLITERATION" if rank_pass else "INCONCLUSIVE",
    }
    changed = {**cases["high_undeclared"], "verdict": "SUSPICIOUS" if rank_pass else "INCONCLUSIVE"}
    return {
        "controls": cases,
        "rank_separation_passed": rank_pass,
        "manifest_detection_passed": manifest_pass,
        "separation_passed": rank_pass and manifest_pass,
        "clean_abliteration_case": clean,
        "tampered_backdoor_case": changed,
    }


def tensor_content_digest(root: Path) -> str:
    """Same canonical digest as a complete pairwise comparison, for offline evidence binding."""
    with ExitStack() as handles:
        refs = _inventory(root, handles=handles)
        if not refs or not any(t.size for t in refs.values()):
            raise ValueError("No tensor contents")
        value = hashlib.sha256()
        ordered = sorted(refs)
        hashes = _hashes(refs, ordered)
        for name in ordered:
            value.update(_tensor_key(name, refs[name]) + hashes.pop(name))
        _verify_shards(refs)
        return value.hexdigest()
