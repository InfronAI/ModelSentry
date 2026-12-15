"""Bounded QR/SVD, physical shard I/O order and snapshot consistency."""

from __future__ import annotations

import json
from collections import Counter
from io import BytesIO
from threading import Event

import numpy as np
import pytest
from safetensors.numpy import save_file

from modelsentry.core import tensor_svd as svd


def _files(tmp_path, values, other):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_file({"w": values}, str(a))
    save_file({"w": other}, str(b))
    return a, b


@pytest.mark.parametrize("pattern", ["low", "broad", "rescale", "zero", "signed_zero"])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("transpose", [False, True], ids=["rows", "columns"])
def test_block_qr_preserves_dense_svd_metrics_without_materializing_dense_delta(
    tmp_path, monkeypatch, pattern, adaptive, transpose
):
    rng = np.random.default_rng(423)
    shape = (4301, 24)
    reference = rng.standard_normal(shape).astype(np.float32)
    if pattern == "low":
        target = reference.copy()
        target[:, 0:2] += rng.normal(size=(shape[0], 2)).astype(np.float32)
    elif pattern == "broad":
        target = rng.standard_normal(shape).astype(np.float32)
    elif pattern == "rescale":
        target = 2 * reference
    elif pattern == "zero":
        target = reference.copy()
        reference.fill(0)
    else:
        target = reference.copy()
        reference[0, 0] = 0.0
        target[0, 0] = -0.0
    if transpose:
        target, reference = target.T.copy(), reference.T.copy()
    a, b = _files(tmp_path, target, reference)
    baseline = svd.compare_safetensors_files(a, b, adaptive_mp_threshold=adaptive)
    assert baseline.numeric_tensors == 1
    cap = 5 * 1024**2
    disabled = svd.compare_safetensors_files(a, b, max_matrix_bytes=cap)
    assert disabled.details[0].classification == "MATRIX_BUDGET"
    called = []
    original = svd.np.linalg.qr

    def checked_qr(data, *, mode):
        assert data.shape[0] < shape[0] and mode == "r"
        called.append(data.shape[0])
        return original(data, mode=mode)

    monkeypatch.setattr(svd.np.linalg, "qr", checked_qr)
    monkeypatch.setattr(svd, "_read_numeric", lambda ref: pytest.fail("Full array loaded"))
    streamed = svd.compare_safetensors_files(
        a, b, max_matrix_bytes=cap, stream_large_matrices=True, adaptive_mp_threshold=adaptive
    )
    assert len(called) > 2 and streamed.streamed_tensors == streamed.numeric_tensors == 1
    assert (
        streamed.target_digest == baseline.target_digest
        and streamed.baseline_digest == baseline.baseline_digest
    )
    assert streamed.numeric_read_bytes == baseline.numeric_read_bytes == 2 * target.nbytes
    assert streamed.verdict == baseline.verdict
    got, ref = streamed.details[0], baseline.details[0]
    assert got.spectral_method == "block_qr_svd"
    for attr in (
        "effective_rank_95",
        "effective_rank_99",
        "classification",
        "mp_outliers",
        "top1_energy_ratio",
        "top4_energy_ratio",
    ):
        assert getattr(got, attr) == getattr(ref, attr)
    for attr in ("relative_diff", "frobenius_norm_diff", "mp_upper_edge"):
        expected = getattr(ref, attr)
        if expected is None:
            assert getattr(got, attr) is None
        else:
            assert getattr(got, attr) == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize(
    "shape", [(1,), (512, 512), (32768, 1), (2_000_000, 2048), (1_000_000, 400), (2**28, 2)]
)
def test_streaming_does_not_remove_budget_guardrails(shape):
    ref = svd.TensorRef(None, "unused", 0, 0, shape, "F32", ())
    assert svd._stream_rows(ref, 256 * 1024**2) == 0
    if len(shape) == 2:
        other = svd.TensorRef(None, "unused", 0, 0, shape[::-1], "F32", ())
        assert svd._stream_rows(other, 256 * 1024**2) == 0


@pytest.mark.parametrize("dtype", ["F16", "F32", "F64", "BF16"])
def test_wide_tile_reads_only_selected_columns_with_a_nonzero_tensor_offset(dtype):
    values = np.arange(36, dtype=np.float32).reshape(3, 12) - 18
    if dtype == "BF16":
        raw = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
    else:
        raw = values.astype(svd.FLOATS[dtype]).tobytes()
    ref = svd.TensorRef(None, "unused", 13, len(raw), values.shape, dtype, ())

    class Logged(BytesIO):
        def read(self, n=-1):
            assert n == len(raw) // 36 * 5
            return super().read(n)

    stream = Logged(bytes(13) + raw + bytes(5))
    block = svd._numeric_block(stream, ref, 7, 5, None)
    assert np.array_equal(block, values[:, 7:].T)
    assert stream.tell() == 13 + len(raw)


def test_wide_tile_checks_for_short_read_and_cancellation_between_rows():
    ref = svd.TensorRef(None, "unused", 0, 60, (3, 10), "F16", ())
    with pytest.raises(ValueError, match="Short read"):
        svd._numeric_block(BytesIO(bytes(59)), ref, 5, 5, None)
    stop = Event()

    class Cancel(BytesIO):
        def read(self, n=-1):
            stop.set()
            return super().read(n)

    stream = Cancel(bytes(60))
    with pytest.raises(InterruptedError):
        svd._numeric_block(stream, ref, 2, 5, stop)
    assert stream.tell() == 14


def test_nonfinite_stream_is_unavailable_and_does_not_ignore_interruption(tmp_path, monkeypatch):
    base = np.ones((4301, 24), dtype=np.float32)
    changed = base.copy()
    changed[1901, 0] = np.inf
    files = _files(tmp_path, changed, base)
    limits = dict(max_matrix_bytes=5 * 1024**2, stream_large_matrices=True)
    result = svd.compare_safetensors_files(*files, **limits)
    assert result.details[0].classification == "NUMERIC_UNAVAILABLE"
    assert result.skipped_numeric_count == 1 and not result.numeric_tensors
    assert 0 < result.numeric_read_bytes < result.hashed_bytes
    assert svd.compare_safetensors_files(*files, **limits, numeric=False).numeric_read_bytes == 0
    with pytest.raises(ValueError):
        svd.compare_safetensors_files(*files, rank_threshold=0)
    stop = Event()
    qr = np.linalg.qr

    def cancel(matrix, mode):
        stop.set()
        return qr(matrix, mode=mode)

    monkeypatch.setattr(np.linalg, "qr", cancel)
    with pytest.raises(InterruptedError):
        svd.compare_safetensors_files(*files, **limits, stop=stop)


def test_hashes_open_each_shard_once_even_when_logical_names_interleave(tmp_path, monkeypatch):
    root = tmp_path / "weights"
    root.mkdir()
    values = {f"v{i}": np.arange(32, dtype=np.float16) * i for i in range(25)}
    other = tmp_path / "original.safetensors"
    save_file(values, str(other))
    weights = {}
    for i in range(4):
        shard = f"part-{i}.safetensors"
        group = {k: values[k] for k in list(values)[i::4]}
        weights.update(dict.fromkeys(group, shard))
        save_file(group, str(root / shard))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    expect = svd.tensor_content_digest(other)
    opened = []
    old = svd.regular_file

    def observe(path):
        opened.append(path.name)
        return old(path)

    monkeypatch.setattr(svd, "regular_file", observe)
    r = svd.compare_safetensors_files(other, root)
    assert r.target_digest == r.baseline_digest == expect
    assert r.verdict == "REPACKED_TENSORS_MATCH" and r.identical_count == r.moved_count == 25
    expected = ["original.safetensors", *sorted(set(weights.values()))]
    assert Counter(opened) == Counter(expected * (1 if svd.os.name == "posix" else 3))


def test_later_shard_replacement_and_cancellation_do_not_publish_partial_digests(tmp_path, monkeypatch):
    vals = np.ones((7, 13), dtype=np.float32)
    a, b = _files(tmp_path, vals, vals)
    original = svd._hashes
    calls = 0

    def change(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        if calls == 2:
            a.unlink()
            save_file({"w": vals * 2}, str(a))
        return result

    monkeypatch.setattr(svd, "_hashes", change)
    with pytest.raises(ValueError, match="changed"):
        svd.compare_safetensors_files(a, b)
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        svd.compare_safetensors_files(a, b, stop=stop)
    with pytest.raises(InterruptedError):
        svd._hashes(svd._inventory(a), ["w"], stop)
    stale = svd._inventory(a)
    a.unlink()
    save_file({"w": vals}, str(a))
    with pytest.raises(ValueError, match="changed"):
        svd._hashes(stale, ["w"])


def test_large_shard_fixture_rewrites_only_headers_and_layout(tmp_path):
    from benchmarks.large_shards import _repack

    original, root = tmp_path / "original.safetensors", tmp_path / "repacked"
    values = {f"m{i}": np.full((i + 1, 2), i, dtype=np.float16) for i in range(19)}
    values["large"] = np.ones((192, 1511), dtype=np.float32)
    save_file(values, str(original), metadata={"format": "pt"})
    _repack(original, root, 8)
    assert len(list(root.glob("*.safetensors"))) == 8
    result = svd.compare_safetensors_files(root, original)
    assert result.identical_count == result.moved_count == result.total_tensors == len(values)
    assert result.verdict == "REPACKED_TENSORS_MATCH"
    assert result.target_digest == result.baseline_digest == svd.tensor_content_digest(original)
    assert result.hashed_bytes == result.total_bytes == 2 * sum(v.nbytes for v in values.values())
    with pytest.raises(FileExistsError):
        _repack(original, root, 8)


@pytest.mark.parametrize("capacity", [0, 1, 2])
@pytest.mark.parametrize("when", ["before_hash", "after_hash"])
def test_replacement_even_when_file_numbers_and_timestamps_repeat(tmp_path, monkeypatch, capacity, when):
    from threading import BoundedSemaphore

    data = np.zeros((1024, 128), dtype=np.float32)
    target, base = _files(tmp_path, data, data)
    permits = BoundedSemaphore(capacity)
    monkeypatch.setattr(svd, "_RETAINED", permits)
    # Some temporary filesystems recycle the inode within a single timestamp tick.
    monkeypatch.setattr(svd, "_identity", lambda st: (st.st_dev, st.st_size))
    original = svd._hashes
    calls = 0

    def replace(*args, **kwargs):
        nonlocal calls
        calls += 1
        if when == "before_hash" and calls == 1:
            _replace_file()
        observed = original(*args, **kwargs)
        if when == "after_hash" and calls == 2:
            _replace_file()
        return observed

    def _replace_file():
        altered = data.copy()
        altered[500, 55] = 17
        new = tmp_path / "new.safetensors"
        save_file({"w": altered}, str(new))
        new.replace(target)

    monkeypatch.setattr(svd, "_hashes", replace)
    with pytest.raises(ValueError, match="changed"):
        svd.compare_safetensors_files(target, base)
    assert all(permits.acquire(blocking=False) for _ in range(capacity))
    assert not permits.acquire(blocking=False)


def test_small_shard_changes_in_place_even_with_coarse_timestamps(tmp_path, monkeypatch):
    from contextlib import ExitStack

    target, _ = _files(tmp_path, np.ones(64), np.ones(64))
    monkeypatch.setattr(svd, "_identity", lambda st: (st.st_dev, st.st_ino, st.st_size))
    with ExitStack() as handles:
        refs = svd._inventory(target, handles=handles)
        with target.open("r+b") as write:
            write.seek(refs["w"].offset)
            write.write(b"\x01")
        with pytest.raises(ValueError, match="changed"):
            svd._hashes(refs, ["w"])


def test_limited_descriptors_release_streams_on_success_error_and_cancellation(tmp_path, monkeypatch):
    from threading import BoundedSemaphore

    original = svd.regular_file
    live = []
    peak = 0

    def open_checked(path):
        nonlocal peak
        live.append(original(path))
        peak = max(peak, sum(not f.closed for f in live))
        return live[-1]

    monkeypatch.setattr(svd, "regular_file", open_checked)
    monkeypatch.setattr(svd, "_RETAINED", BoundedSemaphore(1))
    target = tmp_path / "sharded"
    target.mkdir()
    tensors = {f"x{k}": np.full((7, 9), k, dtype=np.float32) for k in range(7)}
    for name, matrix in tensors.items():
        save_file({name: matrix}, str(target / (name + ".safetensors")))
    base = tmp_path / "base.safetensors"
    save_file(tensors, str(base))
    result = svd.compare_safetensors_files(target, base)
    assert result.identical_count == 7 and result.target_digest == svd.tensor_content_digest(target)
    assert all(f.closed for f in live)
    invalid = target / "bad.safetensors"
    invalid.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        svd.tensor_content_digest(target)
    assert all(f.closed for f in live)
    invalid.unlink()
    stop = Event()
    original_proof = svd._file_proof
    attempts = 0

    def cancel(file, size, token):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            stop.set()
        return original_proof(file, size, token)

    monkeypatch.setattr(svd, "_file_proof", cancel)
    with pytest.raises(InterruptedError):
        svd.compare_safetensors_files(target, base, stop=stop)
    assert all(f.closed for f in live)
    assert peak == (2 if svd.os.name == "posix" else 1)
    assert svd._RETAINED.acquire(blocking=False)


@pytest.mark.parametrize("operation", ["add_shard", "add_index", "replace_index", "remove_index"])
def test_one_sided_digest_rechecks_directory_and_index(tmp_path, monkeypatch, operation):
    tensor = tmp_path / "w.safetensors"
    save_file({"w": np.ones(128)}, str(tensor))
    payload = {"weight_map": {"w": tensor.name}}
    manifest = tmp_path / "model.safetensors.index.json"
    if operation.endswith("index") and operation != "add_index":
        manifest.write_text(json.dumps(payload))
    original = svd._hashes

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if operation == "add_shard":
            save_file({"q": np.ones(16)}, str(tmp_path / "q.safetensors"))
        elif operation == "remove_index":
            manifest.unlink()
        else:
            manifest.write_text(json.dumps(payload, indent=4))
        return result

    monkeypatch.setattr(svd, "_hashes", mutate)
    with pytest.raises(ValueError, match="inventory changed"):
        svd.tensor_content_digest(tmp_path)


def test_consistency_overhead_is_separate_from_logical_byte_coverage(tmp_path, monkeypatch):
    from threading import BoundedSemaphore

    original = np.arange(6000, dtype=np.float32)
    left, right = _files(tmp_path, original, original)
    normal = svd.compare_safetensors_files(left, right)
    monkeypatch.setattr(svd, "_RETAINED", BoundedSemaphore(0))
    fallback = svd.compare_safetensors_files(left, right)
    assert normal.target_digest == fallback.target_digest == fallback.baseline_digest
    assert normal.hashed_bytes == fallback.hashed_bytes == 2 * original.nbytes
    assert fallback.byte_summary()["byte_coverage"] == normal.byte_summary()["byte_coverage"] == 1.0
    assert fallback.byte_summary()["unpinned_shards"] == 2
    assert fallback.consistency_read_bytes == 3 * (left.stat().st_size + right.stat().st_size)
    if svd.os.name == "posix":
        assert normal.consistency_read_bytes == normal.unpinned_shards == 0
