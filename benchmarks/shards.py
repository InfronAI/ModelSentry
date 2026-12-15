"""Compare identical tensor contents in different shard layouts on local storage."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from modelsentry import __version__
from modelsentry.core.files import atomic_write
from modelsentry.core.tensor_svd import compare_safetensors_files, tensor_content_digest


def _shard(root: Path, values: dict[str, np.ndarray], parts: int) -> None:
    root.mkdir(mode=0o700)
    weights = {}
    names = sorted(values)
    for part in range(parts):
        shard = f"model-{part + 1:05d}-of-{parts:05d}.safetensors"
        selected = {name: values[name] for name in names[part::parts]}
        weights.update(dict.fromkeys(selected, shard))
        save_file(selected, str(root / shard))
    metadata = {"total_size": sum(v.nbytes for v in values.values())}
    atomic_write(
        root / "model.safetensors.index.json",
        json.dumps({"metadata": metadata, "weight_map": weights}),
        replace=False,
    )


def measure(original: Path, repacked: Path, repeat: int, subject: str) -> dict:
    baseline = tensor_content_digest(original)
    if tensor_content_digest(repacked) != baseline:
        raise ValueError("Tensor contents changed while repartitioning")
    durations = []
    # Warm both file layouts before collecting durations.
    for i in range(repeat + 1):
        start = time.perf_counter()
        result = compare_safetensors_files(repacked, original)
        duration = (time.perf_counter() - start) * 1000
        if i:
            durations.append(round(duration, 3))
        if (
            result.target_digest != result.baseline_digest
            or result.target_digest != baseline
            or result.identical_count != result.total_tensors
            or result.total_bytes != result.hashed_bytes
            or result.numeric_read_bytes != 0
            or result.moved_count != result.total_tensors
            or result.verdict != "REPACKED_TENSORS_MATCH"
        ):
            raise ValueError("Expected a complete, identical byte comparison across different shards")
    return {
        "workload": subject,
        "version": __version__,
        "machine": platform.machine(),
        "os": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "repeat": repeat,
        "elapsed_ms": durations,
        "median_ms": statistics.median(durations),
        "tensor_digest": baseline,
        "verdict": result.verdict,
        **result.byte_summary(),
    }


def run(work: Path, repeat: int, public: Path | None) -> list:
    base, variant = work / "base", work / "variant"
    base.mkdir()
    values = {f"layer.{i:05d}.weight": np.full((16, 16), i, dtype=np.float32) for i in range(8192)}
    save_file(values, str(base / "model.safetensors"))
    _shard(variant, values, 16)
    del values
    results = [measure(base, variant, repeat, "many_small_tensors")]
    if public is not None:
        source = json.loads(
            (Path(__file__).resolve().parent / "blind" / "activation-sources.json").read_bytes()
        )["pythia"]
        file = public / "model.safetensors"
        if public.is_symlink() or file.is_symlink() or not file.is_file():
            raise ValueError("Provide the pinned local checkpoint")
        with file.open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != source["sha256"][file.name]:
                raise ValueError("Unexpected checkpoint")
        _shard(work / "public", load_file(str(file)), 3)
        results.append(measure(public, work / "public", repeat, source["repo"]))
        if results[-1]["tensor_digest"] != source["tensor_digest"]:
            raise ValueError("Unexpected logical tensor digest")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pythia", type=Path, help="Optional pinned local data only")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 3 <= args.repeat <= 30:
        parser.error("Use 3 to 30 timed iterations")
    with tempfile.TemporaryDirectory(prefix="shard-test-") as folder:
        results = run(Path(folder), args.repeat, args.pythia)
    for entry in results:
        print(entry["workload"], entry["version"], entry["total_tensors"], entry["median_ms"])
    atomic_write(
        args.output, json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", replace=False
    )


if __name__ == "__main__":
    main()
