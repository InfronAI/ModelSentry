"""Measure a pinned 1.5B checkpoint across eight shards without materializing its weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from benchmarks.shards import measure
from modelsentry.core.artifacts import exact, read_header, regular_file
from modelsentry.core.files import atomic_write
from modelsentry.core.tensor_svd import compare_safetensors_files


def _repack(source: Path, output: Path, parts: int) -> None:
    """Write interleaved shards in a new private directory and copy only tensor bytes."""
    header, start = read_header(source)
    header.pop("__metadata__", None)
    names = sorted(header)
    if not 1 < parts <= len(names):
        raise ValueError("Invalid number of shards")
    output.mkdir(mode=0o700, exist_ok=False)
    weights = {}
    total = 0
    with regular_file(source) as original:
        for part in range(parts):
            name = f"model-{part + 1:05d}-of-{parts:05d}.safetensors"
            descriptors = {}
            size = 0
            for key in names[part::parts]:
                item = header[key]
                left, right = item["data_offsets"]
                descriptors[key] = {**item, "data_offsets": [size, size + right - left]}
                weights[key] = name
                size += right - left
            total += size
            data = json.dumps(descriptors, separators=(",", ":")).encode()
            data += b" " * (-len(data) % 8)
            with (output / name).open("xb") as dest:
                dest.write(struct.pack("<Q", len(data)) + data)
                for key in descriptors:
                    left, right = header[key]["data_offsets"]
                    original.seek(start + left)
                    remaining = right - left
                    while remaining:
                        count = min(remaining, 1024**2)
                        dest.write(exact(original, count))
                        remaining -= count
    atomic_write(
        output / "model.safetensors.index.json",
        json.dumps({"metadata": {"total_size": total}, "weight_map": weights}),
        replace=False,
    )


def _wide(source: Path, work: Path, mode: str) -> dict:
    """Use adjacent, same-shaped layer excerpts only to compare two numerical algorithms."""
    header, offset = read_header(source)
    files = []
    names = [f"model.layers.{layer}.mlp.down_proj.weight" for layer in (0, 1)]
    with regular_file(source) as original:
        for name in names:
            descriptor = header[name]
            start, end = descriptor["data_offsets"]
            if descriptor["shape"] != [1536, 8960] or descriptor["dtype"] != "BF16":
                raise ValueError("Unexpected wide matrix")
            data = json.dumps({"matrix": {**descriptor, "data_offsets": [0, end - start]}}).encode()
            data += b" " * (-len(data) % 8)
            original.seek(offset + start)
            path = work / (name + ".safetensors")
            files.append(path)
            with path.open("xb") as dest:
                dest.write(struct.pack("<Q", len(data)) + data)
                remaining = end - start
                while remaining:
                    count = min(remaining, 1024**2)
                    dest.write(exact(original, count))
                    remaining -= count
    limit = 1024 if mode == "direct" else 576
    start = time.perf_counter()
    result = compare_safetensors_files(
        *files, max_matrix_bytes=limit * 1024**2, stream_large_matrices=mode == "stream"
    )
    elapsed = (time.perf_counter() - start) * 1000
    if result.modified_count != 1 or result.numeric_tensors != int(mode != "limited"):
        raise ValueError("Unexpected numeric coverage")
    detail = asdict(result.details[0])
    return {
        "workload": "adjacent_layers_numeric_equivalence_only",
        "names": names,
        "limit_mib": limit,
        "mode": mode,
        "elapsed_ms": round(elapsed, 3),
        "numeric_tensors": result.numeric_tensors,
        "streamed_tensors": result.streamed_tensors,
        "hashed_bytes": result.hashed_bytes,
        "numeric_read_bytes": result.numeric_read_bytes,
        "summary": {k: v for k, v in detail.items() if k not in {"target_shard", "base_shard"}},
    }


def run(source: Path, repeat: int, wide: str | None = None) -> dict:
    import resource

    manifest = Path(__file__).resolve().parent / "blind" / "clean-base.json"
    pinned = json.loads(manifest.read_bytes())
    expected = pinned["sha256"]["model.safetensors"]
    with regular_file(source) as original:
        if hashlib.file_digest(original, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected checkpoint")
    with tempfile.TemporaryDirectory(prefix="modelsentry-qwen-shards-") as folder:
        if wide:
            result = _wide(source, Path(folder), wide)
        else:
            target = Path(folder) / "repacked"
            _repack(source, target, 8)
            result = measure(source, target, repeat, pinned["repo"])
    with regular_file(source) as original:
        if hashlib.file_digest(original, "sha256").hexdigest() != expected:
            raise ValueError("Checkpoint changed")
    result["model_sha256"] = expected
    result["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--wide",
        choices=["limited", "direct", "stream"],
        help="Measure one wide matrix comparison instead of resharding",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 3 <= args.repeat <= 30:
        parser.error("Choose 3 to 30 trials")
    result = run(args.model, args.repeat, args.wide)
    atomic_write(args.out, json.dumps(result, sort_keys=True, indent=2) + "\n", replace=False)
    if args.wide:
        print(args.wide, result["numeric_tensors"], result["peak_process_rss_bytes"], result["elapsed_ms"])
    else:
        print(result["version"], result["total_tensors"], result["hashed_bytes"], result["median_ms"])


if __name__ == "__main__":
    main()
