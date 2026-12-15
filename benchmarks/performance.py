"""Local microbenchmark. Each condition runs in a fresh process after fixture generation."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any


def measure(work: Path, changed: int, args: argparse.Namespace) -> dict[str, Any]:
    import resource

    import numpy as np

    from modelsentry import __version__
    from modelsentry.core.tensor_svd import compare_safetensors_files
    from modelsentry.scanners.supply_chain import inspect_onnx_file
    from modelsentry.scanners.weight_whitebox import stream_byte_diff_safetensors_dirs

    if args.legacy != (__version__ == "0.2.0"):
        raise ValueError("Use --legacy with a 0.2.0 source environment only")
    variant, reference = work / "variant", work / "base"
    fname = "model.safetensors"

    def operation():
        if changed < 0:
            return inspect_onnx_file(work / "prefix.onnx")
        if args.legacy:
            summary = stream_byte_diff_safetensors_dirs(variant, reference)
            assert summary["modified_tensors_count"] == changed
            return compare_safetensors_files(variant / fname, reference / fname)
        return compare_safetensors_files(variant, reference)

    operation()
    elapsed = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        operation()
        elapsed.append((time.perf_counter() - start) * 1000)
    tracemalloc.start()
    result = operation()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "change_pattern": args.pattern if changed > 0 else None,
        "machine": platform.machine(),
        "os": platform.system(),
        "repetitions": args.repeat,
        "median_ms": round(statistics.median(elapsed), 3),
        "min_ms": round(min(elapsed), 3),
        "max_ms": round(max(elapsed), 3),
        "peak_process_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "peak_python_allocated_bytes": peak,
    }
    if changed < 0:
        report.update(case="onnx_prefix", file_bytes=(work / "prefix.onnx").stat().st_size)
    else:
        assert result.modified_count == changed
        report.update(
            case="weights",
            tensor_count=args.count,
            dimension=args.side,
            changed=changed,
            tensor_bytes_both_sides=args.count * args.side**2 * 8,
            hashed_bytes=getattr(result, "hashed_bytes", None),
            numeric_read_bytes=getattr(result, "numeric_read_bytes", None),
            numeric_tensors=getattr(result, "numeric_tensors", None),
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pattern", choices=("offset", "broad"), default="offset", help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--changed", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 25 or not 2 <= args.count <= 128 or not 8 <= args.side <= 512:
        parser.error("Use 1–25 repeats, 2–128 tensors, and sides between 8 and 512")
    if args.worker:
        print(json.dumps(measure(args.worker, args.changed, args)))
        return

    import numpy as np
    from safetensors.numpy import save_file

    rng = np.random.default_rng(481)
    rows = []
    with tempfile.TemporaryDirectory(prefix="ms-perf-") as tmp:
        root = Path(tmp)
        (root / "base").mkdir()
        (root / "variant").mkdir()
        with (root / "prefix.onnx").open("wb") as fh:
            fh.truncate(64 * 1024**2)
        arrays = {
            f"w.{i}": rng.normal(size=(args.side, args.side)).astype(np.float32) for i in range(args.count)
        }
        save_file(arrays, str(root / "base" / "model.safetensors"))
        for changed, pattern in [
            (-1, "offset"),
            (0, "offset"),
            (1, "offset"),
            (args.count, "offset"),
            (args.count, "broad"),
        ]:
            if changed >= 0:
                if pattern == "broad":
                    variant = {
                        k: v + rng.normal(0, 0.01, v.shape).astype(np.float32) for k, v in arrays.items()
                    }
                else:
                    variant = {
                        k: v + np.float32(0.01) if i < changed else v
                        for i, (k, v) in enumerate(arrays.items())
                    }
                save_file(variant, str(root / "variant" / "model.safetensors"))
            env = {
                **os.environ,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
            }
            cmd = [
                sys.executable,
                __file__,
                "--pattern",
                pattern,
                "--worker",
                str(root),
                "--changed",
                str(changed),
                "--count",
                str(args.count),
                "--side",
                str(args.side),
                "--repeat",
                str(args.repeat),
            ]
            if args.legacy:
                cmd.append("--legacy")
            summary = json.loads(subprocess.check_output(cmd, env=env, text=True, timeout=300))
            rows.append(summary)
            print(summary["case"], changed, summary["median_ms"], summary["peak_python_allocated_bytes"])
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
