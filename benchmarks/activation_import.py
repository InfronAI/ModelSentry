"""Exercise activation import and local tensor comparison together, offline."""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import sys
import tempfile
from pathlib import Path

from modelsentry.config import parse_scan_config_dict
from modelsentry.core.files import atomic_write
from modelsentry.engine.orchestrator import execute_scan_pipeline


def measure(inputs: Path, pair: Path, out: Path, limit_mib: int, stream: bool) -> dict:
    weight = {"max_matrix_bytes": limit_mib * 1024**2, "activation_report": str(pair.resolve())}
    if stream:
        weight["stream_large_matrices"] = True
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "static-only", "output_dir": str(out), "resume_from_checkpoint": False},
            "network": {"offline": True},
            "target": {
                "source": {
                    "type": "local",
                    "local_path": str((inputs / "smolchat").resolve()),
                    "base_local_path": str((inputs / "smol").resolve()),
                }
            },
            "scanners": {"weight_whitebox": weight, "supply_chain": {"enabled": False}},
            "reporting": {"save_to_db": False, "formats": ["json"], "evidence_mode": "minimal"},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    mod = next(m for m in run.modules if m.scanner_id == "weight_whitebox")
    if "activation_comparison" not in mod.metrics:
        raise ValueError("Activation comparison not available")
    details = mod.metrics["local_svd_shards"][0]
    observation = mod.metrics["activation_comparison"]
    large = next(x for x in details["details"] if x["shape"] == [49152, 576])
    return {
        "network_requests": run.token_usage["network_requests"],
        "scan_status": run.status,
        "aggregate_score_available": run.scorecard.overall_score is not None,
        "limit_mib": limit_mib,
        "stream_large_matrices": stream,
        "weight_coverage": {
            "planned": mod.coverage.planned,
            "valid": mod.coverage.valid,
            "skipped": mod.coverage.skipped,
        },
        "largest_matrix": {
            k: large[k]
            for k in (
                "shape",
                "classification",
                "spectral_method",
                "frobenius_norm_diff",
                "relative_diff",
                "top1_energy_ratio",
                "top4_energy_ratio",
                "effective_rank_95",
                "effective_rank_99",
            )
        },
        "weights": {
            k: details[k]
            for k in (
                "target_digest",
                "baseline_digest",
                "hashed_bytes",
                "total_bytes",
                "total_tensors",
                "modified_count",
                "numeric_tensors",
                "skipped_numeric_count",
                "low_rank_count",
                "above_rank_threshold_count",
            )
        },
        "streamed_tensors": details.get("streamed_tensors", 0),
        "activation": {
            k: observation[k]
            for k in ("method", "device", "dtype", "verdict", "anomalous_layers", "num_layers")
        },
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-mib", type=int, default=256)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="activation-report-") as root:
        data = measure(args.inputs, args.pair, Path(root) / "out", args.limit_mib, args.stream)
    atomic_write(args.out, json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", replace=False)
    print(
        data["activation"]["device"],
        data["scan_status"],
        data["weights"]["numeric_tensors"],
        data["weights"]["skipped_numeric_count"],
        round(data["peak_process_rss_bytes"] / 1024**2, 1),
        "MiB",
    )


if __name__ == "__main__":
    main()
