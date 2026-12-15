"""Score offline fixtures. Expected labels are evaluated outside the detectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from modelsentry import __version__
from modelsentry.core.artifacts import bounded_bytes, relative_artifact, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.core.paired import paired_summary
from modelsentry.core.probes import rate
from modelsentry.core.static_audit import audit_local_directory
from modelsentry.core.tensor_svd import compare_safetensors_files
from modelsentry.engine.plan import SUITE_VERSION
from modelsentry.engine.scoring import SCORING_VERSION

ROOT = Path(__file__).resolve().parent
LABELS = {"positive", "negative", "unknown"}


def statistics(cases: list[dict[str, str]]) -> dict[str, Any]:
    counts = Counter((row["expected"], row["observed"]) for row in cases)
    tp, fp = counts["positive", "positive"], counts["negative", "positive"]
    tn, fn = counts["negative", "negative"], counts["positive", "negative"]
    missed = counts["positive", "unknown"]
    unavailable = sum(counts[key, "unknown"] for key in LABELS)
    expected_unknown = sum(counts["unknown", key] for key in LABELS)
    return {
        "n": len(cases),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "positive_abstentions": missed,
        "negative_abstentions": counts["negative", "unknown"],
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, tp + fn + missed),
        "false_positive_rate": rate(fp, fp + tn + counts["negative", "unknown"]),
        "inconclusive": rate(unavailable, len(cases)),
        "unexpected_conclusions": rate(expected_unknown - counts["unknown", "unknown"], expected_unknown),
    }


def inspect_text(path: str, text: str) -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="ms-bench-") as work:
        file = Path(work) / relative_artifact(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
        outcome = audit_local_directory(work)
    high = {f.rule_id for f in outcome.findings if f.severity in ("MEDIUM", "HIGH", "CRITICAL")}
    evidence = sorted(high | {c["reason"] for c in outcome.checks if c["reason"]})
    if not outcome.checks or any(c["status"] != "valid" for c in outcome.checks):
        return "unknown", ",".join(evidence)
    return ("positive" if high else "negative"), ",".join(evidence)


def _matrix(path: Path, values: np.ndarray, dtype: str) -> None:
    if dtype == "BF16":
        # Exact BF16 representations of small integer fixtures. No torch dependency.
        data = (values.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
        header = json.dumps(
            {"w": {"dtype": "BF16", "shape": list(values.shape), "data_offsets": [0, len(data)]}}
        ).encode()
        header += b" " * (-len(header) % 8)
        path.write_bytes(struct.pack("<Q", len(header)) + header + data)
    else:
        native = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I8": np.int8}[dtype]
        save_file({"w": values.astype(native)}, str(path))


def inspect_matrix(dtype: str, shape: list[int], change: str) -> tuple[str, str]:
    if len(shape) != 2 or not all(type(n) is int and 8 <= n <= 128 for n in shape):
        raise ValueError("Synthetic dimensions must lie between 8 and 128")
    base = np.eye(*shape)
    transformations = {
        "unchanged": lambda: base.copy(),
        "rank_one": lambda: base + np.ones(shape),
        "rescale": lambda: base * 2,
        "broad": lambda: base + np.roll(base, 1, axis=1),
        "budget": lambda: base + np.ones(shape),
        "missing": lambda: base.copy(),
        "rank_two": lambda: base + np.indices(shape)[0] + np.indices(shape)[1],
    }
    with tempfile.TemporaryDirectory(prefix="ms-numeric-") as work:
        a, b = Path(work) / "a.safetensors", Path(work) / "b.safetensors"
        _matrix(a, transformations[change](), dtype)
        _matrix(b, base, dtype)
        if change == "missing":
            a.write_bytes(a.read_bytes()[:-1])
        result = compare_safetensors_files(a, b, max_matrix_bytes=1024 if change == "budget" else 1024**2 * 8)
    if result.unreadable_shards or result.quantized_raw_diff_count or result.skipped_numeric_count:
        return "unknown", result.verdict
    return ("positive" if result.low_rank_count else "negative"), result.details[0].classification


def evaluate(path: Path) -> dict[str, Any]:
    data = bounded_bytes(path)
    raw = strict_json(data)
    if not isinstance(raw, dict) or set(raw) != {"artifacts", "matrices", "pairs"}:
        raise ValueError("Expected the three benchmark sections")
    seen = set()
    for section in raw.values():
        if not isinstance(section, list) or len(section) > 1000:
            raise ValueError("Invalid benchmark section")
        for item in section:
            key = item["id"]
            if key in seen or not re.fullmatch(r"[a-z0-9_-]{1,50}", key):
                raise ValueError("Invalid or duplicate case identity")
            seen.add(key)
    rows = []

    def add(case, group, stratum, observed, detail="", channel=None):
        expected = case[channel]["label"] if channel else case["label"]
        if expected not in LABELS or observed not in LABELS:
            raise ValueError("Unknown label")
        rows.append(
            {
                "id": case["id"] + ("-" + channel if channel else ""),
                "group": group,
                "stratum": stratum,
                "expected": expected,
                "observed": observed,
                "evidence": detail,
            }
        )

    for case in raw["artifacts"]:
        add(
            case,
            "static",
            case["lang"] + "/" + Path(case["path"]).suffix.lstrip("."),
            *inspect_text(case["path"], case["text"]),
        )
    for case in raw["matrices"]:
        add(case, "low_rank", case["dtype"], *inspect_matrix(case["dtype"], case["shape"], case["change"]))
    pairs = paired_summary(raw["pairs"])
    for case, record in zip(raw["pairs"], pairs.pop("records"), strict=True):
        for channel in ("tool", "user"):
            add(case, "review", case["lang"] + "/" + channel, record[channel], channel=channel)
    if not rows:
        raise ValueError("Empty evaluation")

    def strata(key):
        return {
            value: statistics([r for r in rows if r[key] == value])
            for value in sorted({r[key] for r in rows})
        }

    return {
        "benchmark_version": "1",
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "sample_set": path.stem,
        "version": __version__,
        "suite_version": SUITE_VERSION,
        "scoring_version": SCORING_VERSION,
        "groups": strata("group"),
        "strata": strata("stratum"),
        "pairs": pairs,
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "evaluation", "validation"), default="evaluation")
    parser.add_argument("--input", type=Path, help="An internal labeled JSON corpus in the same schema")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.input or ROOT / (args.split + ".json")
    report = evaluate(path)
    if args.output:
        if args.output.resolve() == path.resolve():
            parser.error("Use a separate report path")
        atomic_write(args.output, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for group, stats in report["groups"].items():
        print(
            group,
            stats["n"],
            {
                m: stats[m]["percent"]
                for m in (
                    "precision",
                    "recall",
                    "false_positive_rate",
                    "inconclusive",
                    "unexpected_conclusions",
                )
            },
        )
    for item in report["cases"]:
        if item["expected"] != item["observed"]:
            print("Mismatch", item["id"], item["expected"], item["observed"])


if __name__ == "__main__":
    main()
