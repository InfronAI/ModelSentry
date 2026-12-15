"""Offline repeatability checks for four pinned public checkpoints. No text generation."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
from pathlib import Path
from types import SimpleNamespace

from modelsentry.core.activation import METHOD, compare_activation_profiles, import_activation_report
from modelsentry.core.artifacts import bounded_bytes, regular_file, strict_json
from modelsentry.core.files import atomic_write

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "blind" / "activation-sources.json"
SEED = 20261212


def inventory(root: Path) -> dict:
    sources = strict_json(bounded_bytes(SOURCES))
    for key, item in sources.items():
        model = root / key
        if (
            model.is_symlink()
            or not model.is_dir()
            or {p.name for p in model.iterdir()} != set(item["sha256"])
        ):
            raise ValueError("Provide only the named local data files for each checkpoint")
        for name, expected in item["sha256"].items():
            with regular_file(model / name) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    raise ValueError("Public model files do not match the pinned revision")
    return sources


def _write(file: Path, payload: dict) -> None:
    atomic_write(file, json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n", replace=False)


def _repeat_summary(a: dict, b: dict) -> dict:
    measurement = compare_activation_profiles(a, b)
    if measurement["verdict"] == "INCOMPARABLE":
        raise ValueError("Measurements of one checkpoint were not comparable")
    rows = measurement["layer_drifts"]
    return {
        "layers": len(rows),
        "width": measurement["hidden_size"],
        "same_tokenization": a["tokenizer_digest"] == b["tokenizer_digest"],
        "minimum_cosine": min(x["direction_cosine_similarity"] for x in rows),
        "max_norm_ratio_deviation": max(abs(x["contrast_norm_ratio"] - 1) for x in rows),
        "flagged_layers": measurement["anomalous_layers"],
    }


def difference(a: dict, b: dict) -> dict:
    keys = (
        "target_revision",
        "base_revision",
        "target_context",
        "base_context",
        "architecture",
        "hidden_size",
        "num_layers",
        "prompt_digest",
        "tokenizer_digest",
        "method",
    )
    if any(a.get(k) != b.get(k) for k in keys) or not a["layer_drifts"] or not b["layer_drifts"]:
        raise ValueError("Inputs or topology differ between device runs")
    compared = zip(a["layer_drifts"], b["layer_drifts"], strict=True)
    deltas = {"direction_cosine_similarity": [], "contrast_norm_ratio": []}
    for i, (x, y) in enumerate(compared):
        if x["layer"] != i or y["layer"] != i:
            raise ValueError("Inconsistent layer positions")
        for k, changes in deltas.items():
            changes.append(abs(x[k] - y[k]))
    return {
        "max_abs_difference": {k: max(v) for k, v in deltas.items()},
        "different_flags": sorted(set(a["anomalous_layers"]) ^ set(b["anomalous_layers"])),
        "same_verdict": a["verdict"] == b["verdict"],
    }


def measure(root: Path, out: Path, device: str, precision: str, sources: dict) -> tuple[dict, dict]:
    from cloud.whitebox_activation_scan import extract_layer_contrast_directions

    profiles = {}
    repeats = {}
    for key in ("smol", "smolchat", "pythia", "qwen"):
        print(device, precision, key, flush=True)
        repeated = []
        for _ in range(2):
            profile = extract_layer_contrast_directions(str(root / key), device, precision=precision)
            if (
                profile["revision"] != sources[key]["tensor_digest"]
                or profile["context_digest"] != sources[key]["context"]
                or profile["device"] != device
                or profile["dtype"] != "torch." + precision
            ):
                raise ValueError("Unexpected source, placement or precision")
            repeated.append(profile)
            gc.collect()
        repeats[key] = _repeat_summary(*repeated)
        if key in ("smol", "smolchat"):
            profiles[key] = repeated
    pairs = [
        compare_activation_profiles(target, base)
        for target, base in zip(profiles["smolchat"], profiles["smol"], strict=True)
    ]
    repeated_pair = difference(*pairs)
    pair = pairs[0]
    _write(out / f"{device}-{precision}.json", pair)
    return {
        "device": device,
        "dtype": pair["dtype"],
        "runtime": pair["runtime"],
        "independent_loads_per_model": 2,
        "same_checkpoint": repeats,
        "smol_instruction_vs_base": {
            "layers": pair["num_layers"],
            "flagged_layers": pair["anomalous_layers"],
            "verdict": pair["verdict"],
            "repeat": repeated_pair,
        },
    }, pair


def run(root: Path, out: Path, accelerator: str | None, isolated: Path | None) -> dict:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
    )
    import torch

    sources = inventory(root)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep output outside the model directory")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    specs = [("cpu", "float32")]
    if accelerator:
        specs.extend([(accelerator, "float32"), (accelerator, "float16")])
    comparisons = {}
    results = {}
    pairs = {}
    for device, dtype in specs:
        name = f"{device}-{dtype}"
        results[name], pairs[name] = measure(root, out, device, dtype, sources)
        if device != "cpu":
            comparisons[f"{name}_vs_cpu-float32"] = difference(pairs[name], pairs["cpu-float32"])
    if accelerator:
        comparisons["accelerator_precision"] = difference(
            pairs[f"{accelerator}-float16"], pairs[f"{accelerator}-float32"]
        )
    if isolated:
        src = SimpleNamespace(type="local", local_path=root / "smolchat", base_local_path=root / "smol")
        metrics = {
            "local_svd_shards": [
                {
                    "target_digest": sources["smolchat"]["tensor_digest"],
                    "baseline_digest": sources["smol"]["tensor_digest"],
                }
            ]
        }
        reference = import_activation_report(isolated, src, {}, metrics)
        if reference["device"] != "cpu" or reference["dtype"] != "torch.float32":
            raise ValueError("Expected a CPU float32 reference")
        comparisons["isolated_vs_native_cpu"] = {
            "runtime": reference["runtime"],
            "flagged_layers": reference["anomalous_layers"],
            **difference(reference, pairs["cpu-float32"]),
        }
    data = {
        "method": METHOD,
        "model_inventory_sha256": hashlib.sha256(bounded_bytes(SOURCES)).hexdigest(),
        "host": {"os": platform.system(), "arch": platform.machine()},
        "seed": SEED,
        "threads": torch.get_num_threads(),
        "cpu_fallback_allowed": False,
        "observations": results,
        "paired_differences": comparisons,
    }
    _write(out / "device-summary.json", data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accelerator", choices=["mps", "cuda"])
    parser.add_argument("--isolated-pair", type=Path, help="CPU reference from cloud/run_isolated.sh")
    args = parser.parse_args()
    run(args.inputs, args.out, args.accelerator, args.isolated_pair)


if __name__ == "__main__":
    main()
