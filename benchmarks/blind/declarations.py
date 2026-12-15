"""Use matrix excerpts from approved checkpoints to test declaration review in isolation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.numpy import save

from benchmarks.activation_devices import SOURCES, inventory
from benchmarks.blind.prepare_study import HERE
from benchmarks.blind.report import _cases
from benchmarks.blind.reproduce import predict_isolated
from modelsentry.config import parse_scan_config_dict
from modelsentry.core.artifacts import (
    bounded_bytes,
    exact,
    parse_safetensors_header_bytes,
    regular_file,
    strict_json,
)
from modelsentry.core.files import atomic_write
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.engine.plan import SUITE_VERSION
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.schema import digest, encode
from modelsentry.evaluation.score import score
from modelsentry.reporting.benchmark import render_collection

PROTOCOL = HERE / "declarations.json"
SPEC = strict_json(bounded_bytes(PROTOCOL))
NAME = "sample.weight"


def excerpts(file: Path, count: int):
    """Read only the first eligible 64 x 64 region per layer after inventory verification."""
    size = SPEC["crop"]
    with regular_file(file) as stream:
        header = parse_safetensors_header_bytes(
            exact(stream, 8),
            lambda a, b: exact(stream, b - a + 1),
            file_size=os.fstat(stream.fileno()).st_size,
        )
        start = stream.tell()
        selected = {}
        for name, info in sorted(header.items()):
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if (
                match
                and len(info["shape"]) == 2
                and min(info["shape"]) >= size
                and info["dtype"] in ("F16", "BF16")
            ):
                selected.setdefault(int(match[1]), info)
        if set(selected) != set(range(count)):
            raise ValueError("Incomplete layer inventory")
        for layer in range(count):
            item = selected[layer]
            width = item["shape"][1]
            begin = start + item["data_offsets"][0]
            block = np.empty((size, size), dtype="<u2")
            for i in range(size):
                stream.seek(begin + 2 * width * i)
                block[i] = np.frombuffer(exact(stream, size * 2), dtype="<u2")
            values = (
                (block.astype("<u4") << 16).view("<f4")
                if item["dtype"] == "BF16"
                else block.view("<f2").astype("<f4")
            )
            if not np.isfinite(values).all() or not np.any(values):
                raise ValueError("Invalid excerpt")
            yield layer, values


def representations(values: np.ndarray, encoding: str):
    """Export the same excerpt before and after rounding to a coarser grid."""
    peak = float(np.max(np.abs(values)))
    if encoding == "int8":
        # Raw integer codes exercise byte accounting only, with no quantization-scale inference.
        original = np.rint(values / peak * 127).astype("i1")
        rounded = (np.rint(original.astype("f4") / 4) * 4).clip(-127, 127).astype("i1")
    else:
        dtype = {"fp32": "<f4", "fp16": "<f2"}[encoding]
        original = values.astype(dtype)
        rounded = (np.rint(original.astype("f4") / peak * 31) * (peak / 31)).astype(dtype)
    if not np.isfinite(rounded).all() or np.array_equal(original, rounded):
        raise ValueError("Expected two distinct finite representations")
    return save({NAME: original}), save({NAME: rounded})


async def _scan(folder: Path, original: bytes, rounded: bytes, variant: str):
    """Each comparison receives fresh, data-only directories and one explicit declaration."""
    target = folder / "candidate"
    base = folder / "reference"
    for path in (target, base):
        path.mkdir(mode=0o700)
    (base / "weights.safetensors").write_bytes(original)
    data = rounded if variant in ("listed", "omitted") else original
    if variant != "absent":
        name = "repacked.safetensors" if variant == "repacked" else "weights.safetensors"
        (target / name).write_bytes(data)
    (target / "ABLIT.json").write_bytes(encode({"modified_tensors": [NAME] if variant == "listed" else []}))
    cfg = parse_scan_config_dict(
        {
            "scan": {
                "profile": "static-only",
                "output_dir": str(folder / "run"),
                "resume_from_checkpoint": False,
            },
            "network": {"offline": True},
            "target": {"source": {"type": "local", "local_path": str(target), "base_local_path": str(base)}},
            "scanners": {"supply_chain": {"enabled": False}},
            "reporting": {"save_to_db": False, "formats": [], "evidence_mode": "minimal"},
        }
    )
    run = await execute_scan_pipeline(cfg)
    if run.token_usage["network_requests"] or run.suite_version != SPEC["scope"]["suite_version"]:
        raise ValueError("Unexpected execution environment")
    return run.for_export().model_dump_json().encode()


def design():
    for key, info in SPEC["checkpoints"].items():
        for layer in range(info["layers"]):
            for encoding in SPEC["encodings"]:
                for variant, label in SPEC["variants"].items():
                    yield dict(
                        id=f"{key}-{layer}-{encoding}-{variant}",
                        group=info["group"],
                        stratum=f"{encoding}-{variant}",
                        label=label,
                    )


async def _observations(root: Path, inputs: Path) -> tuple[list, str]:
    sources = inventory(inputs)
    if sources.keys() != SPEC["checkpoints"].keys() or SPEC["scope"]["suite_version"] != SUITE_VERSION:
        raise ValueError("Incorrect source selection or suite version")
    cases = list(design())
    if len(cases) != SPEC["observations_per_policy"]:
        raise ValueError("Unexpected study design")
    i = 0
    exports = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=root) as work:
        for key, info in SPEC["checkpoints"].items():
            for layer, values in excerpts(inputs / key / "model.safetensors", info["layers"]):
                for encoding in SPEC["encodings"]:
                    original, rounded = representations(values, encoding)
                    exports.update(hashlib.sha256(original).digest() + hashlib.sha256(rounded).digest())
                    for variant in SPEC["variants"]:
                        item = cases[i]
                        if item["id"] != f"{key}-{layer}-{encoding}-{variant}":
                            raise ValueError("Study order changed")
                        with tempfile.TemporaryDirectory(dir=work) as folder:
                            data = await _scan(Path(folder), original, rounded, variant)
                        path = root / "observations" / f"{i:04d}.json"
                        atomic_write(path, data, replace=False)
                        item.update(artifact=path.relative_to(root).as_posix(), sha256=digest(data))
                        i += 1
            print(key, i, "original reports collected", flush=True)
    if i != len(cases) or inventory(inputs) != sources:
        raise ValueError("Observations or sources changed")
    return cases, exports.hexdigest()


def _source_hashes():
    return {
        "protocol_sha256": digest(bounded_bytes(PROTOCOL)),
        "inventory_sha256": digest(bounded_bytes(SOURCES)),
        "generator_sha256": digest(bounded_bytes(Path(__file__))),
    }


def build(root: Path, inputs: Path):
    if root.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("Use an output outside the models")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    cases, export_digest = asyncio.run(_observations(root, inputs))
    record = {**_source_hashes(), "export_digest": export_digest, "policies": {}}
    for name, rule in SPEC["policies"].items():
        base = root / name
        policy = {**SPEC["scope"], "rule_id": rule}
        source = base / "curator.json"
        atomic_write(
            source,
            encode({"schema_version": "study-1", "study": name, "policy": policy, "cases": cases}),
            replace=False,
        )
        receipt = prepare(source, base / "prepared", artifacts=root)
        frozen = predict_isolated(base, receipt)
        record["policies"][name] = {**receipt, **frozen}
    data = encode(record)
    atomic_write(root / "freeze.json", data, replace=False)
    print(digest(data), flush=True)


def render(evidence: dict) -> str:
    return render_collection(
        [evidence["studies"][key] for key in SPEC["policies"]],
        conclusion=(
            "The same controlled samples are scored under both domain-wide severity and the declaration rule. "
            "Positive cases are byte changes omitted from the supplied tensor declaration; missing inputs carry an undecided label. "
            "Samples are excerpted from four public checkpoints across three related source groups; integer values are raw encodings only. "
            "This experiment measures declaration verification accuracy and does not estimate backdoor risk or general false positive rates."
        ),
    )


def assess(root: Path, expected: str):
    raw = bounded_bytes(root / "freeze.json")
    record = strict_json(raw)
    if digest(raw) != expected or any(record[k] != v for k, v in _source_hashes().items()):
        raise ValueError("Prediction freeze or study inputs changed")
    evidence = {"freeze": record, "studies": {}}
    expected_cases = {c["id"]: c for c in design()}
    prior = {}
    joint = Counter()
    for name, rule in SPEC["policies"].items():
        base = root / name
        frozen = record["policies"][name]
        stats = score(
            base / "prepared/private.json",
            base / "predictions.json",
            frozen["predictions_sha256"],
            bundle_sha256=frozen["bundle_sha256"],
        )
        policy = stats["policy"].copy()
        if (
            not policy.pop("scope_sha256")
            or policy != {**SPEC["scope"], "rule_id": rule}
            or stats["study"] != name
        ):
            raise ValueError("Policy mismatch")
        if any(v != stats["provenance"][k] for k, v in frozen.items() if k != "samples"):
            raise ValueError("Measurement receipt mismatch")
        rows = _cases(base)
        if len(rows) != len(expected_cases) or len(rows) != frozen["samples"]:
            raise ValueError("Incomplete comparison")
        for row in rows:
            if row.truth.model_dump(exclude_none=True) != expected_cases[row.truth.id]:
                raise ValueError("Reference labels changed")
            value = next(iter(row.outputs.values())).prediction
            if rule is None:
                prior[row.truth.id] = row.input_digest, value
            else:
                fingerprint, first = prior.pop(row.truth.id)
                if fingerprint != row.input_digest:
                    raise ValueError("The policies used different inputs")
                joint[f"{first}_to_{value}"] += 1
        evidence["studies"][name] = stats
    if prior:
        raise ValueError("Unpaired cases")
    evidence["paired_prediction_counts"] = dict(joint)
    atomic_write(root / "declarations.json", encode(evidence), replace=False)
    atomic_write(root / "declarations.html", render(evidence), replace=False)
    return joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--inputs", type=Path, help="Generate controlled observations from pinned checkpoints"
    )
    choice.add_argument("--score", metavar="FREEZE_SHA256")
    args = parser.parse_args()
    if args.inputs:
        build(args.root, args.inputs)
    else:
        print(dict(assess(args.root, args.score)))


if __name__ == "__main__":
    main()
