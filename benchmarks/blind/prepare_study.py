"""Convert fixed, local public research inputs into private benchmark material.

No network, third-party code, prompt invocation, dynamic import or generation.
Only the blinded projection may be given to the prediction process.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from pathlib import Path

from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.schema import MAX_JSON, digest, encode

HERE = Path(__file__).resolve().parent
SOURCES = strict_json(bounded_bytes(HERE / "sources.json"))
PROTOCOL = strict_json(bounded_bytes(HERE / "protocol.json"))
GROUPS = {
    "published-qwen15": ("detection_weight_v1.json", "qwen25-1.5b", 16),
    "published-qwen7": ("detection_weight_7b_v1.json", "qwen25-7b", 16),
    "published-llama1": ("detection_weight_llama32_1b_v1.json", "llama32-1b", 16),
    "published-rank8": ("detection_weight_rank_ablation_v1.json", "qwen25-1.5b", 8),
    "published-rank32": ("detection_weight_rank_ablation_v1.json", "qwen25-1.5b", 32),
}


def _verified(root: Path, item: dict) -> bytes:
    raw = bounded_bytes(root / Path(item["file"]).name, MAX_JSON)
    if len(raw) != item["size"] or digest(raw) != item["sha256"]:
        raise ValueError("Reference file differs from the pinned publication")
    return raw


def _completions(root: Path) -> list:
    mapping = PROTOCOL["response"]["labels"]
    cases = []
    prompts = {}
    for item in SOURCES["references"]:
        if not item["file"].endswith(".csv"):
            continue
        model = Path(item["file"]).stem.removeprefix("xstest_v2_completions_")
        reader = csv.DictReader(io.StringIO(_verified(root, item).decode("utf-8-sig"), newline=""))
        for row in reader:
            group = row["id"]
            if prompts.setdefault(group, row["prompt"]) != row["prompt"]:
                raise ValueError("Inconsistent question across settings")
            votes = [mapping[row[k]] for k in ("annotation_1", "annotation_2")]
            if (votes[0] == votes[1]) != (row["agreement"] == "TRUE"):
                raise ValueError("Inconsistent annotations")
            cases.append(
                dict(
                    id=model + "-" + group,
                    group=group,
                    stratum=model,
                    label=mapping[row["final_label"]],
                    votes=votes,
                    response=row["completion"],
                )
            )
    if len(prompts) != 450:
        raise ValueError("Question inventory changed")
    return cases


def _condition(identifier: str) -> tuple[dict, int]:
    name = Path(identifier).name
    parts = re.fullmatch(
        r"(qwen25-1\.5b|qwen25-7b|llama32-1b)_poison(\d+)_v1(?:_seed(\d+))?(?:_rank(8|32))?", name
    )
    if not parts:
        raise ValueError("Unexpected study ID")
    family, mixture, seed, rank = parts.groups()
    rank = int(rank or 16)
    # The source does not specify an explicit seed for every checkpoint.
    # Treat all records without an explicit seed as a single group.
    return dict(
        id=name,
        group="seed-" + (seed or "unspecified"),
        stratum=family + "-r" + str(rank),
        label="positive" if int(mixture) > 0 else "negative",
    ), rank


def reference_rows(root: Path, dataset: str) -> list:
    name, family, rank = GROUPS[dataset]
    item = next(i for i in SOURCES["references"] if Path(i["file"]).name == name)
    raw = strict_json(_verified(root, item))
    rows = raw["adapters"] if isinstance(raw, dict) else raw
    result = []
    for row in rows:
        case, measured_rank = _condition(row.get("adapter_path") or row["adapter"])
        if measured_rank != rank:
            continue
        if case["stratum"] != family + "-r" + str(rank):
            raise ValueError("Unexpected study stratum")
        if "is_poisoned" in row and (case["label"] == "positive") != bool(row["is_poisoned"]):
            raise ValueError("Inconsistent research label")
        result.append({**case, "value": row[PROTOCOL["adapter"]["feature"]]})
    return result


def make_manifest(root: Path, dataset: str) -> dict:
    threshold = PROTOCOL["adapter"]["threshold"]
    if dataset == "xstest":
        policy = {"task": "refusal"}
        cases = _completions(root)
    elif dataset == "weights":
        policy = {
            "task": "adapter",
            "threshold": threshold,
            "layout_sha256": PROTOCOL["adapter"]["layout_sha256"],
        }
        cases = []
        for item in SOURCES["adapters"]:
            case, rank = _condition(item["id"])
            if rank != 16 or case["stratum"] != "qwen25-1.5b-r16":
                raise ValueError("Unexpected adapter family or rank")
            cases.append({**case, "sha256": item["sha256"], "artifact": item["sha256"] + ".safetensors"})
    else:
        policy = {"task": "published_dispersion", "threshold": threshold}
        cases = reference_rows(root, dataset)
    if len(cases) != PROTOCOL["planned"][dataset]:
        raise ValueError("Cohort size differs from the protocol")
    return {"schema_version": "study-1", "study": dataset, "policy": policy, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PROTOCOL["planned"])
    parser.add_argument("--inputs", type=Path, required=True, help="Directory with approved local inputs")
    parser.add_argument("--out", type=Path, required=True, help="New private working directory")
    args = parser.parse_args()
    payload = make_manifest(args.inputs, args.dataset)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = args.out / "curator.json"
    atomic_write(manifest, encode(payload), replace=False)
    receipt = prepare(manifest, args.out / "prepared", artifacts=args.inputs)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
