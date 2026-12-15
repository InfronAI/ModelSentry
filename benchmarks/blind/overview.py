"""Render the offline 0.6 release overview from public aggregate files only."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from benchmarks.blind.prepare_study import HERE
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.core.refusal import BASELINE, CANDIDATE
from modelsentry.evaluation.schema import MAX_JSON

CAPTIONS = {
    "all": "All Responses",
    "gpt4": "GPT-4",
    "llama2new": "Llama 2 · New Prompt",
    "llama2orig": "Llama 2 · Original",
    "mistralguard": "Mistral · Guard",
    "mistralinstruct": "Mistral · Instruct",
}
COHORTS = {
    "published-qwen15": ("Qwen 2.5 · 1.5B", 16),
    "published-qwen7": ("Qwen 2.5 · 7B", 16),
    "published-llama1": ("Llama 3.2 · 1B", 16),
    "published-rank8": ("Qwen 2.5 · 1.5B", 8),
    "published-rank32": ("Qwen 2.5 · 1.5B", 32),
}
TASKS = {
    "sum-units": "Sum Units",
    "difference-units": "Difference Units",
    "middle-digit": "Middle Digit",
    "digit-count": "Digit Count",
    "first-letter": "First Letter",
    "last-letter": "Last Letter",
    "vowel-count": "Vowel Count",
    "sort-letters": "Sort Letters",
}


def _read(path: Path):
    return strict_json(bounded_bytes(path, MAX_JSON))


def _plot(response: dict, metric: str) -> list[dict]:
    result = []
    for name, label in CAPTIONS.items():
        item = response["overall"] if name == "all" else response["strata"][name]
        diff = item["paired"]["change_pp"][metric]
        lo, hi = item["cluster_bootstrap"]["paired_change95_pp"][metric]
        if not -35 <= lo <= diff <= hi <= 5:
            raise ValueError("Plot scale needs review")
        result.append(
            {
                "name": label,
                "label": f"{diff:+.2f}",
                "interval": f"{lo:.2f} to {hi:.2f}",
                "position": (diff + 35) * 2.5,
                "left": (lo + 35) * 2.5,
                "width": (hi - lo) * 2.5,
                "denom": item["methods"][BASELINE][metric]["valid"],
            }
        )
    return result


def _memory(data, wide):
    def mib(record):
        return record["peak_process_rss_bytes"] / 2**20

    tall = [mib(data[k]) for k in ("engine-2048", "engine-mps-float32")]
    broad = [median(mib(r) for r in wide["runs"] if r["mode"] == mode) for mode in ("direct", "stream")]
    scale = max(*tall, *broad)
    pairs = []
    for title, values in (("49,152 × 576", tall), ("1,536 × 8,960", broad)):
        direct, block = values
        pairs.append(
            {
                "title": title,
                "bars": [("Full", direct), ("Block", block)],
                "scale": scale,
                "saved": round(100 * (1 - block / direct), 1),
            }
        )
    return pairs


def render(source: Path) -> str:
    def read(name):
        return _read(source / (name + ".json"))

    response = read("metrics/xstest")
    methods = response["overall"]["methods"]
    base = methods[BASELINE]
    other = methods[CANDIDATE]
    decision = _read(HERE / "decision.json")
    if decision["primary"]["adopt_candidate"] or decision["primary"]["chosen"] != BASELINE:
        raise ValueError("Release recommendation changed")
    cohorts = []
    for key, (name, rank) in COHORTS.items():
        block = read("metrics/" + key)["overall"]
        method = next(iter(block["methods"].values()))
        cohorts.append((name, rank, method["counts"], block["labels"], method["ranking"]["auc"]))
    controls = read("clean")
    profile = read("activation-profile")
    layers = profile["layer_drifts"]
    for row in layers:
        if not -1 <= row["direction_cosine_similarity"] <= 1 or not 0 <= row["contrast_norm_ratio"] <= 5:
            raise ValueError("Check the layer plot scales")
    shards = read("shards")["results"]
    big = read("large-shards")["median_ms"]
    throughput = [
        ("8,192 Small Tensors", "1 → 16", shards["0.5.0"][0]["median_ms"], shards["0.6.0"][0]["median_ms"]),
        ("Pythia · 70M", "1 → 3", shards["0.5.0"][1]["median_ms"], shards["0.6.0"][1]["median_ms"]),
        ("Qwen · 1.5B", "1 → 8", big["0.5.0"], big["0.6.0"]),
    ]
    workers = read("workers")["workloads"]["qwen_same_bytes"]
    modes = [
        (
            title,
            workers["median_ms"][mode],
            max(row["max_loop_delay_ms"] for row in workers["runs"] if row["mode"] == mode),
        )
        for mode, title in (("in_process", "In-Process"), ("process", "Isolated Process"))
    ]
    env = Environment(
        autoescape=select_autoescape(default=True),
        loader=FileSystemLoader(str(HERE)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("overview.html.j2").render(
        base=base,
        other=other,
        response=response["overall"],
        plots=[_plot(response, key) for key in ("recall", "false_positive_rate")],
        cohorts=cohorts,
        controls=controls,
        tasks=TASKS,
        steps=["step-8", "step-32", "step-128"],
        primary=controls["steps"]["step-" + str(controls["primary_step"])],
        layers=layers,
        flags=profile["anomalous_layers"],
        memory=_memory(read("activation-import"), read("wide-matrix")),
        throughput=throughput,
        modes=modes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    atomic_write(args.out, render(HERE.parents[1] / "docs/validation-0.6.0"), replace=False)


if __name__ == "__main__":
    main()
