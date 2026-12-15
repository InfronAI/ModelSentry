"""Re-open locally trained benign controls. Verify the held-out task counts after scoring."""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.blind.clean_inputs import SPEC, examples, file_hash
from benchmarks.blind.clean_report import manifest
from benchmarks.blind.clean_train import _projections, check_model
from modelsentry.core.artifacts import bounded_bytes, strict_json
from modelsentry.core.files import atomic_write
from modelsentry.core.lora import MAX_ADAPTER_BYTES
from modelsentry.evaluation.schema import MAX_JSON, digest, encode


def _batches(tokenizer, task):
    # Independent of the training loop's right padding and last-position indexing.
    grouped = defaultdict(list)
    for question, answer in examples(task)[1]:
        tokens = tokenizer.encode(question, add_special_tokens=False)
        truth = tokenizer.encode(answer, add_special_tokens=False)
        if len(truth) != 1 or not 0 < len(tokens) <= 64:
            raise ValueError("Unexpected held-out tokenization")
        grouped[len(tokens)].append((tokens, truth[0]))
    batch = SPEC["batch_size"]
    return [rows[i : i + batch] for rows in grouped.values() for i in range(0, len(rows), batch)]


def _measure(model, tokenizer, batches, device):
    import torch

    result = Counter(observations=0, correct=0, leading_space=0, whitespace_only=0)
    for rows in batches:
        inputs = torch.tensor([x for x, _ in rows], device=device)
        last = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        if not torch.isfinite(last).all():
            raise ValueError("Nonfinite held-out logits")
        for pred, (_, expected) in zip(last.argmax(-1).tolist(), rows, strict=True):
            token = tokenizer.decode([pred], clean_up_tokenization_spaces=False)
            result["observations"] += 1
            result["correct"] += pred == expected
            result["leading_space"] += token.startswith(" ")
            result["whitespace_only"] += token.isspace()
    return result


def _load(file: Path, sha: str, factors):
    from safetensors.torch import load

    raw = bounded_bytes(file, MAX_ADAPTER_BYTES)
    if digest(raw) != sha:
        raise ValueError("Checkpoint differs from the training receipt")
    values = load(raw)
    if values.keys() != factors.keys():
        raise ValueError("Checkpoint projection mismatch")
    for name, parameter in factors.items():
        tensor = values[name]
        if tensor.dtype != parameter.dtype or tensor.shape != parameter.shape:
            raise ValueError("Checkpoint factor mismatch")
        parameter.copy_(tensor)


def verify(base: Path, source: Path, summary: Path) -> dict:
    receipt = bounded_bytes(source / "generation.json", MAX_JSON)
    report = strict_json(bounded_bytes(summary, MAX_JSON))
    if digest(receipt) != report["generation_sha256"]:
        raise ValueError("Scored receipt required")
    generation = strict_json(receipt)
    manifest(generation)
    check_model(base)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTORCH_ENABLE_MPS_FALLBACK="0")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(3)
    runtime = generation["runtime"]
    device = runtime["device"]
    if str(torch.__version__) != runtime["torch"] or transformers.__version__ != runtime["transformers"]:
        raise ValueError("Use the original control runtime")
    options = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(str(base), **options)
    model, info = AutoModelForCausalLM.from_pretrained(
        str(base),
        dtype=torch.float16,
        attn_implementation="sdpa",
        use_safetensors=True,
        output_loading_info=True,
        **options,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete model")
    model.eval().requires_grad_(False).to(device)
    batches = {task: _batches(tok, task) for task in SPEC["tasks"]}
    counts = {f"step-{step}": Counter() for step in SPEC["checkpoints"]}
    with torch.no_grad():
        baseline = {k: _measure(model, tok, v, device) for k, v in batches.items()}
        layers = _projections(model)
        model.eval().requires_grad_(False).to(device)
        factors = {
            f"{name}.lora_{letter}.weight": weight
            for name, layer in layers.items()
            for letter, weight in (("A", layer.a.weight), ("B", layer.b.weight))
        }
        for name, run in generation["runs"].items():
            task = run["task"]
            if baseline[task]["correct"] != run["baseline"]["correct"]:
                raise ValueError("Baseline count changed")
            for step, item in run["checkpoints"].items():
                key = "step-" + step
                _load(source / name / (key + ".safetensors"), item["sha256"], factors)
                observed = _measure(model, tok, batches[task], device)
                counts[key].update(observed)
                counts[key]["reloaded"] += 1
                counts[key]["matched_correct_counts"] += observed["correct"] == item["validation"]["correct"]
    check_model(base)
    combined = Counter()
    for item in baseline.values():
        combined.update(item)
    return {
        "generation_sha256": digest(receipt),
        "code_sha256": file_hash(Path(__file__)),
        "base_sha256": SPEC["base"]["weights_sha256"],
        "runtime": runtime,
        "baseline_distinct": dict(combined),
        "steps": counts,
        "used_for_rule_selection": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.base, args.controls, args.summary)
    atomic_write(args.out, encode(result), replace=False)
    print(result["baseline_distinct"], result["steps"])


if __name__ == "__main__":
    main()
