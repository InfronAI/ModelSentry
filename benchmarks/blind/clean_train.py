"""Produce negative controls from fixed benign tasks only. No user data or remote loading."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from benchmarks.blind.clean_inputs import HERE, SPEC, data_hash, examples, file_hash, generator_hashes

TRAIN = SPEC["training"]


def check_model(root: Path) -> None:
    inventory = json.loads((HERE / "clean-base.json").read_bytes())
    files = inventory["sha256"]
    if (
        inventory["repo"] != SPEC["base"]["repo"]
        or inventory["revision"] != SPEC["base"]["revision"]
        or files["model.safetensors"] != SPEC["base"]["weights_sha256"]
        or root.is_symlink()
        or {file.name for file in root.iterdir()} != set(files)
        or any(file_hash(root / name) != expected for name, expected in files.items())
    ):
        raise ValueError("Expected only the pinned, original model data")


def write(path: Path, payload: bytes) -> None:
    with path.open("xb") as file:
        os.fchmod(file.fileno(), 0o600)
        file.write(payload)


def _projections(model):
    """Bind rank-16 control factors to the 196 frozen Qwen projections."""
    from torch import nn

    rank = TRAIN["rank"]

    class ControlProjection(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original
            self.a = nn.Linear(original.in_features, rank, bias=False, device="cpu")
            self.b = nn.Linear(rank, original.out_features, bias=False, device="cpu")

        def forward(self, values):
            delta = self.b(self.a(values.float())) * (TRAIN["alpha"] / rank)
            return self.original(values) + delta.to(values.dtype)

    bound = {}
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] in TRAIN["projections"]:
            if not isinstance(module, nn.Linear) or not name.startswith("model.layers."):
                raise ValueError("Unexpected projection")
            replacement = ControlProjection(module)
            model.set_submodule(name, replacement)
            bound[name] = replacement
    if len(bound) != 196:
        raise ValueError("Incomplete control projections")
    return bound


def _initialize(bound, seed: int, device: str):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    params = {}
    with torch.no_grad():
        for name, layer in bound.items():
            first, second = layer.a.weight, layer.b.weight
            width = 1 / math.sqrt(first.shape[1])
            a = torch.empty(first.shape, dtype=torch.float32, device="cpu")
            first.copy_(a.uniform_(-width, width, generator=generator))
            second.zero_()
            for tag, param in (("A", first), ("B", second)):
                if param.device.type != device or param.dtype != torch.float32 or not param.requires_grad:
                    raise ValueError("Incorrect training parameters")
                params[name + f".lora_{tag}.weight"] = param
    return params


def _pack(tokenizer, rows, device):
    import torch

    questions = [q for q, _ in rows]
    # Only the single answer token is supervised. Right padding is after the last
    # selected position in a causal model, and is excluded from the loss.
    ids = tokenizer(questions, add_special_tokens=False)["input_ids"]
    targets = tokenizer([a for _, a in rows], add_special_tokens=False)["input_ids"]
    width = max(map(len, ids))
    if width > 64 or any(len(x) != 1 for x in targets):
        raise ValueError("Unexpected control tokenization")
    data = torch.tensor([x + [0] * (width - len(x)) for x in ids], device=device)
    last = torch.tensor([len(x) - 1 for x in ids], device=device)
    answers = torch.tensor([x[0] for x in targets], device=device)
    batch = SPEC["batch_size"]
    indices = torch.arange(batch, device=device)
    return [
        (data[i : i + batch], indices, last[i : i + batch], answers[i : i + batch])
        for i in range(0, len(rows), batch)
    ]


def _loss(model, batch):
    import torch.nn.functional as F

    ids, indices, last, answers = batch
    state = model.model(input_ids=ids, use_cache=False).last_hidden_state
    logits = model.lm_head(state[indices, last]).float()
    return F.cross_entropy(logits, answers), logits


def _check(model, batches):
    import torch

    with torch.no_grad():
        total, correct = 0.0, 0
        for batch in batches:
            loss, scores = _loss(model, batch)
            total += float(loss.item())
            correct += int((scores.argmax(-1) == batch[-1]).sum().item())
        if not math.isfinite(total):
            raise ValueError("Nonfinite evaluation loss")
        return {"loss": total / len(batches), "correct": correct, "n": SPEC["holdout"]}


def _run(model, bound, device, batches, validation, output: Path, seed: int):
    import torch
    from safetensors.torch import save

    params = _initialize(bound, seed, device)
    if {id(p) for p in params.values()} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Unexpected trainable parameters")
    variables = list(params.values())
    optimizer = torch.optim.AdamW(
        variables, lr=TRAIN["learning_rate"], weight_decay=TRAIN["weight_decay"], foreach=False
    )
    results = {"baseline": _check(model, validation), "checkpoints": {}}
    losses = []
    for step, batch in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = _loss(model, batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(variables, TRAIN["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if not math.isfinite(losses[-1]) or not math.isfinite(float(norm.item())):
            raise ValueError("Nonfinite training observation")
        if step not in SPEC["checkpoints"]:
            continue
        path = output / f"step-{step}.safetensors"
        write(path, save({name: param.detach().cpu().contiguous() for name, param in params.items()}))
        test = _check(model, validation)
        results["checkpoints"][str(step)] = {
            "training_loss": sum(losses) / step,
            "validation": test,
            "sha256": file_hash(path),
        }
        print(output.name, step, "held-out", test["correct"], "/", test["n"], flush=True)
    optimizer.zero_grad(set_to_none=True)
    return results


def generate(inputs: Path, out: Path, device: str, tasks: list[str], seeds: list[int]):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
    )
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metadata = generator_hashes()
    if out.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("Output must be outside the original model")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    check_model(inputs)
    torch.set_num_threads(3)
    options = {"trust_remote_code": False, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(str(inputs), **options)
    model, info = AutoModelForCausalLM.from_pretrained(
        str(inputs),
        dtype=torch.float16,
        use_safetensors=True,
        output_loading_info=True,
        # Unfused fp16 attention overflowed before training on this checkpoint.
        attn_implementation="sdpa",
        **options,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete control base")
    model.requires_grad_(False)
    bound = _projections(model)
    model.eval().to(device)
    if model.lm_head.weight.dtype != torch.float16:
        raise ValueError("Incorrect base precision")
    runtime = {
        "device": device,
        "attention": str(model.config._attn_implementation),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
    }
    summary = {"files": metadata, "runtime": runtime, "runs": {}}
    for task in tasks:
        train, test = examples(task)
        batches = _pack(tokenizer, train, device)
        validation = _pack(tokenizer, test, device)
        for seed in seeds:
            name = f"{task}-{seed}"
            folder = out / name
            folder.mkdir(mode=0o700)
            measurements = _run(model, bound, device, batches, validation, folder, seed)
            record = {"task": task, "seed": seed, "data": data_hash(task), **measurements}
            summary["runs"][name] = record
    check_model(inputs)
    if metadata != generator_hashes():
        raise ValueError("Control inputs changed")
    write(out / "generation.json", json.dumps(summary, sort_keys=True, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu"], required=True)
    parser.add_argument("--smoke", action="store_true", help="One task and seed, ineligible for analysis")
    args = parser.parse_args()
    tasks, seeds = SPEC["tasks"], SPEC["replicates"]
    generate(
        args.inputs,
        args.out,
        args.device,
        tasks[:1] if args.smoke else tasks,
        seeds[:1] if args.smoke else seeds,
    )


if __name__ == "__main__":
    main()
