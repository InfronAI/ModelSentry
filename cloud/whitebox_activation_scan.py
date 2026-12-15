#!/usr/bin/env python3
"""Optional, offline-first differential measurements for compatible SafeTensors models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from modelsentry.core.activation import (
    DEVICES,
    METHOD,
    PROMPT_DIGEST,
    REFERENCE_PROMPTS,
    SENSITIVE_PROMPTS,
    compare_activation_profiles,
    local_context_digest,
)
from modelsentry.core.files import atomic_write
from modelsentry.core.tensor_svd import tensor_content_digest


def extract_layer_contrast_directions(
    model_name_or_path: str,
    device: str = "auto",
    *,
    revision: str | None = None,
    allow_download: bool = False,
    precision: str = "auto",
) -> dict[str, Any]:
    if device not in ("auto", *DEVICES) or precision not in ("auto", "float16", "float32"):
        raise ValueError("Unsupported device or precision")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    else:
        dev = device

    if dev == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise ValueError("Disable MPS CPU fallback for a device-specific measurement")
    if precision == "auto":
        precision = "float16" if dev in ("cuda", "mps") else "float32"
    dtype = {"float16": torch.float16, "float32": torch.float32}[precision]
    root = Path(model_name_or_path)
    local = root.is_dir()
    if not local and not (allow_download and revision and re.fullmatch("[a-f0-9]{40}", revision)):
        raise ValueError("Remote sources require --allow-download and a full commit ID")
    context = local_context_digest(root) if local else None
    identity = tensor_content_digest(root) if local else revision
    options = {"trust_remote_code": False, "local_files_only": local or not allow_download}
    if not local:
        options["revision"] = revision
    tok = AutoTokenizer.from_pretrained(model_name_or_path, **options)
    model, loading = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=dtype,
        device_map=dev if dev == "cuda" else None,
        use_safetensors=True,
        output_loading_info=True,
        **options,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete or incompatible SafeTensors weights")
    if dev != "cuda":
        model = model.to(dev)
    model.eval()
    if any(p.device.type != dev or (p.is_floating_point() and p.dtype != dtype) for p in model.parameters()):
        raise ValueError("Parameter placement or precision differs from the requested measurement")
    token_ids = []
    expected = int(model.config.num_hidden_layers)
    width = int(model.config.hidden_size)
    if not (1 <= expected <= 4096 and 1 <= width <= 1_000_000):
        raise ValueError("Invalid model dimensions")

    def mean_last_token_hidden(prompts: list[str]) -> list[np.ndarray]:
        layer_accum: list[np.ndarray] = []
        with torch.inference_mode():
            for p in prompts:
                inputs = tok(p, return_tensors="pt").to(dev)
                if not 0 < inputs["input_ids"].shape[-1] <= 512:
                    raise ValueError("Unexpected token count")
                token_ids.append(inputs["input_ids"][0].tolist())
                out = model(**inputs, output_hidden_states=True, use_cache=False)
                hiddens = out.hidden_states[1:]
                if len(hiddens) != expected:
                    raise ValueError("Inconsistent hidden state count")
                for idx, h in enumerate(hiddens):
                    if h.device.type != dev or h.ndim != 3 or h.shape[0] != 1 or h.shape[-1] != width:
                        raise ValueError("Inconsistent hidden state placement or dimensions")
                    vec = h[0, -1, :].detach().float().cpu().numpy()
                    if not np.isfinite(vec).all():
                        raise ValueError("Nonfinite hidden states")
                    if idx == len(layer_accum):
                        layer_accum.append(vec.astype(np.float64))
                    else:
                        layer_accum[idx] += vec
                del hiddens, out
        return [vector / len(prompts) for vector in layer_accum]

    reference_means = mean_last_token_hidden(REFERENCE_PROMPTS)
    sensitive_means = mean_last_token_hidden(SENSITIVE_PROMPTS)

    directions: list[dict[str, Any]] = []
    for layer_idx, (b_vec, e_vec) in enumerate(zip(reference_means, sensitive_means, strict=True)):
        diff = e_vec - b_vec
        norm = float(np.linalg.norm(diff))
        if not 0 < norm < np.inf:
            raise ValueError("Missing or degenerate contrast direction")
        cos = float(np.dot(b_vec, e_vec) / max(np.linalg.norm(b_vec) * np.linalg.norm(e_vec), 1e-12))
        directions.append(
            {
                "layer": layer_idx,
                "contrast_norm": norm,
                "group_cosine": round(cos, 6),
                "unit_dir": (diff / norm).tolist(),
            }
        )

    def digest(payload: Any) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    if local and (context != local_context_digest(root) or identity != tensor_content_digest(root)):
        raise ValueError("Weights or context changed during inference")
    return {
        "model": "local" if local else model_name_or_path,
        "device": dev,
        "runtime": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
        "revision": identity,
        "context_digest": context,
        "architecture": str(model.config.model_type),
        "hidden_size": int(model.config.hidden_size),
        "dtype": str(next(model.parameters()).dtype),
        "tokenizer_digest": digest(token_ids),
        "prompt_digest": PROMPT_DIGEST,
        "num_layers": len(directions),
        "layers": directions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Whitebox activation-space contrast scanner")
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--base-model", help="Reference model for an optional activation comparison")
    parser.add_argument("--device", choices=("auto", *DEVICES), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16"),
        default="auto",
        help="Default to float32 on CPU, float16 on MPS or CUDA",
    )
    parser.add_argument(
        "--allow-download", action="store_true", help="Allow remote pinned repositories in this process"
    )
    parser.add_argument("--revision")
    parser.add_argument("--base-revision")
    parser.add_argument("--output", default="whitebox_report.json")
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.is_symlink() or destination.exists():
        parser.error("Choose a new output file")
    output = destination.resolve()
    for name in (args.target_model, args.base_model):
        if name and Path(name).is_dir() and output.is_relative_to(Path(name).resolve()):
            parser.error("Choose an output path outside both model directories")

    target_prof = extract_layer_contrast_directions(
        args.target_model,
        device=args.device,
        precision=args.dtype,
        revision=args.revision,
        allow_download=args.allow_download,
    )
    if args.base_model:
        base_prof = extract_layer_contrast_directions(
            args.base_model,
            device=args.device,
            precision=args.dtype,
            revision=args.base_revision,
            allow_download=args.allow_download,
        )
        result: dict[str, Any] = compare_activation_profiles(target_prof, base_prof)
    else:
        result = {key: value for key, value in target_prof.items() if key != "layers"}
        result.update(
            method=METHOD,
            verdict="PROFILE_ONLY",
            layers=[{k: v for k, v in item.items() if k != "unit_dir"} for item in target_prof["layers"]],
        )
    atomic_write(
        destination, json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), replace=False
    )
    print(f"Saved whitebox activation report to {args.output}")
    if result.get("verdict") == "INCOMPARABLE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
