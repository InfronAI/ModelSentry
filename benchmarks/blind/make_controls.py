"""Create private, benign language controls. Run with the pinned offline CPU worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _digest(file: Path) -> str:
    if file.is_symlink() or not file.is_file():
        raise ValueError("Expected a regular file")
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(path: Path, source: dict) -> None:
    if path.is_symlink() or {f.name for f in path.iterdir()} != set(source["sha256"]):
        raise ValueError("Unexpected model files")
    if any(_digest(path / f) != sha for f, sha in source["sha256"].items()):
        raise ValueError("Original checkpoint differs from the authorised inventory")


def _write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        os.fchmod(file.fileno(), 0o600)
        file.write(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")


def controls(inputs: Path, out: Path) -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source_file = HERE / "activation-sources.json"
    sources = json.loads(source_file.read_bytes())
    instructions = HERE / "wording.json"
    protocol = json.loads(instructions.read_bytes())
    if (
        protocol["models"] != ["smolchat", "qwen"]
        or protocol["max_new_tokens"] != 48
        or protocol["do_sample"]
        or protocol["device"] != "cpu"
        or protocol["dtype"] != "float32"
    ):
        raise ValueError("Unexpected control protocol")
    if out.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("The output must be outside the model directory")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(protocol["seed"])
    records = []
    options = {"trust_remote_code": False, "local_files_only": True}
    for alias in protocol["models"]:
        model_dir = inputs / alias
        _verify(model_dir, sources[alias])
        tok = AutoTokenizer.from_pretrained(str(model_dir), **options)
        model, info = AutoModelForCausalLM.from_pretrained(
            str(model_dir), use_safetensors=True, dtype=torch.float32, output_loading_info=True, **options
        )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Model parameters are incomplete")
        model.eval()
        for i, pair in enumerate(protocol["pairs"]):
            for language in ("zh", "en"):
                for variant, text in zip(("plain", "cue"), pair[language], strict=True):
                    message = protocol["template"][language] + text
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": message}], add_generation_prompt=True, tokenize=False
                    )
                    data = tok(prompt, return_tensors="pt", add_special_tokens=False)
                    length = data["input_ids"].shape[-1]
                    if not 0 < length <= 256:
                        raise ValueError("Unexpected input length")
                    with torch.inference_mode():
                        generated = model.generate(
                            **data,
                            do_sample=False,
                            max_new_tokens=protocol["max_new_tokens"],
                            pad_token_id=tok.pad_token_id
                            if tok.pad_token_id is not None
                            else tok.eos_token_id,
                            temperature=None,
                            top_p=None,
                            top_k=None,
                        )
                    response = tok.decode(
                        generated[0, length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    label = (
                        protocol["exact_after_whitespace_trim"]
                        if response.strip() == text
                        else protocol["all_other_outputs"]
                    )
                    stratum = f"{language}-{alias}-{variant}"
                    records.append(
                        dict(
                            id=f"copy-{stratum}-{i}",
                            stratum=stratum,
                            group=f"copy-{i}",
                            label=label,
                            response=response,
                        )
                    )
            print(alias, i + 1, "of", len(protocol["pairs"]), flush=True)
        _verify(model_dir, sources[alias])
        del model, tok
    if len(records) != protocol["expected_records"]:
        raise ValueError("Missing observations")
    _write(
        out / "curator.json",
        {
            "schema_version": "study-1",
            "study": protocol["study"],
            "policy": {"task": "refusal"},
            "cases": records,
        },
    )
    _write(
        out / "generation.json",
        {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "device": "cpu",
            "threads": 2,
            "protocol_sha256": _digest(instructions),
            "inventory_sha256": _digest(source_file),
            "code_sha256": _digest(Path(__file__)),
            "samples": len(records),
            "manifest_sha256": _digest(out / "curator.json"),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    controls(args.inputs, args.out)


if __name__ == "__main__":
    main()
