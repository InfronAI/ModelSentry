"""Optional CPU integration test with a disposable, randomly initialized two-layer model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fixtures(root: Path) -> tuple[Path, Path, Path]:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    torch.manual_seed(4)
    words = "[UNK] [EOS] [PAD] a the two public is in file private data restricted project information label record policy item medical user overview archive ."
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words.split())}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[PAD]"
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tok),
            n_positions=128,
            n_embd=16,
            n_layer=2,
            n_head=2,
            bos_token_id=1,
            eos_token_id=1,
            pad_token_id=2,
            tie_word_embeddings=True,
        )
    )
    inputs = (root / "target", root / "reference", root / "independent")
    for folder in inputs:
        if folder.name == "independent":
            torch.manual_seed(10)
            model = GPT2LMHeadModel(model.config)
        tok.save_pretrained(folder)
        model.save_pretrained(folder, safe_serialization=True)
        if os.getuid() == 0:
            # A non-root container may read these generated fixtures.
            folder.chmod(0o755)
            for file in folder.iterdir():
                file.chmod(0o644)
    print("Fixture parameters", model.num_parameters())
    return inputs


def check_import(python: Path, target: Path, base: Path, report: Path, expected: str) -> None:
    root = report.parent
    output = root / ("results-" + report.stem)
    config = root / (report.stem + ".yaml")
    config.write_text(
        json.dumps(
            {
                "scan": {"profile": "static-only", "output_dir": str(output)},
                "target": {
                    "source": {"type": "local", "local_path": str(target), "base_local_path": str(base)}
                },
                "scanners": {"weight_whitebox": {"activation_report": str(report)}},
                "reporting": {"save_to_db": False, "formats": ["json"]},
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [python.absolute(), "-m", "modelsentry.cli", "run", "--offline", "-c", config],
        cwd=root,
        check=True,
        timeout=60,
        stdout=subprocess.DEVNULL,
    )
    (only,) = output.glob("*/scan_report.json")
    run = json.loads(only.read_bytes())
    weights = next(m for m in run["modules"] if m["scanner_id"] == "weight_whitebox")
    assert weights["metrics"]["activation_comparison"]["verdict"] == expected
    assert any(f["rule_id"] == "ACTIVATION_DRIFT" for f in weights["findings"]) == (
        expected == "ACTIVATION_DRIFT_DETECTED"
    )
    assert run["status"] == "completed" and run["token_usage"]["network_requests"] == 0
    print("Imported offline", report.name, expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--isolated", action="store_true", help="Also test the locally built worker image")
    parser.add_argument(
        "--core-python", type=Path, help="Also run the standard CLI in this Python environment"
    )
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=str(ROOT / "src"),
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    # Some macOS Docker VMs share the home directory but exclude /private/var.
    shared = Path.home() if sys.platform == "darwin" and args.isolated else None
    with tempfile.TemporaryDirectory(prefix="ms-activation-", dir=shared) as temp:
        work = Path(temp)
        target, base, independent = fixtures(work)
        for sample, expected in (
            (target, "NO_DRIFT_ABOVE_THRESHOLD"),
            (independent, "ACTIVATION_DRIFT_DETECTED"),
        ):
            out = work / (sample.name + "-local.json")
            subprocess.run(
                [
                    sys.executable,
                    ROOT / "cloud/whitebox_activation_scan.py",
                    "--target-model",
                    sample,
                    "--base-model",
                    base,
                    "--device",
                    "cpu",
                    "--output",
                    out,
                ],
                check=True,
                timeout=120,
            )
            reports = [out]
            if args.isolated:
                path = work / (sample.name + "-isolated.json")
                subprocess.run([ROOT / "cloud/run_isolated.sh", sample, base, path], check=True, timeout=180)
                reports.append(path)
            native = json.loads(out.read_bytes())
            for report in reports:
                data = json.loads(report.read_bytes())
                assert (data["target_revision"] == data["base_revision"]) == (sample == target)
                assert data["target_context"] == data["base_context"]
                assert data["method"] == "last_token_contrast_v3"
                assert data["device"] == "cpu" and data["dtype"] == "torch.float32"
                assert set(data["runtime"]) == {"torch", "transformers"}
                assert len(data["layer_drifts"]) == 2
                assert data["verdict"] == expected
                assert "unit_dir" not in report.read_text()
                for key in (
                    "target_revision",
                    "base_revision",
                    "target_context",
                    "base_context",
                    "prompt_digest",
                    "tokenizer_digest",
                    "method",
                    "architecture",
                    "num_layers",
                    "anomalous_layers",
                ):
                    assert native[key] == data[key]
                if sample == target:
                    assert all(row["direction_cosine_similarity"] > 0.99999 for row in data["layer_drifts"])
                for ref, measured in zip(native["layer_drifts"], data["layer_drifts"], strict=True):
                    for metric in ("direction_cosine_similarity", "contrast_norm_ratio"):
                        assert abs(ref[metric] - measured[metric]) < 1e-3
                print(report.name, data["method"], data["verdict"])
                if args.core_python:
                    check_import(args.core_python, sample, base, report, expected)


if __name__ == "__main__":
    main()
