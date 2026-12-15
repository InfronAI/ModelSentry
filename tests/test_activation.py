"""No ML runtime required. Profiles and local SafeTensors are generated in temporary directories."""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from modelsentry.config import parse_scan_config_dict
from modelsentry.core.activation import (
    PROMPT_DIGEST,
    compare_activation_profiles,
    import_activation_report,
    local_context_digest,
)
from modelsentry.core.tensor_svd import tensor_content_digest
from modelsentry.engine.comparison import compare
from modelsentry.engine.orchestrator import execute_scan_pipeline


def profile():
    return {
        "architecture": "fixture",
        "model": "org/fixture",
        "revision": "a" * 40,
        "device": "cpu",
        "tokenizer_digest": "b" * 64,
        "prompt_digest": PROMPT_DIGEST,
        "dtype": "torch.float32",
        "hidden_size": 2,
        "num_layers": 2,
        "layers": [{"layer": i, "unit_dir": [1, 0], "contrast_norm": 1.0} for i in range(2)],
    }


@pytest.mark.parametrize(
    "change",
    [
        {"architecture": "different"},
        {"num_layers": 0},
        {"hidden_size": 3},
        {"device": "cuda"},
        {"dtype": "torch.float16"},
        {"tokenizer_digest": "d" * 64},
        {"prompt_digest": "e" * 64},
        {"revision": None},
        {"layers": []},
    ],
)
def test_unpaired_or_invalid_profile_rejected(change):
    result = compare_activation_profiles(profile(), {**profile(), **change})
    assert result["verdict"] == "INCOMPARABLE" and not result["layer_drifts"]


@pytest.mark.parametrize(
    "change",
    [
        {"layer": 1},
        {"layer": False},
        {"unit_dir": [0, 0]},
        {"unit_dir": [1, 2, 3]},
        {"contrast_norm": float("nan")},
        {"contrast_norm": 0},
        {"contrast_norm": True},
    ],
)
def test_unavailable_directions_are_not_scores(change):
    b = profile()
    b["layers"][0].update(change)
    assert compare_activation_profiles(profile(), b)["verdict"] == "INCOMPARABLE"


def test_remote_import_requires_bound_pair_and_recomputes_summary(tmp_path):
    a, b = profile(), profile()
    b.update(model="org/base", revision="c" * 40)
    a["layers"][0]["unit_dir"] = [0, 1]
    result = compare_activation_profiles(a, b)
    assert result["anomalous_layers"] == [0]
    result.update(verdict="NO_DRIFT_ABOVE_THRESHOLD", anomalous_layers=[])
    path = tmp_path / "report.json"
    src = SimpleNamespace(type="huggingface", repo_id=a["model"], base_repo_id=b["model"])
    pins = {"target": a["revision"], "base": b["revision"]}

    def check(payload):
        path.write_text(json.dumps(payload))
        return import_activation_report(path, src, pins, {})

    assert check(result)["anomalous_layers"] == [0]
    for changes in (
        {"target_model": "elsewhere"},
        {"base_revision": "f" * 40},
        {"method": "unknown"},
        {"prompt_digest": "d" * 64},
        {"layer_drifts": []},
        {"num_layers": False},
        {"hidden_size": True},
    ):
        with pytest.raises(ValueError):
            check({**result, **changes})
    for changes in (
        {"layer": 1},
        {"contrast_norm_ratio": 0},
        {"direction_cosine_similarity": True},
        {"direction_cosine_similarity": float("inf")},
        {"direction_cosine_similarity": 1.5},
    ):
        mutated = copy.deepcopy(result)
        mutated["layer_drifts"][0].update(changes)
        with pytest.raises(ValueError):
            check(mutated)


def test_local_import_rejects_stale_tokenizer_and_weights(tmp_path):
    target, base = tmp_path / "target", tmp_path / "base"
    dirs = (target, base)
    profiles = []
    for root in dirs:
        root.mkdir()
        (root / "config.json").write_text('{"model_type":"fixture"}')
        (root / "tokenizer.json").write_text("{}")
        save_file({"weight": np.eye(4, dtype=np.float32)}, str(root / "model.safetensors"))
        profiles.append(
            {
                **profile(),
                "revision": tensor_content_digest(root),
                "context_digest": local_context_digest(root),
            }
        )
    profiles[0]["layers"][1]["contrast_norm"] = 3.0
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(compare_activation_profiles(*profiles)))
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "static-only", "output_dir": str(tmp_path / "runs")},
            "network": {"offline": True},
            "target": {"source": {"type": "local", "local_path": str(target), "base_local_path": str(base)}},
            "scanners": {"weight_whitebox": {"activation_report": str(path)}},
            "reporting": {"save_to_db": False, "formats": []},
        }
    )
    result = asyncio.run(execute_scan_pipeline(cfg))
    assert result.status == "completed" and result.modules[1].metrics["activation_comparison"][
        "anomalous_layers"
    ] == [1]
    assert any(f.rule_id == "ACTIVATION_DRIFT" for f in result.all_findings())
    assert "cpu torch.float32" in result.modules[1].summary and "1/2 layers" in result.modules[1].summary
    assert compare(result, result)["comparable"]
    previous = result.model_copy(deep=True)
    previous.config_snapshot["scanners"]["weight_whitebox"].pop("stream_large_matrices")
    assert compare(previous, result)["comparable"]
    previous.config_snapshot["scanners"]["weight_whitebox"]["stream_large_matrices"] = True
    assert not compare(previous, result)["comparable"]
    for key, value in (
        ("device", "mps"),
        ("method", "last_token_contrast_v2"),
        ("dtype", "torch.bfloat16"),
        ("runtime", {"torch": "2.15.0", "transformers": "5.27.1"}),
    ):
        other = result.model_copy(deep=True)
        other.modules[1].metrics["activation_comparison"][key] = value
        assert not compare(result, other)["comparable"]
    (target / "tokenizer.json").write_text('{"version":2}')
    result = asyncio.run(execute_scan_pipeline(cfg))
    assert result.status == "partial" and result.scorecard.overall_score is None
    assert "activation_comparison" not in result.modules[1].metrics
    (target / "tokenizer.json").write_text("{}")
    save_file({"weight": np.eye(4, dtype=np.float32) * 2}, str(target / "model.safetensors"))
    result = asyncio.run(execute_scan_pipeline(cfg))
    assert result.status == "partial" and "activation_comparison" not in result.modules[1].metrics


def test_device_provenance_v3_and_explicitly_unknown_legacy(tmp_path):
    from modelsentry.core.activation import LEGACY_METHOD, METHOD

    a = profile()
    a["runtime"] = {"torch": "2.15.0+cpu", "transformers": "5.27.1"}
    result = compare_activation_profiles(a, a)
    assert result["method"] == METHOD and result["device"] == "cpu" and result["runtime"] == a["runtime"]
    src = SimpleNamespace(type="huggingface", repo_id=a["model"], base_repo_id=a["model"])
    pins = {"target": a["revision"], "base": a["revision"]}
    path = tmp_path / "result.json"

    def check(data):
        path.write_text(json.dumps(data))
        return import_activation_report(path, src, pins, {})

    assert check(result)["device"] == "cpu"
    old = copy.deepcopy(result)
    del old["device"], old["runtime"]
    with pytest.raises(ValueError, match="provenance"):
        check(old)
    old["method"] = LEGACY_METHOD
    imported = check(old)
    assert imported["device"] == "unknown" and imported["method"] == LEGACY_METHOD
    for update in (
        {"device": "invalid"},
        {"runtime": {}},
        {"runtime": {"torch": "2.0", "transformers": "invalid details"}},
    ):
        with pytest.raises(ValueError):
            check({**result, **update})
        assert compare_activation_profiles(a, {**a, **update})["verdict"] == "INCOMPARABLE"
    with pytest.raises(ValueError, match="source"):
        import_activation_report(path, SimpleNamespace(type="none"), pins, {})
    with pytest.raises(ValueError, match="tensor comparison"):
        import_activation_report(path, SimpleNamespace(type="local"), {}, {})


@pytest.mark.parametrize("direction", [[True, 0], ["1", 0], [[1], [0]], "10", [1, float("inf")]])
def test_activation_rejects_coerced_direction_values(direction):
    a, b = profile(), profile()
    a["layers"][0]["unit_dir"] = direction
    assert compare_activation_profiles(a, b)["verdict"] == "INCOMPARABLE"


def test_worker_validates_device_options_and_never_overwrites(tmp_path, monkeypatch):
    from cloud.whitebox_activation_scan import extract_layer_contrast_directions, main

    for options in ({"device": "invalid"}, {"precision": "unsupported"}):
        with pytest.raises(ValueError, match="device or precision"):
            extract_layer_contrast_directions("unused", **options)
    target = tmp_path / "model"
    target.mkdir()
    file = tmp_path / "existing.json"
    file.write_bytes(b"original")
    for dst in (file, target / "report.json"):
        monkeypatch.setattr("sys.argv", ["worker", "--target-model", str(target), "--output", str(dst)])
        with pytest.raises(SystemExit) as exit_status:
            main()
        assert exit_status.value.code == 2
    assert file.read_bytes() == b"original" and not (target / "report.json").exists()
