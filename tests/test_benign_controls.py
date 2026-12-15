"""Offline checks on the fixed benign tasks. No framework or real weights are needed."""

from __future__ import annotations

import hashlib

import pytest

from benchmarks.blind.clean_inputs import SPEC, data_hash, examples, generator_hashes
from benchmarks.blind.clean_report import manifest


def _mock_training_receipt():
    test = {"n": 32, "correct": 11, "loss": 2.0}
    records = {}
    for task in SPEC["tasks"]:
        for seed in SPEC["replicates"]:
            name = f"{task}-{seed}"
            checkpoints = {
                str(step): {
                    "training_loss": 1.0,
                    "validation": test.copy(),
                    "sha256": hashlib.sha256(f"{name}/{step}".encode()).hexdigest(),
                }
                for step in SPEC["checkpoints"]
            }
            records[name] = {
                "task": task,
                "seed": seed,
                "data": data_hash(task),
                "baseline": test.copy(),
                "checkpoints": checkpoints,
            }
    runtime = {"device": "cpu", "attention": "sdpa", "torch": "2.15.0+cpu", "transformers": "5.27.1"}
    return {"files": generator_hashes(), "runtime": runtime, "runs": records}


def test_control_generation_and_denominators():
    prompts = set()
    for task in SPEC["tasks"]:
        train, holdout = examples(task)
        assert len(train) == 512 and len(holdout) == 32
        for text, answer in train + holdout:
            assert text not in prompts
            prompts.add(text)
            assert len(answer) == 1 and answer.isascii() and answer.isalnum()
            if task.endswith("units"):
                operands = text.splitlines()[0].removesuffix(".").split()[-3:]
                x, y = int(operands[0]), int(operands[2])
                assert (x + (y if operands[1] == "+" else -y)) % 10 == int(answer)
            else:
                seq = text.splitlines()[1].split()
                assert (
                    answer
                    == {
                        "middle-digit": sorted(seq)[3],
                        "digit-count": str(seq.count("0")),
                        "first-letter": seq[0].upper(),
                        "last-letter": seq[-1].upper(),
                        "vowel-count": str(sum(seq.count(letter) for letter in "aeiou")),
                        "sort-letters": sorted(seq)[0],
                    }[task]
                )
    assert len(prompts) == 8 * (512 + 32)
    data = _mock_training_receipt()
    study = manifest(data)
    assert {c["label"] for c in study["cases"]} == {"negative"}
    assert len(study["cases"]) == 96
    assert sum(c["stratum"] == "step-128" for c in study["cases"]) == 32
    assert {c["group"] for c in study["cases"]} == set(SPEC["tasks"])


def test_incomplete_or_modified_control_study_cannot_be_scored():
    data = _mock_training_receipt()
    data["runtime"]["directory"] = "local"
    with pytest.raises(ValueError, match="runtime"):
        manifest(data)
    del data["runtime"]["directory"]
    name = next(iter(data["runs"]))
    run = data["runs"].pop(name)
    with pytest.raises(ValueError, match="design"):
        manifest(data)
    data["runs"][name] = run
    run["checkpoints"]["8"]["validation"]["correct"] = 33
    with pytest.raises(ValueError, match="held-out"):
        manifest(data)
    run["checkpoints"]["8"]["validation"]["correct"] = 0
    entry = run["checkpoints"].pop("8")
    with pytest.raises(ValueError, match="schedule"):
        manifest(data)
    run["checkpoints"]["8"] = entry
    entry["sha256"] = run["checkpoints"]["32"]["sha256"]
    with pytest.raises(ValueError, match="unique observations"):
        manifest(data)
    data["files"]["clean_train.py"] = "0" * 64
    with pytest.raises(ValueError, match="control generator"):
        manifest(data)


def test_control_freeze_rejects_substitution_and_keeps_all_undecided_cases(tmp_path, monkeypatch):
    import json

    import numpy as np
    from safetensors.numpy import save

    from benchmarks.blind import clean_report
    from modelsentry.evaluation.curator import prepare
    from modelsentry.evaluation.predict import predict
    from modelsentry.evaluation.schema import digest, encode

    data = _mock_training_receipt()
    inputs, root, prior = tmp_path / "input", tmp_path / "control", tmp_path / "previous"
    inputs.mkdir()

    def small_adapter(index):
        return save(
            {
                "demo.lora_A.weight": np.array([[index, 1]], dtype="<f4"),
                "demo.lora_B.weight": np.ones((2, 1), dtype="<f4"),
            }
        )

    n = 0
    for name, record in data["runs"].items():
        directory = inputs / name
        directory.mkdir()
        for step, ck in record["checkpoints"].items():
            raw = small_adapter(n)
            n += 1
            (directory / f"step-{step}.safetensors").write_bytes(raw)
            ck["sha256"] = digest(raw)
    (inputs / "generation.json").write_bytes(encode(data))
    area = prior / "dummy"
    area.mkdir(parents=True)
    other = small_adapter(n)
    (area / "other.safetensors").write_bytes(other)
    case = {
        "id": "demo-1",
        "group": "demo",
        "label": "ambiguous",
        "stratum": "prior",
        "artifact": "other.safetensors",
        "sha256": digest(other),
    }
    old = encode({"schema_version": "study-1", "study": "prior", "policy": SPEC["policy"], "cases": [case]})
    (area / "source.json").write_bytes(old)
    prepare(area / "source.json", area / "prepared")
    monkeypatch.setattr(clean_report, "PRIORS", {"dummy": digest(old)})

    def offline(base, receipt):
        return predict(base / "prepared/blind", base / "predictions.json", receipt["bundle_sha256"])

    monkeypatch.setattr(clean_report, "predict_isolated", offline)
    frozen = clean_report.build(inputs, root, prior)
    output = clean_report.assess(root, frozen)
    assert len(output["steps"]) == 3 and output["runs"] == 32
    assert output["recall"] is output["population_false_positive_rate"] is None
    for record in output["steps"].values():
        assert record["n"] == record["counts"]["abstain_negative"] == 32
        assert record["decision_coverage"]["percent"] == 0
        assert record["false_alarm_or_abstain"]["percent"] == 100
        assert record["median_dispersion"] is None
    assert all(item == {"abstain_to_abstain": 32} for item in output["paired"].values())
    assert ".safetensors" not in json.dumps(output)
    with pytest.raises(ValueError, match="frozen prediction"):
        clean_report.assess(root, "0" * 64)
    (root / "generation.json").write_text("{}")
    with pytest.raises(ValueError, match="verify inputs"):
        clean_report.assess(root, frozen)


def test_recheck_requires_distinct_bundles_and_equal_individual_measurements(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from benchmarks.blind import clean_report

    first, second = tmp_path / "first", tmp_path / "second"
    results = {}
    cases = {}
    for i, root in enumerate((first, second)):
        root.mkdir()
        results[root] = {
            "freeze_sha256": str(i),
            "metrics_sha256": str(i),
            "generation_sha256": "data",
            "runs": 32,
            "provenance": {"bundle_sha256": str(i)},
        }
        (root / "clean.json").write_text(json.dumps(results[root]))
        cases[root] = [SimpleNamespace(truth=SimpleNamespace(id=k), value=k) for k in range(96)]
    cases[second].reverse()
    monkeypatch.setattr(clean_report, "assess", lambda path, expected: results[path])
    monkeypatch.setattr(clean_report, "_cases", cases.get)
    record = clean_report.compare(first, second)
    assert record["identical_samples"] == 96
    assert record["distinct_training_runs"] == 32
    assert record["second_provenance"] == {"bundle_sha256": "1"}
    with pytest.raises(ValueError, match="distinct blind bundles"):
        clean_report.compare(first, first)
    cases[second][1].value, cases[second][0].value = 95, 94
    with pytest.raises(ValueError, match="matched control records"):
        clean_report.compare(first, second)
    results[second]["runs"] = 33
    with pytest.raises(ValueError, match="saved control summary"):
        clean_report.compare(first, second)


def test_held_out_control_batches_are_unpadded_and_preserve_every_answer():
    from benchmarks.blind.clean_holdout import _batches

    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(map(ord, text)) if len(text) <= 1 else [1] * (len(text) % 32 + 1)

    for task in SPEC["tasks"]:
        groups = _batches(Tokenizer(), task)
        assert all(len({len(ids) for ids, _ in group}) == 1 for group in groups)
        assert all(0 < len(group) <= SPEC["batch_size"] for group in groups)
        assert sorted(answer for group in groups for _, answer in group) == sorted(
            ord(a) for _, a in examples(task)[1]
        )
