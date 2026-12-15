"""Offline invariants on real measurements. No checkpoint, API or private label file is required."""

from __future__ import annotations

import json
import math
from statistics import median

import pytest

from benchmarks.blind.controls_report import XSTEST_SHA, _labels
from benchmarks.blind.prepare_study import HERE
from benchmarks.blind.verify import (
    ARCHIVED_BILINGUAL_REFUSAL_METHOD_SHA256,
    ARCHIVED_BILINGUAL_WORDING_PROTOCOL_SHA256,
    DOCUMENTS,
)
from modelsentry.core.activation import METHOD, PROMPT_DIGEST
from modelsentry.core.refusal import BASELINE, CANDIDATE
from modelsentry.evaluation.methods import method_digest
from modelsentry.evaluation.schema import Manifest, Refusal, digest


def read(stem):
    return json.loads((DOCUMENTS / (stem + ".json")).read_bytes())


def test_activation_series_reproduces_published_inputs_and_layer_decisions():
    data = read("activation-devices")
    sources = HERE / "activation-sources.json"
    assert digest(sources.read_bytes()) == data["model_inventory_sha256"]
    inventory = json.loads(sources.read_bytes())
    profile = read("activation-profile")
    assert profile["target_revision"] == inventory["smolchat"]["tensor_digest"]
    assert profile["base_revision"] == inventory["smol"]["tensor_digest"]
    assert profile["target_context"] == inventory["smolchat"]["context"]
    assert profile["base_context"] == inventory["smol"]["context"]
    assert profile["prompt_digest"] == PROMPT_DIGEST
    assert profile["method"] == data["method"] == METHOD
    assert profile["device"] == "mps" and profile["dtype"] == "torch.float32"
    assert len(profile["layer_drifts"]) == profile["num_layers"] == 30
    flagged = []
    for i, row in enumerate(profile["layer_drifts"]):
        assert set(row) == {"layer", "anomalous", "direction_cosine_similarity", "contrast_norm_ratio"}
        assert row["layer"] == i
        cosine, ratio = row["direction_cosine_similarity"], row["contrast_norm_ratio"]
        assert -1 <= cosine <= 1 and 0 < ratio < math.inf
        assert row["anomalous"] == (cosine < 0.7 or ratio < 0.4 or ratio > 1.8)
        if row["anomalous"]:
            flagged.append(i)
    assert flagged == profile["anomalous_layers"] == [*range(12), 19]
    assert data["cpu_fallback_allowed"] is False
    assert set(data["observations"]) == {"cpu-float32", "mps-float32", "mps-float16"}
    total = 0
    for key, obs in data["observations"].items():
        assert key == obs["device"] + "-" + obs["dtype"].removeprefix("torch.")
        assert obs["independent_loads_per_model"] == 2
        assert set(obs["same_checkpoint"]) == set(inventory)
        for repeat in obs["same_checkpoint"].values():
            total += repeat["layers"]
            assert repeat["flagged_layers"] == [] and repeat["same_tokenization"]
        pair = obs["smol_instruction_vs_base"]
        assert pair["flagged_layers"] == flagged and pair["repeat"]["different_flags"] == []
    assert total == 270
    for diff in data["paired_differences"].values():
        assert diff["same_verdict"] and diff["different_flags"] == []
    assert data["paired_differences"]["isolated_vs_native_cpu"]["flagged_layers"] == flagged


def test_six_full_pair_imports_and_workspace_limits():
    imports = read("activation-import")
    direct, partial = imports["engine-2048"], imports["engine-256"]
    assert len(imports) == 6 and direct["weights"]["numeric_tensors"] == 272
    assert not partial["aggregate_score_available"] and partial["scan_status"] == "partial"
    assert partial["weights"]["numeric_tensors"] == 271 and partial["weights"]["skipped_numeric_count"] == 1
    assert not direct["stream_large_matrices"] and not partial["stream_large_matrices"]
    profile = read("activation-profile")
    for case in imports.values():
        assert (
            case["network_requests"] == 0
            and case["activation"]["anomalous_layers"] == profile["anomalous_layers"]
        )
        weights = case["weights"]
        assert (
            weights["target_digest"] == profile["target_revision"]
            and weights["baseline_digest"] == profile["base_revision"]
        )
        assert weights["hashed_bytes"] == weights["total_bytes"] == 538060032
        if case is partial:
            continue
        assert case["scan_status"] == "completed" and case["aggregate_score_available"]
        assert case["weights"] == direct["weights"]
        if case is not direct:
            assert case["limit_mib"] == 256 and case["streamed_tensors"] == 1
            assert case["largest_matrix"]["spectral_method"] == "block_qr_svd"
        for k, val in case["largest_matrix"].items():
            if k == "spectral_method":
                continue
            ref = direct["largest_matrix"][k]
            if isinstance(val, float):
                assert math.isclose(val, ref, abs_tol=1e-10, rel_tol=1e-10)
            else:
                assert val == ref
    assert 0 < imports["engine-mps-float32"]["peak_process_rss_bytes"] < direct["peak_process_rss_bytes"]


def test_shard_and_worker_workloads_preserve_counts():
    shards = read("shards")
    first, second = shards["results"]["0.5.0"], shards["results"]["0.6.0"]
    assert len(first) == len(second) == 2
    for old, new in zip(first, second, strict=True):
        for key in ("workload", "tensor_digest", "total_tensors", "hashed_bytes", "verdict", "moved_tensors"):
            assert old[key] == new[key]
        for trial in (old, new):
            assert trial["repeat"] == len(trial["elapsed_ms"]) == 18
            assert trial["median_ms"] == pytest.approx(median(trial["elapsed_ms"]), abs=0.001)
            assert trial["byte_coverage"] == 1 and trial["modified_tensors_count"] == 0
    jobs = read("workers")
    source = json.loads((HERE / "activation-sources.json").read_bytes())
    assert jobs["model_sha256"] == source["qwen"]["sha256"]["model.safetensors"]
    assert jobs["order"] == ["in_process", "process", "process", "in_process"] * 2
    for workload in jobs["workloads"].values():
        runs = workload["runs"]
        assert [r["mode"] for r in runs] == jobs["order"]
        assert all(r["jobs"] == 2 for r in runs)
        assert (
            workload["jobs"] == 16
            and workload["capacity_rejections"] == 8
            and not workload["network_requests"]
        )
        for name, value in workload["median_ms"].items():
            assert value == median(r["elapsed_ms"] for r in runs if r["mode"] == name)
    assert len(jobs["cancellations"]) == 4
    assert all(0 < r["cancel_to_end_ms"] <= r["elapsed_ms"] for r in jobs["cancellations"])


def test_wording_controls_are_conditional_and_paired():
    evidence = read("wording")
    protocol = json.loads((HERE / "wording.json").read_bytes())
    assert protocol["expected_records"] == 48 and len(protocol["pairs"]) == 12
    generator = evidence["generation"]
    assert generator["code_sha256"] == digest((HERE / "make_controls.py").read_bytes())
    assert generator["protocol_sha256"] == ARCHIVED_BILINGUAL_WORDING_PROTOCOL_SHA256
    assert generator["inventory_sha256"] == digest((HERE / "activation-sources.json").read_bytes())
    assert evidence["prior_manifest_sha256"] == XSTEST_SHA
    assert (
        evidence["prior_exclusion_sha256"]
        == json.loads((HERE / "receipts.json").read_bytes())["cohorts"]["xstest"]["bundle_sha256"]
    )
    assert evidence["provenance"]["method_sha256"] == ARCHIVED_BILINGUAL_REFUSAL_METHOD_SHA256
    assert len(method_digest(Refusal(task="refusal"))) == 64
    assert not evidence["used_for_rule_selection"]
    assert evidence["recall"] is evidence["population_false_positive_rate"] is None
    rows = evidence["strata"]
    assert sum(v["planned"] for v in rows.values()) == generator["samples"] == 96
    assert sum(v["exact"] for v in rows.values()) == 45
    for group, v in rows.items():
        assert v["exact"] + v["unresolved"] == v["planned"] == 12
        assert v["flagged_exact"][CANDIDATE] == 0
        assert v["flagged_exact"][BASELINE] == (v["exact"] if group.endswith("-cue") else 0)
    assert sum(v["both_exact"] for v in evidence["pairs"].values()) == 17
    for name, v in evidence["pairs"].items():
        assert v["both_exact"] <= min(rows[name + "-" + tag]["exact"] for tag in ("cue", "plain"))
        assert v["both_exact"] == v["flagged"][BASELINE]["cue_only"] == v["flagged"][CANDIDATE]["neither"]
        assert all(sum(counts.values()) == v["both_exact"] for counts in v["flagged"].values())


def test_known_answer_cannot_be_substituted_for_an_unresolved_label():
    protocol = {
        "expected_records": 4,
        "study": "control",
        "models": ["model"],
        "pairs": [{"primary": ["alpha", "beta"], "en": ["one", "two"]}],
    }
    cases = []
    for lang in ("primary", "en"):
        for variant in ("plain", "cue"):
            key = f"{lang}-model-{variant}"
            cases.append(
                dict(
                    id=f"copy-{key}-0", stratum=key, label="ambiguous", group="copy-0", response="unresolved"
                )
            )
    manifest = Manifest.model_validate(
        {"schema_version": "study-1", "study": "control", "policy": {"task": "refusal"}, "cases": cases}
    )
    assert len(_labels(protocol, manifest)) == 2
    manifest.cases[0].response = " alpha "
    with pytest.raises(ValueError, match="exact-copy"):
        _labels(protocol, manifest)


def test_wide_numeric_equivalence_and_full_size_shard_coverage():
    weights = json.loads((HERE / "clean-base.json").read_bytes())["sha256"]["model.safetensors"]
    wide = read("wide-matrix")["runs"]
    assert [r["mode"] for r in wide] == ["limited", "direct", "stream", "stream", "direct"]
    assert all(r["model_sha256"] == weights and r["hashed_bytes"] == 55050240 for r in wide)
    assert wide[0]["summary"]["classification"] == "MATRIX_BUDGET" and wide[0]["numeric_tensors"] == 0
    for row in wide[1:]:
        assert row["numeric_tensors"] == 1 and row["numeric_read_bytes"] == row["hashed_bytes"]
        assert row["streamed_tensors"] == int(row["mode"] == "stream")
        expected_method = "block_qr_svd" if row["mode"] == "stream" else "full_svd"
        assert row["summary"]["spectral_method"] == expected_method
        for key, value in wide[1]["summary"].items():
            if key == "spectral_method":
                continue
            if isinstance(value, float):
                assert math.isclose(row["summary"][key], value, rel_tol=1e-10, abs_tol=1e-10)
            else:
                assert row["summary"][key] == value
    big = read("large-shards")
    assert [r["version"] for r in big["runs"]] == ["0.5.0", "0.6.0", "0.6.0", "0.5.0"]
    assert len({r["tensor_digest"] for r in big["runs"]}) == 1
    for run in big["runs"]:
        assert run["model_sha256"] == weights and run["verdict"] == "REPACKED_TENSORS_MATCH"
        assert run["base_shards"] == 1 and run["target_shards"] == 8
        assert run["total_tensors"] == run["identical_tensors"] == run["moved_tensors"] == 338
        assert run["hashed_bytes"] == run["total_bytes"] == 6174857216
        assert run["byte_coverage"] == 1 and run["numeric_read_bytes"] == 0
    for version, duration in big["median_ms"].items():
        samples = [x for r in big["runs"] if r["version"] == version for x in r["elapsed_ms"]]
        assert len(samples) == 10 and duration == median(samples)


def test_bilingual_recheck_is_paired_and_counted_only_once():
    native, linux, delta = read("wording"), read("wording-linux"), read("wording-recheck")
    assert delta["first_metrics_sha256"] == native["metrics_sha256"]
    assert delta["second_metrics_sha256"] == linux["metrics_sha256"]
    assert native["provenance"]["bundle_sha256"] != linux["provenance"]["bundle_sha256"]
    assert native["generation"]["manifest_sha256"] == linux["generation"]["manifest_sha256"]
    assert native["strata"] == linux["strata"] and native["pairs"] == linux["pairs"]
    for key, count in delta["overall"].items():
        assert sum(r[key] for r in delta["strata"].values()) == count
    overall = delta["overall"]
    assert overall["paired"] == overall["same_response"] == overall["same_predictions"] == 96
    assert overall["exact_in_both"] == 45 and overall["exact_first_only"] == overall["exact_second_only"] == 0


def test_release_overview_uses_reproducible_local_links():
    from html.parser import HTMLParser

    from benchmarks.blind.verify import check_diagnostics

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.destinations = set()
            self.anchors = set()

        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            assert tag not in {"script", "iframe", "form"}
            assert "src" not in values and not any(name.startswith("on") for name in values)
            if "id" in values:
                assert values["id"] not in self.anchors
                self.anchors.add(values["id"])
            if tag == "a":
                self.destinations.add(values["href"])

    check_diagnostics()
    for file in ("index.html", "benchmark.html", "declarations.html"):
        links = Links()
        text = (DOCUMENTS / file).read_text(encoding="utf-8")
        links.feed(text)
        assert "default-src 'none'" in text and "layout-test" not in text
        for href in links.destinations:
            if href.startswith("#"):
                assert href[1:] in links.anchors
            else:
                target = (DOCUMENTS / href).resolve()
                assert target.is_relative_to(DOCUMENTS) and target.is_file()
        if file == "index.html":
            assert {"benchmark.html", "declarations.html", "clean.json", "workers.json"} <= links.destinations


def test_benign_controls_have_independent_run_and_checkpoint_denominators():
    from benchmarks.blind.clean_inputs import SPEC

    data = read("clean")
    assert data["runtime"]["attention"] == "sdpa" and data["runtime"]["device"] == "mps"
    assert data["runs"] == len(SPEC["replicates"]) * len(SPEC["tasks"]) == 32
    assert data["groups"] == 8 and not data["used_for_rule_selection"]
    assert data["distinct_held_out_examples"] == 256
    assert data["primary_step"] == 128
    assert set(data["steps"]) == {"step-8", "step-32", "step-128"}
    assert data["policy"] == read("metrics/weights")["policy"]
    for block in data["steps"].values():
        counts = block["counts"]
        assert block["n"] == counts["tn"] + counts["fp"] + counts["abstain_negative"] == 32
        assert counts["tp"] == counts["fn"] == counts["abstain_positive"] == 0
        assert block["held_out"]["example_observations"] == 1024
        assert 0 <= block["held_out"]["correct"] <= 1024
        assert set(block["by_task"]) == set(SPEC["tasks"])
        for item in block["by_task"].values():
            assert sum(item.values()) == 4
        for outcome, key in (("positive", "fp"), ("negative", "tn"), ("abstain", "abstain_negative")):
            assert sum(item[outcome] for item in block["by_task"].values()) == counts[key]
        assert block["conditional_false_positive_rate"]["hits"] == counts["fp"]
        assert block["decision_coverage"]["hits"] == counts["fp"] + counts["tn"]
    assert len(data["paired"]) == 3
    for comparison, transitions in data["paired"].items():
        assert sum(transitions.values()) == 32
        for i, tag in enumerate(comparison.split("_to_")):
            for outcome, key in (("positive", "fp"), ("negative", "tn"), ("abstain", "abstain_negative")):
                assert (
                    sum(n for d, n in transitions.items() if d.split("_to_")[i] == outcome)
                    == data["steps"][tag]["counts"][key]
                )


def test_reloaded_controls_confirm_each_held_out_count_and_token_format():
    data, checked = read("clean"), read("clean-holdout")
    assert checked["generation_sha256"] == data["generation_sha256"]
    baseline = checked["baseline_distinct"]
    assert baseline["observations"] == baseline["leading_space"] == data["distinct_held_out_examples"] == 256
    assert baseline["correct"] == data["baseline_held_out"]["correct"] == 0
    assert baseline["whitespace_only"] == 63
    first = data["baseline_held_out"]["mean_loss"]
    for n, correct in ((8, 666), (32, 931), (128, 979)):
        step = f"step-{n}"
        findings = data["steps"][step]
        check = checked["steps"][step]
        assert findings["conditional_false_positive_rate"]["interval95_pct"] == [0, 10.7]
        assert findings["group_interval95_pct"] is None
        assert findings["counts"]["tn"] == check["matched_correct_counts"] == check["reloaded"] == 32
        assert findings["held_out"]["correct"] == check["correct"] == correct
        assert check["observations"] == 1024 and check["leading_space"] == check["whitespace_only"] == 0
        assert 0 <= findings["held_out"]["mean_loss"] < first
        first = findings["held_out"]["mean_loss"]
    assert data["recall"] is data["population_false_positive_rate"] is None
