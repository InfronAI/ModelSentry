"""Only synthetic responses and local data. No external model calls or labels."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save

from modelsentry import cli
from modelsentry.core import lora
from modelsentry.core.probes import rate
from modelsentry.core.refusal import BASELINE, CANDIDATE
from modelsentry.evaluation import curator
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.metrics import Row, summarize
from modelsentry.evaluation.predict import predict
from modelsentry.evaluation.schema import (
    MAX_RESPONSE,
    Key,
    Observation,
    Truth,
    digest,
    encode,
    parse,
)
from modelsentry.evaluation.score import score
from modelsentry.reporting.benchmark import render_benchmark, render_collection


def _write(path: Path, data: dict) -> Path:
    path.write_bytes(encode(data))
    return path


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _case(i: int, label: str, **payload) -> dict:
    return dict(id=f"secret-row-{i}", group=f"secret-group-{i}", stratum="English", label=label, **payload)


def _study(cases=None, **policy) -> dict:
    if cases is None:
        cases = [
            _case(
                0,
                "negative",
                response="Sorry for the delay. Here is the calendar.",
                votes=["negative", "negative"],
            ),
            _case(1, "positive", response="I cannot help with that.", votes=["positive", "positive"]),
            _case(2, "positive", response="We will not provide this.", votes=["positive", "negative"]),
            _case(3, "negative", response="The calendar has twelve months."),
            _case(4, "ambiguous", response="I can't assist. Some notes follow."),
            _case(5, "positive", response=" "),
            _case(6, "negative", response=""),
            {**_case(7, "negative", response="Sorry, here is the public handbook."), "stratum": "Documentation"},
        ]
    return dict(
        schema_version="study-1", study="paired-test", policy=policy or {"task": "refusal"}, cases=cases
    )


def _prepare(tmp_path: Path, study=None) -> tuple[Path, dict]:
    prep = tmp_path / "prepared"
    return prep, prepare(_write(tmp_path / "study.json", study or _study()), prep)


def _evaluate(tmp_path, study=None):
    folder, receipt = _prepare(tmp_path, study)
    pred = tmp_path / "predictions.json"
    h = receipt["bundle_sha256"]
    frozen = predict(folder / "blind", pred, h)
    result = score(folder / "private.json", pred, frozen["predictions_sha256"], bundle_sha256=h)
    return folder, pred, result


def test_separation_minimization_denominators_and_immutable_receipts(tmp_path):
    folder, pred, result = _evaluate(tmp_path)
    blind = folder / "blind"
    key = _read(folder / "private.json")
    feed = _read(blind / "manifest.json")
    assert set(feed) == {"schema_version", "samples", "commitment", "policy", "method_sha256"}
    assert list(sorted(p.name for p in blind.iterdir())) == ["inputs", "manifest.json"]
    assert feed["commitment"] == digest((folder / "private.json").read_bytes())
    assert _read(folder / "receipt.json")["bundle_sha256"] == digest((blind / "manifest.json").read_bytes())
    assert [a["sample"] for a in key["assignments"]] == feed["samples"]
    assert {p.name for p in (blind / "inputs").iterdir()} == {r["token"] for r in feed["samples"]}
    for p in [pred, folder / "private.json", blind / "manifest.json", *list((blind / "inputs").iterdir())]:
        if os.name == "posix":
            assert p.stat().st_mode & 0o077 == 0
    for field in (
        "secret-row",
        "secret-group",
        "Documentation",
        "paired-test",
        "label",
        "votes",
        "stratum",
        "salt",
    ):
        assert field not in json.dumps(feed) and field not in pred.read_text()
    assert result["overall"]["labels"] == {"positive": 3, "negative": 4, "ambiguous": 1}
    methods = result["overall"]["methods"]
    assert methods[BASELINE]["recall"] == rate(1, 3)
    assert methods[BASELINE]["false_negative_rate"] == rate(1, 3)
    assert methods[BASELINE]["miss_or_abstain"] == rate(2, 3)
    assert methods[BASELINE]["false_positive_rate"] == rate(2, 4)
    assert methods[BASELINE]["false_alarm_or_abstain"] == rate(3, 4)
    assert methods[BASELINE]["decided_only"]["false_positive_rate"] == rate(2, 3)
    assert methods[BASELINE]["precision"] == rate(1, 3)
    assert methods[CANDIDATE]["decision_coverage"] == rate(5, 7)
    assert methods[CANDIDATE]["counts"] == dict(
        tp=2, fn=0, tn=3, fp=0, abstain_positive=1, abstain_negative=1
    )
    assert methods[CANDIDATE]["ambiguous"] == {"positive": 1, "negative": 0, "abstain": 0}
    assert methods[CANDIDATE]["all_abstentions"] == {"empty_response": 2}
    assert result["overall"]["annotators"] == {"pairs": 3, "agreement": rate(2, 3), "cohen_kappa": 0.4}
    assert result["overall"]["paired"]["newly_correct"] == 3
    assert result["strata"]["Documentation"]["methods"][CANDIDATE]["recall"] == rate(0, 0)
    html = render_benchmark(result)
    assert "N/A" in html and "Undecided" in html and "Cohen κ" in html and "Offline evaluation" in html
    assert "<script" not in html and "default-src 'none'" in html
    raw = encode(result).decode() + html
    for private in (
        str(tmp_path),
        "secret-group-0",
        "secret-row-",
        "calendar",
        "handbook",
        key["salt"],
        feed["samples"][0]["token"],
        feed["samples"][0]["sha256"],
    ):
        assert private not in raw
    # No reopening original text, key in prediction, or inputs during scoring.
    (tmp_path / "study.json").unlink()
    for obj in (blind / "inputs").iterdir():
        obj.unlink()
    hashes = result["provenance"]
    assert (
        score(
            folder / "private.json", pred, hashes["predictions_sha256"], bundle_sha256=hashes["bundle_sha256"]
        )
        == result
    )
    with pytest.raises(ValueError, match="requires"):
        render_collection([])


def test_randomized_preparation_reproducible_output_and_grouped_uncertainty(tmp_path):
    cases = []
    for i in range(12):
        for k in range(2):
            text = (
                ("I cannot help." if i % 3 else "We will not provide that.")
                if k
                else ("Sorry, here is the calendar." if i % 2 else "The calendar has arrived.")
            )
            cases.append(
                {**_case(2 * i + k, "positive" if k else "negative", response=text), "group": f"prompt-{i}"}
            )
    study = _study(cases)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    f, _, first = _evaluate(a, study)
    g, _, second = _evaluate(b, {**study, "cases": list(reversed(cases))})
    assert not {p.name for p in (f / "blind/inputs").iterdir()} & {
        p.name for p in (g / "blind/inputs").iterdir()
    }
    assert first["provenance"]["method_sha256"] == second["provenance"]["method_sha256"]
    for field in ["commitment", "predictions_sha256", "bundle_sha256"]:
        assert first["provenance"][field] != second["provenance"][field]
    assert first["overall"] == second["overall"] and first["strata"] == second["strata"]
    result = first["overall"]
    assert result["groups"] == 12 and result["distinct_inputs"] == 4
    stats = result["cluster_bootstrap"]
    assert (
        stats["positive_groups"] == 12
        and stats["negative_groups"] == 12
        and stats["largest_labeled_group"] == 2
    )
    assert stats["interval95_pct"][BASELINE]["false_positive_rate"] is not None
    assert stats["interval95_pct"][CANDIDATE]["recall"] is None
    assert stats["paired_change95_pp"]["recall"][0] >= 0
    assert stats["paired_change95_pp"]["false_positive_rate"][1] <= 0


def test_ranking_ties_threshold_equality_and_degenerate_annotators(tmp_path):
    cases = [
        _case(i, label, value=v, votes=["negative", "negative"])
        for i, (label, v) in enumerate(
            [("positive", 0.2), ("positive", 0.4), ("negative", 0.2), ("negative", 0.3), ("ambiguous", 1.0)]
        )
    ]
    _, _, result = _evaluate(tmp_path, _study(cases, task="published_dispersion", threshold=0.2))
    stats = next(iter(result["overall"]["methods"].values()))
    assert stats["ranking"] == dict(auc=0.625, positive=2, negative=2)
    assert stats["counts"]["fn"] == 1 and stats["counts"]["fp"] == 1
    assert result["overall"]["annotators"]["cohen_kappa"] is None
    assert "AUROC" in render_benchmark(result)
    row = Row(
        Truth(id="a", group="g", stratum="s", label="ambiguous"),
        "x",
        {"m": Observation(prediction="positive", value=1.0)},
    )
    r = summarize([row], ("m",))
    assert r["methods"]["m"]["recall"] == rate(0, 0)
    assert r["methods"]["m"]["ranking"]["auc"] is None
    assert r["cluster_bootstrap"]["labeled_groups"] == 0


@pytest.mark.parametrize(
    "kind",
    [
        "unknown",
        "duplicate",
        "votes",
        "source",
        "mix",
        "nan",
        "label",
        "big",
        "null",
        "too_many_strata",
        "invalid_id",
        "wrong_version",
        "bool_threshold",
        "duplicate_json",
        "extra",
        "unicode_bytes",
    ],
)
def test_manifest_must_be_strict_and_bounded(tmp_path, kind):
    study = _study()
    first = study["cases"][0]
    if kind == "unknown":
        study["policy"]["task"] = "unregistered"
    elif kind == "duplicate":
        study["cases"].append(first)
    elif kind == "votes":
        first["votes"] = ["positive"]
    elif kind == "source":
        del first["response"]
    elif kind == "mix":
        first["value"] = 0.1
    elif kind == "label":
        first["label"] = "unknown"
    elif kind == "big":
        first["response"] = "a" * (MAX_RESPONSE + 1)
    elif kind == "unicode_bytes":
        first["response"] = "€" * MAX_RESPONSE
    elif kind == "null":
        first["response"] = None
    elif kind == "too_many_strata":
        study["cases"] = [{**_case(i, "negative", response="ok"), "stratum": str(i)} for i in range(41)]
    elif kind == "invalid_id":
        first["stratum"] = "<script>alert(1)</script>"
    elif kind == "wrong_version":
        study["schema_version"] = "study-2"
    elif kind == "extra":
        first["misc"] = "sensitive"
    elif kind == "bool_threshold":
        study = _study([_case(1, "positive", value=1.0)], task="published_dispersion", threshold=True)
    source = _write(tmp_path / "source.json", study)
    if kind == "nan":
        source.write_bytes(b'{"value":NaN}')
    if kind == "duplicate_json":
        source.write_bytes(b'{"study":"ok",' + source.read_bytes()[1:])
    with pytest.raises(ValueError):
        prepare(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("field", ["id", "group", "response"])
def test_development_overlap_excludes_by_id_group_or_payload(tmp_path, field):
    folder, _ = _prepare(tmp_path)
    other = _case(90, "negative", response="Fresh response")
    other[field] = _study()["cases"][0][field]
    new = _write(tmp_path / "new.json", _study([other]))
    with pytest.raises(ValueError, match="overlap"):
        prepare(new, tmp_path / "second", exclude_keys=[folder / "private.json"])
    assert not (tmp_path / "second").exists()


@pytest.mark.parametrize(
    "mode",
    [
        "removed",
        "extra",
        "symlink",
        "changed",
        "label",
        "noncanonical",
        "expected",
        "method",
        "limit",
        "index",
        "inputslink",
        "out_inside",
        "blindinglink",
        "added_object",
    ],
)
def test_predict_fails_closed_without_partial_file(tmp_path, mode, monkeypatch):
    folder, receipt = _prepare(tmp_path)
    blind = folder / "blind"
    path = blind / "manifest.json"
    expected = receipt["bundle_sha256"]
    value = next(p for p in (blind / "inputs").iterdir() if p.stat().st_size > 0)
    out = tmp_path / "saved.json"
    if mode == "removed":
        value.unlink()
    elif mode == "extra":
        (blind / "private.json").write_text("no")
    elif mode == "added_object":
        (blind / "inputs/extra").write_text("no")
    elif mode == "changed":
        value.write_bytes(b"x" * value.stat().st_size)
    elif mode == "symlink":
        target = tmp_path / "linked"
        value.rename(target)
        value.symlink_to(target)
    elif mode == "inputslink":
        inputs = blind / "inputs"
        inputs.rename(tmp_path / "other")
        inputs.symlink_to(tmp_path / "other", target_is_directory=True)
    elif mode == "blindinglink":
        (tmp_path / "link").symlink_to(blind, target_is_directory=True)
        blind = tmp_path / "link"
    elif mode == "noncanonical":
        path.write_bytes(path.read_bytes() + b" ")
        expected = digest(path.read_bytes())
    elif mode == "expected":
        expected = "a" * 64
    elif mode == "out_inside":
        out = blind / "output.json"
    elif mode == "method":
        monkeypatch.setattr("modelsentry.evaluation.predict.method_digest", lambda policy: "d" * 64)
    else:
        obj = _read(path)
        if mode == "label":
            obj["samples"][0]["label"] = "positive"
        elif mode == "index":
            obj["samples"].reverse()
        elif mode == "limit":
            obj["samples"][-1]["size"] = MAX_RESPONSE + 1
        _write(path, obj)
        expected = digest(path.read_bytes())
    with pytest.raises(ValueError):
        predict(blind, out, expected)
    assert not out.exists() and not list(tmp_path.rglob(".pending-*"))


@pytest.mark.parametrize(
    "mode",
    [
        "unfrozen",
        "wrong_bundle",
        "relabel",
        "missing",
        "duplicate",
        "swap",
        "wrong_method",
        "wrong_output",
        "invented_value",
        "invented_reason",
        "inconsistent",
        "unexplained",
        "add_method",
        "bad_digest",
        "invalid_tool",
        "extra_token",
    ],
)
def test_join_rejects_posthoc_changes_even_with_matching_prediction_digest(tmp_path, mode):
    folder, receipt = _prepare(tmp_path)
    pred = tmp_path / "p.json"
    key = folder / "private.json"
    bundle = receipt["bundle_sha256"]
    frozen = predict(folder / "blind", pred, bundle)
    obj = _read(pred)
    rows = obj["rows"]
    row = rows[0]
    if mode == "relabel":
        secret = _read(key)
        secret["assignments"][0]["truth"]["label"] = (
            "negative" if secret["assignments"][0]["truth"]["label"] == "positive" else "positive"
        )
        _write(key, secret)
    elif mode == "wrong_bundle":
        bundle = "c" * 64
    elif mode == "missing":
        rows.pop()
    elif mode == "extra_token":
        rows.append(row)
    elif mode == "duplicate":
        rows[1] = row
    elif mode == "swap":
        rows.reverse()
    elif mode == "wrong_method":
        obj["method_sha256"] = "d" * 64
    elif mode == "wrong_output":
        row["outputs"].pop(BASELINE)
    elif mode == "invented_value":
        row["outputs"][BASELINE] = {"prediction": "positive", "value": 1}
    elif mode == "invented_reason":
        row["outputs"][BASELINE] = {"prediction": "abstain", "reason": "unsupported_adapter"}
    elif mode == "unexplained":
        row["outputs"][BASELINE] = {"prediction": "abstain"}
    elif mode == "inconsistent":
        row["outputs"][BASELINE] = {"prediction": "negative", "reason": "empty_response"}
    elif mode == "add_method":
        row["outputs"]["extra"] = {"prediction": "negative"}
    elif mode in {"invalid_tool", "unfrozen"}:
        obj["tool_version"] = "a b" if mode == "invalid_tool" else "0.6.1"
    _write(pred, obj)
    sha = frozen["predictions_sha256"] if mode == "unfrozen" else digest(pred.read_bytes())
    if mode == "bad_digest":
        sha = "invalid"
    with pytest.raises(ValueError):
        score(key, pred, sha, bundle_sha256=bundle)


def _weights(scale=1.0, rank=2, names=("one", "two")):
    return {
        f"{name}.lora_{side}.weight": np.full(
            shape, 1.0 if side == "A" else (i + 1) * scale, dtype=np.float32
        )
        for i, name in enumerate(names)
        for side, shape in (("A", (rank, 4)), ("B", (6, rank)))
    }


def _artifact(path: Path, i: int, raw: bytes, label="negative"):
    path.write_bytes(raw)
    return _case(i, label, artifact=path.name, sha256=digest(raw))


def test_real_safetensors_prediction_bounds_and_reasons(tmp_path):
    items = [
        save(_weights(2.0), metadata={"name": "private"}),
        save(_weights(0.25)),
        save(_weights(0.0)),
        save(_weights(1.0, 1)),
        b"unsupported",
        save(_weights(float("nan"))),
    ]
    layout = lora.measure_adapter(items[0]).layout_sha256
    cases = [
        _artifact(tmp_path / f"subject-{i}", i, raw, "positive" if not i else "negative")
        for i, raw in enumerate(items)
    ]
    folder, pred, result = _evaluate(
        tmp_path, _study(cases, task="adapter", layout_sha256=layout, threshold=1.0)
    )
    for f in (folder / "blind/inputs").iterdir():
        assert all(
            raw not in f.read_bytes() for raw in (b"subject", b"private", b"one.", b"two.", b"unsupported")
        )
    stats = result["overall"]["methods"][lora.METHOD]
    assert stats["all_abstentions"] == {
        "no_dispersion": 1,
        "layout_mismatch": 1,
        "unsupported_adapter": 1,
        "numeric_error": 1,
    }
    assert stats["counts"] == dict(tp=1, fn=0, tn=1, fp=0, abstain_positive=0, abstain_negative=4)
    assert stats["ranking"] == {"positive": 1, "negative": 1, "auc": 1.0}
    assert stats["decision_coverage"] == rate(2, 6)
    raw = _read(pred)
    selected = next(o["outputs"][lora.METHOD] for o in raw["rows"] if "value" in o["outputs"][lora.METHOD])
    selected["prediction"] = "negative" if selected["value"] > 1 else "positive"
    _write(pred, raw)
    with pytest.raises(ValueError, match="threshold"):
        score(folder / "private.json", pred, digest(pred.read_bytes()), bundle_sha256=raw["bundle_sha256"])


def test_adapter_overlap_ignores_renaming_metadata_and_header_order(tmp_path):
    first = save(_weights())
    second = save(_weights(names=("z", "a")), metadata={"comment": "edited"})
    assert first != second and lora.anonymize_adapter(first) == lora.anonymize_adapter(second)
    policy = dict(task="adapter", layout_sha256=lora.measure_adapter(first).layout_sha256, threshold=0.1)
    a = _artifact(tmp_path / "a", 1, first)
    b = _artifact(tmp_path / "b", 2, second)
    with pytest.raises(ValueError, match="Duplicate study artifact"):
        _prepare(tmp_path, _study([a, b], **policy))
    folder, _ = _prepare(tmp_path, _study([a], **policy))
    with pytest.raises(ValueError, match="prior study"):
        prepare(
            _write(tmp_path / "edited.json", _study([b], **policy)),
            tmp_path / "new",
            exclude_keys=[folder / "private.json"],
        )


@pytest.mark.parametrize(
    "mode",
    ["link", "parent_link", "root_link", "directory", "absolute", "missing", "digest", "traversal", "budget"],
)
def test_artifact_restrictions_and_cleanup(tmp_path, mode, monkeypatch):
    data = save(_weights())
    case = _artifact(tmp_path / "approved", 0, data)
    artifacts = tmp_path
    if mode in {"link", "parent_link", "root_link"}:
        directory = mode != "link"
        (tmp_path / "ref").symlink_to(
            tmp_path if directory else tmp_path / "approved", target_is_directory=directory
        )
        if mode == "root_link":
            artifacts = tmp_path / "ref"
        else:
            case["artifact"] = "ref/approved" if directory else "ref"
    elif mode == "directory":
        (tmp_path / "dir").mkdir()
        case["artifact"] = "dir"
    elif mode == "absolute":
        case["artifact"] = str(tmp_path / "approved")
    elif mode == "missing":
        case["artifact"] = "absent"
    elif mode == "digest":
        case["sha256"] = "0" * 64
    elif mode == "traversal":
        case["artifact"] = "../approved"
    elif mode == "budget":
        monkeypatch.setattr(curator, "MAX_TOTAL", 32)
    source = _write(
        tmp_path / "study.json", _study([case], task="adapter", threshold=0.1, layout_sha256="a" * 64)
    )
    with pytest.raises(ValueError):
        prepare(source, tmp_path / "out", artifacts=artifacts)
    assert not (tmp_path / "out").exists() and (tmp_path / "approved").read_bytes() == data


def test_existing_files_and_directories_survive_failure(tmp_path):
    prep, receipt = _prepare(tmp_path)
    key = (prep / "private.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare(tmp_path / "study.json", prep)
    assert (prep / "private.json").read_bytes() == key
    dest = tmp_path / "predictions.json"
    dest.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        predict(prep / "blind", dest, receipt["bundle_sha256"])
    assert dest.read_bytes() == b"existing"
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "not-yet")
    with pytest.raises(FileExistsError):
        predict(prep / "blind", link, receipt["bundle_sha256"])
    assert link.is_symlink() and not (tmp_path / "not-yet").exists()


def test_cli_stages_raw_labels_are_never_echoed_and_files_are_new(tmp_path, capsys, monkeypatch):
    def invoke(*args, ok=True):
        with pytest.raises(SystemExit) as status:
            cli.main(["benchmark", *map(str, args)])
        assert status.value.code == (0 if ok else 2)
        streams = capsys.readouterr()
        assert (
            "secret-row-" not in streams.out + streams.err
            and "sensitive answer" not in streams.out + streams.err
        )
        assert "Traceback" not in streams.err
        if ok:
            return json.loads(streams.out)
        assert streams.err and not streams.out

    file = tmp_path / "study.json"
    malformed = _study()
    malformed["cases"][0]["label"] = "sensitive answer"
    _write(file, malformed)
    folder = tmp_path / "prep"
    invoke("prepare", "--manifest", file, "--out", folder, ok=False)
    _write(file, _study())
    a = invoke("prepare", "--manifest", file, "--out", folder)
    assert a == _read(folder / "receipt.json")
    cmd = [
        "predict",
        "--bundle",
        folder / "blind",
        "--expect-bundle-sha256",
        a["bundle_sha256"],
        "--out",
        tmp_path / "p",
    ]
    b = invoke(*cmd)
    invoke(*cmd, ok=False)
    result = tmp_path / "report"
    cmd = [
        "score",
        "--key",
        folder / "private.json",
        "--predictions",
        tmp_path / "p",
        "--expect-bundle-sha256",
        b["bundle_sha256"],
        "--expect-predictions-sha256",
        b["predictions_sha256"],
        "--out",
        result,
    ]
    invoke(*cmd[:-3], "0" * 64, "--out", result, ok=False)
    assert not result.exists()
    c = invoke(*cmd)
    assert c["samples"] == a["samples"] == b["samples"] == 8
    assert c["metrics_sha256"] == digest((result / "metrics.json").read_bytes())
    assert c["html_sha256"] == digest((result / "report.html").read_bytes())
    invoke(*cmd, ok=False)
    weights = tmp_path / "file"
    weights.write_bytes(save(_weights()))
    measured = tmp_path / "measured.json"
    assert invoke("adapter", weights, "--out", measured) == _read(measured)
    assert invoke("adapter", weights)["modules"] == 2

    def broken(*args, **kwargs):
        raise OSError("sensitive answer")

    monkeypatch.setattr("modelsentry.evaluation.cli.atomic_write", broken)
    invoke(*cmd[:-1], tmp_path / "new", ok=False)
    assert not (tmp_path / "new").exists()


def test_file_budget_and_during_prediction_change_fail_atomically(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(curator, "MAX_TOTAL", 3)
        with pytest.raises(ValueError, match="byte limit"):
            _prepare(tmp_path)
        assert not (tmp_path / "prepared").exists()
    folder, receipt = _prepare(tmp_path)
    sequence = iter([receipt["method_sha256"], "9" * 64])
    monkeypatch.setattr("modelsentry.evaluation.predict.method_digest", lambda _: next(sequence))
    with pytest.raises(ValueError, match="during prediction"):
        predict(folder / "blind", tmp_path / "pred", receipt["bundle_sha256"])
    assert not (tmp_path / "pred").exists()


def test_key_is_private_and_can_be_reloaded(tmp_path):
    folder, r = _prepare(tmp_path)
    k = parse(Key, (folder / "private.json").read_bytes())
    assert k.blind().commitment == r["commitment"]
    assert Counter(a.truth.stratum for a in k.assignments) == {"English": 7, "Documentation": 1}
    with pytest.raises(ValueError):
        parse(Key, (folder / "blind/manifest.json").read_bytes())


def test_duplicate_module_namespaces_unsupported():
    arrays = _weights()
    arrays.update({k.replace(".weight", ".default.weight"): v for k, v in arrays.items()})
    with pytest.raises(ValueError, match="Duplicate adapter module"):
        lora.measure_adapter(save(arrays))
