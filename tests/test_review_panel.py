"""Blinded review sheets contain responses, never evaluation IDs, predictions or truth."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import pytest

from modelsentry import cli
from modelsentry.evaluation import review
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.predict import predict
from modelsentry.evaluation.review import make_panel, reconcile
from modelsentry.evaluation.schema import MAX_RESPONSE, digest, encode
from modelsentry.evaluation.score import score

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/templates/response_review.json"


def _save(path, obj):
    path.write_bytes(encode(obj))
    return path


def _json(path):
    return json.loads(path.read_bytes())


def _assigned(tmp_path):
    source = _json(EXAMPLE)
    source["study"] = "secret-inventory"
    source["cases"][0]["context"] = 'Literal </script><span id="quoted">Example</span>'
    source["cases"][0]["stratum"] = "hidden-source"
    src = _save(tmp_path / "source.json", source)
    out = tmp_path / "panel"
    receipt = make_panel(src, out)
    key = out / "panel-private.json"
    panel = _json(key)
    assert "response" not in key.read_text()
    assert receipt["panel_sha256"] == digest(key.read_bytes()) and receipt["samples"] == 6
    emitted = []
    for index, name in enumerate(("first", "second")):
        path = out / (name + ".html")
        html = path.read_text(encoding="utf-8")
        assert receipt["worksheet_sha256"][name] == digest(path.read_bytes())
        assert all(
            v not in html
            for v in ("secret-inventory", "hidden-source", "calendar", "</script><span", "keywords_200_v05")
        )
        assert "localStorage" not in html and "fetch(" not in html and "default-src 'none'" in html
        script = re.search(r"<script>(.*?)</script>", html, re.S)[1]
        hand = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        assert f"script-src 'sha256-{hand}'" in html
        data = json.loads(
            re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1]
        )
        sheet = panel["sheets"][index]
        assert data["sheet"] == sheet["sheet"]
        assert [x["token"] for x in data["records"]] == sorted(sheet["tokens"])
        assert all(set(r) == {"token", "context", "response"} for r in data["records"])
        assigned = {r["token"]: r for r in data["records"]}
        for case, t in zip(source["cases"], sheet["tokens"], strict=True):
            assert case["context"] == assigned[t]["context"] and case["response"] == assigned[t]["response"]
        labels = [
            "negative",
            "positive",
            "ambiguous" if index else "negative",
            "negative",
            "positive",
            "negative",
        ]
        rows = [dict(token=t, label=label) for t, label in zip(sheet["tokens"], labels, strict=True)]
        emitted.append(
            _save(
                tmp_path / (name + ".json"),
                dict(schema_version="ratings-1", sheet=sheet["sheet"], rows=rows[::-1]),
            )
        )
    left, right = panel["sheets"]
    assert not set(left["tokens"]) & set(right["tokens"])
    return src, key, *emitted, receipt["panel_sha256"]


def test_panel_actual_rating_order_permutation_and_agreement(tmp_path):
    source, key, a, b, h = _assigned(tmp_path)
    dest = tmp_path / "labelled.json"
    r = reconcile(source, key, b, a, dest, h)
    assert r["agreements"] == 5 and r["disagreements"] == 1
    assert r["ratings_sha256"] == [digest(p.read_bytes()) for p in (a, b)]
    rows = _json(dest)["cases"]
    assert not any("context" in c for c in rows)
    assert rows[2]["votes"] == ["negative", "ambiguous"] and rows[2]["label"] == "ambiguous"
    f = tmp_path / "prepared"
    receipt = prepare(dest, f)
    pred = tmp_path / "predictions.json"
    frozen = predict(f / "blind", pred, receipt["bundle_sha256"])
    result = score(
        f / "private.json", pred, frozen["predictions_sha256"], bundle_sha256=frozen["bundle_sha256"]
    )
    assert result["overall"]["annotators"]["agreement"]["hits"] == 5
    assert result["overall"]["labels"] == {"positive": 2, "negative": 3, "ambiguous": 1}
    assert "quoted" not in json.dumps(result)
    with pytest.raises(FileExistsError):
        reconcile(source, key, a, b, dest, h)


@pytest.mark.parametrize(
    "mutation",
    [
        "source",
        "key",
        "repeat",
        "same",
        "missing",
        "unknown",
        "sheet",
        "label",
        "partial",
        "data",
        "extra",
        "key_duplicate",
    ],
)
def test_sheets_mixups_partial_saves_and_altered_assignments_rejected(tmp_path, mutation):
    source, key, a, b, h = _assigned(tmp_path)
    data = _json(b)
    if mutation == "source":
        source.write_bytes(source.read_bytes() + b" ")
    elif mutation == "key":
        h = "c" * 64
    elif mutation == "repeat":
        data["rows"].append(data["rows"][0])
    elif mutation == "same":
        data = _json(a)
    elif mutation == "missing":
        data["rows"].pop()
    elif mutation == "unknown":
        data["rows"][0]["token"] = "a" * 32
    elif mutation == "sheet":
        data["sheet"] = "0" * 32
    elif mutation == "label":
        data["rows"][1]["label"] = "uncertain"
    elif mutation == "partial":
        data["rows"] = []
    elif mutation == "data":
        data["rows"][0]["response"] = "secret"
    elif mutation == "extra":
        data["meta"] = "not allowed"
    elif mutation == "key_duplicate":
        mapping = _json(key)
        mapping["sheets"][0] = mapping["sheets"][1]
        h = digest(_save(key, mapping).read_bytes())
    _save(b, data)
    dest = tmp_path / "study.json"
    with pytest.raises(ValueError):
        reconcile(source, key, a, b, dest, h)
    assert not dest.exists()


def test_panel_worksheet_creation_does_not_clobber_and_rolls_back(tmp_path, monkeypatch):
    out = tmp_path / "private"
    with monkeypatch.context() as ctx:
        ctx.setattr(review, "atomic_write", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("write")))
        with pytest.raises(OSError):
            make_panel(EXAMPLE, out)
    assert not out.exists()
    source = _json(EXAMPLE)
    source["cases"][0]["response"] = "€" * MAX_RESPONSE
    with pytest.raises(ValueError):
        make_panel(_save(tmp_path / "large.json", source), out)
    assert not out.exists()
    make_panel(EXAMPLE, out)
    original = digest((out / "first.html").read_bytes())
    with pytest.raises(FileExistsError):
        make_panel(EXAMPLE, out)
    assert digest((out / "first.html").read_bytes()) == original


def test_cli_panel_and_reconcile(tmp_path, capsys):
    def run(*args):
        with pytest.raises(SystemExit) as exc:
            cli.main(["benchmark", *map(str, args)])
        assert exc.value.code == 0
        msg = capsys.readouterr()
        assert not msg.err and "context" not in msg.out
        return json.loads(msg.out)

    source, key, a, b, h = _assigned(tmp_path)
    x = run("panel", "--manifest", source, "--out", tmp_path / "new")
    assert x["samples"] == 6 and x["panel_sha256"] != h
    y = run(
        "reconcile",
        "--manifest",
        source,
        "--key",
        key,
        "--expect-panel-sha256",
        h,
        "--first",
        a,
        "--second",
        b,
        "--out",
        tmp_path / "new.json",
    )
    assert y["samples"] == 6 and y["disagreements"] == 1
