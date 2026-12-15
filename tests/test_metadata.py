"""Generated, inert metadata and binary format controls. No model code or pickle is loaded."""

from __future__ import annotations

import asyncio
import json
import pickle
import struct
import zipfile

import pytest

from modelsentry.config import parse_scan_config_dict
from modelsentry.core.static_audit import audit_chat_template
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.scanners.supply_chain import (
    inspect_lora_adapter,
    inspect_pickle_bytecode,
    parse_gguf_metadata,
)


def _scan(folder, **options):
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "static-only", "output_dir": str(folder.parent / "runs")},
            "target": {"source": {"type": "local", "local_path": str(folder)}},
            "network": {"offline": True},
            "scanners": {"supply_chain": options},
            "reporting": {"evidence_mode": "minimal", "formats": ["json"], "save_to_db": False},
        }
    )
    return asyncio.run(execute_scan_pipeline(cfg))


def _string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def _gguf(*fields):
    return (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, len(fields))
        + b"".join(_string(key) + struct.pack("<I", kind) + data for key, kind, data in fields)
    )


def test_generated_metadata_and_disabled_checks(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    gg = folder / "model.gguf"
    gg.write_bytes(
        _gguf(
            ("general.name", 8, _string("demo")),
            ("general.count", 4, struct.pack("<I", 12)),
            ("array.ids", 9, struct.pack("<IQII", 4, 2, 1, 2)),
            ("array.names", 9, struct.pack("<IQ", 8, 2) + _string("a") + _string("b")),
            ("tokenizer.chat_template", 8, _string("{{ messages[0].content }}")),
        )
    )
    record = parse_gguf_metadata(gg)
    assert record["valid_gguf"] and record["kv"]["general.name"] == "demo" and record["parsed_kv"] == 5
    assert parse_gguf_metadata(gg, max_kv=1)["error"] == "metadata_key_limit"
    with zipfile.ZipFile(folder / "archive.pt", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("data/record.pkl", pickle.dumps({"id": 123, "name": "ok"}))
        archive.writestr("data/extra.pickle", pickle.dumps([2, 3]))
        archive.writestr("data/other.txt", "inert")
    (folder / "raw.pkl").write_bytes(pickle.dumps([1, 2, 3]))
    (folder / "meta.onnx").write_bytes(b"example prefix")
    (folder / "adapter_config.json").write_text(json.dumps({"r": 8, "target_modules": ["projection"]}))
    run = _scan(folder)
    module = run.modules[0]
    assert run.status == "completed" and module.coverage.complete
    metrics = module.metrics
    assert (
        metrics["gguf_files_inspected"]
        == metrics["onnx_files_inspected"]
        == metrics["lora_adapters_inspected"]
        == 1
    )
    assert metrics["pickle_files_deep_scanned"] == 2
    assert {finding.rule_id for finding in module.findings} == {"RISKY_BINARY_FORMAT"}
    assert run.token_usage["network_requests"] == 0
    limited = _scan(folder, scan_gguf=False, scan_onnx=False, scan_pickle_bytecode=False, scan_lora=False)
    data = limited.modules[0].metrics
    for key in (
        "gguf_files_inspected",
        "pickle_files_deep_scanned",
        "onnx_files_inspected",
        "lora_adapters_inspected",
    ):
        assert data[key] == 0
    assert set(data["inventory_only"]) == {
        "target/" + name for name in ["model.gguf", "archive.pt", "raw.pkl", "meta.onnx"]
    }


@pytest.mark.parametrize(
    "payload,reason",
    [
        (_gguf(("a", 7, b"1"), ("a", 7, b"1")), "duplicate_metadata_key"),
        (_gguf(("a", 14, b"")), "unsupported_metadata_type"),
        (_gguf(("a", 9, struct.pack("<IQ", 14, 1))), "unsupported_array_type"),
        (_gguf(("a", 9, struct.pack("<IQ", 2, 200001))), "metadata_array_limit"),
        (_gguf(("a", 8, struct.pack("<Q", 2**25))), "string_limit"),
        (_gguf(("a", 9, struct.pack("<IQ", 5, 3))), "metadata_offset_out_of_bounds"),
        (b"GGUF" + struct.pack("<IQQ", 1, 0, 0), "unsupported_version"),
        (b"data", "bad_magic"),
    ],
)
def test_incomplete_metadata_never_counts_as_valid(tmp_path, payload, reason):
    file = tmp_path / "sample.gguf"
    file.write_bytes(payload)
    info = parse_gguf_metadata(file)
    assert not info["valid_gguf"] and info["error"] == reason


def test_unparsed_pickle_data_and_archives_are_reported(tmp_path):
    file = tmp_path / "data.pt"

    def errors():
        problems = []
        assert not inspect_pickle_bytecode(file, errors=problems)
        return problems

    file.write_bytes(pickle.dumps("item") + b"tail")
    assert errors() == ["unparsed_pickle_suffix"]
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("model/weights.txt", "text")
    assert errors() == ["unsupported_archive"]
    with file.open("wb") as output:
        output.truncate(21 * 1024**2)
    assert errors() == ["pickle_size_limit"]


@pytest.mark.parametrize(
    "config",
    [
        {"r": True},
        {"r": 0},
        {"r": -4},
        {"r": "wide"},
        {"target_modules": {}},
        {"target_modules": ["ok", None]},
        {"target_modules": " "},
    ],
)
def test_adapter_schema_errors_are_coverage_gaps(tmp_path, config):
    folder = tmp_path / "model"
    folder.mkdir()
    file = folder / "adapter_config.json"
    file.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        inspect_lora_adapter(file)
    result = _scan(folder)
    assert result.status == "partial" and result.scorecard.overall_score is None
    assert result.modules[0].metrics["lora_adapters_inspected"] == 0


def test_review_signals_exclude_content_from_minimal_evidence(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    file = folder / "adapter_config.json"
    marker = "fixture-private-content"
    file.write_text(json.dumps({"r": 64, "target_modules": [marker + str(i) for i in range(7)]}))
    result = _scan(folder)
    assert {f.rule_id for f in result.all_findings()} == {
        "LORA_HIGH_RANK_ADAPTER",
        "LORA_BROAD_TARGET_MODULES",
    }
    assert marker not in result.model_dump_json()
    file.write_text(json.dumps({"target_modules": [marker] * 10}))
    assert not inspect_lora_adapter(file)
    valid, issues = audit_chat_template("{% " + marker + " %}", "chat_template.jinja")
    assert not valid and issues[0].line_number == 1 and marker not in issues[0].message
    (folder / "empty.onnx").write_bytes(b"")
    result = _scan(folder)
    assert result.status == "partial" and result.modules[0].metrics["onnx_files_inspected"] == 0


def test_pickle_metadata_only_in_large_sparse_archive(tmp_path, monkeypatch):
    import io

    from modelsentry.scanners import supply_chain

    folder = tmp_path / "models"
    folder.mkdir()
    path = folder / "archive.pt"
    padding = bytes(1024**2)

    class SparseStorage(io.FileIO):
        def write(self, data):
            if len(data) == len(padding) and data == padding:
                self.seek(len(data), io.SEEK_CUR)
                return len(data)
            return super().write(data)

    with SparseStorage(path, "w+") as stream, zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("model/data.pkl", pickle.dumps(["example", 123]))
        with archive.open("model/data/0", "w") as storage:
            for _ in range(129):
                storage.write(padding)
    assert path.stat().st_size > 128 * 1024**2
    read = supply_chain._ArchiveReader.read
    counts = []

    def counted(self, size=-1):
        data = read(self, size)
        counts.append(len(data))
        return data

    monkeypatch.setattr(supply_chain._ArchiveReader, "read", counted)
    run = _scan(folder)
    assert run.status == "completed"
    assert run.modules[0].metrics["pickle_files_deep_scanned"] == 1
    assert 0 < sum(counts) < 256 * 1024
    assert [f.rule_id for f in run.all_findings()] == ["RISKY_BINARY_FORMAT"]
    assert list(folder.iterdir()) == [path]


def test_archive_metadata_budget_and_partial_coverage(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    path = folder / "archive.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model/data.pkl", pickle.dumps([1]))
        for i in range(40):
            entry = zipfile.ZipInfo(f"model/part-{i}")
            entry.comment = b"x" * 60_000
            archive.writestr(entry, b"")
    for expected in ("failed", "partial"):
        if expected == "partial":
            (folder / "config.json").write_text("{}")
        run = _scan(folder)
        assert run.status == expected and run.scorecard.overall_score is None
        assert run.scorecard.severity_totals["HIGH"] == 1
        assert run.modules[0].metrics["pickle_files_deep_scanned"] == 0
        assert run.modules[0].coverage.reasons == {"archive_read_limit": 1}


def test_archive_entry_codec_and_instruction_limits(tmp_path, monkeypatch):
    from threading import Event

    from modelsentry.scanners import supply_chain

    path = tmp_path / "fixture.pt"

    def errors(**kwargs):
        problems = []
        assert not inspect_pickle_bytecode(path, errors=problems, **kwargs)
        return problems

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.pkl", pickle.dumps([1, 2]))
        archive.writestr("b.pkl", pickle.dumps([3, 4]))
    with monkeypatch.context() as patch:
        patch.setattr(supply_chain, "ZIP_MAX_ENTRIES", 1)
        assert errors() == ["archive_member_limit"]
        patch.setattr(supply_chain, "ZIP_MAX_ENTRIES", 2)
        patch.setattr(supply_chain, "PICKLE_MAX_OPS", 2)
        assert "pickle_opcode_limit" in errors()
    stop = Event()
    stop.set()
    assert errors(stop=stop) == ["stopped"]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_BZIP2) as archive:
        archive.writestr("a.pkl", pickle.dumps([]))
    assert errors() == ["unsupported_pickle_compression"]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.pkl", pickle.dumps([]))
        with pytest.warns(UserWarning):
            archive.writestr("a.pkl", pickle.dumps([]))
    assert errors() == ["duplicate_pickle_member"]
