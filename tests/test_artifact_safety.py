"""Artifact fixtures use generated files and an in-memory repository transport only."""

from __future__ import annotations

import asyncio
import json
import struct
import tracemalloc

import httpx
import numpy as np
import pytest
from safetensors.numpy import save_file

from modelsentry.config import parse_scan_config_dict
from modelsentry.core import hf_diff, static_audit
from modelsentry.core.artifacts import parse_safetensors_header_bytes, read_header
from modelsentry.core.remote import DownloadBudget, RepositoryError, inspect_remote_safetensors_header
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.scanners.supply_chain import inspect_onnx_file, parse_gguf_metadata


def test_ignored_range_never_consumes_the_body():
    class Unreadable(httpx.SyncByteStream):
        def __iter__(self):
            raise AssertionError("Body should not have been requested")

    budget = DownloadBudget(allow_hf_auth=False)
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Unreadable()))
    ) as client:
        with pytest.raises(RepositoryError, match="range_ignored"):
            inspect_remote_safetensors_header(
                client, "demo/fixture", "model.safetensors", "a" * 40, budget=budget
            )
    assert (budget.requests, budget.bytes_read) == (1, 0)


def test_local_static_false_positive_controls():
    valid, findings = static_audit.audit_chat_template(
        "{% set comma=joiner(',') %}{{ comma() }}", "chat_template.jinja"
    )
    assert valid and findings == []
    assert static_audit.scan_text_content("Never commit id_rsa to source control.", "README.md") == []


@pytest.mark.parametrize(
    "digest,verdict",
    [(None, "INCONCLUSIVE"), ("b" * 64, "NEEDS_REVIEW"), ("a" * 64, "PUBLISHED_DIGEST_MATCH")],
)
def test_missing_digests_do_not_imply_equivalence(monkeypatch, digest, verdict):
    def respond(req):
        target = "/variant" in req.url.path
        shard = {"type": "file", "path": "weights.safetensors", "size": 20}
        if digest:
            shard["lfs"] = {"oid": digest if target else "a" * 64}
        return httpx.Response(200, json=[shard])

    monkeypatch.setattr(
        hf_diff, "create_http_client", lambda **kw: httpx.Client(transport=httpx.MockTransport(respond))
    )
    diff = hf_diff.compare_hf_repos_lfs(
        "x/variant",
        "x/base",
        revision="a" * 40,
        base_revision="b" * 40,
        budget=DownloadBudget(allow_hf_auth=False),
    )
    assert diff.verdict == verdict
    if not digest:
        assert diff.unknown_shards == ["weights.safetensors"] and not diff.identical_shards


def static_run(root, source, **settings):
    cfg = parse_scan_config_dict(
        {
            "scan": {"profile": "static-only", "output_dir": str(root / "reports")},
            "target": {"source": source},
            "scanners": settings,
            "reporting": {"save_to_db": False, "formats": ["json"]},
        }
    )
    return asyncio.run(execute_scan_pipeline(cfg))


def test_local_onnx_prefix_is_bounded_and_visible(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    path = root / "large.onnx"
    with path.open("wb") as fh:
        fh.truncate(64 * 1024 * 1024)
    tracemalloc.start()
    try:
        inspect_onnx_file(path)
        assert tracemalloc.get_traced_memory()[1] < 12 * 1024 * 1024
    finally:
        tracemalloc.stop()
    run = static_run(tmp_path, {"type": "local", "local_path": str(root)})
    assert run.status == "partial"
    assert "onnx_prefix_only" in run.modules[0].coverage.reasons


def test_invalid_binary_inputs_and_links(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    gg = root / "truncated.gguf"
    gg.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
    (root / "ignored.pkl").write_bytes(b"invalid")
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    assert not parse_gguf_metadata(gg)["valid_gguf"]
    run = static_run(tmp_path, {"type": "local", "local_path": str(root)})
    m = run.modules[0]
    assert m.status == "failed" and m.coverage.errors == 2
    assert m.coverage.skipped == 1 and m.metrics["pickle_files_deep_scanned"] == 0
    assert run.scorecard.overall_score is None


def test_pinned_revisions_for_metadata_index_and_ranges(tmp_path, monkeypatch):
    target, base = "a" * 40, "b" * 40
    f = tmp_path / "model.safetensors"
    save_file({"matrix": np.eye(4, dtype=np.float32)}, str(f))
    content = f.read_bytes()
    index = "model.safetensors.index.json"
    payloads = {
        "config.json": b"{}",
        "ABLIT.json": b"{}",
        index: json.dumps({"weight_map": {"matrix": f.name}}).encode(),
    }
    seen = []

    def serve(request):
        path = request.url.path
        seen.append(path)
        is_target = "/demo/target/" in path
        sha = target if is_target else base
        if "/revision/" in path:
            assert path.endswith("/v2") if is_target else path.endswith("/v1")
            return httpx.Response(200, json={"sha": sha})
        assert sha in path and "main" not in path
        if "/tree/" in path:
            return httpx.Response(
                200,
                json=[
                    *[{"path": k, "type": "file", "size": len(v)} for k, v in payloads.items()],
                    {"path": f.name, "type": "file", "lfs": {"oid": "4" * 64, "size": len(content)}},
                ],
            )
        filename = path.rsplit("/", 1)[1]
        if filename == f.name:
            a, b = map(int, request.headers["Range"].split("=")[1].split("-"))
            return httpx.Response(
                206, headers={"Content-Range": f"bytes {a}-{b}/{len(content)}"}, content=content[a : b + 1]
            )
        return httpx.Response(200, content=payloads[filename])

    for plugin in (static_audit, hf_diff):
        monkeypatch.setattr(
            plugin, "create_http_client", lambda **kw: httpx.Client(transport=httpx.MockTransport(serve))
        )
    monkeypatch.setattr("modelsentry.core.remote.resolve_hf_token", lambda: None)
    run = static_run(
        tmp_path,
        {
            "type": "huggingface",
            "repo_id": "demo/target",
            "base_repo_id": "demo/base",
            "revision": "v2",
            "base_revision": "v1",
        },
    )
    assert run.status == "completed"
    assert run.target.resolved_revision == target and run.target.resolved_base_revision == base
    assert seen.count("/api/models/demo/target/revision/v2") == 1
    assert seen.count(f"/api/models/demo/target/tree/{target}") == 1
    assert seen.count(f"/demo/target/resolve/{target}/{f.name}") == 2
    assert f"/demo/base/resolve/{base}/{index}" in seen
    assert f"/demo/target/resolve/{target}/ABLIT.json" in seen
    assert run.modules[1].verdict == "PUBLISHED_DIGEST_MATCH"
    assert run.token_usage["repository_requests"] == len(seen)


def test_denied_file_does_not_hide_later_files(tmp_path, monkeypatch):
    def serve(req):
        if "/tree/" in req.url.path:
            return httpx.Response(
                200, json=[{"type": "file", "path": "a.md"}, {"type": "file", "path": "b.md"}]
            )
        return (
            httpx.Response(403) if req.url.path.endswith("a.md") else httpx.Response(200, content=b"normal")
        )

    monkeypatch.setattr(
        static_audit, "create_http_client", lambda **kw: httpx.Client(transport=httpx.MockTransport(serve))
    )
    result = static_audit.audit_hf_repo(
        "demo/x", tmp_path / "out", revision="d" * 40, budget=DownloadBudget(allow_hf_auth=False)
    )
    assert result.scanned_files == ["b.md"] and any(c["reason"] == "http_403" for c in result.checks)


@pytest.mark.parametrize(
    "span,body", [("bytes 1-8/500", b"0" * 8), ("bytes 0-7/500", b"0" * 7), ("bytes 0-7/2", b"0" * 8)]
)
def test_bad_content_ranges(span, body):
    def serve(req):
        return httpx.Response(206, content=body, headers={"Content-Range": span})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client, pytest.raises(RepositoryError):
        inspect_remote_safetensors_header(
            client, "demo/x", "m.safetensors", "a" * 40, budget=DownloadBudget(allow_hf_auth=False)
        )


def test_external_adapter_exposes_status_and_findings(tmp_path, monkeypatch):
    source = tmp_path / "src"
    source.mkdir()
    (source / "config.json").write_text("{}")
    data = {
        "available": True,
        "exit_code": 1,
        "result": {"issues": [{"message": "sample", "severity": "warning", "location": "config.json"}]},
    }
    monkeypatch.setattr(static_audit, "run_external_modelaudit", lambda _: data)
    run = static_run(
        tmp_path, {"type": "local", "local_path": str(source)}, supply_chain={"run_external_modelaudit": True}
    )
    assert run.modules[0].metrics["external_modelaudit"][0]["issue_count"] == 1
    assert any(f.rule_id == "MODELAUDIT_ISSUE" for f in run.all_findings())


def test_header_size_and_duplicates(tmp_path):
    path = tmp_path / "valid.safetensors"
    save_file({"tensor": np.eye(2, dtype=np.float32)}, str(path))
    assert read_header(path)[0]["tensor"]["shape"] == [2, 2]
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="size mismatch"):
        read_header(path)
    data = b'{"a": {}, "a": {}}'
    with pytest.raises(ValueError, match="Duplicate"):
        parse_safetensors_header_bytes(struct.pack("<Q", len(data)), lambda a, b: data)


def test_cross_shard_alignment_unsigned_changes_and_counts(tmp_path):
    target, base = tmp_path / "target", tmp_path / "base"
    target.mkdir()
    base.mkdir()
    source = {"type": "local", "local_path": str(target), "base_local_path": str(base)}
    key = "w"
    matrix = np.eye(16, dtype=np.float32)
    t, b = target / "a.safetensors", base / "b.safetensors"
    save_file({key: matrix}, str(t))
    save_file({key: matrix}, str(b))
    result = static_run(tmp_path, source)
    diff = result.modules[1]
    assert diff.verdict == "REPACKED_TENSORS_MATCH"
    summary = diff.metrics["local_byte_diff"]
    assert summary["common_shards"] == 0 and summary["identical_tensors"] == 1
    assert summary["numeric_read_bytes"] == 0 and summary["byte_coverage"] == 1
    save_file({key: matrix.astype(np.int32)}, str(b))
    save_file({key: (matrix * 2).astype(np.int32)}, str(t))
    result = static_run(tmp_path, source)
    assert result.status == "partial" and result.scorecard.overall_score is None
    assert result.modules[1].verdict == "QUANTIZED_SCOPED_DIFF"
    save_file({str(i): matrix for i in range(31)}, str(t))
    result = static_run(tmp_path, source)
    summary = result.modules[1].metrics["local_byte_diff"]
    assert result.modules[1].verdict == "INCONCLUSIVE"
    assert len(summary["added_tensors"]) == 20 and summary["added_tensors_count"] == 31
    assert result.scorecard.overall_score is None


def test_unreadable_shard_does_not_destroy_remaining_evidence(tmp_path):
    from modelsentry.core.tensor_svd import tensor_content_digest

    a, b = tmp_path / "variant", tmp_path / "reference"
    for folder in (a, b):
        folder.mkdir()
        save_file({"w": np.eye(8, dtype=np.float32)}, str(folder / "first.safetensors"))
        save_file({"b": np.ones((4,), dtype=np.float32)}, str(folder / "second.safetensors"))
        (folder / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "first.safetensors", "b": "second.safetensors"}})
        )
    (a / "second.safetensors").write_bytes(b"short")
    with pytest.raises(ValueError):
        tensor_content_digest(a)
    run = static_run(tmp_path, {"type": "local", "local_path": str(a), "base_local_path": str(b)})
    diff = run.modules[1]
    data = diff.metrics["local_byte_diff"]
    assert diff.status == "partial" and diff.verdict == "INCONCLUSIVE"
    assert data["unreadable_shard_count"] == 1 and data["identical_tensors"] == 1
    assert data["removed_tensors_count"] == 0 and data["byte_coverage"] is None
    assert diff.metrics["baseline_digest"] is None
    assert str(a) not in diff.model_dump_json() and str(b) not in diff.model_dump_json()
    assert run.scorecard.overall_score is None


def test_malformed_declaration_still_compares_available_weights(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        save_file({"w": np.eye(8, dtype=np.float32)}, str(folder / "one.safetensors"))
    (a / "ABLIT.json").write_text('{"modified_tensors":false}')
    run = static_run(tmp_path, {"type": "local", "local_path": str(a), "base_local_path": str(b)})
    assert run.modules[1].metrics["local_byte_diff"]["identical_tensors"] == 1
    assert run.modules[1].verdict == "INCONCLUSIVE" and "invalid_manifest" in run.modules[1].error
    assert run.scorecard.overall_score is None


def test_unavailable_numbers_and_budget_remain_inconclusive(tmp_path):
    from modelsentry.core.tensor_svd import compare_safetensors_files

    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    base = np.eye(16, dtype=np.float32)
    save_file({"w": base}, str(b))
    save_file({"w": base * 2}, str(a))
    assert compare_safetensors_files(a, b).details[0].classification == "UNIFORM_RESCALE"
    limited = compare_safetensors_files(a, b, max_matrix_bytes=1024)
    assert limited.details[0].classification == "MATRIX_BUDGET" and limited.numeric_read_bytes == 0
    base[3][7] = np.nan
    save_file({"w": base}, str(a))
    invalid = compare_safetensors_files(a, b)
    assert invalid.details[0].classification == "NUMERIC_UNAVAILABLE"
    assert invalid.skipped_numeric_count == 1 and not invalid.numeric_tensors


@pytest.mark.parametrize("shape", [(11, 83), (85, 7), (256, 256), (16, 51)])
@pytest.mark.parametrize("noise", [0.0, 1e-5, 0.004, 1.0])
def test_leading_energy_bound_agrees_with_full_svd(shape, noise):
    from modelsentry.core.tensor_svd import analyze_matrix_delta_svd

    rng = np.random.default_rng(17)
    delta = rng.normal(size=(shape[0], 1)) @ rng.normal(size=(1, shape[1]))
    delta += noise * rng.normal(size=shape)
    reference = rng.normal(size=shape)
    detected = analyze_matrix_delta_svd(delta, reference)
    reference_svd = analyze_matrix_delta_svd(delta, reference, adaptive_mp_threshold=True)
    assert reference_svd["spectral_method"] == "full_svd"
    assert detected["spectral_method"] == ("leading_energy_bound" if noise <= 1e-5 else "full_svd")
    for key in ("effective_rank_95", "effective_rank_99", "top1_energy_ratio", "top4_energy_ratio"):
        assert detected[key] == reference_svd[key]


def test_listing_failure_keeps_first_resolved_commit_for_this_scan_only(tmp_path, monkeypatch):
    refs = []
    listings = []

    def respond(request):
        path = request.url.path
        if "/revision/" in path:
            if "owner/target/" in path:
                refs.append("a" * 40 if not refs else "c" * 40)
                return httpx.Response(200, json={"sha": refs[-1]})
            return httpx.Response(200, json={"sha": "b" * 40})
        assert "/tree/" in path
        if "owner/target/" in path:
            listings.append(path.split("/")[-1])
            if len(listings) in (1, 3, 4):
                return httpx.Response(503)
        return httpx.Response(
            200, json=[{"type": "file", "path": "m.safetensors", "lfs": {"oid": "3" * 64, "size": 90}}]
        )

    for plugin in (static_audit, hf_diff):
        monkeypatch.setattr(
            plugin, "create_http_client", lambda **kw: httpx.Client(transport=httpx.MockTransport(respond))
        )
    monkeypatch.setattr("modelsentry.core.remote.resolve_hf_token", lambda: None)
    source = {"type": "huggingface", "repo_id": "owner/target", "base_repo_id": "owner/base"}
    run = static_run(tmp_path, source)
    assert listings == ["a" * 40, "a" * 40] and refs == ["a" * 40]
    assert run.status == "partial" and run.target.resolved_revision == "a" * 40
    assert run.modules[1].verdict == "PUBLISHED_DIGEST_MATCH"
    retry = static_run(tmp_path, source)
    assert listings[2:] == ["c" * 40, "c" * 40] and refs == ["a" * 40, "c" * 40]
    assert retry.status == "failed" and retry.target.resolved_revision == "c" * 40
    assert retry.target.resolved_base_revision == "b" * 40


def test_paginated_tree_cache_only_retains_complete_immutable_data():
    from modelsentry.core.remote import list_hf_repo_tree

    calls = []

    def serve(req):
        page = req.url.params.get("cursor", "1")
        calls.append(page)
        if len(calls) == 2:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json=[{"type": "file", "path": page + ".json", "lfs": {"oid": "x"}}],
            headers={"Link": '<?cursor=2>; rel="next"'} if page == "1" else {},
        )

    budget = DownloadBudget(allow_hf_auth=False)
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:

        def read():
            return list_hf_repo_tree(client, "owner/a", "a" * 40, budget=budget)

        with pytest.raises(RepositoryError, match="http_503"):
            read()
        tree = read()
        tree[0]["lfs"]["oid"] = "edited"
        assert len(read()) == 2 and read()[0]["lfs"]["oid"] == "x"
    assert calls == ["1", "2", "1", "2"] and budget.requests == 4


def _remote_diff(
    monkeypatch, *, target_entry=None, base_entry=None, manifest=None, weight_map=None, base_map=None
):
    file = "model-00001-of-00001.safetensors"
    index = "model.safetensors.index.json"

    def serve(req):
        target = "/owner/target/" in req.url.path
        if "/tree/" in req.url.path:
            shard = {"type": "file", "path": file, "size": 100, "lfs": {"oid": "f" * 64, "size": 100}}
            shard.update((target_entry if target else base_entry) or {})
            files = [shard, {"type": "file", "path": "config.json"}]
            if target and manifest is not None:
                files.append({"type": "file", "path": "ABLIT.json"})
            if weight_map is not None:
                files.append({"type": "file", "path": index})
            return httpx.Response(200, json=files)
        if req.url.path.endswith("ABLIT.json"):
            return httpx.Response(200, json=manifest)
        assert req.url.path.endswith(index)
        return httpx.Response(
            200, json={"weight_map": weight_map if target or base_map is None else base_map}
        )

    monkeypatch.setattr(
        hf_diff, "create_http_client", lambda **kw: httpx.Client(transport=httpx.MockTransport(serve))
    )
    return hf_diff.compare_hf_repos_lfs(
        "owner/target",
        "owner/base",
        revision="a" * 40,
        base_revision="b" * 40,
        budget=DownloadBudget(allow_hf_auth=False),
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"lfs": "unknown"},
        {"lfs": {"oid": "f" * 64, "size": 101}},
        {"lfs": {"oid": "f" * 64, "size": 101}, "size": 101},
        {"lfs": {"oid": "f" * 64, "size": False}, "size": False},
        {"lfs": {"oid": "f" * 64, "size": "100"}},
        {"lfs": {"oid": "f" * 64, "size": 0}, "size": 0},
    ],
)
def test_inconsistent_lfs_metadata_is_unknown(monkeypatch, invalid):
    diff = _remote_diff(monkeypatch, target_entry=invalid)
    assert diff.verdict == "INCONCLUSIVE" and len(diff.unknown_shards) == 1


def test_git_pointer_is_never_reported_as_verified_weights(monkeypatch):
    git = {"oid": "a" * 40, "lfs": None}
    diff = _remote_diff(monkeypatch, target_entry=git, base_entry=git)
    assert diff.verdict == "INCONCLUSIVE" and len(diff.git_object_matches) == 1
    assert not diff.identical_shards


@pytest.mark.parametrize(
    "bad_map",
    [
        {},
        {"x": "config.json"},
        {"x": "absent.safetensors"},
        {"x": "../other.safetensors"},
        {" ": "model-00001-of-00001.safetensors"},
    ],
)
def test_remote_index_requires_named_tensor_and_real_shard(monkeypatch, bad_map):
    diff = _remote_diff(monkeypatch, weight_map=bad_map)
    assert diff.verdict == "INCONCLUSIVE" and diff.evidence_errors == ["index_ValueError"]


def test_remote_declarations_are_explicit_and_consistent(monkeypatch):
    shard = "model-00001-of-00001.safetensors"
    changed = {"lfs": {"oid": "c" * 64, "size": 100}}
    free = _remote_diff(
        monkeypatch, target_entry=changed, manifest={"description": shard, "method": "private note"}
    )
    assert free.verdict == "NEEDS_REVIEW" and "private note" not in json.dumps(free.to_dict())
    explicit = _remote_diff(monkeypatch, target_entry=changed, manifest={"modified_shards": [shard]})
    assert explicit.verdict == "DECLARED_SHARD_CHANGE"
    missing = _remote_diff(monkeypatch, manifest={"shards": ["other.safetensors"]})
    assert missing.verdict == "STRUCTURAL_DIFFERENCE"
    malformed = _remote_diff(monkeypatch, manifest={"modified_tensors": False})
    assert malformed.verdict == "INCONCLUSIVE" and malformed.evidence_errors == ["manifest_ValueError"]
    mapped = _remote_diff(monkeypatch, weight_map={"a": shard}, base_map={"b": shard})
    assert mapped.verdict == "STRUCTURAL_DIFFERENCE"
    assert mapped.index_weight_map_diff["added"] == mapped.index_weight_map_diff["removed"] == 1


def test_declared_tensor_set_gaps_remain_visible(tmp_path):
    folder, base = tmp_path / "target", tmp_path / "base"
    for path in (folder, base):
        path.mkdir()
        save_file({"x": np.eye(8, dtype=np.float32)}, str(path / "shard.safetensors"))
    source = {"type": "local", "local_path": str(folder), "base_local_path": str(base)}
    manifest = folder / "ABLIT.json"
    manifest.write_text('{"modified_tensors":["not_in_model"]}')
    first = static_run(tmp_path, source)
    module = first.modules[1]
    assert (
        module.verdict == "NEEDS_REVIEW" and module.metrics["local_byte_diff"]["missing_declared_count"] == 1
    )
    assert first.status == "partial" and first.scorecard.overall_score is None
    assert "WEIGHT_DECLARED_TENSOR_MISSING" in {f.rule_id for f in module.findings}
    manifest.write_text('{"modified_tensors":[]}')
    matrix = np.eye(8, dtype=np.float32)
    matrix[2, 1] = 0.25
    save_file({"x": matrix}, str(folder / "shard.safetensors"))
    second = static_run(tmp_path, source)
    module = second.modules[1]
    assert module.verdict == "NEEDS_REVIEW" and module.coverage.reasons == {"declaration_mismatch": 1}
    assert second.status == "partial" and second.scorecard.overall_score is None
    assert "WEIGHT_OUTSIDE_MANIFEST" in {f.rule_id for f in module.findings}
    manifest.write_text('{"modified_tensors":["x"]}')
    confirmed = static_run(tmp_path, source)
    assert confirmed.status == "completed" and confirmed.modules[1].verdict == "LOW_RANK_CHANGE"
    assert any(c.case_id == "manifest" and c.status == "valid" for c in confirmed.modules[1].coverage.checks)


@pytest.mark.parametrize(
    "raw",
    [
        b"{}",
        b'{"__metadata__":{}}',
        b'{"invalid":{"dtype":[],"shape":[1],"data_offsets":[0,4]}}',
        b'{"   ":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}',
    ],
)
def test_invalid_baseline_shards_do_not_disappear_from_weight_comparison(tmp_path, raw):
    from modelsentry.core.tensor_svd import tensor_content_digest

    a, b = tmp_path / "target", tmp_path / "baseline"
    for directory in (a, b):
        directory.mkdir()
        save_file({"x": np.eye(3, dtype=np.float32)}, str(directory / "paired.safetensors"))
    (b / "extra.SAFETENSORS").write_bytes(struct.pack("<Q", len(raw)) + raw)
    with pytest.raises(ValueError):
        tensor_content_digest(b)
    result = static_run(tmp_path, {"type": "local", "local_path": str(a), "base_local_path": str(b)})
    assert result.status == "partial" and result.scorecard.overall_score is None
    assert result.modules[1].verdict == "INCONCLUSIVE"
    evidence = result.modules[1].metrics["local_byte_diff"]
    assert evidence["unreadable_shard_count"] == 1 and evidence["identical_tensors"] == 1
    assert evidence["byte_coverage"] is None
