"""Layer 2a: Zero-download Hugging Face LFS SHA-256 shard diff + ABLIT.json cross-check."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from modelsentry.core.artifacts import MAX_FILES, MAX_HEADER, relative_artifact
from modelsentry.core.remote import (
    DownloadBudget,
    fetch_json,
    hf_file,
    list_hf_repo_tree,
    resolve_hf_revision,
)
from modelsentry.network import create_http_client


@dataclass
class ShardDiffEntry:
    path: str
    status: str  # identical, modified, added, removed
    target_sha256: str | None = None
    base_sha256: str | None = None
    digest_source: str = "unknown"
    target_size: int | None = None
    base_size: int | None = None


@dataclass
class HFLFSDiffResult:
    target_repo: str
    base_repo: str
    target_revision: str | None = None
    base_revision: str | None = None
    unknown_shards: list[str] = field(default_factory=list)
    git_object_matches: list[str] = field(default_factory=list)
    evidence_errors: list[str] = field(default_factory=list)
    total_target_shards: int = 0
    total_base_shards: int = 0
    identical_shards: list[str] = field(default_factory=list)
    modified_shards: list[ShardDiffEntry] = field(default_factory=list)
    added_shards: list[ShardDiffEntry] = field(default_factory=list)
    removed_shards: list[ShardDiffEntry] = field(default_factory=list)
    non_shard_diffs: list[ShardDiffEntry] = field(default_factory=list)
    ablit_manifest_found: bool = False
    ablit_manifest_summary: dict[str, Any] = field(default_factory=dict)
    index_weight_map_diff: dict[str, Any] = field(default_factory=dict)
    verdict: str = "UNKNOWN"
    anomalies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_masked_hash(val: str | None) -> bool:
    return not isinstance(val, str) or not re.fullmatch(r"[A-Fa-f0-9]{64}", val)


def _extract_file_map(tree: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for entry in tree:
        if entry.get("type") != "file":
            continue
        lfs = entry.get("lfs")
        if not isinstance(lfs, dict):
            lfs = {}
        lfs_oid = lfs.get("oid")
        git_oid = entry.get("oid")
        size = lfs.get("size", entry.get("size"))
        valid_size = type(size) is int and size > 0
        if "size" in entry and (type(entry["size"]) is not int or entry["size"] != size):
            valid_size = False
        result[entry["path"]] = {
            "lfs_sha256": None if not valid_size or _is_masked_hash(lfs_oid) else lfs_oid.lower(),
            "git_oid": git_oid,
            "size": size if valid_size else None,
            "is_lfs": bool(lfs),
        }
    return result


def _extract_declared_layers_or_shards(ablit_data: dict[str, Any]) -> dict[str, Any]:
    """Trust only explicit, well-formed declarations. Never republish free-form manifest text."""
    refs: set[str] = set()
    for field_name in ("modified_shards", "shards"):
        values = ablit_data.get(field_name, [])
        if not isinstance(values, list) or len(values) > MAX_FILES:
            raise ValueError("Invalid shard declaration")
        for value in values:
            if not relative_artifact(value).lower().endswith(".safetensors"):
                raise ValueError("Invalid declared shard")
            refs.add(value)
    tensors = ablit_data.get("modified_tensors", [])
    if (
        not isinstance(tensors, list)
        or len(tensors) > 250_000
        or any(not isinstance(name, str) or not name.strip() or len(name) > 2048 for name in tensors)
    ):
        raise ValueError("Invalid tensor declaration")
    return {"declared_shard_refs": sorted(refs), "declared_tensor_count": len(set(tensors))}


def _weight_map(data: Any, files: dict[str, dict[str, Any]]) -> dict[str, str]:
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weights, dict) or not weights or len(weights) > 250_000:
        raise ValueError("Invalid tensor map")
    for name, path in weights.items():
        if (
            not name.strip()
            or len(name) > 2048
            or not relative_artifact(path).lower().endswith(".safetensors")
            or path not in files
        ):
            raise ValueError("Unresolvable tensor map")
    return weights


def compare_hf_repos_lfs(
    target_repo: str,
    base_repo: str,
    ablit_manifest_file: str = "ABLIT.json",
    proxy: str | None = "auto",
    timeout: float = 30.0,
    *,
    revision: str = "main",
    base_revision: str = "main",
    budget: DownloadBudget | None = None,
) -> HFLFSDiffResult:
    """Only compare published digests of the same type. Remote metadata does not verify model safety."""
    budget = budget or DownloadBudget()
    result = HFLFSDiffResult(target_repo, base_repo)
    with create_http_client(proxy=proxy, timeout=timeout, include_hf_auth=False) as client:
        target_sha = resolve_hf_revision(client, target_repo, revision, budget)
        base_sha = resolve_hf_revision(client, base_repo, base_revision, budget)
        result.target_revision, result.base_revision = target_sha, base_sha
        target = _extract_file_map(list_hf_repo_tree(client, target_repo, target_sha, budget=budget))
        base = _extract_file_map(list_hf_repo_tree(client, base_repo, base_sha, budget=budget))
        for path in sorted(set(target) | set(base)):
            t, b = target.get(path, {}), base.get(path, {})
            t_digest, b_digest = t.get("lfs_sha256"), b.get("lfs_sha256")
            git_t, git_b = t.get("git_oid"), b.get("git_oid")
            source = "unknown"
            if not t or not b:
                state = "added" if t else "removed"
            elif t_digest and b_digest:
                source = "lfs_sha256"
                state = "identical" if t_digest.lower() == b_digest.lower() else "modified"
                if state == "identical" and t.get("size") != b.get("size"):
                    state = "unknown"
            elif (
                isinstance(git_t, str)
                and isinstance(git_b, str)
                and len(git_t) == len(git_b)
                and all(re.fullmatch(r"[a-fA-F0-9]{40}(?:[a-fA-F0-9]{24})?", v) for v in (git_t, git_b))
            ):
                source = "git_oid"
                state = "git_match" if git_t.lower() == git_b.lower() else "unknown"
            else:
                state = "unknown"
            entry = ShardDiffEntry(
                path=path,
                status=state,
                target_sha256=t_digest,
                base_sha256=b_digest,
                digest_source=source,
                target_size=t.get("size"),
                base_size=b.get("size"),
            )
            if not path.lower().endswith(".safetensors"):
                if state not in ("identical", "git_match"):
                    result.non_shard_diffs.append(entry)
                continue
            result.total_target_shards += int(bool(t))
            result.total_base_shards += int(bool(b))
            if state == "identical":
                result.identical_shards.append(path)
            elif state == "modified":
                result.modified_shards.append(entry)
            elif state == "added":
                result.added_shards.append(entry)
            elif state == "removed":
                result.removed_shards.append(entry)
            elif state == "git_match":
                result.git_object_matches.append(path)
            else:
                result.unknown_shards.append(path)

        if ablit_manifest_file in target:
            result.ablit_manifest_found = True
            try:
                manifest = fetch_json(client, hf_file(target_repo, target_sha, ablit_manifest_file), budget)
                if not isinstance(manifest, dict):
                    raise ValueError("Invalid manifest")
                result.ablit_manifest_summary = _extract_declared_layers_or_shards(manifest)
            except (httpx.HTTPError, ValueError, TypeError, RecursionError) as exc:
                result.evidence_errors.append("manifest_" + type(exc).__name__)
        index = "model.safetensors.index.json"
        if index in target or index in base:
            try:

                def mapping(repo, commit, files):
                    if index not in files:
                        raise ValueError("Missing index")
                    data = fetch_json(client, hf_file(repo, commit, index), budget, MAX_HEADER)
                    return _weight_map(data, files)

                w_t = mapping(target_repo, target_sha, target)
                w_b = mapping(base_repo, base_sha, base)
                added = set(w_t) - set(w_b)
                removed = set(w_b) - set(w_t)
                moved = {name for name in set(w_t) & set(w_b) if w_t[name] != w_b[name]}
                result.index_weight_map_diff = {
                    "added": len(added),
                    "removed": len(removed),
                    "reassigned": len(moved),
                    "index_identical": w_t == w_b,
                    "samples": sorted(added | removed | moved)[:20],
                }
                if added or removed or moved:
                    result.anomalies.append("Tensor index layout changed.")
            except (httpx.HTTPError, ValueError, TypeError, RecursionError) as exc:
                result.evidence_errors.append("index_" + type(exc).__name__)

    declared = set(result.ablit_manifest_summary.get("declared_shard_refs", []))
    modified = {entry.path for entry in result.modified_shards}
    if declared - set(target):
        result.anomalies.append(f"{len(declared - set(target))} declared shards missing from the target.")
    if declared and modified - declared:
        result.anomalies.append(f"{len(modified - declared)} modified shards outside the declaration.")
    if result.added_shards or result.removed_shards:
        result.anomalies.append(
            f"Shard set changed (+{len(result.added_shards)}, -{len(result.removed_shards)})."
        )
    if result.anomalies:
        result.verdict = "STRUCTURAL_DIFFERENCE"
    elif (
        result.evidence_errors
        or result.unknown_shards
        or result.git_object_matches
        or not result.total_target_shards
    ):
        result.verdict = "INCONCLUSIVE"
    elif modified:
        result.verdict = "DECLARED_SHARD_CHANGE" if declared and not modified - declared else "NEEDS_REVIEW"
    else:
        result.verdict = "PUBLISHED_DIGEST_MATCH"
    return result
