"""Prepare restricted evaluator inputs and commit to labels before prediction."""

from __future__ import annotations

import os
import secrets
import shutil
from pathlib import Path

from modelsentry.core.artifacts import bounded_bytes, relative_artifact
from modelsentry.core.files import atomic_write
from modelsentry.core.lora import MAX_ADAPTER_BYTES, anonymize_adapter
from modelsentry.evaluation.methods import Scalar, method_digest
from modelsentry.evaluation.scan import Projection, project_scan
from modelsentry.evaluation.schema import (
    MAX_JSON,
    MAX_RESPONSE,
    MAX_TOTAL,
    Adapter,
    Assignment,
    Case,
    Key,
    Manifest,
    Policy,
    Published,
    Refusal,
    Sample,
    Signal,
    Truth,
    digest,
    encode,
    parse,
)


def _source_file(root: Path, name: str) -> Path:
    current = root
    for piece in relative_artifact(name).split("/"):
        current = current / piece
        if current.is_symlink():
            raise ValueError("No links permitted in study sources")
    if not current.is_file() or not current.resolve().is_relative_to(root):
        raise ValueError("Missing study artifact or invalid file type")
    return current


def _project(root: Path, case: Case, policy: Policy, remaining: int) -> tuple[Projection, str, int]:
    if isinstance(policy, Refusal):
        data = case.response.encode("utf-8")
        if len(data) > MAX_RESPONSE:
            raise ValueError("Response bytes exceed the input limit")
        return Projection(data), digest(data), len(data)
    if isinstance(policy, Published):
        data = encode(Scalar(value=case.value))
        return Projection(data), digest(data), len(data)
    path = _source_file(root, case.artifact)
    limit = MAX_ADAPTER_BYTES if isinstance(policy, Adapter) else MAX_JSON
    raw = bounded_bytes(path, min(limit, remaining))
    if digest(raw) != case.sha256:
        raise ValueError("A study artifact does not match its pinned SHA-256")
    if isinstance(policy, Adapter):
        try:
            data = anonymize_adapter(raw)
        except (ValueError, RecursionError, OverflowError):
            # Do not copy unparsed headers or any file metadata into the blind bundle.
            data = b""
        return Projection(data), case.sha256, len(raw)
    return project_scan(raw, policy), case.sha256, len(raw)


def _write_new(file: Path, data: bytes) -> None:
    with file.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(data)


def prepare(
    manifest: Path, out: Path, *, exclude_keys: list[Path] | None = None, artifacts: Path | None = None
) -> dict:
    """Create a label-free input directory and a separately retained salted key."""
    source = bounded_bytes(manifest, MAX_JSON)
    study = parse(Manifest, source)
    if artifacts is not None and (artifacts.is_symlink() or not artifacts.is_dir()):
        raise ValueError("Expected a regular directory for artifacts")
    root = (artifacts or manifest.parent).resolve()
    excluded_ids, excluded_groups, excluded_hashes = set(), set(), set()
    for previous in exclude_keys or []:
        key = parse(Key, bounded_bytes(previous, MAX_JSON))
        for record in key.assignments:
            excluded_ids.add(record.truth.id)
            excluded_groups.add(record.truth.group)
            excluded_hashes.add(record.source_sha256)
            if record.scan_identity_sha256:
                excluded_hashes.add(record.scan_identity_sha256)
            if isinstance(key.policy, Adapter) and record.sample.size:
                excluded_hashes.add(record.sample.sha256)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        blind = out / "blind"
        objects = blind / "inputs"
        objects.mkdir(parents=True, mode=0o700)
        total = 0
        assignments = []
        # Write in a shuffled order too, so file creation order does not encode the manifest.
        rows = sorted((secrets.token_hex(16), i) for i in range(len(study.cases)))
        artifact_digests = set()
        for token, i in rows:
            case = study.cases[i]
            projection, sha, size = _project(root, case, study.policy, MAX_TOTAL - total)
            payload = projection.data
            if isinstance(study.policy, Signal) and projection.scope:
                study.policy.scope_sha256 = projection.scope
            if case.id in excluded_ids or case.group in excluded_groups or sha in excluded_hashes:
                raise ValueError("Evaluation overlaps a prior study by ID, group or input")
            if isinstance(study.policy, (Adapter, Signal)):
                reference = (
                    digest(payload)
                    if isinstance(study.policy, Adapter) and payload
                    else projection.identity or sha
                )
                if reference in excluded_hashes:
                    raise ValueError("Normalized input repeats a prior study")
                if reference in artifact_digests:
                    raise ValueError("Duplicate study artifact")
                artifact_digests.add(reference)
            total += max(size, len(payload))
            if total > MAX_TOTAL:
                raise ValueError("Total study byte limit exceeded")
            sample = Sample(token=token, sha256=digest(payload), size=len(payload))
            truth = Truth(**case.model_dump(include=set(Truth.model_fields)))
            assignments.append(
                Assignment(
                    sample=sample, truth=truth, source_sha256=sha, scan_identity_sha256=projection.identity
                )
            )
            _write_new(objects / token, payload)
            del payload, projection
        key = Key(
            schema_version="key-1",
            study=study.study,
            manifest_sha256=digest(source),
            policy=study.policy,
            method_sha256=method_digest(study.policy),
            salt=secrets.token_hex(32),
            assignments=assignments,
        )
        public = key.blind()
        data = encode(public)
        receipt = {
            "bundle_sha256": digest(data),
            "commitment": public.commitment,
            "method_sha256": key.method_sha256,
            "samples": len(rows),
        }
        atomic_write(out / "private.json", encode(key), replace=False)
        atomic_write(blind / "manifest.json", data, replace=False)
        atomic_write(out / "receipt.json", encode(receipt), replace=False)
        return receipt
    except BaseException:
        # Only the directory created by this call can reach this handler.
        shutil.rmtree(out, ignore_errors=True)
        raise
