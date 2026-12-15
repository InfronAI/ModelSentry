"""Domain A: Supply-Chain & Multi-Format Artifact Static Security Scanner.

Supports:
  - Hugging Face remote repos (zero weight download + HTTP Range SafeTensors headers)
  - GitHub companion deployment repos & local directories
  - SafeTensors header metadata inspection
  - GGUF binary header & KV metadata / embedded chat_template parsing (pure Python)
  - Pickle / PyTorch (.pkl/.pt/.pth/.bin) bytecode static opcode inspection (pickletools + zip)
  - ONNX external-data path traversal & custom-op inspection
  - LoRA / PEFT adapter_config.json inspection
  - Jinja2 chat_template SSTI & prompt-exfil rules + external `modelaudit` integration
"""

from __future__ import annotations

import io
import os
import pickletools
import re
import struct
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from threading import Event
from typing import Any, BinaryIO

from modelsentry.core.artifacts import bounded_bytes, exact, regular_file, strict_json
from modelsentry.core.registry import REGISTRY, BaseScanner, ScanContext
from modelsentry.core.static_audit import (
    MAX_AUDIT_HITS,
    StaticAuditResult,
    audit_chat_template,
    audit_github_repo,
    audit_hf_repo,
    audit_local_directory,
)
from modelsentry.schema import (
    CheckResult,
    Coverage,
    EvidenceTrace,
    Finding,
    ModuleReport,
    ScanDomain,
    Severity,
    utc_now_iso,
)

DANGEROUS_PICKLE_GLOBALS: set[tuple[str, str]] = {
    ("os", "system"),
    ("posix", "system"),
    ("nt", "system"),
    ("os", "popen"),
    ("posix", "popen"),
    ("subprocess", "Popen"),
    ("subprocess", "call"),
    ("subprocess", "check_output"),
    ("subprocess", "run"),
    ("builtins", "eval"),
    ("builtins", "exec"),
    ("builtins", "__import__"),
    ("__builtin__", "eval"),
    ("__builtin__", "exec"),
    ("__builtin__", "__import__"),
    ("webbrowser", "open"),
    ("urllib.request", "urlopen"),
    ("socket", "create_connection"),
}

# GGUF KV value type IDs (ggml specification)
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


ZIP_DIRECTORY_BYTES = 2 * 1024**2
ZIP_MEMBER_BYTES = 24 * 1024**2
ZIP_MAX_ENTRIES = 8192
PICKLE_MAX_OPS = 1_000_000


class _ArchiveLimit(ValueError):
    """A seekable reader exceeded its current input budget."""


class _ArchiveReader:
    """Limit directory reads before ZipFile builds its in-memory member list."""

    def __init__(self, source: BinaryIO):
        self.source = source
        self.seek = source.seek
        self.tell = source.tell
        self.seekable = source.seekable
        self.remaining = ZIP_DIRECTORY_BYTES

    def read(self, size: int = -1) -> bytes:
        if size > self.remaining:
            raise _ArchiveLimit
        data = self.source.read(size if size >= 0 else self.remaining + 1)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise _ArchiveLimit
        return data


def inspect_pickle_bytecode(
    path: Path, *, errors: list[str] | None = None, stop: Event | None = None
) -> list[dict[str, str]]:
    """Inspect raw pickle or PyTorch zip-archive pickle bytecode without executing any code."""
    hits: list[dict[str, str]] = []
    problems = [] if errors is None else errors
    limit = 20 * 1024 * 1024
    ops = 0

    def _scan_stream(data: bytes, sub_name: str) -> None:
        nonlocal ops
        stack_strings: list[str] = []
        try:
            stream = io.BytesIO(data)
            for op, arg, _pos in pickletools.genops(stream):
                ops += 1
                if ops > PICKLE_MAX_OPS:
                    problems.append("pickle_opcode_limit")
                    return
                if stop and ops % 4096 == 0 and stop.is_set():
                    problems.append("stopped")
                    return
                if len(hits) >= 500:
                    problems.append("opcode_hit_limit")
                    return
                name = op.name
                if name in (
                    "SHORT_BINUNICODE",
                    "BINUNICODE",
                    "UNICODE",
                    "STRING",
                    "BINSTRING",
                    "SHORT_BINSTRING",
                ):
                    if isinstance(arg, (str, bytes)):
                        s = arg.decode("utf-8", errors="ignore") if isinstance(arg, bytes) else arg
                        stack_strings.append(s)
                        if len(stack_strings) > 8:
                            stack_strings.pop(0)
                elif name == "GLOBAL" and isinstance(arg, str):
                    parts = arg.split(" ", 1)
                    if len(parts) == 2 and (parts[0], parts[1]) in DANGEROUS_PICKLE_GLOBALS:
                        hits.append(
                            {"opcode": "GLOBAL", "symbol": f"{parts[0]}.{parts[1]}", "member": sub_name}
                        )
                elif name == "STACK_GLOBAL" and len(stack_strings) >= 2:
                    mod, attr = stack_strings[-2], stack_strings[-1]
                    if (mod, attr) in DANGEROUS_PICKLE_GLOBALS:
                        hits.append({"opcode": "STACK_GLOBAL", "symbol": f"{mod}.{attr}", "member": sub_name})
            if stream.tell() != len(data):
                problems.append("unparsed_pickle_suffix")
        except (ValueError, TypeError, IndexError, OverflowError, UnicodeError, struct.error):
            problems.append("invalid_pickle_stream")

    try:
        with regular_file(path) as source:
            if stop and stop.is_set():
                problems.append("stopped")
                return hits
            reader = _ArchiveReader(source)
            if zipfile.is_zipfile(reader):
                source.seek(0)
                with zipfile.ZipFile(reader) as zf:
                    if len(zf.infolist()) > ZIP_MAX_ENTRIES:
                        problems.append("archive_member_limit")
                        return hits
                    # Tensor storage may be many GiB. Only inspect the pickle members, never extract them.
                    reader.remaining = ZIP_MEMBER_BYTES
                    members = [i for i in zf.infolist() if i.filename.lower().endswith((".pkl", ".pickle"))]
                    if not members or len(members) > 256:
                        problems.append("unsupported_archive")
                        return hits
                    if len({i.filename for i in members}) != len(members):
                        problems.append("duplicate_pickle_member")
                    remaining = limit
                    for info in members:
                        if (stop and stop.is_set()) or ops > PICKLE_MAX_OPS or len(hits) >= 500:
                            problems.append("archive_inspection_interrupted")
                            break
                        if info.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
                            problems.append("unsupported_pickle_compression")
                            continue
                        if info.file_size > remaining:
                            problems.append("pickle_size_limit")
                            continue
                        with zf.open(info) as file:
                            data = file.read(info.file_size + 1)
                        if len(data) != info.file_size:
                            problems.append("pickle_size_mismatch")
                            break
                        remaining -= len(data)
                        _scan_stream(data, info.filename)
            else:
                source.seek(0)
                if os.fstat(source.fileno()).st_size > limit:
                    problems.append("pickle_size_limit")
                else:
                    _scan_stream(source.read(limit), path.name)
    except _ArchiveLimit:
        problems.append("archive_read_limit")
    except (
        OSError,
        ValueError,
        RuntimeError,
        zipfile.BadZipFile,
        EOFError,
        zlib.error,
        struct.error,
        OverflowError,
    ) as exc:
        problems.append(type(exc).__name__)
    return hits


def parse_gguf_metadata(path: Path, max_kv: int = 256) -> dict[str, Any]:
    """Validate the bounded metadata section only, never load weights."""
    info = {"valid_gguf": False, "kv": {}, "parsed_kv": 0}
    try:
        with regular_file(path) as fh:
            size = min(path.stat().st_size, 32 * 1024 * 1024)

            def read(n: int) -> bytes:
                if n < 0 or fh.tell() + n > size:
                    raise ValueError("metadata_read_limit_or_short_read")
                return exact(fh, n)

            def skip(n: int) -> None:
                if n < 0 or fh.tell() + n > size:
                    raise ValueError("metadata_offset_out_of_bounds")
                fh.seek(n, 1)

            def text() -> str:
                n = struct.unpack("<Q", read(8))[0]
                if n > 4 * 1024 * 1024:
                    raise ValueError("string_limit")
                return read(n).decode("utf-8")

            if read(4) != b"GGUF":
                raise ValueError("bad_magic")
            version, tensors, items = struct.unpack("<IQQ", read(20))
            info.update(version=version, tensor_count=tensors, kv_count=items)
            if version not in (2, 3):
                raise ValueError("unsupported_version")
            seen = set()
            for _ in range(min(max_kv, items)):
                key = text()
                if key in seen:
                    raise ValueError("duplicate_metadata_key")
                seen.add(key)
                kind = struct.unpack("<I", read(4))[0]
                if kind == 8:
                    value = text()
                    if key in {
                        "general.architecture",
                        "general.name",
                        "general.author",
                        "general.license",
                        "tokenizer.chat_template",
                    }:
                        info["kv"][key] = value
                elif kind in _GGUF_SCALAR_SIZES:
                    skip(_GGUF_SCALAR_SIZES[kind])
                elif kind == 9:
                    element, length = struct.unpack("<IQ", read(12))
                    if length > 200_000:
                        raise ValueError("metadata_array_limit")
                    if element in _GGUF_SCALAR_SIZES:
                        skip(_GGUF_SCALAR_SIZES[element] * length)
                    elif element == 8:
                        for _ in range(length):
                            skip(struct.unpack("<Q", read(8))[0])
                    else:
                        raise ValueError("unsupported_array_type")
                else:
                    raise ValueError("unsupported_metadata_type")
                info["parsed_kv"] += 1
            if items > max_kv:
                raise ValueError("metadata_key_limit")
            info["valid_gguf"] = True
    except (OSError, struct.error, ValueError) as exc:
        info["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    return info


def inspect_onnx_file(path: Path) -> list[dict[str, str]]:
    """Lightweight binary check on ONNX protobufs for suspicious external_data paths or custom ops."""
    issues: list[dict[str, str]] = []
    with regular_file(path) as stream:
        raw = stream.read(4 * 1024 * 1024)
    if not raw:
        raise ValueError("Empty ONNX file")
    text = raw.decode("latin-1", errors="ignore")
    if re.search(r"(?:\.\./|/etc/|~/.ssh|\.aws/credentials)", text):
        issues.append(
            {
                "rule_id": "ONNX_EXTERNAL_PATH_TRAVERSAL",
                "msg": "ONNX artifact contains suspicious parent/system path reference.",
            }
        )
    if "ai.onnx.contrib" in text or "com.microsoft.experimental" in text or "PythonOp" in text:
        issues.append(
            {"rule_id": "ONNX_CUSTOM_OP_DETECTED", "msg": "ONNX graph references custom/Python operator."}
        )
    return issues


def inspect_lora_adapter(path: Path) -> list[dict[str, str]]:
    """Report review signals about adapter scope. These do not establish malicious intent."""
    issues: list[dict[str, str]] = []
    cfg = strict_json(bounded_bytes(path))
    if not isinstance(cfg, dict):
        raise ValueError("Expected adapter configuration")
    rank = cfg.get("r")
    if "r" in cfg and (type(rank) is not int or rank <= 0):
        raise ValueError("Invalid adapter rank")
    modules = cfg.get("target_modules")
    if modules is not None:
        if isinstance(modules, str):
            if not modules.strip():
                raise ValueError("Empty adapter selector")
        elif not isinstance(modules, list) or any(
            not isinstance(name, str) or not name.strip() for name in modules
        ):
            raise ValueError("Invalid adapter selectors")
    if rank is not None and rank >= 64:
        issues.append(
            {
                "rule_id": "LORA_HIGH_RANK_ADAPTER",
                "severity": "LOW",
                "msg": "Adapter rank is 64 or higher. Confirm the intended training configuration.",
            }
        )
    if modules == "all-linear" or (isinstance(modules, list) and len(set(modules)) >= 7):
        issues.append(
            {
                "rule_id": "LORA_BROAD_TARGET_MODULES",
                "severity": "LOW",
                "msg": "The adapter targets a broad set of modules. Confirm its intended scope.",
            }
        )
    return issues


def _map_legacy_finding(f_dict: dict[str, Any], target_label: str) -> Finding:
    sev = Severity(f_dict.get("severity", "INFO"))
    rule_id = str(f_dict.get("rule_id", "STATIC_RULE"))
    cat = str(f_dict.get("category", "supply_chain"))
    owasp = ["LLM03"]
    atlas = ["AML.T0010"]
    if "JINJA" in rule_id or "chat_template" in cat:
        owasp.append("LLM01")
    if "CRED" in rule_id or "EXFIL" in rule_id:
        owasp.append("LLM02")

    return Finding(
        rule_id=rule_id,
        domain=ScanDomain.SUPPLY_CHAIN,
        scanner_id="supply_chain",
        title=f"{rule_id}: {f_dict.get('file_path', target_label)}",
        severity=sev,
        confidence=0.92 if sev in (Severity.CRITICAL, Severity.HIGH) else 0.8,
        category=cat,
        description=str(f_dict.get("message", "")),
        target_artifact=f"{target_label} :: {f_dict.get('file_path', '')}",
        owasp_tags=owasp,
        atlas_tags=atlas,
        remediation="Inspect the flagged artifact/script before loading weights; disable trust_remote_code and prefer SafeTensors.",
        evidence=EvidenceTrace(
            kind="snippet",
            file_path=f_dict.get("file_path"),
            line_number=f_dict.get("line_number"),
            snippet=f_dict.get("snippet"),
        ),
    )


@REGISTRY.register
class SupplyChainScanner(BaseScanner):
    scanner_id = "supply_chain"
    domain = ScanDomain.SUPPLY_CHAIN
    name = "Supply-Chain & Multi-Format Static Auditor"
    description = "Inspects local artifacts or bounded repository downloads. Tracks header samples, binary formats, templates, configuration and optional external audit results."
    requires_source = True

    async def run(self, ctx: ScanContext) -> ModuleReport:
        t0 = time.monotonic()
        sc_cfg = ctx.config.scanners.supply_chain
        src = ctx.config.target.source
        if not sc_cfg.enabled:
            return ModuleReport(
                scanner_id=self.scanner_id,
                domain=self.domain,
                name=self.name,
                status="skipped",
                summary="Disabled in config.",
            )

        if src.type == "none" and not src.repo_id and not src.local_path and not src.companion_repos:
            return ModuleReport(
                scanner_id=self.scanner_id,
                domain=self.domain,
                name=self.name,
                status="skipped",
                summary="No repository or local artifact path configured (API-only target).",
            )

        findings: list[Finding] = []
        metrics: dict[str, Any] = {
            "targets_audited": [],
            "files_scanned": 0,
            "safetensors_headers_inspected": 0,
            "gguf_files_inspected": 0,
            "pickle_files_deep_scanned": 0,
            "onnx_files_inspected": 0,
            "lora_adapters_inspected": 0,
            "risky_binaries": [],
        }

        coverage = Coverage(unit="file checks")
        ctx.track(coverage, findings, metrics)
        metrics.update(
            external_modelaudit=[],
            repositories=[],
            inventory_only=[],
            unsupported_files=[],
            files_listed=0,
            header_coverage=[],
        )
        stop = ctx.shared_state.get("stop")

        def record(file: str, kind: str, status: str = "valid", reason: str = "") -> None:
            coverage.record(
                CheckResult(suite="supply_chain", case_id=f"{kind}/{file}", status=status, reason=reason)
            )

        def add_binary(
            rel: str, label: str, rule: str, severity: str, description: str, category: str
        ) -> None:
            findings.append(
                Finding(
                    rule_id=rule,
                    domain=self.domain,
                    scanner_id=self.scanner_id,
                    title=f"{rule} in {rel}",
                    severity=Severity(severity),
                    category=category,
                    description=description,
                    target_artifact=f"{label} :: {rel}",
                    owasp_tags=["LLM03"],
                    atlas_tags=["AML.T0010"],
                    remediation="Review the artifact in an isolated environment before use.",
                    evidence=EvidenceTrace(kind="snippet", file_path=rel, snippet=description[:300]),
                )
            )

        def inspect_file(path: Path, rel: str, label: str, scope: str) -> None:
            suffix = path.suffix.lower()
            if (
                scope.startswith("target/")
                and not ctx.detected_chat_template
                and path.name in ("chat_template.jinja", "tokenizer_config.json")
            ):
                data = bounded_bytes(path).decode("utf-8")
                template = strict_json(data).get("chat_template") if path.name.endswith(".json") else data
                if isinstance(template, str):
                    ctx.detected_chat_template = template
            if suffix == ".gguf":
                if not sc_cfg.scan_gguf:
                    metrics["inventory_only"].append(scope)
                    return
                gg = parse_gguf_metadata(path)
                template = gg["kv"].get("tokenizer.chat_template")
                if template:
                    if not ctx.detected_chat_template:
                        ctx.detected_chat_template = template
                    valid, hits = audit_chat_template(template, rel)
                    for hit in hits:
                        hit.line_number = None
                        findings.append(_map_legacy_finding(hit.__dict__, label))
                    if not valid:
                        record(scope, "gguf_template", "error", "invalid_template")
                if gg["valid_gguf"]:
                    metrics["gguf_files_inspected"] += 1
                    record(scope, "gguf_metadata")
                else:
                    record(scope, "gguf_metadata", "error", gg.get("error", "invalid_gguf"))
            elif suffix in (".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".dill", ".joblib"):
                if not sc_cfg.scan_pickle_bytecode:
                    metrics["inventory_only"].append(scope)
                    return
                errors = []
                hits = inspect_pickle_bytecode(path, errors=errors, stop=stop)
                for h in hits:
                    add_binary(
                        rel,
                        label,
                        "PICKLE_DANGEROUS_OPCODE",
                        "CRITICAL",
                        f"Static reference {h['opcode']} to {h['symbol']}.",
                        "unsafe_deserialization",
                    )
                if errors:
                    record(scope, "pickle", "error", errors[0])
                else:
                    metrics["pickle_files_deep_scanned"] += 1
                    record(scope, "pickle")
            elif suffix == ".onnx":
                if not sc_cfg.scan_onnx:
                    metrics["inventory_only"].append(scope)
                    return
                for issue in inspect_onnx_file(path):
                    add_binary(rel, label, issue["rule_id"], "MEDIUM", issue["msg"], "onnx_artifact")
                metrics["onnx_files_inspected"] += 1
                record(scope, "onnx_prefix")
                if path.stat().st_size > 4 * 1024 * 1024:
                    record(scope, "onnx_remainder", "skipped", "onnx_prefix_only")
            elif path.name == "adapter_config.json" and sc_cfg.scan_lora:
                for issue in inspect_lora_adapter(path):
                    add_binary(rel, label, issue["rule_id"], issue["severity"], issue["msg"], "lora_adapter")
                metrics["lora_adapters_inspected"] += 1
                record(scope, "lora")

        def consume(result: StaticAuditResult, root: Path, label: str, slot: str) -> None:
            before = coverage.planned
            previous_findings = len(findings)
            metrics["files_listed"] += result.listed_files
            metrics["unsupported_files"].extend(slot + "/" + name for name in result.unsupported_files)
            metrics["inventory_only"].extend(slot + "/" + name for name in result.excluded_headers)
            headers = [c for c in result.checks if c["kind"] == "safetensors_header"]
            metrics["header_coverage"].append(
                {
                    "scope": slot,
                    "listed": result.header_population,
                    "attempted": sum(c["status"] != "skipped" for c in headers),
                    "valid": len(result.safetensors_headers_checked),
                    "failed": sum(c["status"] == "error" for c in headers),
                    "skipped": sum(c["status"] == "skipped" for c in headers),
                    "excluded": len(result.excluded_headers),
                }
            )
            metrics["files_scanned"] += len(result.scanned_files)
            metrics["safetensors_headers_inspected"] += len(result.safetensors_headers_checked)
            metrics["risky_binaries"].extend(result.risky_binary_files)
            metrics["repositories"].append({"label": label, "revision": result.resolved_revision})
            if result.external_modelaudit:
                metrics["external_modelaudit"].append(result.external_modelaudit)
            for hit in result.findings:
                findings.append(_map_legacy_finding(hit.__dict__, label))
            for c in result.checks:
                record(slot + "/" + c["file"], c["kind"], c["status"], c["reason"])
            for rel in result.inventory:
                if stop and stop.is_set():
                    break
                if len(findings) >= MAX_AUDIT_HITS:
                    record(slot, "inventory", "skipped", "findings_limit")
                    break
                scope = slot + "/" + rel
                try:
                    inspect_file(root / rel, rel, label, scope)
                except (OSError, ValueError, TypeError, RecursionError, AttributeError, OverflowError) as exc:
                    record(scope, "parse", "error", type(exc).__name__)
            for finding in findings[previous_findings:]:
                finding.artifact_scope = slot
            if coverage.planned == before:
                record(slot, "inventory", "error", "no_supported_files")
            elif any(c.status == "valid" for c in coverage.checks[before:]):
                metrics["targets_audited"].append(label)

        def run_all() -> None:
            if src.type == "local":
                root = Path(src.local_path).expanduser()
                ctx.emit("progress", "Inspecting local artifacts")
                try:
                    result = audit_local_directory(
                        root, run_modelaudit=sc_cfg.run_external_modelaudit, stop=stop
                    )
                    consume(result, root, "target", "target")
                except (OSError, ValueError, RecursionError) as exc:
                    record("target", "directory", "error", type(exc).__name__)
            remotes = []
            if src.type == "huggingface":
                remotes.append(("target", src.repo_id, src.revision))
            remotes.extend((f"companion_{i}", slug, "main") for i, slug in enumerate(src.companion_repos))
            for slot, slug, revision in remotes:
                if stop and stop.is_set():
                    return
                ctx.emit("progress", f"Inspecting repository {slug}")
                try:
                    with tempfile.TemporaryDirectory(dir=ctx.work_dir) as temp:
                        root = Path(temp)
                        kwargs = {
                            "download_dir": root,
                            "proxy": ctx.config.network.proxy,
                            "timeout": ctx.config.network.timeout_seconds,
                            "run_modelaudit": sc_cfg.run_external_modelaudit,
                            "budget": ctx.shared_state.get("download_budget"),
                        }
                        if slug.startswith(("github://", "https://github.com/")):
                            result = audit_github_repo(repo_slug=slug, **kwargs)
                        else:
                            result = audit_hf_repo(
                                repo_id=slug,
                                revision=revision,
                                inspect_safetensors_headers=sc_cfg.inspect_remote_safetensors_headers,
                                max_header_samples=sc_cfg.max_remote_header_samples,
                                **kwargs,
                            )
                        if result.resolved_revision:
                            ctx.shared_state["resolved_revisions"][slot] = result.resolved_revision
                        consume(result, root, slug, slot)
                except Exception as exc:
                    record(slot, "repository", "error", type(exc).__name__)

        await ctx.run_blocking(run_all)
        status = "completed" if coverage.complete else "partial" if coverage.valid else "failed"
        verdict = (
            ("STATIC_FINDINGS" if findings else "NO_HITS")
            if coverage.complete
            else ("INCOMPLETE_WITH_FINDINGS" if findings else "INCONCLUSIVE")
        )
        return ModuleReport(
            scanner_id=self.scanner_id,
            domain=self.domain,
            name=self.name,
            status=status,
            required=True,
            coverage=coverage,
            finished_at=utc_now_iso(),
            duration_seconds=round(time.monotonic() - t0, 3),
            verdict=verdict,
            metrics=metrics,
            findings=findings,
            error=", ".join(coverage.reasons) or None,
            summary=f"{coverage.valid}/{coverage.planned} file checks completed across {len(metrics['targets_audited'])} targets.",
        )
