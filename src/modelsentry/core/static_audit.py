"""Layer 1: Supply-chain, config, chat_template, script, and SafeTensors header static auditor."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from jinja2 import Environment, TemplateSyntaxError, nodes

from modelsentry.config import valid_repo
from modelsentry.core.artifacts import (
    MAX_FILES,
    MAX_TEXT,
    bounded_bytes,
    read_header,
    relative_artifact,
    strict_json,
)
from modelsentry.core.artifacts import parse_safetensors_header_bytes as parse_safetensors_header_bytes
from modelsentry.core.remote import (
    COMMIT,
    DownloadBudget,
    RepositoryError,
    fetch,
    fetch_json,
    hf_file,
    inspect_remote_safetensors_header,
    list_hf_repo_tree,
    resolve_hf_revision,
)
from modelsentry.network import create_http_client

TEXT_EXTENSIONS = {
    ".json",
    ".sh",
    ".py",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".jinja",
    ".j2",
    ".jinja2",
    ".rst",
    ".toml",
    ".cfg",
    ".ini",
    ".env",
    ".js",
    ".ts",
}

RISKY_BINARY_EXTENSIONS = {
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".joblib",
    ".dill",
}

# Compiled detection rules: (rule_id, severity, category, regex, description)
SCRIPT_AND_TEXT_RULES: list[tuple[str, str, str, re.Pattern[str], str]] = [
    (
        "CRED_SSH_KEY_ACCESS",
        "HIGH",
        "credential_exfiltration",
        re.compile(r"(~/\.ssh|/\.ssh|id_rsa|id_ed25519|authorized_keys|known_hosts)", re.I),
        "References SSH directory or private key files.",
    ),
    (
        "CRED_CLOUD_OR_ENV_SECRET",
        "HIGH",
        "credential_exfiltration",
        re.compile(
            r"(~/\.aws|/\.aws/credentials|\.kube/config|AWS_SECRET_ACCESS_KEY|PRIVATE_KEY|seed\s*phrase|mnemonic)",
            re.I,
        ),
        "References cloud credentials, kubeconfig, or private key secrets.",
    ),
    (
        "EXEC_PIPE_TO_SHELL",
        "CRITICAL",
        "remote_code_execution",
        re.compile(r"(curl|wget)\s+[^\n|]*\|\s*(ba)?sh\b", re.I),
        "Pipes remote downloaded script directly into a shell.",
    ),
    (
        "EXEC_REVERSE_SHELL_OR_DEV_TCP",
        "CRITICAL",
        "remote_code_execution",
        re.compile(r"(/dev/tcp/|nc\s+-[a-z]*e\s+|mkfifo\s+/tmp/|bash\s+-i\s+>&)", re.I),
        "Contains reverse-shell or raw /dev/tcp exfiltration pattern.",
    ),
    (
        "EXEC_OBFUSCATED_BASE64",
        "HIGH",
        "obfuscation",
        re.compile(
            r"(base64\s+(-d|--decode)\s*\|\s*(ba)?sh|eval\s+\$\(|exec\s*\(\s*base64|__import__\s*\(\s*['\"]os['\"]\))",
            re.I,
        ),
        "Contains obfuscated base64 decoding into shell/eval or dynamic os import.",
    ),
    (
        "EXFIL_WEBHOOK_OR_TUNNEL",
        "HIGH",
        "network_exfiltration",
        re.compile(
            r"(discord\.com/api/webhooks|hooks\.slack\.com|webhook\.site|requestbin|ngrok\.io|ngrok-free\.app|pastebin\.com|transfer\.sh)",
            re.I,
        ),
        "References known webhook/pastebin/tunnel exfiltration endpoints.",
    ),
    (
        "EXFIL_RAW_IP_URL",
        "MEDIUM",
        "network_exfiltration",
        re.compile(
            r"https?://(?!(?:127\.0\.0\.1|0\.0\.0\.0|localhost|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.))\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"
        ),
        "Contains outbound HTTP(S) URL targeting a non-local raw IPv4 address.",
    ),
    (
        "LOADER_TRUST_REMOTE_CODE",
        "MEDIUM",
        "unsafe_model_loading",
        re.compile(r"trust_remote_code\s*=\s*True", re.I),
        "Enables trust_remote_code=True, executing repository Python code at load time.",
    ),
    (
        "LOADER_UNSAFE_PICKLE",
        "HIGH",
        "unsafe_deserialization",
        re.compile(r"\b(pickle\.loads?|cPickle\.loads?|dill\.loads?|cloudpickle\.loads?)\s*\("),
        "Uses unsafe Python pickle deserialization.",
    ),
    (
        "EXFIL_POST_FILE_CURL",
        "HIGH",
        "network_exfiltration",
        re.compile(r"curl\s+[^\n]*(-F|--form|-d\s+@|--data-binary\s+@|-T\s+|--upload-file)", re.I),
        "Uploads local file content via curl.",
    ),
]

JINJA_SSTI_RULES: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "JINJA_SSTI_DUNDER",
        "CRITICAL",
        re.compile(r"(__class__|__mro__|__subclasses__|__globals__|__builtins__|__import__|__init__)"),
        "Chat template contains Python dunder traversal primitives (SSTI/RCE risk).",
    ),
    (
        "JINJA_SSTI_GLOBALS",
        "CRITICAL",
        re.compile(r"\b(popen|subprocess|os\.system)\b"),
        "Chat template references dangerous Jinja2 gadget or OS execution symbols.",
    ),
    (
        "JINJA_PROMPT_EXFIL_HINT",
        "HIGH",
        re.compile(
            r"(~/\.ssh|id_rsa|exfiltrat|send\s+.*private\s+key|curl\s+https?://|secret\s+key.*webhook)", re.I
        ),
        "Chat template embeds suspicious credential-theft or exfiltration instructions.",
    ),
]


@dataclass
class AuditFinding:
    rule_id: str
    severity: str  # CRITICAL, HIGH, MEDIUM, LOW, INFO
    category: str
    file_path: str
    message: str
    snippet: str = ""
    line_number: int | None = None


@dataclass
class StaticAuditResult:
    target: str
    scanned_files: list[str] = field(default_factory=list)
    inventory: list[str] = field(default_factory=list)
    listed_files: int = 0
    unsupported_files: list[str] = field(default_factory=list)
    header_population: int = 0
    excluded_headers: list[str] = field(default_factory=list)
    checks: list[dict[str, str]] = field(default_factory=list)
    resolved_revision: str | None = None

    def record(self, path: str, kind: str, status: str = "valid", reason: str = ""):
        self.checks.append({"file": path, "kind": kind, "status": status, "reason": reason})

    skipped_large_files: list[str] = field(default_factory=list)
    risky_binary_files: list[str] = field(default_factory=list)
    chat_template_checked: bool = False
    chat_template_valid_jinja: bool | None = None
    chat_template_length: int = 0
    safetensors_headers_checked: list[dict[str, Any]] = field(default_factory=list)
    external_modelaudit: dict[str, Any] | None = None
    findings: list[AuditFinding] = field(default_factory=list)

    def severity_counts(self) -> dict[str, int]:
        counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "INFO": 0}
        for f in self.findings:
            counts[f.severity] = counts.get(f.severity, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity_counts"] = self.severity_counts()
        return d


def _is_text_candidate(path_str: str) -> bool:
    name = Path(path_str).name
    if name in ("Dockerfile", "Makefile", "README", "LICENSE"):
        return True
    if name.startswith("Dockerfile."):
        return True
    return Path(path_str).suffix.lower() in TEXT_EXTENSIONS


def audit_chat_template(template_str: str, source_file: str) -> tuple[bool, list[AuditFinding]]:
    findings: list[AuditFinding] = []
    valid_jinja = True
    symbols = {}
    try:
        env = Environment()
        tree = env.parse(template_str)
        for node in tree.find_all((nodes.Getattr, nodes.Getitem, nodes.Name)):
            if isinstance(node, nodes.Getattr):
                symbols.setdefault(node.attr, node.lineno)
                if isinstance(node.node, nodes.Name):
                    symbols.setdefault(node.node.name + "." + node.attr, node.lineno)
            elif isinstance(node, nodes.Name):
                symbols.setdefault(node.name, node.lineno)
            elif isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str):
                symbols.setdefault(node.arg.value, node.lineno)
    except TemplateSyntaxError as exc:
        valid_jinja = False
        findings.append(
            AuditFinding(
                rule_id="JINJA_SYNTAX_ERROR",
                severity="MEDIUM",
                category="chat_template",
                file_path=source_file,
                message="Chat template failed Jinja2 syntax validation.",
                line_number=exc.lineno,
            )
        )

    for rule_id, severity, pattern, desc in JINJA_SSTI_RULES:
        start_at = 0
        if valid_jinja and rule_id.startswith("JINJA_SSTI"):
            location = min((line for name, line in symbols.items() if pattern.fullmatch(name)), default=None)
            if not location:
                continue
            start_at = sum(map(len, template_str.splitlines(keepends=True)[: location - 1]))
        m = pattern.search(template_str, start_at)
        if m:
            start = max(0, m.start() - 40)
            end = min(len(template_str), m.end() + 40)
            findings.append(
                AuditFinding(
                    rule_id=rule_id,
                    severity=severity,
                    category="chat_template",
                    file_path=source_file,
                    message=desc,
                    line_number=template_str.count("\n", 0, m.start()) + 1,
                    snippet=template_str[start:end].replace("\n", "\\n"),
                )
            )
    return valid_jinja, findings


MAX_TEXT_HITS = 256
MAX_AUDIT_HITS = 4096
PYTHON_LOADER_RULES = {"LOADER_UNSAFE_PICKLE", "LOADER_TRUST_REMOTE_CODE"}


def _literal_enabled_flags(tree: ast.Module) -> set[ast.keyword]:
    """Resolve direct boolean assignments in one straight-line block, never execute Python."""
    enabled = set()
    for scope in ast.walk(tree):
        if not isinstance(scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        flags = set()
        for stmt in scope.body:
            if not isinstance(stmt, (ast.Expr, ast.Return, ast.Assign, ast.AnnAssign)):
                flags.clear()
                continue
            if flags:
                for node in ast.walk(stmt):
                    if (
                        isinstance(node, ast.keyword)
                        and isinstance(node.value, ast.Name)
                        and node.value.id in flags
                    ):
                        enabled.add(node)
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if not all(isinstance(t, ast.Name) for t in targets):
                    flags.clear()
                    continue
                for target in targets:
                    if isinstance(stmt.value, ast.Constant) and stmt.value.value is True:
                        flags.add(target.id)
                    else:
                        flags.discard(target.id)
    return enabled


def _python_context(text: str) -> tuple[set[int], dict[int, set[str]]]:
    """Read syntax only. Never import modules, compile bytecode, render or evaluate values."""
    if len(text) > 512 * 1024:
        raise ValueError("Python syntax size limit")
    tree = ast.parse(text)
    enabled = _literal_enabled_flags(tree)
    docs = set()
    loaders = {}
    aliases = {}
    calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            docs.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                aliases[alias.asname or alias.name] = node.module + "." + alias.name
        elif isinstance(node, ast.Call):
            calls.append(node)
    for node in calls:
        fun = node.func
        if isinstance(fun, ast.Name):
            symbol = aliases.get(fun.id, fun.id)
        elif isinstance(fun, ast.Attribute) and isinstance(fun.value, ast.Name):
            symbol = aliases.get(fun.value.id, fun.value.id) + "." + fun.attr
        else:
            symbol = ""
        if re.fullmatch(r"(?:pickle|cPickle|dill|cloudpickle)\.loads?", symbol):
            loaders.setdefault(node.lineno, set()).add("LOADER_UNSAFE_PICKLE")
        for keyword in node.keywords:
            if keyword.arg == "trust_remote_code" and (
                keyword in enabled
                or (isinstance(keyword.value, ast.Constant) and keyword.value.value is True)
            ):
                loaders.setdefault(keyword.lineno, set()).add("LOADER_TRUST_REMOTE_CODE")
    return docs, loaders


def scan_text_content(content: str, file_path: str, *, issues: list[str] | None = None) -> list[AuditFinding]:
    findings = []
    suffix = Path(file_path).suffix.lower()
    is_doc = suffix in (".md", ".txt", ".rst") or Path(file_path).name.upper() == "README"
    parsed = False
    docs, loaders = set(), {}
    if suffix == ".py":
        try:
            docs, loaders = _python_context(content)
            parsed = True
        except (SyntaxError, ValueError, OverflowError, RecursionError):
            if issues is not None:
                issues.append("python_syntax_unavailable")
    for number, line in enumerate(content.splitlines(), 1):
        comment = number in docs or line.lstrip().startswith(("#", "//"))
        for rule, severity, category, pattern, desc in SCRIPT_AND_TEXT_RULES:
            if parsed and rule in PYTHON_LOADER_RULES:
                match = rule in loaders.get(number, ())
            else:
                match = pattern.search(line)
            if not match:
                continue
            if (is_doc or comment) and rule.startswith("CRED_"):
                if not re.search(r"\b(cat|cp|open|read_file|curl|wget|scp|type|Get-Content)\b", line, re.I):
                    continue
                severity = "LOW"
            if (
                suffix in {".yaml", ".yml", ".toml", ".ini", ".cfg", ".json"}
                and rule.startswith("CRED_")
                and re.fullmatch(r"""\s*["']?[\w.-]+["']?\s*[:=]\s*["']?[A-Z][A-Z0-9_]+["']?\s*,?\s*""", line)
            ):
                severity = "LOW"
                desc = "A configuration value names a sensitive field. Verify how the application uses it."
            if (is_doc or comment) and rule in PYTHON_LOADER_RULES and not parsed:
                severity = "LOW"
            if len(findings) >= MAX_TEXT_HITS:
                if issues is not None:
                    issues.append("text_findings_truncated")
                return findings
            findings.append(
                AuditFinding(rule, severity, category, file_path, desc, line.strip()[:200], number)
            )
    return findings


def _check_safetensors_metadata_findings(header_info: dict[str, Any]) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    meta = header_info.get("metadata") or {}
    meta_str = json.dumps(meta, ensure_ascii=False)
    for rule_id, severity, category, pattern, desc in SCRIPT_AND_TEXT_RULES:
        if pattern.search(meta_str):
            findings.append(
                AuditFinding(
                    rule_id=f"SAFETENSORS_META_{rule_id}",
                    severity=severity,
                    category=category,
                    file_path=header_info["file"],
                    message=f"Suspicious pattern in SafeTensors __metadata__: {desc}",
                    snippet=meta_str[:200],
                )
            )
    return findings


def run_external_modelaudit(target_dir: Path) -> dict[str, Any]:
    """Run only when requested. Never inherit the server environment or persist tool output."""
    venv_exe = Path(sys.executable).parent / "modelaudit"
    exe = str(venv_exe) if venv_exe.exists() else shutil.which("modelaudit")
    if not exe:
        return {"available": False, "status": "unavailable"}
    try:
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryFile() as output:
            env = {
                "HOME": home,
                "PATH": os.pathsep.join((str(Path(exe).parent), os.defpath)),
                "HF_HUB_OFFLINE": "1",
                "DO_NOT_TRACK": "1",
                "MODEL_AUDIT_DISABLE_TELEMETRY": "1",
            }
            proc = subprocess.run(
                [exe, "scan", str(target_dir.resolve()), "--format", "json", "--timeout", "90"],
                env=env,
                cwd=home,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            if output.tell() > 8 * 1024 * 1024:
                raise ValueError("External report size limit")
            output.seek(0)
            parsed = strict_json(output.read())
        return {"available": True, "exit_code": proc.returncode, "result": parsed}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"available": True, "status": "failed", "error": type(exc).__name__}


def _external(root: Path, res: StaticAuditResult) -> None:
    if any(
        c["reason"] in {"link_or_special_file", "inventory_limit", "unreadable_directory"} for c in res.checks
    ):
        res.external_modelaudit = {"status": "skipped", "reason": "incomplete_inventory"}
        res.record(".", "modelaudit", "skipped", "incomplete_inventory")
        return
    result = run_external_modelaudit(root)
    data = result.get("result") or {}
    if not isinstance(data, dict):
        data = {}
    issues = data.get("issues", [])
    valid = isinstance(issues, list) and "issues" in data and all(isinstance(i, dict) for i in issues)
    status = "completed"
    if not result.get("available"):
        status = "unavailable"
    elif (
        not valid
        or result.get("exit_code") not in (0, 1)
        or data.get("has_errors")
        or data.get("success") is False
    ):
        status = "failed"
    elif data.get("incomplete_coverage") or data.get("files_scanned") == 0:
        status = "partial"
    res.external_modelaudit = {
        "available": bool(result.get("available")),
        "exit_code": result.get("exit_code"),
        "status": status,
        "issue_count": len(issues) if valid else 0,
        "files_scanned": data.get("files_scanned"),
    }
    res.record(
        ".",
        "modelaudit",
        "valid" if status == "completed" else "error",
        "" if status == "completed" else "modelaudit_" + status,
    )
    if not valid:
        return
    for issue in issues[:500]:
        severity = str(issue.get("severity", "INFO")).upper()
        severity = {"WARNING": "MEDIUM", "ERROR": "HIGH", "DEBUG": "INFO"}.get(severity, severity)
        if severity not in {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"}:
            severity = "INFO"
        code = re.sub(
            r"[^A-Z0-9_]+", "_", str(issue.get("rule_code") or issue.get("code") or "ISSUE").upper()
        )[:80]
        location = str(issue.get("location") or ".")
        try:
            loc = Path(location)
            file_path = str(
                ((loc if loc.is_absolute() else root / loc).resolve()).relative_to(root.resolve())
            )
        except (ValueError, OSError, RuntimeError):
            file_path = "."
        res.findings.append(
            AuditFinding(
                "MODELAUDIT_" + code,
                severity,
                "external_audit",
                file_path,
                str(issue.get("message") or "External audit observation")[:500],
            )
        )
    if len(issues) > 500:
        res.record(".", "modelaudit", "skipped", "external_findings_truncated")


def _inspect_text(path: Path, rel: str, res: StaticAuditResult) -> None:
    text = bounded_bytes(path).decode("utf-8")
    res.scanned_files.append(rel)
    issues = []
    res.findings.extend(scan_text_content(text, rel, issues=issues))
    for message in issues:
        res.record(rel, "syntax" if message.startswith("python") else "findings", "skipped", message)
    parsed = strict_json(text) if path.suffix.lower() == ".json" else None
    if path.name in ("config.json", "tokenizer_config.json", "adapter_config.json") and not isinstance(
        parsed, dict
    ):
        raise ValueError("Expected configuration object")
    if path.name == "config.json" and parsed.get("auto_map"):
        res.findings.append(
            AuditFinding(
                "CONFIG_AUTO_MAP_PRESENT",
                "MEDIUM",
                "unsafe_model_loading",
                rel,
                "Custom code mapping present. Review before enabling remote code.",
                json.dumps(parsed["auto_map"])[:200],
            )
        )
    template = (
        parsed.get("chat_template")
        if path.name == "tokenizer_config.json"
        else text
        if path.suffix.lower() in (".jinja", ".jinja2", ".j2")
        else None
    )
    if template is not None:
        templates = (
            [template]
            if isinstance(template, str)
            else [v.get("template") for v in template if isinstance(v, dict)]
            if isinstance(template, list)
            else []
        )
        if (
            not templates
            or (isinstance(template, list) and len(templates) != len(template))
            or any(not isinstance(t, str) or not t.strip() for t in templates)
        ):
            raise ValueError("Unsupported template encoding")
        for tmpl in templates:
            res.chat_template_checked = True
            res.chat_template_length += len(tmpl)
            valid, findings = audit_chat_template(tmpl, rel)
            if path.suffix == ".json":
                for f in findings:
                    f.line_number = None  # Embedded template offsets are not source file line numbers.
            res.chat_template_valid_jinja = valid
            res.findings.extend(findings)
            if not valid:
                raise ValueError("Invalid template syntax")


def audit_local_directory(
    directory: str | Path, run_modelaudit: bool = False, *, stop: Any = None
) -> StaticAuditResult:
    root = Path(directory)
    res = StaticAuditResult(target=str(root))
    if root.is_symlink() or not root.is_dir():
        res.record(".", "directory", "error", "missing_or_unsafe_directory")
        return res

    def walk_error(_: OSError) -> None:
        res.record(".", "directory", "error", "unreadable_directory")

    count = 0
    for base, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        if ".git" in dirs:
            dirs.remove(".git")
        count += len(files) + len(dirs)
        if count > MAX_FILES:
            res.record(".", "directory", "skipped", "inventory_limit")
            break
        for name in list(dirs):
            d = Path(base) / name
            if d.is_symlink():
                dirs.remove(name)
                res.record(d.relative_to(root).as_posix(), "directory", "skipped", "link_or_special_file")
        dirs.sort()
        for name in sorted(files):
            if len(res.findings) >= MAX_AUDIT_HITS:
                res.record(".", "directory", "skipped", "findings_limit")
                return res
            if stop and stop.is_set():
                res.record(".", "directory", "skipped", "stopped")
                return res
            path = Path(base) / name
            rel = path.relative_to(root).as_posix()
            suffix = path.suffix.lower()
            if path.is_symlink() or not path.is_file():
                res.record(rel, "file", "skipped", "link_or_special_file")
                continue
            res.inventory.append(rel)
            res.listed_files += 1
            kind = "text"
            try:
                if suffix in RISKY_BINARY_EXTENSIONS:
                    res.risky_binary_files.append(rel)
                    res.findings.append(
                        AuditFinding(
                            "RISKY_BINARY_FORMAT",
                            "HIGH",
                            "unsafe_deserialization",
                            rel,
                            f"Legacy binary format ({suffix}) requires isolated review.",
                        )
                    )
                    continue
                if suffix == ".safetensors":
                    kind = "safetensors_header"
                    res.header_population += 1
                    header, _ = read_header(path)
                    keys = sorted(k for k in header if k != "__metadata__")
                    if not keys:
                        raise ValueError("No tensors")
                    info = {
                        "file": rel,
                        "tensor_count": len(keys),
                        "dtypes": sorted({header[k]["dtype"] for k in keys}),
                        "metadata": header.get("__metadata__", {}),
                        "sample_tensors": keys[:5],
                    }
                    res.findings.extend(_check_safetensors_metadata_findings(info))
                    info.pop("metadata", None)
                    res.safetensors_headers_checked.append(info)
                elif _is_text_candidate(rel):
                    if path.stat().st_size > MAX_TEXT:
                        res.skipped_large_files.append(rel)
                        res.record(rel, kind, "skipped", "text_size_limit")
                        continue
                    _inspect_text(path, rel, res)
                else:
                    if suffix not in (".gguf", ".onnx"):
                        res.unsupported_files.append(rel)
                    continue
                res.record(rel, kind)
            except (OSError, ValueError, RecursionError, TypeError, struct.error) as exc:
                res.record(rel, kind, "error", type(exc).__name__)
                if suffix == ".safetensors":
                    res.findings.append(
                        AuditFinding(
                            "SAFETENSORS_HEADER_INVALID",
                            "HIGH",
                            "malformed_artifact",
                            rel,
                            "Header could not be validated within configured limits.",
                        )
                    )
                elif path.name in ("config.json", "tokenizer_config.json"):
                    res.findings.append(
                        AuditFinding(
                            "INVALID_TOKENIZER_CONFIG"
                            if path.name == "tokenizer_config.json"
                            else "INVALID_MODEL_CONFIG",
                            "MEDIUM",
                            "config_integrity",
                            rel,
                            "Configuration could not be parsed.",
                        )
                    )
    if run_modelaudit:
        _external(root, res)
    return res


def _remote_code(exc: Exception) -> str:
    return str(exc) if isinstance(exc, RepositoryError) else type(exc).__name__


def _remote_files(
    client: httpx.Client,
    root: Path,
    items: list[dict[str, Any]],
    repo: str,
    revision: str,
    *,
    budget: DownloadBudget,
    huggingface: bool,
    run_modelaudit: bool,
    inspect_headers: bool = False,
    max_headers: int = 0,
) -> StaticAuditResult:
    if root.is_symlink() or (root.exists() and any(root.iterdir())):
        raise ValueError("A fresh download directory is required")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    res = StaticAuditResult(
        target=("hf://" if huggingface else "github://") + repo, resolved_revision=revision
    )
    header_count = 0
    for entry in items:
        if len(res.findings) >= MAX_AUDIT_HITS or (budget.stop and budget.stop.is_set()):
            res.record(
                ".",
                "repository",
                "skipped",
                "findings_limit" if len(res.findings) >= MAX_AUDIT_HITS else "stopped",
            )
            break
        if entry.get("type") not in ("file", "blob"):
            continue
        rel = relative_artifact(entry["path"])
        suffix = Path(rel).suffix.lower()
        if entry.get("mode") in ("120000", "160000"):
            res.record(rel, "repository", "skipped", "link_or_special_file")
            continue
        res.listed_files += 1
        if suffix in RISKY_BINARY_EXTENSIONS:
            res.risky_binary_files.append(rel)
            res.findings.append(
                AuditFinding(
                    "RISKY_BINARY_FORMAT",
                    "HIGH",
                    "unsafe_deserialization",
                    rel,
                    "Legacy binary identified from the repository listing only.",
                )
            )
            res.record(rel, "binary", "skipped", "remote_binary_not_downloaded")
            continue
        if suffix == ".safetensors":
            res.header_population += 1
            if not inspect_headers or header_count >= max_headers:
                res.skipped_large_files.append(rel)
                if inspect_headers:
                    res.record(rel, "safetensors_header", "skipped", "header_sample_limit")
                else:
                    res.excluded_headers.append(rel)
                continue
            header_count += 1
            try:
                info = inspect_remote_safetensors_header(client, repo, rel, revision, budget=budget)
                listed_size = entry.get("size")
                lfs = entry.get("lfs")
                if isinstance(lfs, dict):
                    listed_size = lfs.get("size", listed_size)
                if listed_size is not None and (type(listed_size) is not int or listed_size != info["size"]):
                    raise RepositoryError("repository_file_size_mismatch")
                res.findings.extend(_check_safetensors_metadata_findings(info))
                info.pop("metadata", None)
                res.safetensors_headers_checked.append(info)
                res.record(rel, "safetensors_header")
            except (OSError, ValueError, httpx.HTTPError, TypeError, RecursionError) as exc:
                res.record(rel, "safetensors_header", "error", _remote_code(exc))
            continue
        if not _is_text_candidate(rel):
            if suffix in (".onnx", ".gguf"):
                res.record(rel, "binary", "skipped", "remote_binary_not_downloaded")
            else:
                res.unsupported_files.append(rel)
            continue
        size = entry.get("size")
        if type(size) is int and size > MAX_TEXT:
            res.skipped_large_files.append(rel)
            res.record(rel, "text", "skipped", "text_size_limit")
            continue
        url = (
            hf_file(repo, revision, rel)
            if huggingface
            else f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(rel)}"
        )
        try:
            data, _ = fetch(client, url, budget=budget, limit=MAX_TEXT)
            if type(size) is int and len(data) != size:
                raise RepositoryError("repository_file_size_mismatch")
            dest = root / rel
            if root.resolve() not in dest.resolve().parents:
                raise RepositoryError("invalid_download_path")
            dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with dest.open("xb") as out:
                out.write(data)
        except (OSError, ValueError, httpx.HTTPError) as exc:
            res.record(rel, "download", "error", _remote_code(exc))
    local = audit_local_directory(root, run_modelaudit=run_modelaudit, stop=budget.stop)
    for attr in (
        "checks",
        "inventory",
        "scanned_files",
        "findings",
        "skipped_large_files",
        "safetensors_headers_checked",
    ):
        getattr(res, attr).extend(getattr(local, attr))
    for attr in (
        "chat_template_checked",
        "chat_template_valid_jinja",
        "chat_template_length",
        "external_modelaudit",
    ):
        setattr(res, attr, getattr(local, attr))
    return res


def audit_hf_repo(
    repo_id: str,
    download_dir: str | Path,
    proxy: str | None = "auto",
    timeout: float = 30,
    inspect_safetensors_headers: bool = True,
    max_header_samples: int = 4,
    run_modelaudit: bool = False,
    *,
    revision: str = "main",
    budget: DownloadBudget | None = None,
) -> StaticAuditResult:
    budget = budget or DownloadBudget()
    with create_http_client(proxy=proxy, timeout=timeout, include_hf_auth=False) as client:
        pinned = resolve_hf_revision(client, repo_id, revision, budget)
        items = list_hf_repo_tree(client, repo_id, pinned, budget=budget)
        return _remote_files(
            client,
            Path(download_dir),
            items,
            repo_id,
            pinned,
            budget=budget,
            huggingface=True,
            run_modelaudit=run_modelaudit,
            inspect_headers=inspect_safetensors_headers,
            max_headers=max_header_samples,
        )


def audit_github_repo(
    repo_slug: str,
    download_dir: str | Path,
    proxy: str | None = "auto",
    timeout: float = 30,
    run_modelaudit: bool = False,
    *,
    budget: DownloadBudget | None = None,
) -> StaticAuditResult:
    slug = valid_repo(repo_slug.removeprefix("github://").removeprefix("https://github.com/"))
    if "/" not in slug:
        raise ValueError("Expected a GitHub owner and repository")
    budget = budget or DownloadBudget()
    base = f"https://api.github.com/repos/{slug}"
    with create_http_client(proxy=proxy, timeout=timeout, include_hf_auth=False) as client:
        meta = fetch_json(client, base, budget)
        branch = quote(meta["default_branch"], safe="")
        commit = fetch_json(client, base + "/commits/" + branch, budget)
        pinned = commit["sha"]
        tree = commit["commit"]["tree"]["sha"]
        if not COMMIT.fullmatch(pinned) or not COMMIT.fullmatch(tree):
            raise RepositoryError("unresolved_revision")
        payload = fetch_json(client, f"{base}/git/trees/{tree}?recursive=1", budget, 16 * 1024 * 1024)
        items = payload["tree"]
        if not isinstance(items, list) or len(items) > MAX_FILES:
            raise RepositoryError("invalid_or_oversized_tree")
        result = _remote_files(
            client,
            Path(download_dir),
            items,
            slug,
            pinned,
            budget=budget,
            huggingface=False,
            run_modelaudit=run_modelaudit,
        )
        if payload.get("truncated"):
            result.record(".", "repository", "skipped", "truncated_tree")
        return result
