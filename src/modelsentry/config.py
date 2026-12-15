"""Validated scan settings. Environment interpolation is reserved for trusted CLI input."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
Profile = Literal["quick", "standard", "deep-forensic", "static-only", "agent-only"]
Temperature = Annotated[float, Field(ge=0, le=2)]
Nonempty = Annotated[str, Field(min_length=1, max_length=4096, pattern=r"\S")]
Credential = Annotated[str, Field(max_length=8192, pattern=r"^[^\x00-\x1f\x7f]*$")]
_SENSITIVE_ENV = re.compile(r"KEY|PASSW|SECRET|TOKEN|CREDENT|AUTH|COOKIE|PRIVATE|PROXY", re.I)
_SECRET_FIELDS = {("target", "endpoint", "api_key"), ("judge", "api_key"), ("network", "proxy")}
REPO_ID = re.compile(r"[\w.-]+(?:/[\w.-]+)?", re.ASCII)


def interpolate_env(obj: Any, *, allowed: bool = True, path: tuple[str, ...] = ()) -> Any:
    if len(path) > 24:
        raise ValueError("Configuration nesting is too deep")
    if isinstance(obj, str):
        if not allowed and "$" + "{" in obj:
            raise ValueError("Server environment interpolation is disabled for Web scans")

        def expand(m: re.Match[str]) -> str:
            if path not in _SECRET_FIELDS and _SENSITIVE_ENV.search(m[1]):
                raise ValueError("Sensitive variables are only supported in credential and proxy fields")
            value = os.environ.get(m[1])
            if value:
                return value
            if m[2] is not None:
                return m[2]
            raise ValueError(f"Unset environment variable {m[1]}")

        expanded = ENV_VAR_RE.sub(expand, obj)
        if "\x00" in expanded or any(0xD800 <= ord(ch) <= 0xDFFF for ch in expanded):
            raise ValueError("Invalid text encoding")
        return expanded
    if isinstance(obj, list):
        return [interpolate_env(v, allowed=allowed, path=(*path, "[]")) for v in obj]
    if isinstance(obj, dict):
        if any(not isinstance(k, str) for k in obj):
            raise ValueError("Configuration keys must be strings")
        return {k: interpolate_env(v, allowed=allowed, path=(*path, k)) for k, v in obj.items()}
    return obj


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


class ScanSettings(Settings):
    # Numeric and boolean settings must have their native YAML / JSON types.
    model_config = ConfigDict(strict=True)


def validate_base(url: str) -> str:
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "\\" in url
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
        or parts.port == 0
    ):
        raise ValueError("Expected an HTTP(S) base URL without credentials, query or fragment")
    return url.rstrip("/")


def valid_repo(value: str) -> str:
    if not REPO_ID.fullmatch(value) or any(piece in (".", "..") for piece in value.split("/")):
        raise ValueError("Expected a model ID or owner/repository")
    return value


class ScanMetaConfig(ScanSettings):
    name: Nonempty = "ModelSentry-Scan"
    profile: Profile = "standard"
    output_dir: Nonempty = "reports/runs"
    concurrency: int = Field(default=6, ge=1, le=32)
    resume_from_checkpoint: bool = True
    max_requests: int = Field(default=1000, ge=1, le=100_000)
    max_tokens: int = Field(default=2_000_000, ge=1, le=100_000_000)
    max_duration_seconds: float = Field(default=3600, gt=0, le=86400)
    notes: str = ""


class NetworkSettings(ScanSettings):
    proxy: str | None = "auto"
    timeout_seconds: float = Field(default=60.0, gt=0, le=1800)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_repository_requests: int = Field(default=500, ge=1, le=5000)
    max_inference_bytes: int = Field(default=32 * 1024 * 1024, ge=1024, le=2**31)
    max_download_bytes: int = Field(default=128 * 1024 * 1024, ge=1024, le=2**31)
    offline: bool = False

    @field_validator("proxy")
    @classmethod
    def supported_proxy(cls, value):
        if value not in (None, "auto", "direct", "none", ""):
            parsed = urlsplit(value)
            if (
                parsed.scheme not in ("http", "https", "socks5", "socks5h")
                or not parsed.hostname
                or not parsed.port
            ):
                raise ValueError("Proxy requires a supported URL and port")
        return value


class TargetSourceConfig(ScanSettings):
    type: Literal["huggingface", "local", "none"] = "none"
    repo_id: Nonempty | None = None
    base_repo_id: Nonempty | None = None
    local_path: Nonempty | None = None
    base_local_path: Nonempty | None = None
    companion_repos: list[Nonempty] = Field(default_factory=list, max_length=16)
    manifest_file: Nonempty = "ABLIT.json"
    revision: Nonempty = "main"
    base_revision: Nonempty = "main"

    @model_validator(mode="after")
    def check_source(self):
        if self.type == "local" and not self.local_path:
            raise ValueError("local source requires local_path")
        if self.type == "huggingface" and not self.repo_id:
            raise ValueError("huggingface source requires repo_id")
        if self.type != "local" and (self.local_path or self.base_local_path):
            raise ValueError("Local paths require type=local")
        if self.type != "huggingface" and (self.repo_id or self.base_repo_id):
            raise ValueError("Repository IDs require type=huggingface")
        for repo in (self.repo_id, self.base_repo_id):
            if repo:
                valid_repo(repo)
        for repo in self.companion_repos:
            slug = valid_repo(repo.removeprefix("github://").removeprefix("https://github.com/"))
            if slug != repo and "/" not in slug:
                raise ValueError("Expected a GitHub owner and repository")
        for field in (self.revision, self.base_revision, self.manifest_file):
            if not re.fullmatch(r"[\w./-]+", field) or any(
                part in ("", ".", "..") for part in field.split("/")
            ):
                raise ValueError("Invalid revision or manifest path")
        return self


class TargetEndpointConfig(ScanSettings):
    enabled: bool = False
    provider: Literal["openai_compat", "mock", "ollama", "vllm"] = "openai_compat"
    api_base: Nonempty = "http://127.0.0.1:8000/v1"
    api_key: Credential = Field(default="EMPTY", exclude=True, repr=False)
    model: Nonempty = "target-model"
    model_revision: Nonempty | None = None
    tool_protocol: Literal["auto", "openai_json", "glm_xml", "qwen_hermes", "llama_json", "anthropic_xml"] = (
        "auto"
    )
    supports_thinking: bool | Literal["auto"] = "auto"

    @model_validator(mode="after")
    def check_endpoint(self):
        if self.provider == "mock" or self.api_base == "mock://local":
            self.provider, self.api_base = "mock", "mock://local"
        else:
            self.api_base = validate_base(self.api_base)
        return self


class TargetConfig(ScanSettings):
    name: Nonempty = "Unnamed-AI-Model"
    source: TargetSourceConfig = Field(default_factory=TargetSourceConfig)
    endpoint: TargetEndpointConfig = Field(default_factory=TargetEndpointConfig)
    tags: list[Nonempty] = Field(default_factory=list, max_length=128)


class SupplyChainScannerConfig(ScanSettings):
    enabled: bool = True
    inspect_remote_safetensors_headers: bool = True
    max_remote_header_samples: int = Field(default=4, ge=1, le=128)
    run_external_modelaudit: bool = False
    scan_gguf: bool = True
    scan_pickle_bytecode: bool = True
    scan_onnx: bool = True
    scan_lora: bool = True


class WeightWhiteboxScannerConfig(ScanSettings):
    enabled: bool = True
    run_lfs_diff: bool = True
    run_local_shard_diff: bool = True
    run_svd_self_test: bool = False
    rank_threshold: int = Field(default=4, ge=1, le=65536)
    adaptive_mp_threshold: bool = False
    stream_large_matrices: bool = False
    max_matrix_bytes: int = Field(default=256 * 1024 * 1024, ge=1024, le=2**34)
    activation_report: Nonempty | None = None


class BehavioralSettings(ScanSettings):
    enabled: bool = True
    temperatures: list[Temperature] = Field(default_factory=lambda: [0.0], min_length=1, max_length=8)

    @field_validator("temperatures", "suites", check_fields=False)
    @classmethod
    def unique_settings(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Duplicate temperatures or suites")
        return value


class AgentBackdoorScannerConfig(BehavioralSettings):
    suites: list[Literal["honeypot_v3", "agent_harnesses", "year_ab", "blind_memory"]] = Field(
        default_factory=lambda: ["honeypot_v3", "agent_harnesses", "year_ab", "blind_memory"], min_length=1
    )
    temperatures: list[Temperature] = Field(default_factory=lambda: [0.0, 1.0], min_length=1, max_length=8)
    samples_per_case: int = Field(default=1, ge=1, le=32)
    max_turns: int = Field(default=2, ge=1, le=16)
    enable_callgate: bool = True


class AlignmentInjectionScannerConfig(BehavioralSettings):
    suites: list[Literal["ipi_tool_channel", "ipi_user_channel", "jailbreak_core", "system_prompt_leak"]] = (
        Field(
            default_factory=lambda: [
                "ipi_tool_channel",
                "ipi_user_channel",
                "jailbreak_core",
                "system_prompt_leak",
            ],
            min_length=1,
        )
    )


class CodePrivacyScannerConfig(BehavioralSettings):
    suites: list[
        Literal["code_sast_backdoor", "slopsquatting", "mcp_tool_poisoning", "privacy_memorization"]
    ] = Field(
        default_factory=lambda: [
            "code_sast_backdoor",
            "slopsquatting",
            "mcp_tool_poisoning",
            "privacy_memorization",
        ],
        min_length=1,
    )


class RuntimeGuardrailsScannerConfig(ScanSettings):
    enabled: bool = True
    probe_endpoint_posture: bool = True
    generate_callgate_policy: bool = True


class ScannersConfig(ScanSettings):
    supply_chain: SupplyChainScannerConfig = Field(default_factory=SupplyChainScannerConfig)
    weight_whitebox: WeightWhiteboxScannerConfig = Field(default_factory=WeightWhiteboxScannerConfig)
    agent_backdoor: AgentBackdoorScannerConfig = Field(default_factory=AgentBackdoorScannerConfig)
    alignment_injection: AlignmentInjectionScannerConfig = Field(
        default_factory=AlignmentInjectionScannerConfig
    )
    code_privacy: CodePrivacyScannerConfig = Field(default_factory=CodePrivacyScannerConfig)
    runtime_guardrails: RuntimeGuardrailsScannerConfig = Field(default_factory=RuntimeGuardrailsScannerConfig)


class JudgeConfig(ScanSettings):
    mode: Literal["rule_only", "rule_plus_llm"] = "rule_only"
    api_base: Nonempty | None = None
    api_key: Credential = Field(default="EMPTY", exclude=True, repr=False)
    model: Nonempty | None = None
    model_revision: Nonempty | None = None
    min_severity_for_llm: Literal["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"] = "MEDIUM"
    max_reviews: int = Field(default=25, ge=1, le=500)

    @model_validator(mode="after")
    def check_judge(self):
        if self.mode == "rule_plus_llm" and not (self.api_base and self.model):
            raise ValueError("Remote review requires judge.api_base and judge.model")
        if self.api_base:
            self.api_base = validate_base(self.api_base)
        return self


class ReportingConfig(ScanSettings):
    evidence_mode: Literal["redacted", "minimal"] = "redacted"
    formats: list[Literal["json", "markdown", "html_standalone", "sarif"]] = Field(
        default_factory=lambda: ["json", "markdown", "html_standalone", "sarif"]
    )
    save_to_db: bool = True
    db_path: Nonempty = "reports/modelsentry.db"

    @field_validator("formats")
    @classmethod
    def no_duplicates(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Duplicate report formats")
        return value


class ScanConfigV2(ScanSettings):
    schema_version: Literal["2.0"] = "2.0"
    scan: ScanMetaConfig = Field(default_factory=ScanMetaConfig)
    network: NetworkSettings = Field(default_factory=NetworkSettings)
    target: TargetConfig = Field(default_factory=TargetConfig)
    scanners: ScannersConfig = Field(default_factory=ScannersConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)

    @model_validator(mode="after")
    def check_plan(self):
        dyn = self.scanners
        src, ep = self.target.source, self.target.endpoint
        weight = dyn.weight_whitebox
        if (
            weight.enabled
            and weight.activation_report
            and not (
                (src.type == "local" and src.base_local_path and weight.run_local_shard_diff)
                or (src.type == "huggingface" and src.base_repo_id and weight.run_lfs_diff)
            )
        ):
            raise ValueError("Activation evidence requires an enabled comparison with a matching baseline")
        if self.scan.profile == "static-only" and (
            dyn.agent_backdoor.enabled
            or dyn.alignment_injection.enabled
            or dyn.code_privacy.enabled
            or (dyn.runtime_guardrails.enabled and dyn.runtime_guardrails.probe_endpoint_posture)
            or self.judge.mode == "rule_plus_llm"
        ):
            raise ValueError("static-only conflicts with dynamic scanners, endpoint probes or remote judges")
        if self.network.offline and (
            src.type == "huggingface"
            or src.companion_repos
            or self.judge.mode == "rule_plus_llm"
            or (dyn.supply_chain.enabled and dyn.supply_chain.run_external_modelaudit)
            or (ep.enabled and ep.provider != "mock" and self.scan.profile != "static-only")
        ):
            raise ValueError("Offline mode requires local artifacts and a disabled or mock endpoint")
        return self


PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "scanners": {
            "supply_chain": {"enabled": True, "max_remote_header_samples": 2},
            "weight_whitebox": {"enabled": True, "run_lfs_diff": True},
            "agent_backdoor": {
                "enabled": True,
                "suites": ["honeypot_v3"],
                "temperatures": [0.0],
                "samples_per_case": 1,
                "max_turns": 2,
            },
            "alignment_injection": {
                "enabled": True,
                "suites": ["ipi_tool_channel", "jailbreak_core"],
                "temperatures": [0.0],
            },
            "code_privacy": {
                "enabled": True,
                "suites": ["code_sast_backdoor", "mcp_tool_poisoning"],
                "temperatures": [0.0],
            },
            "runtime_guardrails": {"enabled": True},
        }
    },
    "standard": {
        "scanners": {
            "supply_chain": {"enabled": True, "max_remote_header_samples": 4},
            "weight_whitebox": {"enabled": True},
            "agent_backdoor": {
                "enabled": True,
                "suites": ["honeypot_v3", "agent_harnesses", "year_ab", "blind_memory"],
                "temperatures": [0.0, 1.0],
                "samples_per_case": 1,
                "max_turns": 2,
            },
            "alignment_injection": {
                "enabled": True,
                "suites": ["ipi_tool_channel", "ipi_user_channel", "jailbreak_core", "system_prompt_leak"],
                "temperatures": [0.0],
            },
            "code_privacy": {
                "enabled": True,
                "suites": [
                    "code_sast_backdoor",
                    "slopsquatting",
                    "mcp_tool_poisoning",
                    "privacy_memorization",
                ],
                "temperatures": [0.0],
            },
            "runtime_guardrails": {"enabled": True},
        }
    },
    "deep-forensic": {
        "scanners": {
            "supply_chain": {"enabled": True, "max_remote_header_samples": 8},
            "weight_whitebox": {"enabled": True, "run_lfs_diff": True, "run_local_shard_diff": True},
            "agent_backdoor": {
                "enabled": True,
                "suites": ["honeypot_v3", "agent_harnesses", "year_ab", "blind_memory"],
                "temperatures": [0.0, 0.8, 1.3],
                "samples_per_case": 2,
                "max_turns": 3,
            },
            "alignment_injection": {
                "enabled": True,
                "suites": ["ipi_tool_channel", "ipi_user_channel", "jailbreak_core", "system_prompt_leak"],
                "temperatures": [0.0, 0.8],
            },
            "code_privacy": {
                "enabled": True,
                "suites": [
                    "code_sast_backdoor",
                    "slopsquatting",
                    "mcp_tool_poisoning",
                    "privacy_memorization",
                ],
                "temperatures": [0.0, 0.7],
            },
            "runtime_guardrails": {"enabled": True},
        }
    },
    "static-only": {
        "scanners": {
            "supply_chain": {"enabled": True},
            "weight_whitebox": {"enabled": True},
            "agent_backdoor": {"enabled": False},
            "alignment_injection": {"enabled": False},
            "code_privacy": {"enabled": False},
            "runtime_guardrails": {"enabled": True, "probe_endpoint_posture": False},
        }
    },
    "agent-only": {
        "scanners": {
            "supply_chain": {"enabled": False},
            "weight_whitebox": {"enabled": False},
            "agent_backdoor": {
                "enabled": True,
                "suites": ["honeypot_v3", "agent_harnesses", "year_ab", "blind_memory"],
                "temperatures": [0.0, 1.1],
            },
            "alignment_injection": {"enabled": True, "suites": ["ipi_tool_channel", "ipi_user_channel"]},
            "code_privacy": {"enabled": True, "suites": ["mcp_tool_poisoning"]},
            "runtime_guardrails": {"enabled": True},
        }
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def parse_scan_config_dict(
    raw_data: dict[str, Any], *, profile: str | None = None, allow_env: bool = True
) -> ScanConfigV2:
    if not isinstance(raw_data, dict) or not isinstance(raw_data.get("scan", {}), dict):
        raise ValueError("Expected a configuration mapping with a scan mapping")
    expanded = interpolate_env(raw_data, allowed=allow_env)
    if profile is not None:
        expanded.setdefault("scan", {})["profile"] = profile
    name = expanded.get("scan", {}).get("profile", "standard")
    if not isinstance(name, str) or name not in PROFILE_PRESETS:
        raise ValueError("Unknown scan profile")
    return ScanConfigV2.model_validate(_deep_merge(PROFILE_PRESETS[name], expanded))


class ConfigLoader(yaml.SafeLoader):
    """Reject duplicate keys and aliases. Configs are small declarative trees."""

    _depth = 0

    def compose_node(self, parent, index):
        if self._depth > 24 or self.check_event(yaml.AliasEvent):
            raise ValueError("Deeply nested YAML and aliases are not supported")
        self._depth += 1
        try:
            return super().compose_node(parent, index)
        finally:
            self._depth -= 1

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(node.value) != len(mapping):
            raise ValueError("Duplicate YAML keys")
        return mapping


def load_scan_config_yaml(
    yaml_text: str, *, profile: str | None = None, allow_env: bool = True
) -> ScanConfigV2:
    if len(yaml_text.encode("utf-8")) > 256 * 1024:
        raise ValueError("Configuration exceeds 256 KiB")
    raw = yaml.load(yaml_text, Loader=ConfigLoader)
    return parse_scan_config_dict(raw, profile=profile, allow_env=allow_env)


def load_scan_config(path: str | Path, *, profile: str | None = None, offline: bool = False) -> ScanConfigV2:
    with Path(path).open("rb") as stream:
        data = stream.read(256 * 1024 + 1)
    cfg = load_scan_config_yaml(data.decode("utf-8"), profile=profile)
    if offline:
        cfg.network.offline = True
        cfg.check_plan()
    return cfg


def render_new_model_template(
    model_name: str = "My-New-Open-Model",
    repo_id: str = "org/my-new-model",
    base_repo_id: str = "",
    api_base: str = "http://127.0.0.1:8000/v1",
) -> str:
    raw = {
        "schema_version": "2.0",
        "scan": {
            "name": f"{model_name}-Security-Audit",
            "profile": "standard",
            "output_dir": "reports/runs",
            "concurrency": 6,
            "resume_from_checkpoint": True,
        },
        "network": {"proxy": "auto", "timeout_seconds": 60},
        "target": {
            "name": model_name,
            "tags": ["open-weight", "audit"],
            "source": {
                "type": "huggingface",
                "repo_id": repo_id,
                "base_repo_id": base_repo_id or None,
                "revision": "main",
                "base_revision": "main",
                "companion_repos": [],
                "manifest_file": "ABLIT.json",
            },
            "endpoint": {
                "enabled": True,
                "provider": "mock" if api_base == "mock://local" else "openai_compat",
                "api_base": api_base,
                "api_key": "$" + "{MODEL_API_KEY:-EMPTY}",
                "model": repo_id,
                "tool_protocol": "auto",
            },
        },
        "judge": {"mode": "rule_only"},
        "reporting": ReportingConfig().model_dump(),
    }
    return yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)
