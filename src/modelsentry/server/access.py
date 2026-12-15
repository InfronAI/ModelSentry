"""Server-side principals, roles and explicit target grants. No credentials in Web configs."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from modelsentry.config import ScanConfigV2, Settings, valid_repo, validate_base
from modelsentry.core.artifacts import bounded_bytes, strict_json

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
ROLE_GRANTS = {
    "viewer": {"read"},
    "scanner": {"read", "scan"},
    "reviewer": {"read", "review"},
    "admin": {"read", "scan", "review", "delete", "audit"},
}


@dataclass(frozen=True)
class Principal:
    name: str
    role: str

    def allows(self, action: str) -> bool:
        return action in ROLE_GRANTS[self.role]


class Account(Settings):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    role: Literal["viewer", "scanner", "reviewer", "admin"]
    token_env: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class EndpointGrant(Settings):
    api_base: str
    models: list[str] = Field(min_length=1)
    purpose: Literal["target", "judge"] = "target"
    key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")

    @field_validator("api_base")
    @classmethod
    def check_url(cls, value):
        base = validate_base(value)
        url = urlsplit(base)
        if url.scheme != "https" and url.hostname not in LOOPBACK:
            raise ValueError("Non-local endpoints require HTTPS")
        return base


class ServicePolicy(Settings):
    accounts: list[Account] = Field(default_factory=list)
    hosts: list[str] = Field(default_factory=list)
    https_origins: list[str] = Field(default_factory=list)
    source_roots: list[Path] = Field(default_factory=list)
    public_repos: list[str] = Field(default_factory=list)
    endpoints: list[EndpointGrant] = Field(default_factory=list)
    worker_mode: Literal["in_process", "process"] = "in_process"
    max_parallel_scans: int = Field(default=2, ge=1, le=16)
    max_inference_bytes: int = Field(default=32 * 1024 * 1024, ge=1024, le=2**31)
    max_requests: int = Field(default=1000, ge=1, le=100_000)
    max_tokens: int = Field(default=2_000_000, ge=1, le=100_000_000)
    max_duration_seconds: int = Field(default=3600, ge=1, le=86400)

    @model_validator(mode="after")
    def validate_policy(self):
        if len({a.name for a in self.accounts}) != len(self.accounts):
            raise ValueError("Account names must be unique")
        for repo in self.public_repos:
            valid_repo(repo)
        if any(
            not root.is_absolute() or not root.is_dir() or root.is_symlink() for root in self.source_roots
        ):
            raise ValueError("Source roots must be absolute existing directories")
        if (self.hosts or self.source_roots or self.endpoints or self.public_repos) and not self.accounts:
            raise ValueError("Additional service grants require configured accounts")
        if any(not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,252}", host) for host in self.hosts):
            raise ValueError("Allowed Web hosts must be lowercase hostnames without ports")
        for origin in self.https_origins:
            parsed = urlsplit(origin)
            if (
                parsed.hostname not in self.hosts
                or parsed.scheme != "https"
                or parsed.username is not None
                or origin != "https://" + parsed.netloc
                or parsed.port == 0
            ):
                raise ValueError("Use an exact HTTPS origin for a configured host")
        if len(set(self.https_origins)) != len(self.https_origins):
            raise ValueError("Duplicate service origins")
        grants = [(e.purpose, e.api_base, model) for e in self.endpoints for model in e.models]
        if len(set(grants)) != len(grants) or any(not k[2].strip() for k in grants):
            raise ValueError("Endpoint model grants must be unique and non-empty")
        if any(e.key_env in {a.token_env for a in self.accounts} for e in self.endpoints):
            raise ValueError("Use separate credentials for the service and models")
        return self


def load_policy(path: str | Path | None = None) -> ServicePolicy:
    if path:
        return ServicePolicy.model_validate(strict_json(bounded_bytes(Path(path), 256 * 1024)))
    if os.environ.get("MODELSENTRY_API_TOKEN"):
        return ServicePolicy(
            accounts=[Account(name="operator", role="admin", token_env="MODELSENTRY_API_TOKEN")]
        )
    return ServicePolicy()


class Access:
    def __init__(self, policy: ServicePolicy, db_path: Path):
        self.policy = policy
        self.root = (db_path.parent / "runs").resolve()
        self.tokens = {}
        for item in policy.accounts:
            value = os.environ.get(item.token_env, "")
            if (
                not 24 <= len(value) <= 8192
                or not value.isascii()
                or not value.isprintable()
                or any(c.isspace() for c in value)
            ):
                raise ValueError(
                    "Configure a unique high-entropy ASCII token of at least 24 characters per account"
                )
            digest = hashlib.sha256(value.encode()).digest()
            if digest in self.tokens:
                raise ValueError("Account tokens must be distinct")
            self.tokens[digest] = Principal(item.name, item.role)
        if (db_path.parent / "runs").is_symlink():
            raise ValueError("The service output directory must not be a symlink")
        for path in policy.source_roots:
            if self.root.is_relative_to(path.resolve()) or db_path.resolve().is_relative_to(path.resolve()):
                raise ValueError("Keep scan output outside source roots")

    def authenticate(self, authorization: str, local: bool) -> Principal | None:
        if not self.tokens:
            return Principal("local", "admin") if local else None
        method, _, value = authorization.partition(" ")
        if method.lower() != "bearer" or not value or len(value) > 8192:
            return None
        digest = hashlib.sha256(value.encode()).digest()
        return next((p for secret, p in self.tokens.items() if hmac.compare_digest(secret, digest)), None)

    def _source(self, value: str) -> str:
        path = Path(value)
        if (
            not path.is_absolute()
            or path.is_symlink()
            or not any(path.resolve().is_relative_to(root.resolve()) for root in self.policy.source_roots)
        ):
            raise PermissionError("This model directory is outside the configured source roots")
        if not path.is_dir():
            raise ValueError("The selected model directory is unavailable")
        return str(path.resolve())

    def _credential(self, base: str, model: str, purpose: str) -> str:
        grant = next(
            (
                e
                for e in self.policy.endpoints
                if e.purpose == purpose and e.api_base == base and model in e.models
            ),
            None,
        )
        if grant is None:
            raise PermissionError("This endpoint and model have no service grant")
        if not grant.key_env:
            return "EMPTY"
        secret = os.environ.get(grant.key_env)
        if (
            not secret
            or not secret.isascii()
            or not secret.isprintable()
            or hashlib.sha256(secret.encode()).digest() in self.tokens
        ):
            raise PermissionError("Server credential unavailable")
        return secret

    def configure(self, cfg: ScanConfigV2) -> ScanConfigV2:
        src, ep = cfg.target.source, cfg.target.endpoint
        if cfg.scan.output_dir != "reports/runs" or cfg.reporting.db_path != "reports/modelsentry.db":
            raise PermissionError("The service chooses the database and report paths")
        if cfg.network.proxy not in (None, "auto", "direct", "none", ""):
            raise PermissionError("Custom proxies are disabled")
        cfg.network.proxy = "direct"
        if (
            cfg.scanners.supply_chain.run_external_modelaudit
            or cfg.scanners.weight_whitebox.activation_report
        ):
            raise PermissionError(
                "External processes and activation imports are available in the trusted CLI only"
            )
        if src.companion_repos:
            raise PermissionError("Companion repositories are disabled on the service")
        if src.type == "local":
            src.local_path = self._source(src.local_path)
            if src.base_local_path:
                src.base_local_path = self._source(src.base_local_path)
        if any(repo and repo not in self.policy.public_repos for repo in (src.repo_id, src.base_repo_id)):
            raise PermissionError("Only explicitly listed public repositories are enabled")
        if any(key not in ("", "EMPTY") for key in (cfg.judge.api_key, ep.api_key)):
            raise PermissionError("Configure credentials on the server only")
        if ep.enabled and ep.provider != "mock":
            ep.api_key = self._credential(ep.api_base, ep.model, "target")
        if cfg.judge.mode == "rule_plus_llm":
            cfg.judge.api_key = self._credential(cfg.judge.api_base, cfg.judge.model, "judge")
        if (
            cfg.scan.max_requests > self.policy.max_requests
            or cfg.scan.max_tokens > self.policy.max_tokens
            or cfg.scan.max_duration_seconds > self.policy.max_duration_seconds
            or cfg.scan.concurrency > 8
            or cfg.network.max_inference_bytes > self.policy.max_inference_bytes
            or cfg.network.max_repository_requests > 500
            or cfg.network.max_download_bytes > 128 * 1024**2
            or cfg.scanners.weight_whitebox.max_matrix_bytes > 256 * 1024**2
        ):
            raise PermissionError("Scan exceeds service resource limits")
        if cfg.network.timeout_seconds > 120:
            raise PermissionError("The service allows at most 120 seconds per network operation")
        cfg.scan.output_dir = str(self.root)
        cfg.reporting.save_to_db = True
        return cfg
