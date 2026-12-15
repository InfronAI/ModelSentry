"""Pinned repository reads with a scan-wide transfer budget and strict range validation."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

from modelsentry.config import valid_repo
from modelsentry.core.artifacts import (
    MAX_FILES,
    MAX_HEADER,
    MAX_TEXT,
    parse_safetensors_header_bytes,
    relative_artifact,
    strict_json,
)
from modelsentry.network import resolve_hf_token

HF_API_BASE = "https://huggingface.co/api"
HF_RAW_BASE = "https://huggingface.co"
COMMIT = re.compile(r"[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?")
TRUSTED_HOSTS = {"huggingface.co", "api.github.com", "raw.githubusercontent.com"}


class RepositoryError(ValueError):
    """Deliberately exclude URLs (which may be signed), credentials and response bodies."""


@dataclass
class DownloadBudget:
    byte_limit: int = 128 * 1024 * 1024
    request_limit: int = 500
    allow_hf_auth: bool = True
    stop: threading.Event | None = None
    bytes_read: int = 0
    requests: int = 0
    # Scoped to this run, including failed attempts to enumerate files at an already resolved ref.
    resolved: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False)
    tree_cache: dict[tuple[str, str], tuple[bytes, ...]] = field(default_factory=dict, init=False, repr=False)
    cache_bytes_left: int = field(default=4 * 1024 * 1024, init=False, repr=False)

    def begin(self) -> None:
        if self.stop and self.stop.is_set():
            raise RepositoryError("stopped")
        if self.requests >= self.request_limit or self.bytes_read >= self.byte_limit:
            raise RepositoryError("repository_budget")
        self.requests += 1

    def charge(self, size: int) -> None:
        self.bytes_read += size
        if self.bytes_read > self.byte_limit:
            raise RepositoryError("repository_budget")
        if self.stop and self.stop.is_set():
            raise RepositoryError("stopped")


def _allowed(url: str, *, redirect: bool = False) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme != "https"
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
        or "\\" in url
        or parts.fragment
        or not host
        or not (host in TRUSTED_HOSTS or (redirect and host.endswith((".hf.co", ".huggingface.co"))))
    ):
        raise RepositoryError("unapproved_repository_origin")
    return host


def fetch(
    client: httpx.Client,
    url: str,
    *,
    budget: DownloadBudget,
    limit: int = MAX_TEXT,
    span: tuple[int, int] | None = None,
) -> tuple[bytes, dict[str, str]]:
    if span and (span[0] < 0 or span[0] > span[1] or span[1] - span[0] + 1 > limit):
        raise RepositoryError("invalid_request_range")
    for hop in range(6):
        host = _allowed(url, redirect=hop > 0)
        headers = {"Accept-Encoding": "identity"}
        if budget.allow_hf_auth and host == "huggingface.co":
            token = resolve_hf_token()
            if token:
                headers["Authorization"] = "Bearer " + token
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        budget.begin()
        with client.stream("GET", url, headers=headers, follow_redirects=False) as response:
            if response.has_redirect_location:
                url = urljoin(url, response.headers["location"])
                continue
            if response.status_code != (206 if span else 200):
                raise RepositoryError(
                    "range_ignored"
                    if span and response.status_code == 200
                    else f"http_{response.status_code}"
                )
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise RepositoryError("unexpected_compression")
            meta = {}
            expected = None
            if span:
                match = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("content-range", ""), re.I
                )
                if not match or (int(match[1]), int(match[2])) != span or int(match[3]) <= span[1]:
                    raise RepositoryError("invalid_content_range")
                expected = span[1] - span[0] + 1
                meta["size"] = match[3]
            length = response.headers.get("content-length")
            if length is not None:
                if not length.isdecimal() or (expected is not None and int(length) != expected):
                    raise RepositoryError("invalid_content_length")
                expected = int(length)
            cap = min(limit, budget.byte_limit - budget.bytes_read)
            if expected is not None and expected > cap:
                raise RepositoryError("response_size_limit")
            data = bytearray()
            for part in response.iter_bytes(chunk_size=min(65536, cap + 1)):
                budget.charge(len(part))
                if len(data) + len(part) > cap or (expected is not None and len(data) + len(part) > expected):
                    raise RepositoryError("response_size_limit")
                data.extend(part)
            if expected is not None and len(data) != expected:
                raise RepositoryError("short_read")
            if "next" in response.links:
                meta["next"] = urljoin(url, response.links["next"]["url"])
            return bytes(data), meta
    raise RepositoryError("repository_redirect_limit")


def fetch_json(client: httpx.Client, url: str, budget: DownloadBudget, limit: int = MAX_TEXT) -> Any:
    raw, _ = fetch(client, url, budget=budget, limit=limit)
    return strict_json(raw)


def resolve_hf_revision(client: httpx.Client, repo: str, revision: str, budget: DownloadBudget) -> str:
    valid_repo(repo)
    key = (repo, revision)
    if key not in budget.resolved:
        commit = revision
        if not COMMIT.fullmatch(revision):
            document = fetch_json(
                client, f"{HF_API_BASE}/models/{repo}/revision/{quote(revision, safe='')}", budget, MAX_HEADER
            )
            commit = document.get("sha") if isinstance(document, dict) else None
            if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
                raise RepositoryError("unresolved_revision")
        budget.resolved[key] = commit.lower()
    return budget.resolved[key]


def list_hf_repo_tree(
    client: httpx.Client, repo_id: str, revision: str = "main", *, budget: DownloadBudget | None = None
) -> list[dict[str, Any]]:
    budget = budget or DownloadBudget()
    pinned = resolve_hf_revision(client, repo_id, revision, budget)
    key = (repo_id, pinned)
    if key in budget.tree_cache:
        return [entry for page in budget.tree_cache[key] for entry in strict_json(page)]
    pages: list[bytes] = []
    size = 0
    root = f"{HF_API_BASE}/models/{repo_id}/tree/{pinned}"
    url = root + "?recursive=true"
    seen = set()
    files = set()
    entries = []
    while url:
        if url in seen or len(seen) >= 100 or url.split("?", 1)[0] != root:
            raise RepositoryError("invalid_pagination")
        seen.add(url)
        data, meta = fetch(client, url, budget=budget, limit=MAX_HEADER)
        size += len(data)
        if size <= budget.cache_bytes_left:
            pages.append(data)
        page = strict_json(data)
        if not isinstance(page, list) or len(entries) + len(page) > MAX_FILES:
            raise RepositoryError("invalid_or_oversized_tree")
        for item in page:
            if not isinstance(item, dict) or item.get("type") not in ("file", "directory"):
                raise RepositoryError("invalid_tree_entry")
            path = relative_artifact(item.get("path"))
            if path in files:
                raise RepositoryError("duplicate_repository_path")
            files.add(path)
            entries.append(item)
        url = meta.get("next")
    # Cache only complete listings. Raw pages bound retained memory and isolate caller mutations.
    if size <= budget.cache_bytes_left:
        budget.tree_cache[key] = tuple(pages)
        budget.cache_bytes_left -= size
    return entries


def hf_file(repo: str, revision: str, path: str) -> str:
    if not COMMIT.fullmatch(revision):
        raise RepositoryError("revision_not_pinned")
    return f"{HF_RAW_BASE}/{valid_repo(repo)}/resolve/{revision}/{quote(relative_artifact(path))}"


def inspect_remote_safetensors_header(
    client: httpx.Client,
    repo_id: str,
    file_path: str,
    revision: str = "main",
    *,
    budget: DownloadBudget | None = None,
) -> dict[str, Any]:
    budget = budget or DownloadBudget()
    commit = resolve_hf_revision(client, repo_id, revision, budget)
    url = hf_file(repo_id, commit, file_path)
    prefix, details = fetch(client, url, budget=budget, limit=8, span=(0, 7))

    def read_span(start: int, end: int) -> bytes:
        data, meta = fetch(client, url, budget=budget, limit=MAX_HEADER, span=(start, end))
        if meta["size"] != details["size"]:
            raise RepositoryError("inconsistent_content_range")
        return data

    header = parse_safetensors_header_bytes(prefix, read_span, file_size=int(details["size"]))
    keys = sorted(k for k in header if k != "__metadata__")
    if not keys:
        raise RepositoryError("empty_tensor_header")
    return {
        "file": file_path,
        "revision": commit,
        "size": int(details["size"]),
        "tensor_count": len(keys),
        "dtypes": sorted({header[k]["dtype"] for k in keys}),
        "metadata": header.get("__metadata__", {}),
        "sample_tensors": keys[:5],
    }
