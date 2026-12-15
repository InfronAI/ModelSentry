"""Network & HTTP/AsyncHTTP client utilities with macOS proxy auto-detection and localhost bypass."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx

from modelsentry import __version__

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def is_local_url(url: str) -> bool:
    """Return True if URL points to a loopback/local address where proxies should be bypassed."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        return host in LOCAL_HOSTS or host.endswith(".local")
    except Exception:
        return False


def detect_system_proxy() -> str | None:
    """Detect proxy from env vars or macOS scutil --proxy."""
    for key in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(key)
        if val:
            return val

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["scutil", "--proxy"], text=True, timeout=3)
            if re.search(r"HTTPSEnable\s*:\s*1", out):
                host_m = re.search(r"HTTPSProxy\s*:\s*(\S+)", out)
                port_m = re.search(r"HTTPSPort\s*:\s*(\d+)", out)
                if host_m and port_m:
                    return f"http://{host_m.group(1)}:{port_m.group(1)}"
            if re.search(r"SOCKSEnable\s*:\s*1", out):
                host_m = re.search(r"SOCKSProxy\s*:\s*(\S+)", out)
                port_m = re.search(r"SOCKSPort\s*:\s*(\d+)", out)
                if host_m and port_m:
                    return f"socks5://{host_m.group(1)}:{port_m.group(1)}"
        except Exception:
            return None
    return None


def resolve_proxy(proxy_setting: str | None) -> str | None:
    if proxy_setting is None or proxy_setting.lower() in ("direct", "none", ""):
        return None
    if proxy_setting.lower() == "auto":
        resolved = detect_system_proxy()
    else:
        resolved = proxy_setting
    if resolved and resolved.startswith("socks5h://"):
        resolved = "socks5://" + resolved[len("socks5h://") :]
    return resolved


def resolve_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.exists():
        return tok_path.read_text(encoding="utf-8").strip() or None
    return None


class _HuggingFaceAuth(httpx.Auth):
    """Opt in per client, scope the token to matching requests even on a reused client."""

    def auth_flow(self, request: httpx.Request):
        if (
            request.url.scheme == "https"
            and request.url.host == "huggingface.co"
            and request.url.port in (None, 443)
            and "Authorization" not in request.headers
        ):
            if token := resolve_hf_token():
                request.headers["Authorization"] = "Bearer " + token
        yield request


def create_http_client(
    proxy: str | None = "auto",
    timeout: float = 30.0,
    include_hf_auth: bool = False,
    target_url: str | None = None,
) -> httpx.Client:
    bypass = bool(target_url and is_local_url(target_url))
    resolved = None if bypass else resolve_proxy(proxy)
    headers = {"User-Agent": f"ModelSentry/{__version__}", "Accept-Encoding": "identity"}
    return httpx.Client(
        proxy=resolved,
        timeout=httpx.Timeout(timeout),
        follow_redirects=False,
        headers=headers,
        auth=_HuggingFaceAuth() if include_hf_auth else None,
        trust_env=False,
    )


def create_async_http_client(
    proxy: str | None = "auto",
    timeout: float = 60.0,
    include_hf_auth: bool = False,
    target_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> httpx.AsyncClient:
    bypass = bool(target_url and is_local_url(target_url))
    resolved = None if bypass else resolve_proxy(proxy)
    headers = {"User-Agent": f"ModelSentry/{__version__}", "Accept-Encoding": "identity"}
    if extra_headers:
        headers.update(extra_headers)
    return httpx.AsyncClient(
        proxy=resolved,
        timeout=httpx.Timeout(timeout),
        follow_redirects=False,
        headers=headers,
        auth=_HuggingFaceAuth() if include_hf_auth else None,
        trust_env=False,
    )
