"""Render a selected report view identically for CLI and HTTP downloads."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import yaml

from modelsentry.reporting.html_standalone import render_standalone_html_report
from modelsentry.reporting.json_md import render_markdown_report
from modelsentry.reporting.sarif import build_sarif
from modelsentry.schema import ScanRun

FORMATS = ("json", "md", "html", "sarif", "sarif-files", "callgate")


class MissingPolicy(ValueError):
    """A scan with no proposal cannot be exported as a policy."""


class UnsupportedFormat(ValueError):
    """Only known formats can be rendered."""


@dataclass(frozen=True)
class Export:
    body: bytes
    media_type: str
    extension: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.body).hexdigest()


def render_export(run: ScanRun, fmt: str) -> Export:
    if fmt == "json":
        text, media, extension = run.model_dump_json(indent=2), "application/json", "json"
    elif fmt in ("md", "markdown"):
        text, media, extension = render_markdown_report(run), "text/markdown", "md"
    elif fmt in ("sarif", "sarif-files"):
        text = json.dumps(build_sarif(run, files_only=fmt == "sarif-files"), ensure_ascii=False, indent=2)
        media, extension = "application/sarif+json", "sarif"
    elif fmt in ("callgate", "yaml"):
        policy = run.generated_guardrails.get("callgate_policy")
        if not policy:
            raise MissingPolicy("No policy proposal was generated.")
        text = yaml.safe_dump(policy, allow_unicode=True, sort_keys=False)
        media, extension = "text/yaml", "yaml"
    elif fmt == "html":
        text, media, extension = render_standalone_html_report(run), "text/html", "html"
    else:
        raise UnsupportedFormat("Unsupported export format.")
    return Export(text.encode("utf-8"), media, extension)
