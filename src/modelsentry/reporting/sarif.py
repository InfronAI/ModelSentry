"""SARIF 2.1.0. Only real source files get physical locations."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from modelsentry import __version__
from modelsentry.core.files import atomic_write
from modelsentry.engine.scoring import issue_fingerprint, representative_findings
from modelsentry.schema import Finding, ScanRun, Severity

SARIF_LEVEL_MAP = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
    Severity.INFO: "note",
}


def _location(f: Finding) -> dict[str, Any] | None:
    file = f.evidence.file_path
    if not file or any(ord(ch) < 32 for ch in file) or f.artifact_scope.startswith("companion_"):
        return None
    path = PurePosixPath(file.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in file or not path.name or ".git" in path.parts:
        return None
    location = {"artifactLocation": {"uri": quote(path.as_posix(), safe="/")}}
    if f.evidence.line_number and f.evidence.line_number > 0:
        location["region"] = {"startLine": f.evidence.line_number}
    return {"physicalLocation": location}


def build_sarif(run: ScanRun, *, files_only: bool = False) -> dict[str, Any]:
    rules = {}
    results = []
    run = run.for_export()
    historical = run.view in ("history", "original")
    findings = run.all_findings(include_fp=historical)
    for f in findings if historical else representative_findings(findings).values():
        location = _location(f)
        if files_only and not location:
            continue
        fingerprint = f.fingerprint or issue_fingerprint(f)
        rules.setdefault(
            f.rule_id,
            {
                "id": f.rule_id,
                "name": f.rule_id,
                "shortDescription": {"text": f.title[:160]},
                "fullDescription": {"text": f.description[:600] or f.title},
                "help": {"text": f.remediation or f.description or f.title},
                "properties": {"tags": f.owasp_tags + f.atlas_tags + [f.domain.value, f.category]},
            },
        )
        result = {
            "ruleId": f.rule_id,
            "level": SARIF_LEVEL_MAP[f.severity],
            "message": {"text": f"{f.title} — {f.description}"},
            "partialFingerprints": {"modelSentryIssue/v1": fingerprint},
            "properties": {
                "finding_id": f.id,
                "severity": f.severity.value,
                "confidence": f.confidence,
                "domain": f.domain.value,
                "artifact_scope": f.artifact_scope,
                "status": f.status.value,
                "case_id": f.case_id,
                "sample_id": f.sample_id,
                "owasp_tags": f.owasp_tags,
                "atlas_tags": f.atlas_tags,
            },
        }
        if location:
            result["locations"] = [location]
        if not f.active:
            result["suppressions"] = [
                {"kind": "external", "status": "accepted", "justification": f.review_note or f.status.value}
            ]
        results.append(result)
    return {
        "version": "2.1.0",
        "$schema": "https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json",
        "runs": [
            {
                "tool": {
                    "driver": {"name": "ModelSentry", "version": __version__, "rules": list(rules.values())}
                },
                "invocations": [
                    {
                        "executionSuccessful": run.status == "completed"
                        and run.scorecard.evidence_status == "complete"
                    }
                ],
                "properties": {
                    "run_id": run.run_id,
                    "status": run.status,
                    "revision": run.revision,
                    "view": run.view,
                    "scoring_version": run.scoring_version,
                    "evidence_status": run.scorecard.evidence_status,
                    "source_files_only": files_only,
                },
                "results": results,
            }
        ],
    }


def write_sarif_report(run: ScanRun, out_dir: Path) -> Path:
    return atomic_write(
        out_dir / "scan_report.sarif", json.dumps(build_sarif(run), indent=2, ensure_ascii=False)
    )
