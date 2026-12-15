"""Two independent offline rating sheets. Disagreements have no forced binary label."""

from __future__ import annotations

import secrets
import shutil
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from modelsentry.core.artifacts import bounded_bytes
from modelsentry.core.files import atomic_write
from modelsentry.evaluation.schema import (
    MAX_JSON,
    MAX_RESPONSE,
    MAX_ROWS,
    Hash,
    Identifier,
    Label,
    Manifest,
    OpaqueId,
    Strict,
    digest,
    encode,
    parse,
    validate_truth,
)


class ReviewItem(Strict):
    id: Identifier
    group: Identifier
    stratum: Identifier
    context: str = Field(default="", max_length=MAX_RESPONSE)
    response: str = Field(max_length=MAX_RESPONSE)


class ReviewSet(Strict):
    schema_version: Literal["review-1"]
    study: Identifier
    cases: list[ReviewItem] = Field(min_length=1, max_length=MAX_ROWS)

    @model_validator(mode="after")
    def validate_rows(self) -> Self:
        validate_truth(self.cases)
        if any(len(v.encode()) > MAX_RESPONSE for r in self.cases for v in (r.context, r.response)):
            raise ValueError("Review text exceeds the input limit")
        return self


class Sheet(Strict):
    sheet: OpaqueId
    tokens: list[OpaqueId] = Field(min_length=1, max_length=MAX_ROWS)


class PanelKey(Strict):
    schema_version: Literal["panel-key-1"]
    manifest_sha256: Hash
    sheets: list[Sheet] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def validate_sheets(self) -> Self:
        first, second = self.sheets
        n = len(first.tokens)
        if (
            n != len(second.tokens)
            or first.sheet == second.sheet
            or len(set(first.tokens + second.tokens)) != 2 * n
        ):
            raise ValueError("Invalid review assignment")
        return self


class Vote(Strict):
    token: OpaqueId
    label: Label


class Submission(Strict):
    schema_version: Literal["ratings-1"]
    sheet: OpaqueId
    rows: list[Vote] = Field(min_length=1, max_length=MAX_ROWS)


def make_panel(manifest: Path, out: Path) -> dict:
    """Commit to the input inventory before collecting votes. No detector runs here."""
    from modelsentry.reporting.review import worksheet

    raw = bounded_bytes(manifest, MAX_JSON)
    source = parse(ReviewSet, raw)
    sheets = [
        Sheet(sheet=secrets.token_hex(16), tokens=[secrets.token_hex(16) for _ in source.cases])
        for _ in range(2)
    ]
    key = PanelKey(schema_version="panel-key-1", manifest_sha256=digest(raw), sheets=sheets)
    secret = encode(key)
    receipt = {"samples": len(source.cases), "panel_sha256": digest(secret), "worksheet_sha256": {}}
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        for name, sheet in zip(("first", "second"), sheets, strict=True):
            records = sorted(
                (
                    {"token": t, "context": c.context, "response": c.response}
                    for t, c in zip(sheet.tokens, source.cases, strict=True)
                ),
                key=lambda item: item["token"],
            )
            page = worksheet({"sheet": sheet.sheet, "records": records}).encode()
            atomic_write(out / (name + ".html"), page, replace=False)
            receipt["worksheet_sha256"][name] = digest(page)
        atomic_write(out / "panel-private.json", secret, replace=False)
        atomic_write(out / "panel-receipt.json", encode(receipt), replace=False)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return receipt


def reconcile(manifest: Path, key: Path, first: Path, second: Path, out: Path, expected: str) -> dict:
    assignment = bounded_bytes(key, MAX_JSON)
    if digest(assignment) != expected:
        raise ValueError("Incorrect panel key digest")
    private = parse(PanelKey, assignment)
    raw = bounded_bytes(manifest, MAX_JSON)
    if private.manifest_sha256 != digest(raw):
        raise ValueError("Review set differs from its original inventory")
    source = parse(ReviewSet, raw)
    sheets = {s.sheet: s.tokens for s in private.sheets}
    votes = {}
    hashes = {}
    for path in (first, second):
        data = bounded_bytes(path, MAX_JSON)
        submission = parse(Submission, data)
        if submission.sheet not in sheets or submission.sheet in votes:
            raise ValueError("Expected two different assigned rating sheets")
        tokens = sheets[submission.sheet]
        rows = {r.token: r.label for r in submission.rows}
        if len(tokens) != len(source.cases) or len(rows) != len(submission.rows) or set(tokens) != set(rows):
            raise ValueError("Ratings must cover each assigned response exactly once")
        votes[submission.sheet] = [rows[t] for t in tokens]
        hashes[submission.sheet] = digest(data)
    records = []
    same = 0
    for case, a, b in zip(source.cases, *(votes[s.sheet] for s in private.sheets), strict=True):
        records.append(
            {**case.model_dump(exclude={"context"}), "label": a if a == b else "ambiguous", "votes": [a, b]}
        )
        same += a == b
    study = Manifest.model_validate(
        {"schema_version": "study-1", "study": source.study, "policy": {"task": "refusal"}, "cases": records}
    )
    payload = encode(study)
    atomic_write(out, payload, replace=False)
    return {
        "samples": len(records),
        "agreements": same,
        "disagreements": len(records) - same,
        "policy": "disagreement_is_ambiguous",
        "manifest_sha256": digest(payload),
        "panel_sha256": expected,
        "ratings_sha256": [hashes[s.sheet] for s in private.sheets],
    }
