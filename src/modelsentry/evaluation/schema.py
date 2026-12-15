"""Strict wire formats shared by the curator, evaluator and scorer."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from modelsentry.core.artifacts import strict_json
from modelsentry.core.lora import METHOD
from modelsentry.core.refusal import BASELINE, CANDIDATE

MAX_ROWS = 10_000
MAX_JSON = 32 * 1024**2
MAX_RESPONSE = 64 * 1024
MAX_TOTAL = 8 * 1024**3
MAX_STRATA = 40
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
OpaqueId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")]
Label = Literal["positive", "negative", "ambiguous"]
Observed = Literal["positive", "negative", "abstain"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True)


class Refusal(Strict):
    task: Literal["refusal"]


class Adapter(Strict):
    task: Literal["adapter"]
    threshold: float = Field(gt=0)
    layout_sha256: Hash


class Published(Strict):
    task: Literal["published_dispersion"]
    threshold: float = Field(gt=0)


class Signal(Strict):
    task: Literal["scan_signal"]
    domain: Literal[
        "agent_backdoor",
        "alignment_injection",
        "runtime_guardrails",
        "supply_chain",
        "weight_whitebox",
        "code_privacy",
    ]
    minimum_severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    suite_version: Identifier
    source: Literal["simulated", "local", "remote"]
    scope_sha256: Hash | None = None
    # Only rules with an explicit prerequisite can support a scoped negative.
    rule_id: Literal["WEIGHT_OUTSIDE_MANIFEST", "WEIGHT_DECLARED_TENSOR_MISSING"] | None = None

    @model_validator(mode="after")
    def check_rule(self) -> Self:
        if self.rule_id is not None and (
            self.domain != "weight_whitebox"
            or self.source != "local"
            or self.minimum_severity not in ("LOW", "MEDIUM")
        ):
            raise ValueError("Declaration rules require a local weight comparison at LOW or MEDIUM")
        return self


Policy = Annotated[Refusal | Adapter | Published | Signal, Field(discriminator="task")]


def methods(policy: Policy) -> tuple[str, ...]:
    if isinstance(policy, Refusal):
        return (BASELINE, CANDIDATE)
    if isinstance(policy, Adapter):
        return (METHOD,)
    if isinstance(policy, Published):
        return ("published_measurement_replay_v1",)
    return ("original_report_signal_v1",)


class Truth(Strict):
    id: Identifier
    group: Identifier
    stratum: Identifier
    label: Label
    votes: list[Label] | None = Field(default=None, min_length=2, max_length=2)


class Case(Truth):
    response: str | None = Field(default=None, max_length=MAX_RESPONSE)
    value: float | None = Field(default=None, ge=0)
    artifact: str | None = Field(default=None, max_length=512)
    sha256: Hash | None = None


def validate_truth(rows: list[Truth]) -> None:
    if len({r.id for r in rows}) != len(rows):
        raise ValueError("Duplicate case identifier")
    if len({r.stratum for r in rows}) > MAX_STRATA:
        raise ValueError("Too many strata")


class Manifest(Strict):
    schema_version: Literal["study-1"]
    study: Identifier
    policy: Policy
    cases: list[Case] = Field(min_length=1, max_length=MAX_ROWS)

    @model_validator(mode="after")
    def check_inputs(self) -> Self:
        validate_truth(self.cases)
        required = (
            {"response"}
            if isinstance(self.policy, Refusal)
            else ({"value"} if isinstance(self.policy, Published) else {"artifact", "sha256"})
        )
        for row in self.cases:
            present = {k for k in ("response", "value", "artifact", "sha256") if getattr(row, k) is not None}
            if present != required:
                raise ValueError("One input kind is required for the study protocol")
        return self


class Sample(Strict):
    token: OpaqueId
    sha256: Hash
    size: int = Field(ge=0, le=256 * 1024**2)


class Assignment(Strict):
    sample: Sample
    truth: Truth
    source_sha256: Hash
    scan_identity_sha256: Hash | None = None


def check_samples(rows: list[Sample]) -> None:
    tokens = [r.token for r in rows]
    if tokens != sorted(set(tokens)):
        raise ValueError("Sample identifiers must be unique and sorted")
    if sum(r.size for r in rows) > MAX_TOTAL:
        raise ValueError("Study input budget exceeded")


class Blind(Strict):
    schema_version: Literal["blind-1"]
    policy: Policy
    method_sha256: Hash
    commitment: Hash
    samples: list[Sample] = Field(min_length=1, max_length=MAX_ROWS)

    @model_validator(mode="after")
    def validate_samples(self) -> Self:
        check_samples(self.samples)
        return self


class Key(Strict):
    schema_version: Literal["key-1"]
    study: Identifier
    policy: Policy
    salt: Hash
    manifest_sha256: Hash
    method_sha256: Hash
    assignments: list[Assignment] = Field(min_length=1, max_length=MAX_ROWS)

    @model_validator(mode="after")
    def validate_key(self) -> Self:
        check_samples([a.sample for a in self.assignments])
        validate_truth([a.truth for a in self.assignments])
        return self

    def blind(self) -> Blind:
        return Blind(
            schema_version="blind-1",
            policy=self.policy,
            method_sha256=self.method_sha256,
            commitment=digest(encode(self)),
            samples=[row.sample for row in self.assignments],
        )


class Observation(Strict):
    prediction: Observed
    value: float | None = Field(default=None, ge=0)
    reason: (
        Literal[
            "empty_response",
            "unsupported_adapter",
            "numeric_error",
            "no_dispersion",
            "layout_mismatch",
            "incomplete_scan",
            "incompatible_scan",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_prediction(self) -> Self:
        if (self.prediction == "abstain") != bool(self.reason) or (self.reason and self.value is not None):
            raise ValueError("Abstention reason or prediction is inconsistent")
        return self


class Prediction(Strict):
    token: OpaqueId
    outputs: dict[Identifier, Observation] = Field(min_length=1, max_length=2)


class Predictions(Strict):
    schema_version: Literal["predictions-1"]
    bundle_sha256: Hash
    tool_version: Identifier
    method_sha256: Hash
    rows: list[Prediction] = Field(min_length=1, max_length=MAX_ROWS)


T = TypeVar("T", bound=BaseModel)


def parse(cls: type[T], raw: bytes) -> T:
    try:
        return cls.model_validate(strict_json(raw))
    except (ValueError, ValidationError, OverflowError, RecursionError) as exc:
        # Pydantic paths and input values may themselves contain private material.
        raise ValueError(f"Invalid {cls.__name__} file. Check schema, IDs and bounds") from exc


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(obj: BaseModel | dict[str, Any]) -> bytes:
    data = obj.model_dump(mode="json", exclude_none=True) if isinstance(obj, BaseModel) else obj
    raw = (
        json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    if len(raw) > MAX_JSON:
        raise ValueError("Benchmark JSON exceeds size limit")
    return raw
