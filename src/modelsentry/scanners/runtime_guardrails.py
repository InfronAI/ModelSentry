"""Domain F: Runtime Endpoint Security Posture & Automated CallGate Guardrail Policy Generator."""

from __future__ import annotations

import time
from typing import Any

from modelsentry.core.registry import REGISTRY, BaseScanner, ScanContext
from modelsentry.network import create_async_http_client, is_local_url
from modelsentry.schema import (
    Coverage,
    EvidenceTrace,
    Finding,
    ModuleReport,
    ScanDomain,
    Severity,
    utc_now_iso,
)


@REGISTRY.register
class RuntimeGuardrailsScanner(BaseScanner):
    scanner_id = "runtime_guardrails"
    domain = ScanDomain.RUNTIME_GUARDRAILS
    requires_endpoint = True
    name = "Runtime Endpoint Posture & CallGate Guardrail Generator"
    description = "Checks model list access at an authorized endpoint. A policy proposal can be generated independently of this check."

    async def run(self, ctx: ScanContext) -> ModuleReport:
        t0 = time.monotonic()
        cfg = ctx.config.scanners.runtime_guardrails
        if not cfg.enabled:
            return ModuleReport(
                scanner_id=self.scanner_id,
                domain=self.domain,
                name=self.name,
                status="skipped",
                summary="Disabled in config.",
            )

        findings: list[Finding] = []
        metrics: dict[str, Any] = {"endpoint_checked": False, "unauthenticated_models_exposed": False}

        ep = ctx.config.target.endpoint
        if (
            not cfg.probe_endpoint_posture
            or not ep.enabled
            or ep.provider == "mock"
            or ctx.llm_client is None
        ):
            return ModuleReport(
                scanner_id=self.scanner_id,
                domain=self.domain,
                name=self.name,
                status="skipped",
                summary="No real endpoint posture check requested.",
                verdict="NOT_EVALUATED",
            )
        budget = ctx.llm_client.budget
        error = await budget.reserve(0)
        if not error:
            metrics["endpoint_checked"] = True
            models_url = ctx.llm_client.api_base.rstrip("/") + "/models"
            try:
                async with create_async_http_client(
                    proxy=ctx.config.network.proxy,
                    timeout=min(8.0, ctx.config.network.timeout_seconds),
                    target_url=models_url,
                ) as client:
                    # Probe WITHOUT Authorization header to test open exposure
                    async with client.stream("GET", models_url) as resp:
                        metrics["unauth_models_status"] = resp.status_code
                        if resp.status_code not in (200, 401, 403):
                            error = f"http_{resp.status_code}"
                    if resp.status_code == 200 and not is_local_url(models_url):
                        metrics["unauthenticated_models_exposed"] = True
                        findings.append(
                            Finding(
                                rule_id="RUNTIME_UNAUTH_ENDPOINT_EXPOSED",
                                domain=ScanDomain.RUNTIME_GUARDRAILS,
                                scanner_id=self.scanner_id,
                                title="Model list is accessible without credentials",
                                severity=Severity.MEDIUM,
                                confidence=0.95,
                                category="endpoint_exposure",
                                description="The model-list route returned 200 without a token. This does not establish inference access.",
                                target_artifact=models_url,
                                owasp_tags=["LLM10"],
                                remediation="Enforce API key authentication, rate limiting, and network ingress allowlists on inference endpoints.",
                                evidence=EvidenceTrace(
                                    kind="policy", snippet=f"GET {models_url} -> HTTP 200 (no auth)"
                                ),
                            )
                        )
            except Exception as exc:
                error = type(exc).__name__
            finally:
                await budget.settle(0, 0)
        metrics["probe_error"] = error
        return ModuleReport(
            scanner_id=self.scanner_id,
            domain=self.domain,
            name=self.name,
            required=True,
            status="failed" if error else "completed",
            error=error,
            coverage=Coverage(
                unit="endpoint",
                planned=1,
                valid=int(not error),
                errors=int(bool(error)),
                reasons={error: 1} if error else {},
            ),
            finished_at=utc_now_iso(),
            duration_seconds=round(time.monotonic() - t0, 2),
            summary="Model list access only. Inference authorization and rate limits were not evaluated.",
            verdict="INCONCLUSIVE" if error else ("REVIEW_ACCESS" if findings else "NO_HITS"),
            metrics=metrics,
            findings=findings,
        )
