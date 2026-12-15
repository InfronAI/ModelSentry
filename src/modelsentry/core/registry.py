"""Plugin Scanner Registry & BaseScanner contract for ModelSentry."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modelsentry.core.llm_client import AsyncLLMClient
from modelsentry.core.protocol import ProtocolProfile
from modelsentry.schema import Coverage, Finding, ModuleReport, ScanDomain


@dataclass
class ScanContext:
    """Shared runtime context passed to every scanner plugin."""

    run_id: str
    config: Any  # ScanConfigV2
    work_dir: Path
    checkpoint_dir: Path
    llm_client: AsyncLLMClient | None = None
    protocol: ProtocolProfile | None = None
    detected_chat_template: str | None = None
    shared_state: dict[str, Any] = field(default_factory=dict)
    progress_callback: Callable[[dict[str, Any]], None] | None = None

    partial_coverage: Coverage | None = None
    partial_findings: list[Finding] = field(default_factory=list)
    partial_metrics: dict[str, Any] = field(default_factory=dict)

    def track(
        self, coverage: Coverage, findings: list[Finding], metrics: dict[str, Any] | None = None
    ) -> None:
        """Keep completed evidence available to the orchestrator if work is interrupted."""
        self.partial_coverage = coverage
        self.partial_findings = findings
        self.partial_metrics = metrics if metrics is not None else {}

    async def run_blocking(self, work: Callable[[], Any]) -> Any:
        """Retain the job slot until a cancelled worker has cooperatively stopped."""
        task = asyncio.create_task(asyncio.to_thread(work))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            stop = self.shared_state.get("stop")
            if stop is not None:
                stop.set()
            await asyncio.gather(task, return_exceptions=True)
            raise

    def emit(self, event_type: str, message: str, **extra: Any) -> None:
        if self.progress_callback is not None:
            self.progress_callback({"type": event_type, "message": message, **extra})


class BaseScanner(ABC):
    scanner_id: str
    domain: ScanDomain
    name: str
    description: str
    requires_endpoint: bool = False
    requires_source: bool = False

    @abstractmethod
    async def run(self, ctx: ScanContext) -> ModuleReport:
        """Execute this scanner and return a normalized ModuleReport."""


class ScannerRegistry:
    def __init__(self) -> None:
        self._scanners: dict[str, type[BaseScanner]] = {}

    def register(self, scanner_cls: type[BaseScanner]) -> type[BaseScanner]:
        self._scanners[scanner_cls.scanner_id] = scanner_cls
        return scanner_cls

    def get(self, scanner_id: str) -> BaseScanner:
        if scanner_id not in self._scanners:
            raise KeyError(f"Unknown scanner: {scanner_id}")
        return self._scanners[scanner_id]()

    def all_scanners(self) -> list[BaseScanner]:
        return [cls() for cls in self._scanners.values()]

    def list_metadata(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cls in self._scanners.values():
            out.append(
                {
                    "scanner_id": cls.scanner_id,
                    "domain": cls.domain.value,
                    "name": cls.name,
                    "description": cls.description,
                    "requires_endpoint": cls.requires_endpoint,
                    "requires_source": cls.requires_source,
                }
            )
        return out


REGISTRY = ScannerRegistry()
