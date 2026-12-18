from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from ..schemas import AdapterResult, BatchReview, ReviewPacket


class SubmissionUncertain(RuntimeError):
    """The provider may have accepted work; reconciliation is required."""

    def __init__(self, message: str, *, remote_id: str | None = None):
        super().__init__(message)
        self.remote_id = remote_id


class PreSubmitFailure(RuntimeError):
    """A verified failure occurred before any generation request was posted."""


class ReviewRequired(RuntimeError):
    """A persisted review packet is waiting for a host-harness agent decision."""

    def __init__(self, request: Mapping[str, Any]):
        super().__init__("visual review by a host-harness agent is required")
        self.request = dict(request)


class GenerationAdapter(Protocol):
    name: str
    version: str

    def capabilities(self) -> set[str]: ...

    def execute(
        self,
        payload: Mapping[str, Any],
        *,
        staging_dir: Path,
        remote_id: str | None = None,
        on_remote_id: Callable[[str], None] | None = None,
    ) -> AdapterResult: ...

    def reconcile(
        self,
        payload: Mapping[str, Any],
        *,
        staging_dir: Path,
        remote_id: str | None = None,
    ) -> AdapterResult: ...


@dataclass(frozen=True)
class DecisionResponse:
    review: BatchReview
    provenance: dict[str, Any]
    raw_response: dict[str, Any]


class DecisionProvider(Protocol):
    name: str

    def inspect(self, packet: ReviewPacket) -> DecisionResponse: ...
