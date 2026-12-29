"""Consume benchmark results using the same restrictions as queue feedback."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from chem_compute_core.candidate_eligibility import candidate_exclusion


def benchmark_filter(payload: Mapping[str, object]) -> Callable[[Mapping[str, object]], str | None]:
    """Partial worker batches require an explicit result status on each survivor."""
    status = payload.get("status")
    partial = isinstance(status, str) and status.strip().casefold() in ("partial", "partial_failed")
    batch = candidate_exclusion({k: v for k, v in payload.items() if k != "status"} if partial else payload)

    def reason(row: Mapping[str, object]) -> str | None:
        if rejection := batch or candidate_exclusion(row):
            return rejection
        return "unverified" if partial and "status" not in row else None

    return reason
