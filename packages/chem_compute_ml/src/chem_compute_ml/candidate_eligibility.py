"""Resolve candidate-level restrictions without inferring scientific validation."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping

_FLAGS = {
    "eligible": "ineligible",
    "verified": "unverified",
    "valid": "invalid",
    "converged": "unconverged",
}
QUALIFICATION_FIELDS = frozenset((*_FLAGS, "status", "blockers", "eligibility"))
_READY = {"ok", "ready", "eligible", "verified", "valid", "converged", "pass", "passed", "success"}
_REASONS = {"failed", "blocked", "unverified", "invalid", "unconverged", "ineligible"}


def _exclusion(record: Mapping[str, object], *, csv: bool = False) -> str | None:
    """A positive declaration never overrides a negative or ambiguous one."""
    if "blockers" in record:
        blockers = record["blockers"]
        if csv and isinstance(blockers, str):
            try:
                blockers = json.loads(blockers)
            except (ValueError, RecursionError):
                return "blocked" if blockers.strip() else "unverified"
        if not isinstance(blockers, list):
            return "unverified"
        if blockers:
            return "blocked"
    if "status" in record:
        status = record["status"]
        if not isinstance(status, str):
            return "unverified"
        status = status.strip().casefold()
        if status not in _READY:
            return status if status in _REASONS else "unverified"
    for key, reason in _FLAGS.items():
        if key not in record:
            continue
        flag = record[key]
        if csv and isinstance(flag, str):
            flag = {"true": True, "false": False}.get(flag.strip().casefold())
        if flag is not True:
            return reason if flag is False else "unverified"
    return None


def candidate_exclusion(record: Mapping[str, object], *, csv: bool = False) -> str | None:
    if "eligibility" in record:
        nested = record["eligibility"]
        if not isinstance(nested, dict) or not nested or not nested.keys() <= QUALIFICATION_FIELDS - {"eligibility"}:
            return "unverified"
        if reason := _exclusion(nested):
            return reason
    if reason := _exclusion(record, csv=csv):
        return reason
    if not csv and "identity_refs" in record:
        identities = record["identity_refs"]
        if not isinstance(identities, dict):
            return "unverified"
        return candidate_exclusion(identities, csv=True)
    return None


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
