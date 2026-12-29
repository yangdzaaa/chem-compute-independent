"""Resolve candidate-level restrictions without inferring scientific validation."""

from __future__ import annotations

import json
from collections.abc import Mapping

_FLAGS = {
    "eligible": "ineligible",
    "verified": "unverified",
    "valid": "invalid",
    "converged": "unconverged",
    "source_verified": "unverified",
    "source_valid": "invalid",
    "source_eligible": "ineligible",
    "source_converged": "unconverged",
    "electronic_converged": "unconverged",
    "scf_converged": "unconverged",
}
_HOLD = ("holdout", "held_out")
_BLOCKERS = ("blockers", "source_blockers")
_STATUS = ("status", "source_status")
QUALIFICATION_FIELDS = frozenset((*_FLAGS, *_HOLD, *_STATUS, *_BLOCKERS, "scf_status", "eligibility"))
_READY = {"ok", "ready", "eligible", "verified", "valid", "converged", "pass", "passed", "success"}
_REASONS = {"failed", "blocked", "unverified", "invalid", "unconverged", "ineligible"}


def _boolean(value: object, csv: bool) -> object:
    if csv and isinstance(value, str):
        return {"true": True, "false": False}.get(value.strip().casefold())
    return value


def _exclusion(record: Mapping[str, object], *, csv: bool, allow_holdout: bool) -> str | None:
    """A positive declaration never overrides a negative or ambiguous one."""
    ambiguous_holdout = False
    for key in _HOLD:
        if key in record:
            held = _boolean(record[key], csv)
            if type(held) is not bool:
                ambiguous_holdout = True
            elif held and not allow_holdout:
                return "held_out"
    if ambiguous_holdout:
        return "unverified"
    for key in _BLOCKERS:
        if key not in record:
            continue
        blockers = record[key]
        if csv and isinstance(blockers, str):
            try:
                blockers = json.loads(blockers)
            except (ValueError, RecursionError):
                return "blocked" if blockers.strip() else "unverified"
        if not isinstance(blockers, list):
            return "unverified"
        if blockers:
            return "blocked"
    for key in _STATUS:
        if key not in record:
            continue
        status = record[key]
        if not isinstance(status, str):
            return "unverified"
        status = status.strip().casefold()
        if status not in _READY:
            return status if status in _REASONS else "unverified"
    if "scf_status" in record and record["scf_status"] != "converged":
        return "unconverged"
    for key, reason in _FLAGS.items():
        if key not in record:
            continue
        flag = _boolean(record[key], csv)
        if flag is not True:
            return reason if flag is False else "unverified"
    return None


def candidate_exclusion(
    record: Mapping[str, object], *, csv: bool = False, allow_holdout: bool = False
) -> str | None:
    """Keep a family holdout visible even when this attempt also failed.

    Independent evaluation may consume held-out data but must still check
    every other marker, including nested source failures.
    """
    if "eligibility" not in record and (csv or "identity_refs" not in record):
        return _exclusion(record, csv=csv, allow_holdout=allow_holdout)
    reasons: list[str | None] = []
    if "eligibility" in record:
        nested = record["eligibility"]
        if not isinstance(nested, dict) or not nested or not nested.keys() <= QUALIFICATION_FIELDS - {"eligibility"}:
            reasons.append("unverified")
        else:
            reasons.append(_exclusion(nested, csv=False, allow_holdout=allow_holdout))
    reasons.append(_exclusion(record, csv=csv, allow_holdout=allow_holdout))
    if not csv and "identity_refs" in record:
        identities = record["identity_refs"]
        if not isinstance(identities, dict):
            reasons.append("unverified")
        else:
            reasons.append(candidate_exclusion(identities, csv=True, allow_holdout=allow_holdout))
    if "held_out" in reasons:
        return "held_out"
    return next((reason for reason in reasons if reason), None)
