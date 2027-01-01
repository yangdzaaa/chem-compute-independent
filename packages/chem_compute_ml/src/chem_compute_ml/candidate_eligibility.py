"""Consume benchmark results using the same restrictions as queue feedback."""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Iterable, Mapping
from sys import float_info
from typing import Annotated, TypeGuard

from chem_compute_core.candidate_eligibility import QUALIFICATION_FIELDS, candidate_exclusion
from pydantic import BeforeValidator

MISSING_GROUP_LABELS = frozenset({"", "?", "unknown", "n/a", "none", "nan", "null", "<na>"})
_INVISIBLE_MARKS = re.compile("[\u034f\u180b-\u180f\ufe00-\ufe0f\U000e0100-\U000e01ef]")
PARENT_KEYS = ("parent_ref", "parent_id")
_REFERENCE_FLAGS = (QUALIFICATION_FIELDS - {"valid", "eligible"}) | {"identity_refs"}


def _literal_key(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str) and value == value.strip() and value.isprintable()
        and (value.isascii() or _INVISIBLE_MARKS.search(value) is None)
    )


def missing_group_label(value: str | None) -> bool:
    """Only placeholders ignore case. Keep actual labels (including Na) exact."""
    return not is_identifier(value)


def is_identifier(value: object) -> TypeGuard[str]:
    return _literal_key(value) and value.casefold() not in MISSING_GROUP_LABELS


def _preserve_group_key(value: object) -> str:
    if not _literal_key(value):
        raise ValueError("invalid_group_identity: expected a trimmed, printable key")
    return value


def verified_identifier(value: object) -> str:
    if not is_identifier(value):
        raise ValueError("identifier must be trimmed and not a placeholder or contain control characters")
    return value


# The regression models otherwise strip whitespace before matching labels.
ExactIdentifier = Annotated[str, BeforeValidator(verified_identifier)]
# Preserve explicit missing markers until the group-aware checks can protect
# linked holdouts, exclude individual rows or report a missing observation.
GroupKey = Annotated[str, BeforeValidator(_preserve_group_key)]


def candidate_reference(row: Mapping[str, object]) -> str:
    """Never normalize a key shared by a score, a price and a later label."""
    try:
        ref = verified_identifier(row.get("candidate_ref"))
    except ValueError as exc:
        raise ValueError("candidate_ref must be a trimmed, printable, non-placeholder identifier") from exc
    identities = row.get("identity_refs")
    if isinstance(identities, dict) and identities.get("candidate_ref", ref) != ref:
        raise ValueError("candidate_ref disagrees with identity_refs")
    return ref


def selection_exclusion(row: Mapping[str, object]) -> str | None:
    """Keep qualification flags and exact identity fields distinct in transferred rows."""
    if reason := candidate_exclusion(row):
        return reason
    identities = row.get("identity_refs")
    if isinstance(identities, dict):
        for field, value in identities.items():
            if field not in QUALIFICATION_FIELDS and not is_identifier(value):
                return "unverified"
    return None


def finite_number(value: object) -> TypeGuard[int | float]:
    """Check JSON numbers, including integers too large for a float conversion."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and -float_info.max <= value <= float_info.max
    )


def validate_uncertainty(value: object) -> None:
    if not finite_number(value) or value < 0:
        raise ValueError("candidate uncertainty must be non-negative finite numeric data")


def reference_exclusion(row: Mapping[str, object]) -> str | None:
    """A rejected structure can be a valid observation in a holdout audit.

    Distinguish selection decisions from a failed or unverified calculation.
    Existing energy comparisons also use 'executed' alongside SCF evidence.
    """
    if _REFERENCE_FLAGS.isdisjoint(row):
        return None
    evidence = {
        key: row[key] for key in _REFERENCE_FLAGS.intersection(row)
        if not (key == "status" and row[key] == "executed")
    }
    return candidate_exclusion(evidence, allow_holdout=True)


def candidate_parent(*records: Mapping[str, object]) -> str | None:
    """Return None when unspecified and an empty marker for an unverifiable declaration."""
    parents: set[str] = set()
    missing = False
    for record in records:
        for obj in (record, record.get("identity_refs")):
            if not isinstance(obj, dict):
                continue
            for key in PARENT_KEYS:
                if key not in obj:
                    continue
                text = obj[key]
                if not is_identifier(text):
                    missing = True
                else:
                    parents.add(text)
    if len(parents) > 1 or (parents and missing):
        raise ValueError("candidate parent_ref and parent_id declarations disagree")
    return "" if missing else next(iter(parents), None)


def protect_siblings(parents: Mapping[str, str], withheld: dict[str, str]) -> None:
    """A holdout applies to the family. A failed calculation affects only that attempt."""
    held = {parent for ref, parent in parents.items() if withheld.get(ref) == "held_out"}
    if held:
        for ref, parent in parents.items():
            if parent in held:
                withheld.setdefault(ref, "held_out")


def benchmark_filter(payload: Mapping[str, object]) -> Callable[[Mapping[str, object]], str | None]:
    """Partial worker batches require an explicit result status on each survivor."""
    status = payload.get("status")
    partial = isinstance(status, str) and status.strip().casefold() in ("partial", "partial_failed")
    batch = candidate_exclusion({k: v for k, v in payload.items() if k != "status"} if partial else payload)

    def reason(row: Mapping[str, object]) -> str | None:
        if rejection := batch or selection_exclusion(row):
            return rejection
        return "unverified" if partial and "status" not in row else None

    return reason


def family_review(
    status: str, budget: int, ranked_ids: Iterable[str], eligible: Mapping[str, Hashable],
) -> tuple[str, list[str]]:
    """Unit-cost review only. Families must include links beyond the ranked subset."""
    if not budget:
        return "budget_exhausted", []
    if status != "requires_independent_evidence":
        return status, []
    selected = []
    seen = set()
    for key in ranked_ids:
        if key not in eligible or eligible[key] in seen:
            continue
        seen.add(eligible[key])
        selected.append(key)
        if len(selected) == budget:
            break
    return ("review_only" if selected else "no_eligible_family"), selected
