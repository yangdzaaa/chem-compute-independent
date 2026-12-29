"""Consume benchmark results using the same restrictions as queue feedback."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from chem_compute_core.candidate_eligibility import QUALIFICATION_FIELDS, candidate_exclusion

from chem_compute_ml.grouped_regression import missing_group_label

PARENT_KEYS = ("parent_ref", "parent_id")
_REFERENCE_FLAGS = (QUALIFICATION_FIELDS - {"valid", "eligible"}) | {"identity_refs"}


def verified_identifier(value: str) -> str:
    """Use the same missing-value convention as grouped training (Na is a valid ID)."""
    if missing_group_label(value) or not value.isprintable():
        raise ValueError("identifier must not be a placeholder or contain control characters")
    return value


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
                if (
                    not isinstance(text, str) or text != text.strip()
                    or not text.isprintable() or missing_group_label(text)
                ):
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
        if rejection := batch or candidate_exclusion(row):
            return rejection
        return "unverified" if partial and "status" not in row else None

    return reason
