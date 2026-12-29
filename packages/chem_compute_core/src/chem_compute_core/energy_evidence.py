"""Shared evidence checks for deriving metrics from reported energies."""
from __future__ import annotations

from collections.abc import Mapping


def endpoint_preserved(identity: Mapping[str, object], *, require_complete: bool) -> bool:
    """Older project summaries may only contain hashes. Never ignore contradictions."""
    expected = {
        "classification": "intact", "retain_original_label": True,
        "original_species_status": "declared_checks_passed",
        "changes": [], "evidence_gaps": [], "geometry_blockers": [],
    }
    for key, value in expected.items():
        if key not in identity and not require_complete:
            continue
        actual = identity.get(key)
        if type(actual) is not type(value) or actual != value:
            return False
    return True


def species_metric_issue(state: Mapping[str, object]) -> str | None:
    """Do not discard species evidence when handing component rows to a solver."""
    pending = [state]
    seen = set()
    while pending:
        record = pending.pop()
        if id(record) in seen:
            continue
        seen.add(id(record))
        if issue := _species_issue(record):
            return issue
        for key in ("scientific_assessment", "parsed", "source"):
            child = record.get(key)
            if isinstance(child, Mapping):
                pending.append(child)
    return None


def _species_issue(state: Mapping[str, object]) -> str | None:
    keys = {"original_species_status", "retain_original_label", "endpoint_identity",
            "original_species_metric_eligible", "project_original_species_metric_eligible", "endpoint_structure"}
    if keys.isdisjoint(state):
        return None
    endpoint = state.get("endpoint_identity")
    if not isinstance(endpoint, dict) or not endpoint_preserved(endpoint, require_complete=True):
        return "target_species_changed_or_unverified"
    if (state.get("original_species_status", "declared_checks_passed") != "declared_checks_passed"
            or state.get("retain_original_label", True) is not True
            or state.get("original_species_metric_eligible") is not True
            or state.get("project_original_species_metric_eligible", True) is not True):
        return "original_species_metric_ineligible"
    if "endpoint_structure" in state:
        structure = state["endpoint_structure"]
        if (not isinstance(structure, dict) or structure.get("matches_output_frame") is not True
                or not structure.get("sha256") or structure["sha256"] != endpoint.get("source_poscar_sha256")):
            return "endpoint_structure_mismatch"
    return None


# Source status is distinct from a scheduler snapshot and from permission to
# publish. Some consumers have their own stricter gate (e.g. NEB requires pass).
_COMPLETED = frozenset({
    "accepted", "ok", "complete", "completed", "computed", "converged", "pass",
    "passed", "qualified", "success", "succeeded", "successful", "verified",
    "review", "used", "parsed", "valid",
})
_EVIDENCE_FIELDS = ("scientific_assessment", "parsed", "summary", "electronic", "gate", "numerical_convergence")


def energy_evidence_issue(data: Mapping[str, object], *, allow_dissociation: bool = False) -> str | None:
    """Preserve explicit failures in either receipt format, including conflicts.

    Plain signed components need no invented convergence record. A supplied
    numerical assessment must confirm the electronic result. Static calculations
    can report a null ionic flag, but a relaxation requires a converged geometry.
    """
    # Only follow assessments of this quantity. A retry, sibling candidate or
    # independent diagnostic can have a different lifecycle.
    stack = [(data, False, False)]
    seen: set[tuple[int, bool, bool]] = set()
    while stack:
        record, relaxation, numerical = stack.pop()
        key = (id(record), relaxation, numerical)
        if key in seen:
            continue
        seen.add(key)
        relaxation = relaxation or str(record.get("stage", "")).strip().lower() in {
            "relax", "relaxation", "optimization",
        }
        if issue := _record_issue(record, relaxation, allow_dissociation):
            return issue
        # VASP uses electronic.source for output-file integrity. Other
        # producers use a plain source label, which is not a receipt.
        source = record.get("source")
        if isinstance(source, Mapping):
            stack.append((source, relaxation, False))
        for field in _EVIDENCE_FIELDS:
            if field not in record or (numerical and field == "electronic"):
                continue
            child = record[field]
            if not isinstance(child, Mapping):
                return "periodic_source_not_verified"
            stack.append((child, relaxation, field == "numerical_convergence"))
    return None


def _record_issue(data: Mapping[str, object], relaxation: bool, allow_dissociation: bool) -> str | None:
    if data.get("blockers"):
        return "source_blocked:" + str(data["blockers"])
    if data.get("missing_output") or data.get("output_present", True) is not True:
        return "missing_static_output"
    if (data.get("truncated") or data.get("error_markers")
            or any(data.get(k, True) is not True for k in ("result_readable", "completed", "source_unchanged"))):
        return "incomplete_static_output"
    if (
        any(data.get(k, True) is not True
            for k in ("electronic_converged", "last_cycle_converged", "all_cycles_converged", "scf_converged"))
        or str(data.get("scf_status", "converged")).strip().lower() != "converged"
    ):
        return "electronic_not_converged"
    if "numerical_convergence" in data:
        assessment = data["numerical_convergence"]
        if not isinstance(assessment, Mapping) or assessment.get("electronic") is not True:
            return "electronic_not_converged"
        ionic = assessment.get("ionic")
        if ionic is not True and (relaxation or ionic is not None):
            return "source_not_converged"
    ionic = data.get("ionic_converged", True)
    if ionic is not True and (relaxation or ionic is not None):
        return "source_not_converged"
    if any(data.get(k, True) is not True for k in ("converged", "optimization_converged", "normal_termination")):
        return "source_not_converged"
    if not _status_valid(data) or any(data.get(k, True) is not True for k in ("verified", "identity_valid")):
        return "periodic_source_not_verified"
    if (not allow_dissociation and data.get("dissociated")) or data.get("excluded_from_target"):
        return "target_species_changed"
    return None


def _status_valid(data: Mapping[str, object]) -> bool:
    for key in ("status", "scientific_gate_status", "gate_status", "source_status"):
        if key not in data or (key == "source_status" and data[key] is None):
            continue
        value = data[key]
        if not isinstance(value, str) or value.strip().casefold() not in _COMPLETED:
            return False
    return True
