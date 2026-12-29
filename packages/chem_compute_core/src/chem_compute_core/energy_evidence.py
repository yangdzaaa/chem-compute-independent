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


def energy_evidence_issue(data: Mapping[str, object]) -> str | None:
    """Preserve explicit failures in either receipt format, including conflicts.

    Plain signed components need no invented convergence record. A supplied
    numerical assessment must confirm the electronic result. Static calculations
    can report a null ionic flag, but a relaxation requires a converged geometry.
    """
    if data.get("blockers"):
        return "source_blocked:" + str(data["blockers"])
    if data.get("missing_output") or data.get("output_present", True) is not True:
        return "missing_static_output"
    if (
        any(data.get(k, True) is not True
            for k in ("electronic_converged", "last_cycle_converged", "scf_converged"))
        or str(data.get("scf_status", "converged")).strip().lower() != "converged"
    ):
        return "electronic_not_converged"
    relaxation = str(data.get("stage", "")).strip().lower() in {"relax", "relaxation", "optimization"}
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
    if any(data.get(k, True) is not True for k in ("verified", "identity_valid")) or any(
        str(data.get(key, "")).strip().upper() in {
            "BLOCK", "BLOCKED", "FAIL", "FAILED", "REJECTED", "ERROR", "COMPLETED_UNVERIFIED",
        }
        for key in ("scientific_gate_status", "status")
    ):
        return "periodic_source_not_verified"
    if data.get("dissociated") or data.get("excluded_from_target"):
        return "target_species_changed"
    return None
