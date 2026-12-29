"""Shared evidence checks for deriving metrics from reported energies."""
from __future__ import annotations

import math
from collections.abc import Mapping
from sys import float_info
from typing import TypeGuard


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


def energy_source_layers(node: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Selected quantity only, excluding historical attempts and sibling observations."""
    layers = [node]
    seen = {id(node)}
    for layer in layers:
        for key in ("parsed", "energy_source", "source", "scientific_assessment"):
            child = layer.get(key)
            if isinstance(child, Mapping) and id(child) not in seen:
                seen.add(id(child))
                layers.append(child)
    return layers


def same_evidence_value(expected: object, actual: object) -> bool:
    """Nested atom orders and boolean constraint masks must not compare True equal to 1."""
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(
            same_evidence_value(left, right) for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, dict):
        return isinstance(actual, dict) and expected.keys() == actual.keys() and all(
            same_evidence_value(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    return expected == actual


def species_metric_issue(state: Mapping[str, object]) -> str | None:
    """Do not discard species evidence when handing component rows to a solver."""
    for record in energy_source_layers(state):
        if issue := _species_issue(record):
            return issue
    return None


def _species_issue(state: Mapping[str, object]) -> str | None:
    if state.get("geometry_changed", False) is not False:
        # A vertical comparison needs the same frame. After a relaxation,
        # motion alone does not establish whether the species changed.
        if state.get("stage") in ("static", "vertical") or state.get("vertical") is True:
            return "endpoint_structure_mismatch"
        trajectory = state.get("trajectory")
        if ("endpoint_identity" not in state and state.get("species_preserved") is not True
                and not (isinstance(trajectory, Mapping) and trajectory.get("identity") == "graph_preserved"
                         and trajectory.get("retain_original_label") is True)):
            return "target_species_changed_or_unverified"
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
_EVIDENCE_FIELDS = (
    "scientific_assessment", "parsed", "summary", "electronic", "gate", "numerical_convergence",
    "electronic_cycles", "numerical_evidence", "final_evidence",
)


def _nonnegative(value: object) -> TypeGuard[float]:
    return (type(value) is int or type(value) is float) and 0 <= value <= float_info.max


def _force_issue(record: Mapping[str, object], relaxation: bool) -> str | None:
    """Use the final active force, never a raw maximum or an earlier complete step."""
    criterion = record.get("force_criterion_status")
    if criterion in ("not_applicable", "not_applicable_to_aimd"):
        # Positive EDIFFG, static and AIMD outputs need not have a force criterion.
        if not relaxation:
            return None
    elif "force_criterion_status" in record and criterion not in ("below_threshold", "met"):
        return "force_criterion_not_confirmed"
    elif not relaxation and criterion is None:
        return None
    if (record.get("newer_force_block_incomplete") or record.get("latest_force_block_complete", True) is not True):
        return "final_force_block_incomplete"
    if "ionic_stop" in record:
        stop = record["ionic_stop"]
        if not isinstance(stop, Mapping) or any(
            stop.get(key) is not True for key in ("final_accuracy", "final_force_seen")
        ):
            return "final_ionic_step_not_converged"
    step = record.get("final_ionic_step")
    if isinstance(step, Mapping) and any(
        step.get(k, True) is not True for k in ("force_table_complete", "force_table_is_final", "ionic_accuracy_reached")
    ):
        return "final_ionic_step_not_converged"
    # The assessment puts the cutoff at the top and force in summary.
    # Status views can instead carry one or both in numerical_evidence.
    # Do not mix in retry history, other stages, or the raw Cartesian force.
    views = [record]
    for key in ("summary", "numerical_evidence", "numerical_convergence", "final_evidence"):
        child = record.get(key)
        if isinstance(child, Mapping):
            views.append(child)
    for source in views:
        ratio = source.get("force_to_threshold_ratio")
        if ratio is not None and (not _nonnegative(ratio) or ratio >= 1):
            return "force_criterion_not_confirmed"
    for source in views:
        limit = source.get("force_threshold_ev_per_ang")
        if limit is None:
            continue
        if not _nonnegative(limit) or limit == 0:
            return "invalid_force_threshold"
        # A separately declared scientific cap is inclusive. A negative
        # EDIFFG is strict and may have a different value in the same run.
        cap = source.get("force_threshold_source") == "scientific_spec"
        for observation in views:
            if "active_max_force_ev_per_ang" not in observation:
                continue
            force = observation["active_max_force_ev_per_ang"]
            if not _nonnegative(force) or force > limit or (force == limit and not cap):
                return "force_criterion_not_confirmed"
            for view in views:
                ratio = view.get("force_to_threshold_ratio")
                if (ratio is not None and view.get("force_threshold_ev_per_ang", limit) == limit
                        and _nonnegative(ratio)
                        and not math.isclose(force / limit, ratio, rel_tol=1e-9, abs_tol=1e-12)):
                    return "force_ratio_mismatch"
    return None


def energy_evidence_issue(data: Mapping[str, object], *, allow_dissociation: bool = False) -> str | None:
    """Preserve explicit failures in either receipt format, including conflicts.

    Plain signed components need no invented convergence record. A supplied
    numerical assessment must confirm the electronic result. Static calculations
    can report a null ionic flag, but a relaxation requires a converged geometry.
    """
    # Only follow assessments of this quantity. A retry, sibling candidate or
    # independent diagnostic can have a different lifecycle.
    stack = [(data, False, "")]
    seen: set[tuple[int, bool, str]] = set()
    while stack:
        record, relaxation, layer = stack.pop()
        key = (id(record), relaxation, layer)
        if key in seen:
            continue
        seen.add(key)
        relaxation = relaxation or str(record.get("stage", "")).strip().lower() in {
            "relax", "relaxation", "optimization",
        }
        if issue := _record_issue(record, relaxation, allow_dissociation, layer):
            return issue
        # VASP uses electronic.source for output-file integrity. Other
        # producers use a plain source label, which is not a receipt.
        for label in ("source", "energy_source"):
            source = record.get(label)
            if isinstance(source, Mapping):
                stack.append((source, relaxation, label))
            elif label == "energy_source" and label in record and (not isinstance(source, str) or not source.strip()):
                return "periodic_source_not_verified"
        for field in _EVIDENCE_FIELDS:
            if field not in record or (layer == "numerical_convergence" and field == "electronic"):
                continue
            child = record[field]
            if not isinstance(child, Mapping):
                return "periodic_source_not_verified"
            stack.append((child, relaxation, field))
    return None


def _record_issue(data: Mapping[str, object], relaxation: bool, allow_dissociation: bool, layer: str) -> str | None:
    if data.get("blockers"):
        return "source_blocked:" + str(data["blockers"])
    if data.get("missing_output") or data.get("output_present", True) is not True:
        return "missing_static_output"
    if "exit_code" in data and (type(data["exit_code"]) is not int or data["exit_code"] != 0):
        return "source_process_not_successful"
    if (data.get("truncated") or data.get("error_markers")
            or any(data.get(k, True) is not True for k in ("result_readable", "completed", "source_unchanged"))):
        return "incomplete_static_output"
    if (
        any(data.get(k, True) is not True
            for k in ("electronic_converged", "last_cycle_converged", "all_cycles_converged",
                      "all_electronic_cycles_converged", "scf_converged"))
        or str(data.get("scf_status", "converged")).strip().lower() != "converged"
        or data.get("electronic_status", "converged") not in ("converged", "criterion_observed")
    ):
        return "electronic_not_converged"
    if layer == "electronic_cycles":
        count = data.get("cycles", 1)
        if type(count) is not int or count < 1 or data.get("last_cycle_converged") is not True:
            return "electronic_not_converged"
    if issue := _force_issue(data, relaxation):
        return issue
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
    if any(data.get(k, True) is not True for k in (
        "converged", "numeric_converged", "optimization_converged", "normal_termination",
    )):
        return "source_not_converged"
    if not _status_valid(data, layer) or any(data.get(k, True) is not True for k in ("verified", "identity_valid")):
        return "periodic_source_not_verified"
    if (data.get("species_preserved", True) is not True or (not allow_dissociation and data.get("dissociated"))
            or data.get("excluded_from_target")):
        return "target_species_changed"
    return None


def _status_valid(data: Mapping[str, object], layer: str) -> bool:
    for key in ("status", "scientific_gate_status", "gate_status", "source_status"):
        if key not in data or (key == "source_status" and data[key] is None):
            continue
        value = data[key]
        if layer == "numerical_evidence" and key == "status" and value == "observed":
            continue
        if not isinstance(value, str) or value.strip().casefold() not in _COMPLETED:
            return False
    return True
