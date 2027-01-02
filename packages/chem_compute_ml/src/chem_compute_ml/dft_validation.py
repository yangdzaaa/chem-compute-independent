"""Explicitly mapped MLIP/DFT checks. Distances in Å, energies in eV, forces in eV/Å."""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping
from decimal import Decimal
from itertools import accumulate, pairwise
from math import fsum, hypot, isfinite, log, sqrt
from random import Random
from statistics import variance
from types import SimpleNamespace

import numpy as np
from ase.geometry import find_mic
from numpy.typing import NDArray
from scipy.stats import spearmanr

from chem_compute_ml.candidate_eligibility import (
    candidate_parent,
    is_identifier,
    reference_exclusion,
)
from chem_compute_ml.energy_ties import within_energy_limit
from chem_compute_ml.force_conventions import compatible_force_units
from chem_compute_ml.grouped_regression import missing_group_label
from chem_compute_ml.local_worker import finite_json_number
from chem_compute_ml.split_calibration import components


def _array(
    value: object, shape: tuple[int, ...], *, mask: bool = False,
    invalid: str = "nonnumeric_frame_component",
) -> NDArray[np.float64]:
    # Keep booleans distinct from 0/1 until we know this is a constraint mask.
    raw = np.asarray(value, dtype=object)
    if raw.shape != shape:
        raise ValueError("invalid_shape_or_nonfinite")
    accepted = (int, float, bool) if mask else (int, float)
    if any(type(item) not in accepted for item in raw.flat):
        raise ValueError(invalid)
    data = raw.astype(float)
    if not np.isfinite(data).all():
        raise ValueError("invalid_shape_or_nonfinite")
    return data


def _finite_scalar(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _check_active_vectors(
    side: str, frame: Mapping[str, object], supplied: NDArray[np.float64],
    projected: NDArray[np.float64], order: NDArray[np.intp] | None,
) -> None:
    """An active vector must already be in the allowed Cartesian subspace."""
    # This is a numerical roundoff check, independent of the user's sign and geometry cutoffs.
    if frame.get("force_basis") == "active" and not np.allclose(
        supplied, projected, atol=1e-10, rtol=1e-12
    ):
        raise ValueError(f"{side}_active_force_outside_allowed_subspace")
    companions = []
    if "active_forces_ev_per_angstrom" in frame:
        companions.append(("active", frame["active_forces_ev_per_angstrom"], projected))
    metrics = frame.get("force_metrics")
    if isinstance(metrics, dict):
        for basis, expected in (("raw", supplied), ("active", projected)):
            if basis == "raw" and frame.get("force_basis") == "active":
                continue
            part = metrics.get(basis)
            if isinstance(part, dict) and "forces" in part:
                companions.append((basis, part["forces"], expected))
    for basis, values, expected in companions:
        companion = _array(values, projected.shape, invalid="nonnumeric_force_component")
        if order is not None:
            companion = companion[order]
        if not np.allclose(companion, expected, atol=1e-10, rtol=1e-12):
            raise ValueError(f"{side}_inconsistent_{basis}_force_vectors")


def check_panel_constraints(
    rows: Iterable[Mapping[str, object]], vectors: Iterable[NDArray[np.float64]],
) -> list[NDArray[np.float64] | None]:
    """Check explicit constraints accompanying otherwise digest-bound ordered forces."""
    signature = None
    projections: list[NDArray[np.float64] | None] = []
    for frame, forces in zip(rows, vectors, strict=True):
        if "active_mask" not in frame:
            projections.append(None)
            continue
        mask = _array(frame["active_mask"], forces.shape, mask=True)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("invalid_active_mask")
        partial = np.any(mask != mask[:, :1])
        basis = frame.get("mask_basis") if partial else None
        if partial and basis not in ("cartesian", "direct"):
            raise ValueError("partial_mask_requires_explicit_basis")
        current = basis, mask.astype(bool).tobytes()
        if signature is not None and current != signature:
            raise ValueError("explicit_constraint_mismatch")
        signature = current
        projected = None
        if "active_forces_ev_per_angstrom" in frame or "force_metrics" in frame:
            if basis == "direct":
                geometry = frame.get("geometry")
                if not isinstance(geometry, dict):
                    raise ValueError("missing_direct_constraint_cell")
                cell = _array(geometry.get("cell_angstrom"), (3, 3))
                projected, = _project_direct(mask, cell, forces)
            else:
                projected = forces * mask
            _check_active_vectors("panel", frame, forces, projected, None)
        projections.append(projected)
    return projections


def _endpoint_label(key, value):
    if key == "site":
        # A multi-adsorbate site is unknown if any component is unlabelled.
        return _state_label(value)
    if key == "dissociated":
        return type(value) is bool
    if isinstance(value, str):
        return not missing_group_label(value)
    if isinstance(value, (list, dict)):
        return bool(value)
    return _finite_scalar(value)


STATE_FIELDS = ("charge", "magnetic_state", "multiplicity", "external_field", "special_electronic_state")


def prediction_element_issue(prediction: Mapping[str, object]) -> str | None:
    """Apply the same composition guard to direct scores and atom-mapped frames."""
    geometry = prediction.get("geometry")
    species = geometry.get("species") if isinstance(geometry, dict) else None
    for scope in (prediction, prediction.get("applicability"), prediction.get("state_capabilities")):
        if not isinstance(scope, dict):
            continue
        if scope.get("element_coverage") == "unsupported":
            return "unsupported_elements"
        if "supported_elements" in scope:
            supported = scope["supported_elements"]
            if not isinstance(species, list) or not species:
                return "unknown_species"
            if not isinstance(supported, list) or any(symbol not in supported for symbol in species):
                return "unsupported_elements"
    return None


def _state_label(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value) and all(is_identifier(k) and _state_label(v) for k, v in value.items())
    if isinstance(value, list):
        return bool(value) and all(_state_label(v) for v in value)
    if isinstance(value, str):
        return is_identifier(value) and value.casefold() not in {
            "uncontrolled", "unverified", "unsupported", "unspecified", "not_evaluated",
        }
    return _finite_scalar(value)


def electronic_checks(
    ml: Mapping[str, object], dft: Mapping[str, object], *, require_metadata: bool = True,
) -> dict[str, str]:
    """Check every declared condition before downgrading missing or uncontrolled state."""
    app = ml.get("applicability", {})
    caps = ml.get("state_capabilities", {})
    if not isinstance(app, dict) or not isinstance(caps, dict):
        raise ValueError("invalid_prediction_applicability")
    for key in ("weight_ref", "weights_sha256", "head"):
        if key in caps and key in ml and caps[key] != ml[key]:
            raise ValueError("model_capability_identity_conflict:" + key)
    limits = app.get("limitations", ())
    if not isinstance(limits, (tuple, list)) or any(not isinstance(x, str) for x in limits):
        raise ValueError("invalid_prediction_applicability")

    def supported(*keys: str, legacy: bool = False) -> bool:
        # Element coverage, or a positive flag in only one of two conflicting
        # receipts, is not evidence of conditioning on the requested state.
        claims = [scope[k] for scope in (app, caps) for k in keys if k in scope]
        return all(value == "supported" for value in claims) if claims else legacy

    spin_keys = ("explicit_spin_control", "magnetic_state_control")
    unsupported_spin = "magnetic_state_uncontrolled" in limits or not supported(*spin_keys, legacy=True)
    # Match local_catalog.select_local_model: any periodic axis means a
    # material. Cell dimensions alone say nothing about molecular boundaries.
    declared = {scope["boundary"] for scope in (app, caps) if scope.get("boundary") in ("molecule", "material")}
    observed = set()
    for frame in (ml, dft):
        geometry = frame.get("geometry")
        pbc = geometry.get("pbc") if isinstance(geometry, dict) else None
        if isinstance(pbc, (list, tuple)) and len(pbc) == 3 and all(type(v) is bool for v in pbc):
            observed.add("material" if any(pbc) else "molecule")
    conflicting_boundary = bool(declared) and len(declared | observed) > 1
    periodic = "material" in declared or "material" in observed
    charge_keys = ("nonzero_charge", "charged_periodic_cell") if periodic else ("nonzero_charge",)
    legacy = "applicability" not in ml and "state_capabilities" not in ml
    checks = {"boundary": "unverified"} if conflicting_boundary else {}
    for field in STATE_FIELDS:
        if field not in ml and field not in dft and not (
            require_metadata and field in ("charge", "magnetic_state")
        ):
            if field == "magnetic_state" and unsupported_spin:
                checks[field] = "uncontrolled"
            continue
        values = (ml.get(field), dft.get(field))
        if any(v is None or (isinstance(v, str) and not _state_label(v)) for v in values):
            checks[field] = "uncontrolled" if field == "magnetic_state" and unsupported_spin else "unverified"
        elif (
            (field == "charge" and not all(_finite_scalar(v) for v in values))
            or (field == "multiplicity" and any(type(v) is not int or v < 1 for v in values))
            or (field == "external_field" and not all(
                isinstance(v, list) and len(v) == 3 and all(_finite_scalar(x) for x in v) for v in values
            ))
        ):
            checks[field] = "invalid"
        elif not all(_state_label(v) for v in values):
            checks[field] = "unverified"
        elif field == "magnetic_state" and any(isinstance(v, (dict, list)) for v in values):
            # Atom order and the spin basis of local moments are not established
            # by matching JSON. Keep the force observations, not a spin claim.
            checks[field] = "unverified"
        elif values[0] != values[1]:
            checks[field] = "mismatched"
        elif conflicting_boundary:
            checks[field] = "unverified"
        elif field == "magnetic_state":
            label = str(values[0]).casefold().replace("-", "").replace("_", "").replace(" ", "")
            nonmagnetic = label in {"nonmagnetic", "unpolarized", "ispin=1", "nm", "0"}
            # Legacy collinear labels predate capability receipts. An explicit
            # vector-spin request cannot be inferred from a scalar label.
            old_label = legacy and "noncollinear" not in label
            if unsupported_spin or (not nonmagnetic and not supported(*spin_keys, legacy=old_label)):
                checks[field] = "uncontrolled"
            else:
                checks[field] = "matched"
        elif (
            (field == "multiplicity" and (
                "material" in declared or (values[0] != 1 and (periodic or not supported("open_shell_multiplicity")))
            ))
            or (field == "charge" and values[0] != 0 and (
                "periodic_charge_not_conditioned" in limits or not supported(*charge_keys, legacy=legacy)
            ))
            or (field == "external_field" and isinstance(values[0], list)
                and any(values[0]) and not supported("external_field"))
            or (field == "special_electronic_state" and not supported(field))
        ):
            checks[field] = "uncontrolled"
        else:
            checks[field] = "matched"
    return checks


def _cp2k_constraint_issue(dft):
    """A matching pair of final masks cannot clear a trajectory-wide veto."""
    if "cp2k_fixed_atoms" not in dft:
        return None
    native = dft["cp2k_fixed_atoms"]
    if isinstance(native, Mapping):
        if native.get("reason") in ("fixed_components_changed", "ordered_atoms_or_cell_changed"):
            return "dft_trajectory_constraint_conflict"
        if native.get("status") == "input_geometry_matched":
            try:
                shape = (len(dft["geometry"]["species"]), 3)
                actual = _array(native["active_mask"], shape, mask=True)
                declared = _array(dft["active_mask"], shape, mask=True)
            except (KeyError, ValueError, TypeError, OverflowError):
                return "unverified_dft_trajectory_constraints"
            if not np.array_equal(actual, declared):
                return "dft_trajectory_constraint_conflict"
            if native.get("atom_index_base") == 0 and native.get("mask_basis") == "direct":
                return None
    return "unverified_dft_trajectory_constraints"


def _dft_convergence_issue(dft, endpoint):
    """A converged SCF at a fixed geometry is not evidence of a relaxed basin."""
    # Accept the existing flat frame and VASP review/parse convergence records.
    # A generic converged=True cannot override a more specific failed check.
    if "scf" in dft and dft["scf"] != "converged":
        return "unverified_dft_endpoint_scf" if endpoint else "unverified_dft_scf"
    ionic = []
    has_electronic = "scf" in dft
    for source, electronic_key, ionic_key in (
        (dft, "electronic_converged", "ionic_converged"),
        (dft.get("numerical_convergence", {}), "electronic", "ionic"),
        (dft.get("convergence_summary", {}), "electronic_converged", "ionic_converged"),
    ):
        if not isinstance(source, Mapping) or source.get(electronic_key, True) is not True:
            return "unconfirmed_dft_settings_or_convergence"
        has_electronic |= electronic_key in source
        if ionic_key in source:
            ionic.append(source[ionic_key])
    if not endpoint:
        return None
    if issue := _cp2k_constraint_issue(dft):
        return issue
    modes = {str(dft[k]).strip().lower().replace("-", "_")
             for k in ("stage", "calculation", "calculation_type", "run_type", "task_type", "source_calculation_mode")
             if k in dft}
    if modes & {"static", "single_point", "single_point_energy", "scf"} or dft.get("single_point") is True:
        return "dft_single_point_not_endpoint"
    if any(k in dft for k in ("source_calculation_mode", "source_optimization_termination", "cp2k_optimization_frame")):
        # md_analysis_aimd exposes the stop marker on *every* frame of a
        # segment. Only the numbered converged CP2K step is an endpoint.
        # A post-optimization single-point re-evaluation is not a new step.
        if "source_optimization_termination" in dft and dft["source_optimization_termination"] != "converged":
            return "unverified_dft_endpoint_convergence"
        frame = dft.get("cp2k_optimization_frame")
        step = dft.get("native_step")
        source = dft.get("source")
        # An unmatched companion XYZ frame can make the segment mixed.
        if (
            dft.get("source_calculation_mode") not in ("ionic_steps", "mixed")
            or (isinstance(source, Mapping) and source.get("format", "cp2k_xyz") != "cp2k_xyz")
            or dft.get("source_optimization_termination") != "converged"
            or dft.get("scf") != "converged"
            or not isinstance(frame, Mapping)
            or frame.get("role") != "converged_numbered_step"
            or frame.get("program_ended") is not True
            or type(step) is not int or step < 0
            or type(frame.get("last_numbered_step")) is not int or frame["last_numbered_step"] != step
        ):
            return "unverified_dft_terminal_frame"
        ionic.append(True)
    if "optimizer_converged" in dft or "optimizer_steps" in dft:
        ionic.append(dft.get("optimizer_converged"))
    if "optimization_converged" in dft:
        ionic.append(dft["optimization_converged"])
    # Preserve legacy independent endpoint declarations without run metadata.
    needs_ionic = has_electronic or modes & {"relax", "vc_relax", "relaxation", "optimization"}
    if any(value is not True for value in ionic) or (not ionic and needs_ionic):
        return "unverified_dft_endpoint_convergence"
    return None


def frame_state_issue(
    ml: Mapping[str, object], dft: Mapping[str, object], *, require_metadata: bool = True,
    endpoint: bool = False,
) -> str | None:
    """Check declared state even for descriptive comparisons of legacy frame pairs."""
    if issue := prediction_element_issue(ml):
        return issue
    settings = dft.get("settings_hash")
    if (
        ((require_metadata or "converged" in dft) and dft.get("converged") is not True)
        or ((require_metadata or "settings_hash" in dft) and (
            not is_identifier(settings)
        ))
        or reference_exclusion(dft)
    ):
        return "unconfirmed_dft_settings_or_convergence"
    if (
        ml.get("status", "ok") not in ("ok", "executed")
        or reference_exclusion(ml)
        or ml.get("dft_settings_hash", dft.get("settings_hash")) != dft.get("settings_hash")
    ):
        return "failed_model_or_settings_conflict"
    checks = electronic_checks(ml, dft, require_metadata=require_metadata)
    for field, status in checks.items():
        if status in ("invalid", "mismatched"):
            return status + "_" + field
    if issue := _dft_convergence_issue(dft, endpoint):
        return issue
    # A stopped MLIP trajectory still describes a geometry and can supply
    # same-frame forces. It cannot attest to the optimized endpoint.
    if endpoint and ("optimizer_steps" in ml or "optimizer_converged" in ml) and ml.get("optimizer_converged") is not True:
        return "unverified_ml_endpoint_convergence"
    if checks.get("magnetic_state") == "uncontrolled":
        return "unverified_magnetic_state"
    for field, status in checks.items():
        if status in ("unverified", "uncontrolled"):
            return "unverified_" + field
    if dft.get("label_scope") == "observation":
        return "reference_observation_only"
    return None


def withhold_endpoint_scores(metrics):
    metrics["dft_relaxation_drop_ev"] = None
    for key in ("site", "dissociated", "coordination", "identity"):
        metrics[key + "_correct"] = None


def descriptive_comparison(issue, dft):
    return issue in {
        "dft_single_point_not_endpoint", "unverified_dft_endpoint_convergence",
        "unverified_dft_terminal_frame", "unverified_dft_endpoint_scf",
        "dft_trajectory_constraint_conflict", "unverified_dft_trajectory_constraints",
        "unverified_ml_endpoint_convergence", "unverified_boundary",
        "unverified_magnetic_state", "unverified_charge", "reference_observation_only",
        "unverified_multiplicity", "unverified_external_field", "unverified_special_electronic_state",
    } or (
        dft.get("label_scope") == "observation"
        and issue == "unconfirmed_dft_settings_or_convergence"
    )


def _indices(ids, n):
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(type(i) is not int or not 0 <= i < n for i in ids)
    ):
        raise ValueError("invalid_atom_indices")
    return np.array(ids)


def compatible_energy_units(*rows: Mapping[str, object]) -> bool:
    """A *_ev field has a unit even on legacy records. Never convert conflicting values."""
    for row in rows:
        for key in ("energy_unit", "energy_units"):
            if key in row:
                unit = row[key]
                if not isinstance(unit, str) or unit.strip() != "eV":
                    return False
    return True


def reference_energy_convention(
    rows: Iterable[Mapping[str, object]], *, source: str = "dft",
) -> tuple[str | None, str | None]:
    conventions: set[tuple[str | None, str | None]] = set()
    for row in rows:
        if not compatible_energy_units(row):
            raise ValueError("energy_unit_conflict")
        if "energy_kind" not in row and "energy_reference" not in row:
            conventions.add((None, None))
            continue
        kind, reference = row.get("energy_kind"), row.get("energy_reference")
        if not is_identifier(kind) or not is_identifier(reference):
            raise ValueError(f"incomplete_{source}_energy_convention")
        conventions.add((kind, reference))
    if len(conventions) > 1:
        raise ValueError(f"mixed_{source}_energy_conventions")
    return next(iter(conventions), (None, None))


def prediction_energy_issue(
    seen: dict[tuple[str, str], tuple[str | None, str | None]],
    group: str, model: str, row: Mapping[str, object],
) -> str | None:
    """Rank relative energies only within a single model's reference convention."""
    try:
        convention = reference_energy_convention([row], source="ml")
    except ValueError as exc:
        return str(exc)
    if seen.setdefault((group, model), convention) != convention:
        return "mixed_ml_energy_conventions"
    return None


def _endpoint_energy_drop(
    row: Mapping[str, object], ml: Mapping[str, object], dft: Mapping[str, object],
) -> float:
    # A DFT single point on the ML geometry is distinct from the model's own energy.
    single = {key.removeprefix("dft_"): ml[key] for key in (
        "dft_energy_unit", "dft_energy_units", "dft_energy_kind", "dft_energy_reference",
    ) if key in ml}
    if not compatible_energy_units(row, ml, single, dft):
        raise ValueError("energy_unit_conflict")
    source = single if "energy_kind" in single or "energy_reference" in single else ml
    checks = [source, dft]
    if "energy_kind" in row or "energy_reference" in row:
        checks.append(row)
    reference_energy_convention(checks)
    initial, final = ml.get("dft_single_point_ev"), dft.get("energy_ev")
    if (not isinstance(initial, (int, float)) or not isinstance(final, (int, float))
            or not finite_json_number(initial) or not finite_json_number(final)):
        raise ValueError("invalid_endpoint_energy")
    delta = initial - final
    if not finite_json_number(delta):
        raise ValueError("invalid_endpoint_energy")
    return float(delta)


def oriented_normal(value: object) -> NDArray[np.float64]:
    normal = _array(value, (3,))
    scale = abs(normal).max()
    if scale == 0:
        raise ValueError("invalid_normal_or_zero_tolerance")
    normal /= scale
    return normal / np.linalg.norm(normal)


def same_normal(values: Iterable[object]) -> bool:
    """Compare directions up to positive scaling and normalization roundoff only."""
    vectors = [oriented_normal(value) for value in values]
    return bool(vectors) and bool(np.allclose(vectors, vectors[0], rtol=0, atol=8 * np.finfo(float).eps))


def check_frame_normal(frame: Mapping[str, object], normal: NDArray[np.float64]) -> None:
    surface = frame.get("adsorption") or {}
    policy = surface.get("policy") if isinstance(surface, dict) else None
    for source in (frame, surface, policy, frame.get("force_metrics")):
        if isinstance(source, dict) and "normal" in source and not same_normal([normal.tolist(), source["normal"]]):
            raise ValueError("inconsistent_oriented_normal")


class _InitialConstraintConflict(ValueError):
    def __init__(self, reason, metrics):
        super().__init__(reason)
        self.metrics = metrics


def _check_initial_constraints(row, mask, metrics):
    """Cross-check an ABC initial frame, not another copy of the two reported masks.

    initial_atom_map[i] is the initial atom for DFT atom i (default: DFT order).
    The digest is a caller-provided pin, not authentication of the source file.
    """
    review = metrics["constraint_review"] = dict(status="pair_only", initial_hash_checked=False, source_file_verified=False)
    if "initial" not in row and "initial_atom_map" not in row:
        # In legacy ABC comparisons initial_hash alone may identify a different
        # geometry (e.g. before a rigid scan); it does not certify this mask.
        return

    def reject(reason):
        review["status"] = "conflict"
        raise _InitialConstraintConflict(reason, metrics)

    initial = row.get("initial")
    if not isinstance(initial, dict) or not isinstance(initial.get("geometry"), dict):
        reject("missing_initial_geometry")
    n = len(mask)
    geo = initial["geometry"]
    active = _array(initial.get("active_mask"), (n, 3), mask=True)
    partial = np.any(active != active[:, :1])
    basis = initial.get("mask_basis")
    if partial and basis not in ("direct", "cartesian"):
        reject("initial_partial_mask_requires_explicit_basis")
    # Match the ABC/local-runtime convention: Direct is implicit in the hash.
    pinned = dict(geometry=geo, active_mask=initial["active_mask"])
    if partial and basis == "cartesian":
        pinned["mask_basis"] = basis
    sha = hashlib.sha256(json.dumps(pinned, sort_keys=True, allow_nan=False).encode()).hexdigest()
    review["initial_hash"] = sha
    if row.get("initial_hash") != sha or any(
        frame.get("initial_hash", sha) != sha for frame in (row["ml"], row["dft"])
    ):
        reject("initial_hash_mismatch")
    review["initial_hash_checked"] = True
    order = _indices(row.get("initial_atom_map", list(range(n))), n)
    review["initial_atom_map"] = order.tolist()
    ref = row["dft"]["geometry"]
    cell = _array(ref["cell_angstrom"], (3, 3))
    tol = row["geometry_tolerance_angstrom"]
    if (
        len(order) != n or len(geo["species"]) != n
        or [geo["species"][i] for i in order] != ref["species"]
        or geo["pbc"] != ref["pbc"] or any(type(x) is not bool for x in geo["pbc"])
        or not np.allclose(cell, _array(geo["cell_angstrom"], (3, 3)), rtol=0, atol=tol)
    ):
        reject("initial_atom_or_cell_mismatch")
    mismatch = np.flatnonzero(np.any(active[order] != mask, axis=1))
    if mismatch.size:
        review["mismatched_dft_atoms"] = mismatch.tolist()
        reject("initial_constraint_mismatch")
    if partial and basis != row["mask_basis"]:
        reject("initial_constraint_basis_mismatch")
    start = _array(geo["positions_angstrom"], (n, 3))[order]
    for frame, mapping in ((row["dft"], np.arange(n)), (row["ml"], row["atom_map"])):
        positions = _array(frame["geometry"]["positions_angstrom"], (n, 3))[mapping]
        displacement = find_mic(positions - start, cell, ref["pbc"])[0]
        if row.get("endpoint"):
            # Relaxed atoms may move, but not in a frozen direction.
            if partial and basis == "direct":
                allowed, = _project_direct(mask, cell, displacement)
                displacement -= allowed
            else:
                displacement *= 1 - mask
        if np.any(np.linalg.norm(displacement, axis=1) > tol):
            reject("initial_geometry_mismatch")
    review["status"] = "matched_pinned_initial"


@np.errstate(over="raise", invalid="raise")
def compare_frame(row):
    """atom_map[i] is the zero-based ML atom matching DFT atom i."""
    ml, dft = row["ml"], row["dft"]
    mg, dg = ml["geometry"], dft["geometry"]
    n = len(dg["species"])
    order = _indices(row["atom_map"], n)
    tol = row["geometry_tolerance_angstrom"]
    if not _finite_scalar(tol) or tol < 0:
        raise ValueError("invalid_position_tolerance")
    if type(row.get("endpoint", False)) is not bool:
        raise ValueError("invalid_endpoint_flag")
    cell = _array(dg["cell_angstrom"], (3, 3))
    pbc = dg["pbc"]
    if (
        len(order) != n
        or len(mg["species"]) != n
        or [mg["species"][i] for i in order] != dg["species"]
        or len(pbc) != 3
        or any(type(v) is not bool for v in (*pbc, *mg["pbc"]))
        or np.linalg.matrix_rank(cell[np.asarray(pbc)], tol=1e-12) != sum(pbc)
        or pbc != mg["pbc"]
        or not np.allclose(cell, _array(mg["cell_angstrom"], (3, 3)), rtol=0, atol=tol)
    ):
        raise ValueError("atom_or_cell_mismatch")
    delta = _array(mg["positions_angstrom"], (n, 3))[order] - _array(
        dg["positions_angstrom"], (n, 3)
    )
    endpoint_alignment = {}
    if row.get("endpoint"):
        stable = _indices(row["stable_substrate"], n)
        shifts = delta[stable]
        anchor = find_mic(shifts[0], cell, pbc)[0]
        # Unwrap shifts relative to one stable atom before averaging across the periodic seam.
        centered = find_mic(shifts - shifts[0], cell, pbc)[0]
        translation = anchor + centered.mean(axis=0)
        delta -= translation
        endpoint_alignment = dict(
            substrate_translation_angstrom=translation.tolist(),
            stable_substrate_rmsd_angstrom=float(np.sqrt(np.mean(np.sum(
                (centered - centered.mean(axis=0)) ** 2, axis=1
            )))),
        )
    dist = find_mic(delta, cell, pbc)[1]
    groups = {"all": np.arange(n)}
    if not isinstance(row.get("groups", {}), dict):
        raise ValueError("invalid_comparison_groups")
    for key, ids in row.get("groups", {}).items():
        if key == "all":
            raise ValueError("reserved_group_name")
        groups[key] = _indices(ids, n)
    result = {
        "atom_map": row["atom_map"],
        "candidate_id": row["candidate_id"],
        "max_distance_angstrom": float(dist.max()),
    }
    if row.get("endpoint"):
        result.update(endpoint_alignment)
        ml_mask = _array(ml["active_mask"], (n, 3), mask=True)[order]
        ref_mask = _array(dft["active_mask"], (n, 3), mask=True)
        if not np.isin(ref_mask, [0, 1]).all() or not np.array_equal(ml_mask, ref_mask):
            raise ValueError("endpoint_constraint_mismatch")
        if np.any(ref_mask != ref_mask[:, :1]):
            mask_basis = row.get("mask_basis")
            if mask_basis not in ("cartesian", "direct") or any(
                f.get("mask_basis", mask_basis) != mask_basis for f in (ml, dft)
            ):
                raise ValueError("endpoint_partial_constraint_basis_mismatch")
        result["rmsd_angstrom"] = {
            k: float(np.sqrt(np.mean(dist[g] ** 2))) for k, g in groups.items()
        }
        _check_initial_constraints(row, ref_mask, result)
        if "cp2k_fixed_atoms" in dft:
            review = result["constraint_review"]
            native = dft["cp2k_fixed_atoms"]
            if isinstance(native, Mapping):
                review["cp2k_fixed_atoms"] = {k: native[k] for k in ("status", "reason") if k in native}
            if issue := _cp2k_constraint_issue(dft):
                review["initial_status"] = review["status"]
                review["status"] = "conflict" if issue == "dft_trajectory_constraint_conflict" else "unverified"
                withhold_endpoint_scores(result)
                return result
        for key in ("height_angstrom", "bond_length_angstrom"):
            result[key + "_error"] = (
                ml[key] - dft[key]
                if _finite_scalar(ml.get(key)) and _finite_scalar(dft.get(key)) else None
            )
        for key in ("site", "dissociated", "coordination", "identity"):
            result[key + "_correct"] = (
                ml[key] == dft[key]
                if dft.get("independent_label") is True
                and all(_endpoint_label(key, frame.get(key)) for frame in (ml, dft))
                else None
            )
        result["dft_relaxation_drop_ev"] = None
        if ("dft_single_point_ev" in ml and dft.get("settings_hash")
                and dft["settings_hash"] == ml.get("dft_settings_hash")):
            try:
                result["dft_relaxation_drop_ev"] = _endpoint_energy_drop(row, ml, dft)
            except ValueError as exc:
                result["dft_relaxation_drop_issue"] = str(exc)
        return result
    if dist.max() > tol:
        raise ValueError("geometry_mismatch")
    if not all(map(compatible_force_units, (row, ml, dft))):
        raise ValueError("force_unit_conflict")
    masks = [_array(frame["active_mask"], (n, 3), mask=True) for frame in (ml, dft)]
    if (
        not np.isin(masks[0], [0, 1]).all()
        or not np.array_equal(masks[0][order], masks[1])
        or ml["force_basis"] != dft["force_basis"]
        or row.get("force_basis", ml["force_basis"]) != ml["force_basis"]
        or ml["force_basis"] not in ("raw", "active")
    ):
        raise ValueError("force_basis_or_constraint_mismatch")
    threshold = row["near_zero_ev_per_angstrom"]
    normal = oriented_normal(row["normal"])
    if not _finite_scalar(threshold) or threshold < 0:
        raise ValueError("invalid_normal_or_zero_tolerance")
    for frame in (ml, dft):
        check_frame_normal(frame, normal)
    a, b = [
        _array(frame["forces_ev_per_angstrom"], (n, 3), invalid="nonnumeric_force_component")
        for frame in (ml, dft)
    ]
    result["force_basis"] = ml["force_basis"]
    ads = row.get("adsorbate_indices")
    result["height_review"] = "unspecified_adsorbate" if ads is None else "no_adsorbate"
    if row.get("surface_indices"):
        groups["surface_local"] = _indices(row["surface_indices"], n)
    if ads:
        groups["adsorbate"] = _indices(ads, n)
        if len(ads) == n:
            raise ValueError("slab_required")
    mask = masks[1]
    partial = np.any(mask != mask[:, :1])
    if partial and row.get("mask_basis") not in ("cartesian", "direct"):
        raise ValueError("partial_mask_requires_explicit_basis")
    if partial and any(
        f.get("mask_basis", row["mask_basis"]) != row["mask_basis"] for f in (ml, dft)
    ):
        raise ValueError("constraint_basis_conflict")
    _check_initial_constraints(row, mask, result)
    result["groups"] = {}
    if ads and set(ads).intersection(row.get("surface_indices", [])):
        raise ValueError("adsorbate_surface_overlap")

    mapped = a[order]
    raw_available = ml["force_basis"] == "raw"
    result["raw_forces_available"] = raw_available
    if partial and row["mask_basis"] == "direct":
        # Project the residual itself so exact zero virtual work is preserved
        # even when both input forces have a shared nonzero free component.
        active_ml, active_dft, active_error = _project_direct(mask, cell, mapped, b, mapped - b)
        result["active_projection"] = "orthogonal_cartesian_displacement_subspace"
    else:
        active_ml, active_dft = mapped * mask, b * mask
        active_error = active_ml - active_dft
        result["active_projection"] = "cartesian_mask"
    _check_active_vectors("ml", ml, mapped, active_ml, order)
    _check_active_vectors("dft", dft, b, active_dft, None)
    for key, indices in groups.items():
        result["groups"][key] = (
            _group_metrics(mapped[indices], b[indices], normal, threshold) if raw_available else {}
        )
        result["groups"][key]["active"] = _group_metrics(
            active_ml[indices], active_dft[indices], normal, threshold
        )
        # Legacy component_rmse averages the projected Cartesian vectors over
        # 3N. For constrained groups normalize by the allowed subspace rank.
        # _project_direct already checked independence of each selected basis.
        dof = int(mask[indices].sum())
        result["groups"][key]["active"].update(
            dof=dof,
            dof_rmse=float(np.linalg.norm(active_error[indices]) / sqrt(dof)) if dof else None,
        )
    error_limit = row.get("force_error_limit_ev_per_angstrom")
    if error_limit is not None:
        if type(error_limit) not in (float, int) or not isfinite(error_limit) or error_limit < 0:
            raise ValueError("invalid_force_error_limit")
        active_hits = np.linalg.norm(active_error, axis=1) > error_limit
        hits = np.linalg.norm(mapped - b, axis=1) > error_limit if raw_available else active_hits
        result["force_outliers"] = dict(
            basis=ml["force_basis"],
            limit_ev_per_angstrom=error_limit,
            dft_indices=np.flatnonzero(hits).tolist(),
            active_dft_indices=np.flatnonzero(active_hits).tolist(),
            raw_only_dft_indices=np.flatnonzero(hits & ~active_hits).tolist() if raw_available else None,
            active_dof=result["groups"]["all"]["active"]["dof"],
            active_dof_rmse=result["groups"]["all"]["active"]["dof_rmse"],
        )
    rigid_groups = row.get("rigid_groups", {})
    if not isinstance(rigid_groups, dict):
        raise ValueError("invalid_rigid_group")
    if rigid_groups:
        participating = []
        for name, ids in rigid_groups.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("invalid_rigid_group")
            participating.extend(_indices(ids, n).tolist())
        if not ads or len(participating) != len(set(participating)) or set(participating) != set(ads):
            raise ValueError("rigid_groups_must_partition_adsorbate")
    if ads:
        from ase import Atoms

        atoms = Atoms(dg["species"], positions=dg["positions_angstrom"], cell=cell, pbc=pbc)
        forces = dict(active=(active_ml, active_dft))
        if raw_available:
            forces["raw"] = (mapped, b)
        result["rigid"] = _rigid_comparison(atoms, ads, normal, forces)
        if rigid_groups:
            result["rigid_groups"] = {
                name: _rigid_comparison(atoms, ids, normal, forces)
                for name, ids in rigid_groups.items()
            }
        part = result["groups"]["adsorbate"]
        signs = [part["active"]["net_normal_sign_correct"]]
        if raw_available:
            signs.append(part["net_normal_sign_correct"])
        for detail in result.get("rigid_groups", {}).values():
            for entry in detail.values():
                model_normal = entry["ml"]["normal_ev_per_angstrom"]
                reference_normal = entry["dft"]["normal_ev_per_angstrom"]
                comparable = min(abs(model_normal), abs(reference_normal)) > threshold
                sign = (model_normal > 0) == (reference_normal > 0) if comparable else None
                entry["net_normal_sign_correct"] = sign
                signs.append(sign)
        result["height_review"] = (
            "retain_alternatives"
            if False in signs
            else "raw_forces_unavailable"
            if not raw_available
            else "near_zero_or_constrained"
            if None in signs
            else "scan_required"
        )
    return result


def _rigid_comparison(atoms, indices, normal, forces):
    from chem_compute_ml.adsorption import rigid_splitter

    def summary(values):
        return dict(
            normal_ev_per_angstrom=values["normal"], lateral_ev_per_angstrom=values["parallel"],
            torque_ev=values["torque_eV"], internal_max_ev_per_angstrom=values["internal_max"],
            internal_net_residual_ev_per_angstrom=values["residual_force"],
            internal_torque_residual_ev=values["residual_torque"],
            reconstruction_max_ev_per_angstrom=values["reconstruction_max"],
        )

    result = {}
    split = rigid_splitter(atoms, list(indices), normal)
    for basis, (model, reference) in forces.items():
        lhs, rhs = split(model), split(reference)
        result[basis] = dict(
            ml=summary(lhs), dft=summary(rhs),
            torque_error_ev=float(np.linalg.norm(np.subtract(lhs["torque_eV"], rhs["torque_eV"]))),
            lateral_error_ev_A=float(np.linalg.norm(np.subtract(lhs["parallel"], rhs["parallel"]))),
            internal_max_error_ev_A=float(
                np.linalg.norm(np.subtract(lhs["internal"], rhs["internal"]), axis=1).max()
            ),
        )
    return result


def _project_direct(
    mask: NDArray[np.float64], cell: NDArray[np.float64], *forces: NDArray[np.float64],
) -> list[NDArray[np.float64]]:
    if np.linalg.matrix_rank(cell) != np.count_nonzero(np.any(cell, axis=1)):
        raise ValueError("rank_deficient_direct_constraints")
    projected = [np.zeros_like(vectors) for vectors in forces]
    for flags in np.unique(mask.astype(bool), axis=0):
        selected = np.all(mask == flags, axis=1)
        if not flags.any():
            continue
        if flags.all():
            for target, vectors in zip(projected, forces, strict=True):
                target[selected] = vectors[selected]
            continue
        allowed = cell[flags].T
        if np.linalg.matrix_rank(allowed) != sum(flags):
            raise ValueError("rank_deficient_direct_constraints")
        basis, _ = np.linalg.qr(allowed)
        projector = basis @ basis.T
        for target, vectors in zip(projected, forces, strict=True):
            values = vectors[selected]
            active = values @ projector
            # QR can leave a signed residue for a purely normal reaction.
            # Test virtual work on the original axes, using the roundoff
            # bound for a three-term dot product, not a force-magnitude floor.
            bound = 3 * np.finfo(float).eps * (abs(values) @ abs(allowed))
            active[np.all(abs(values @ allowed) <= bound, axis=1)] = 0
            target[selected] = active
    return projected


def _group_metrics(x, y, normal, threshold):
    def cancellation(values):
        total = float(abs(values).sum())
        return 1 - abs(float(values.sum())) / total if total > threshold else None

    err = x - y
    u, v = np.hypot.reduce(x, axis=1), np.hypot.reduce(y, axis=1)
    valid = (u > threshold) & (v > threshold)
    dots = (x[valid] / u[valid, None]) * (y[valid] / v[valid, None])
    cos = np.clip(dots.sum(axis=1), -1, 1)
    fx, fy = x @ normal, y @ normal
    usable = (abs(fx) > threshold) & (abs(fy) > threshold)
    return {
        "net_normal_error": float(fx.sum() - fy.sum()),
        "net_vector_error": float(np.linalg.norm(err.sum(axis=0))),
        "ml_cancellation": cancellation(fx),
        "dft_cancellation": cancellation(fy),
        "ml_net_normal": float(fx.sum()),
        "dft_net_normal": float(fy.sum()),
        "n": len(x),
        "component_mae": float(abs(err).mean()),
        "vector_mae": float(np.linalg.norm(err, axis=1).mean()),
        "vector_rmse": float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
        "component_rmse": float(np.sqrt(np.mean(err**2))),
        "max_vector_error": float(np.linalg.norm(err, axis=1).max()),
        "mean_cosine": float(cos.mean()) if cos.size else None,
        "near_zero_count": int((~valid).sum()),
        "direction_comparable_n": int(valid.sum()),
        "normal_near_zero_count": int((~usable).sum()),
        "normal_sign_n": int(usable.sum()),
        "normal_sign_accuracy": float(np.mean((fx[usable] > 0) == (fy[usable] > 0)))
        if usable.any()
        else None,
        "net_normal_sign_correct": bool((fx.sum() > 0) == (fy.sum() > 0))
        if min(abs(fx.sum()), abs(fy.sum())) > threshold
        else None,
    }


def _finite_interval(totals):
    """Invert equal-tail hypergeometric tests with simultaneous Bonferroni bounds."""
    from scipy.stats import hypergeom

    sampled_strata = sum(len(x) < N for _, N, x in totals)
    tail = 0.025 / sampled_strata if sampled_strata else 0
    bounds = [[0, 0], [0, 0]]
    for rejected, N, x in totals:
        n = len(x)
        successes = sum(x)
        if n == N:
            bounds[rejected][0] += successes
            bounds[rejected][1] += successes
            continue

        def lower(successes, N=N, n=n):
            lo, hi = successes, N - n + successes
            while lo < hi:
                mid = (lo + hi) // 2
                if hypergeom.sf(successes - 1, N, mid, n) >= tail:
                    hi = mid
                else:
                    lo = mid + 1
            return lo

        bounds[rejected][0] += lower(successes)
        bounds[rejected][1] += N - lower(n - successes)
    (a, b), (c, d) = bounds
    if not b + d:
        return None
    return dict(
        lower=c / (c + b) if b else 1.0,
        upper=d / (d + a) if d else 0.0,
        confidence=0.95,
        method="Bonferroni hypergeometric inversion under stratified SRSWOR; conditional on at least one valid candidate",
    )


def top_k_with_ties(energies: Mapping[str, float], k: int, tolerance: float) -> set[str]:
    """Retain the k lowest energies and everything within tolerance of the kth."""
    if not energies:
        return set()
    values = sorted(energies.values())
    anchor = values[min(k, len(values)) - 1]
    return {key for key, energy in energies.items() if within_energy_limit(energy, anchor, tolerance)}


def _partial_recall_targets(rows, k, tolerance):
    known = sorted(
        [
            row
            for row in rows
            if row.get("valid") is True
            and row.get("dft_ev") is not None
            and isfinite(row["dft_ev"])
        ],
        key=lambda row: row["dft_ev"],
    )
    uncertain = [
        row
        for row in rows
        if row.get("valid") is not False
        and (
            row.get("valid") is not True or row.get("dft_ev") is None or not isfinite(row["dft_ev"])
        )
    ]
    if not uncertain or len(known) + len(uncertain) < k:
        return None
    certain_k = k - len(uncertain)
    guaranteed = (
        [row for row in known if within_energy_limit(row["dft_ev"], known[certain_k - 1]["dft_ev"], tolerance)]
        if certain_k > 0 and len(known) >= certain_k
        else []
    )
    possible = uncertain + (
        [row for row in known if within_energy_limit(row["dft_ev"], known[k - 1]["dft_ev"], tolerance)]
        if len(known) >= k
        else known
    )
    return tuple({row["candidate_id"] for row in items} for items in (guaranteed, possible))


def _recall_bounds(guaranteed, possible, kept_min, kept_max):
    rejected_min = guaranteed - kept_min
    rejected_max = possible - kept_max
    return dict(
        lower=kept_min / (kept_min + rejected_max) if kept_min + rejected_max else 1.0,
        upper=kept_max / (kept_max + rejected_min) if kept_max + rejected_min else 0.0,
        guaranteed_targets=guaranteed,
        possible_targets=possible,
        scope="Finite-pool bounds conditional on at least k valid candidates with finite reference energies.",
    )


def _partial_recall_bounds(rows, k, tolerance):
    if targets := _partial_recall_targets(rows, k, tolerance):
        certain, possible = targets
        retained = {row["candidate_id"] for row in rows if row["kept"]}
        return _recall_bounds(len(certain), len(possible), len(retained & certain), len(retained & possible))
    return None


def _screen_energy_issues(
    rows: list[dict[str, object]], data: Mapping[str, object],
) -> tuple[dict[str, str], dict[str, object]]:
    """Check the energy convention independently of the validity of each structure."""
    keys = ("energy_kind", "energy_reference")
    convention = {k: data[k] for k in keys if k in data}
    if convention:
        reference_energy_convention([convention])
    else:
        # Infer a convention only if every supplied label carries the same pair.
        for row in rows:
            if row.get("dft_ev") is None:
                continue
            if not all(is_identifier(row.get(k)) for k in keys):
                convention = {}
                break
            current = {k: row[k] for k in keys}
            if convention and convention != current:
                convention = {}
                break
            convention = current
    unit_ok = compatible_energy_units(data)
    conflicts: dict[str, str] = {}
    for row in rows:
        try:
            if not unit_ok or not compatible_energy_units(row):
                raise ValueError("energy_unit_conflict")
            if any(k in row for k in keys):
                reference_energy_convention([convention, {**convention, **row}])
        except ValueError as exc:
            conflicts[str(row["candidate_id"])] = str(exc)
    return conflicts, convention


def screening(data):
    """Finite-population combined ratio, linearized variance under stratified SRSWOR."""
    rows = data["candidates"]
    k, tol = data["k"], data["degeneracy_ev"]
    if (
        not data["validity_rule"]
        or not data["composition"]
        or not data["dft_settings_hash"]
        or not data["model_version"]
        or type(k) is not int
        or not 1 <= k <= len(rows)
        or type(tol) not in (int, float)
        or tol < 0
        or not isfinite(tol)
        or any(not is_identifier(r.get("candidate_id")) for r in rows)
        or len({r["candidate_id"] for r in rows}) != len(rows)
    ):
        raise ValueError("invalid_screening_design")
    original_count = len(rows)
    duplicates = _screening_duplicates(rows, data)
    if duplicates:
        rows = [row for row in rows if row["candidate_id"] not in duplicates]
        if k > len(rows):
            raise ValueError("top_k_exceeds_unique_screening_pool")
    # Keep the sampling frame and cost denominator fixed. A failed reference
    # is missing evidence, not a scientifically invalid structure.
    invalid_labels = {
        r["candidate_id"] for r in rows
        if r.get("valid") is not None and (
            reference_exclusion(r) or _dft_convergence_issue(r, endpoint=r.get("endpoint") is True)
        )
    }
    if invalid_labels:
        rows = [
            dict(r, valid=None, dft_ev=None) if r["candidate_id"] in invalid_labels else r
            for r in rows
        ]
    energy_conflicts, energy_convention = _screen_energy_issues(rows, data)
    if energy_conflicts:
        rows = list(rows)
        for index, row in enumerate(rows):
            if issue := energy_conflicts.get(row["candidate_id"]):
                rows[index] = dict(row, dft_ev=None)
                if issue == "energy_unit_conflict":
                    rows[index]["ml_ev"] = None
    strata = defaultdict(list)
    stages = data.get("selection_stages")
    independent_draw = data.get("sampling") == "independent_bernoulli"
    recorded_srs = (
        data.get("sampling") == "stratified_srswor" and "draw" not in data
        and any("sampled" in row for row in rows)
    )
    if independent_draw and "draw" in data:
        raise ValueError("independent_bernoulli_requires_recorded_inclusions")
    if stages is not None and (
        not isinstance(stages, list) or not stages
        or not all(isinstance(stage, str) and stage.strip() for stage in stages)
        or len(set(stages)) != len(stages)
    ):
        raise ValueError("invalid_screening_stages")
    zero_probability = []
    for r in rows:
        if (
            type(r["kept"]) is not bool
            or any(
                r.get(key) is not None and (type(r[key]) not in (int, float) or not isfinite(r[key]))
                for key in ("ml_ev", "dft_ev")
            )
            or any(
                r.get(f, data[f]) != data[f]
                for f in ("composition", "dft_settings_hash", "model_version")
            )
        ):
            raise ValueError("incomparable_screening_rows")
        stage = r.get("first_rejected_stage")
        if stages is not None and (stage is not None if r["kept"] else stage not in stages):
            raise ValueError("invalid_first_rejected_stage")
        probability = r.get("inclusion_probability")
        if (independent_draw or recorded_srs) and (probability is None or type(r.get("sampled")) is not bool):
            raise ValueError(
                "independent_bernoulli_requires_probability_and_sampled"
                if independent_draw else "recorded_stratified_draw_requires_probability_and_sampled"
            )
        if probability is not None:
            if type(probability) not in (int, float) or not isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("invalid_screening_probability")
            if probability == 0:
                zero_probability.append(r["candidate_id"])
            if (independent_draw or recorded_srs) and (
                (probability == 0 and r["sampled"]) or (probability == 1 and not r["sampled"])
            ):
                raise ValueError("impossible_sampling_outcome")
        strata[(r["kept"], r.get("stratum"), stage if stages is not None else None)].append(r)
    if recorded_srs:
        for group in strata.values():
            probability = sum(r["sampled"] for r in group) / len(group)
            if any(abs(r["inclusion_probability"] - probability) > 1e-10 for r in group):
                raise ValueError("recorded_stratified_probability_mismatch")
    valid = [r for r in rows if r.get("valid") is True]
    design = {
        k: data.get(k)
        for k in (
            "composition",
            "model_version",
            "dft_settings_hash",
            "validity_rule",
            "k",
            "degeneracy_ev",
            "sampling",
            "draw",
        )
    }
    design.update(energy_convention)
    # A stable score record is not evidence that the structure sent to DFT
    # is unchanged. Preserve legacy designs that declared no structure hashes.
    pool_fields = ("candidate_id", "source_sha256", "kept", "stratum", "ml_ev")
    if any(r.get("structure_sha256") is not None for r in rows):
        pool_fields += ("structure_sha256",)
    design["pool"] = sorted(
        [{k: r.get(k) for k in pool_fields} for r in rows],
        key=lambda r: str(r["candidate_id"]),
    )
    if stages is not None:
        design["selection_stages"] = stages
        stage_by_id = {r["candidate_id"]: r.get("first_rejected_stage") for r in rows}
        for row in design["pool"]:
            row["first_rejected_stage"] = stage_by_id[row["candidate_id"]]
    if duplicates:
        design["duplicates"] = duplicates
    if independent_draw or recorded_srs:
        inclusion = {r["candidate_id"]: (r["inclusion_probability"], r["sampled"]) for r in rows}
        for row in design["pool"]:
            row["inclusion_probability"], row["sampled"] = inclusion[row["candidate_id"]]
    elif "draw" not in data and any("inclusion_probability" in row for row in rows):
        probabilities = {row["candidate_id"]: row.get("inclusion_probability") for row in rows}
        for row in design["pool"]:
            row["inclusion_probability"] = probabilities[row["candidate_id"]]
    budgets = data.get("budget_comparison")
    if budgets is not None:
        design["budget_comparison"] = budgets
        costs = {row["candidate_id"]: row["cost"] for row in rows}
        for row in design["pool"]:
            row["cost"] = costs[row["candidate_id"]]
    binding = hashlib.sha256(
        json.dumps(design, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if data.get("expected_design_sha256", binding) != binding:
        raise ValueError("screening_design_drift")
    complete = all(type(r.get("valid")) is bool for r in rows)
    result = {
        "validated": sum(type(r.get("valid")) is bool for r in rows),
        "design_sha256": binding,
        "total": len(rows),
        "validity_rule": data["validity_rule"],
        "pool_counts": {
            "kept": sum(r["kept"] for r in rows),
            "rejected": sum(not r["kept"] for r in rows),
            "kept_validated": sum(r["kept"] and type(r.get("valid")) is bool for r in rows),
            "rejected_validated": sum(not r["kept"] and type(r.get("valid")) is bool for r in rows),
        },
        "sampling_evidence": (
            "complete_candidate_pool"
            if complete
            else "replayed_seeded_draw"
            if "draw" in data
            else "recorded_stratified_draw"
            if recorded_srs
            else "declared_inclusion_probabilities"
            if data.get("sampling") == "stratified_srswor"
            else "recorded_independent_bernoulli_draw"
            if independent_draw
            else "selection_mechanism_unverified"
        ),
        "design_pinned": "expected_design_sha256" in data,
        "k": k,
        "degeneracy_ev": tol,
        "false_elimination_rate": None,
        "false_elimination_interval": None,
        "top_k_recall": None,
        "spearman": None,
        "status": "insufficient_evidence",
        "standard_error": None,
        "limitations": [],
        "generalization_verified": False,
        "unvalidated_ids": [r["candidate_id"] for r in rows if type(r.get("valid")) is not bool],
    }
    if duplicates:
        result.update(input_count=original_count, duplicates_removed=len(duplicates))
    if invalid_labels:
        result["limitations"].append("unverified_reference_labels")
    page = data.get("detail_page")
    if energy_conflicts:
        result["limitations"].append("incomparable_screen_energies")
        result["energy_conflict_count"] = len(energy_conflicts)
        if page is None:
            result["energy_conflicts"] = energy_conflicts
    if page is not None:
        ordered = sorted(rows, key=lambda row: str(row["candidate_id"]))
        digest = hashlib.sha256(json.dumps(
            [binding, ordered], sort_keys=True, allow_nan=False
        ).encode()).hexdigest()
        offset, limit = page.get("offset", 0), page["limit"]
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= 250:
            raise ValueError("invalid_screen_detail_page")
        if page.get("expected_sha256", digest) != digest:
            raise ValueError("screen_detail_population_changed")
        result["detail_page"] = dict(
            sha256=digest, offset=offset, limit=limit, total=len(rows),
            next_offset=offset + limit if limit and offset + limit < len(rows) else None,
            candidates=ordered[offset:offset + limit],
        )
        if energy_conflicts:
            result["detail_page"]["energy_conflicts"] = {
                r["candidate_id"]: energy_conflicts[r["candidate_id"]]
                for r in ordered[offset:offset + limit] if r["candidate_id"] in energy_conflicts
            }
    if bounds := _partial_recall_bounds(rows, k, tol):
        result["top_k_recall_bounds"] = bounds
    if budgets is not None:
        result["budget_comparison"] = _compare_budgets(rows, budgets, k, tol)
    if stages is not None:
        result["stage_counts"] = {stage: 0 for stage in stages}
        for row in rows:
            if not row["kept"]:
                result["stage_counts"][row["first_rejected_stage"]] += 1
    unknown_kept = sum(r["kept"] and type(r.get("valid")) is not bool for r in rows)
    unknown_rejected = len(rows) - result["validated"] - unknown_kept
    known_kept = sum(r["kept"] for r in valid)
    known_rejected = len(valid) - known_kept
    if not complete and (known_kept + known_rejected + unknown_kept + unknown_rejected):
        low_count = known_kept + unknown_kept + known_rejected
        high_count = known_kept + known_rejected + unknown_rejected
        result["false_elimination_bounds"] = dict(
            lower=known_rejected / low_count if low_count else 1.0,
            upper=(known_rejected + unknown_rejected) / high_count if high_count else 0.0,
            scope="Worst-case finite-pool bounds conditional on at least one valid candidate.",
        )
    if not complete:
        result["limitations"].append("partial_references_top_k_unavailable")
        if not any(not r["kept"] and type(r.get("valid")) is bool for r in rows):
            result["limitations"].append("kept_only_no_rejected_validation")
    elif not valid:
        result["limitations"].append("no_valid_reference")
    elif len(valid) < k or any(r.get("dft_ev") is None for r in valid):
        result["limitations"].append("insufficient_dft_top_k_references")
    if zero_probability:
        result["zero_probability_ids"] = zero_probability
        if not complete:
            result["limitations"].append("zero_inclusion_probability")
            return _screen_view(result, page)
    if "draw" in data:
        plan = data["draw"]
        size = plan["rejected_per_stratum"]
        if (
            data.get("sampling") != "stratified_srswor"
            or type(plan["seed"]) is not int
            or type(size) is not int
            or size < 2
        ):
            raise ValueError("invalid_rejected_sample_design")
        rng = Random(plan["seed"])
        result["draw"] = []
        missing_planned = []
        page_rows = {
            r["candidate_id"]: dict(r) for r in result.get("detail_page", {}).get("candidates", [])
        }
        for (kept, stratum, stage), group in sorted(strata.items(), key=lambda item: repr(item[0])):
            if kept:
                missing_planned.extend(r["candidate_id"] for r in group if type(r.get("valid")) is not bool)
                for row in group:
                    if row["candidate_id"] in page_rows:
                        page_rows[row["candidate_id"]].update(
                            planned_for_validation=True, design_inclusion_probability=1.0
                        )
                continue
            n = min(size, len(group))
            sample = rng.sample(sorted(group, key=lambda r: repr(r["candidate_id"])), n)
            probability = n / len(group)
            result["draw"].extend(
                dict(
                    candidate_id=r["candidate_id"],
                    stratum=stratum,
                    inclusion_probability=probability,
                    **({"first_rejected_stage": stage} if stages is not None else {}),
                )
                for r in sample
            )
            missing_planned.extend(r["candidate_id"] for r in sample if type(r.get("valid")) is not bool)
            for r in sample:
                if r.get("inclusion_probability", probability) != probability:
                    raise ValueError("draw_probability_mismatch")
            selected_ids = {r["candidate_id"] for r in sample}
            for row in group:
                key = row["candidate_id"]
                if key in page_rows:
                    page_rows[key].update(
                        planned_for_validation=key in selected_ids,
                        design_inclusion_probability=probability,
                    )
            strata[kept, stratum, stage] = [
                dict(r, inclusion_probability=probability)
                if r["candidate_id"] in selected_ids else dict(r, valid=None)
                for r in group
            ]
        if page is not None:
            result["detail_page"]["candidates"] = list(page_rows.values())
        result["missing_planned_validation_ids"] = sorted(missing_planned)
        if not complete and missing_planned:
            result["limitations"].append("missing_planned_validation")
            return _screen_view(result, page)
    if complete and valid:
        result.update(
            status="census", false_elimination_rate=sum(not r["kept"] for r in valid) / len(valid)
        )
        if all(r.get("dft_ev") is not None and isfinite(r["dft_ev"]) for r in valid):
            if len(valid) >= k:
                ids = top_k_with_ties({r["candidate_id"]: r["dft_ev"] for r in valid}, k, tol)
                target = [r for r in valid if r["candidate_id"] in ids]
                result.update(
                    target_ids=[r["candidate_id"] for r in target],
                    missed_ids=[r["candidate_id"] for r in target if not r["kept"]],
                    top_k_recall=sum(r["kept"] for r in target) / len(target),
                )
            if all(r.get("ml_ev") is not None and isfinite(r["ml_ev"]) for r in valid):
                x, y = [r["ml_ev"] for r in valid], [r["dft_ev"] for r in valid]
                if len(set(x)) > 1 and len(set(y)) > 1:
                    result["spearman"] = float(spearmanr(x, y).statistic)
    elif not complete and independent_draw:
        _bernoulli_estimate(result, strata)
    elif not complete and data.get("sampling") == "stratified_srswor":
        if recorded_srs:
            missing = sorted(r["candidate_id"] for r in rows
                             if r["sampled"] and type(r.get("valid")) is not bool)
            result["missing_planned_validation_ids"] = missing
            if missing:
                result["limitations"].append("missing_planned_validation")
                return _screen_view(result, page)
        totals = []
        result["strata"] = []
        for (kept, stratum, stage), group in strata.items():
            sample = [r for r in group if type(r.get("valid")) is bool
                      and (not recorded_srs or r["sampled"])]
            n, N = len(sample), len(group)
            if n == 0 or (
                n < N
                and (
                    n < 2
                    or any(
                        r.get("inclusion_probability") is None
                        or not isfinite(r["inclusion_probability"])
                        or abs(r["inclusion_probability"] - n / N) > 1e-10
                        for r in sample
                    )
                )
            ):
                result["limitations"].append("insufficient_stratum_or_invalid_probability")
                return _screen_view(result, page)
            outcomes = [int(r["valid"]) for r in sample]
            se = sqrt((1 - n / N) * variance(outcomes) / n) if n < N else 0.0
            result["strata"].append(
                dict(
                    kept=kept,
                    stratum=stratum,
                    **({"first_rejected_stage": stage} if stages is not None else {}),
                    population=N,
                    sampled=n,
                    weight=N / n,
                    estimated_valid=N * sum(r["valid"] for r in sample) / n,
                    valid_fraction_se=se if n == N or se > 0 else None,
                    uncertainty="census" if n == N else "estimated" if se > 0 else "unresolved",
                )
            )
            totals.append((int(not kept), N, outcomes))
        denom = sum(N * sum(x) / len(x) for _, N, x in totals)
        result["false_elimination_interval"] = _finite_interval(totals)
        if denom:
            ratio = sum(d * N * sum(x) / len(x) for d, N, x in totals) / denom
            var = (
                sum(
                    N * N * (1 - len(x) / N) * (d - ratio) ** 2 * variance(x) / len(x)
                    for d, N, x in totals
                    if len(x) < N
                )
                / denom**2
            )
            result.update(
                status="stratified_estimate",
                false_elimination_rate=ratio,
                standard_error=sqrt(var) if var > 0 else None,
                uncertainty_method="linearization; zero estimated variance unresolved",
            )
        else:
            result["limitations"].append("no_observed_valid_denominator")
    return _screen_view(result, page)


def _screening_duplicates(rows, data):
    """Remove explicit exact aliases before selecting or sampling the population."""
    if not any("duplicate_of" in row for row in rows):
        return {}
    index = {row["candidate_id"]: row for row in rows}
    duplicates = {}
    for row in rows:
        if "duplicate_of" not in row:
            continue
        representative = index.get(row["duplicate_of"])
        sha = row.get("structure_sha256")
        if (
            representative is None or "duplicate_of" in representative
            or not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha)
            or sha != representative.get("structure_sha256")
            or row.get("kept") is not False or row.get("sampled") is True
            or "inclusion_probability" in row
            or any(row.get(k, data[k]) != representative.get(k, data[k])
                   for k in ("composition", "dft_settings_hash", "model_version"))
            or any(row.get(k) is not None and row[k] != representative.get(k)
                   for k in ("valid", "dft_ev", "ml_ev"))
        ):
            raise ValueError("incompatible_screening_duplicate")
        duplicates[row["candidate_id"]] = {"representative": row["duplicate_of"], "structure_sha256": sha}
    return duplicates


def _valid_fraction(valid, unknown, confirmed, unknown_in):
    unknown_out = unknown - unknown_in
    if valid + unknown_in + unknown_out == 0:
        return None, None
    if not (unknown_in or unknown_out):
        return confirmed / valid, [confirmed / valid] * 2
    lower = confirmed / (valid + unknown_out) if valid + unknown_out else 1.0
    upper = (confirmed + unknown_in) / (valid + unknown_in) if valid + unknown_in else 0.0
    return None, [lower, upper]


def _compare_budgets(rows, plan, k, tolerance):
    """Apply one prespecified, nested priority order to a shared DFT pool."""
    priority, budgets, unit, target = (
        plan[field] for field in ("priority", "budgets", "cost_unit", "target_recall")
    )
    index = {row["candidate_id"]: row for row in rows}
    if (
        not isinstance(priority, list) or len(priority) != len(index) or set(priority) != index.keys()
        or not isinstance(unit, str) or not unit.strip()
        or type(target) not in (int, float) or not 0 <= target <= 1
        or not isinstance(budgets, list) or not 2 <= len(budgets) <= 32
        or any(type(b) not in (int, float) or not isfinite(b) or b < 0 for b in budgets)
        or any(b <= a for a, b in pairwise(budgets))
        or any(type(row["cost"]) not in (int, float) or not isfinite(row["cost"]) or row["cost"] <= 0
               for row in rows)
        or any(row.get("valid") is not None and type(row["valid"]) is not bool for row in rows)
    ):
        raise ValueError("invalid_screening_budget_comparison")
    cumulative = list(accumulate(Decimal(str(index[key]["cost"])) for key in priority))
    if not isfinite(cumulative[-1]):
        raise ValueError("invalid_screening_budget_comparison")
    valid = [row for row in rows if row.get("valid") is True]
    target_ids = None
    if len(valid) >= k and all(type(row.get("valid")) is bool for row in rows) and all(
        row.get("dft_ev") is not None and isfinite(row["dft_ev"]) for row in valid
    ):
        target_ids = top_k_with_ties({row["candidate_id"]: row["dft_ev"] for row in valid}, k, tolerance)
    partial = _partial_recall_targets(rows, k, tolerance) if target_ids is None else None
    valid_prefix = list(accumulate((index[key].get("valid") is True for key in priority), initial=0))
    unknown_prefix = list(accumulate((index[key].get("valid") is None for key in priority), initial=0))
    if partial is not None:
        certain, possible = partial
        certain_prefix = list(accumulate((key in certain for key in priority), initial=0))
        possible_prefix = list(accumulate((key in possible for key in priority), initial=0))
    if target_ids is not None:
        target_prefix = list(accumulate((key in target_ids for key in priority), initial=0))
    strata = defaultdict(lambda: dict(total=0, labelled=0))
    for row in rows:
        stratum = strata[row.get("stratum") or "unassigned"]
        stratum["total"] += 1
        stratum["labelled"] += type(row.get("valid")) is bool
    strategies, changes = [], []
    previous = 0
    for budget in budgets:
        limit = bisect_right(cumulative, Decimal(str(budget)))
        total_valid, total_unknown = valid_prefix[-1], unknown_prefix[-1]
        risk, risk_bounds = _valid_fraction(
            total_valid, total_unknown, total_valid - valid_prefix[limit], total_unknown - unknown_prefix[limit]
        )
        recall = target_prefix[limit] / len(target_ids) if target_ids else None
        bounds = _recall_bounds(len(certain), len(possible), certain_prefix[limit], possible_prefix[limit]) if partial else None
        if strategies:
            reduction, interval = _valid_fraction(
                total_valid, total_unknown, valid_prefix[limit] - valid_prefix[previous],
                unknown_prefix[limit] - unknown_prefix[previous],
            )
            gain_bounds = _recall_bounds(
                len(certain), len(possible), certain_prefix[limit] - certain_prefix[previous],
                possible_prefix[limit] - possible_prefix[previous],
            ) if partial else None
            changes.append(dict(
                from_budget=strategies[-1]["budget"], to_budget=budget,
                false_elimination_reduction=reduction, false_elimination_reduction_bounds=interval,
                top_k_recall_gain=recall - strategies[-1]["top_k_recall"] if recall is not None else None,
                top_k_recall_gain_bounds=gain_bounds,
            ))
        strategies.append(dict(
            budget=budget, cost_used=float(cumulative[limit - 1]) if limit else 0,
            retained_count=limit, false_elimination_rate=risk, false_elimination_bounds=risk_bounds,
            top_k_recall=recall, top_k_recall_bounds=bounds,
        ))
        previous = limit
    return dict(
        cost_unit=unit, target_recall=target, budgets=strategies, paired_changes=changes,
        strata=dict(strata),
        first_target_budget=next((r["budget"] for r in strategies
                                  if r["top_k_recall"] is not None and r["top_k_recall"] >= target), None),
        scope="Shared finite candidate pool. Bounds condition on a nonzero valid population.",
    )


def _bernoulli_estimate(result, strata):
    missing = [
        row["candidate_id"] for group in strata.values() for row in group
        if row["sampled"] and type(row.get("valid")) is not bool
    ]
    if missing:
        result["missing_planned_validation_ids"] = sorted(missing)
        result["limitations"].append("missing_planned_validation")
        return
    totals = {True: 0.0, False: 0.0}
    bounds = {True: [0.0, 0.0], False: [0.0, 0.0]}
    result["strata"] = []
    for (kept, stratum, stage), group in strata.items():
        observed = [row for row in group if row["sampled"]]
        successes = sum(row["valid"] for row in observed)
        estimate = sum(1 / row["inclusion_probability"] for row in observed if row["valid"])
        radius = sqrt(log(40 * len(strata)) / 2) * hypot(*(
            1 / row["inclusion_probability"] for row in group if row["inclusion_probability"] < 1
        ))
        if not isfinite(estimate) or not isfinite(radius):
            result["limitations"].append("probability_weights_not_finite")
            return
        lower = max(successes, min(len(group), estimate - radius))
        upper = min(successes + len(group) - len(observed), max(successes, estimate + radius))
        if lower > upper:
            lower, upper = successes, successes + len(group) - len(observed)
        totals[kept] += estimate
        bounds[kept][0] += lower
        bounds[kept][1] += upper
        result["strata"].append(dict(
            kept=kept, stratum=stratum, first_rejected_stage=stage,
            population=len(group), sampled=len(observed),
            sampled_valid=successes, estimated_valid=estimate,
            valid_total_interval=[lower, upper],
        ))
    if any(not row["sampled"] for row in result["strata"]):
        result["limitations"].append("some_strata_have_no_observed_draw")
    retained_low, retained_high = bounds[True]
    rejected_low, rejected_high = bounds[False]
    if rejected_high + retained_high:
        result["false_elimination_interval"] = dict(
            lower=rejected_low / (rejected_low + retained_high) if rejected_low + retained_high else 1.0,
            upper=rejected_high / (rejected_high + retained_low) if rejected_high + retained_low else 0.0,
            confidence=0.95, method="Hoeffding bounds for independent Bernoulli draws with Bonferroni correction",
        )
    observed_sides = {s["kept"] for s in result["strata"] if s["sampled"]}
    denominator = sum(totals.values())
    if not isfinite(denominator):
        result["limitations"].append("probability_weights_not_finite")
    elif denominator and any(s["kept"] not in observed_sides for s in result["strata"]):
        # No draw on an entire side is not evidence of zero valid candidates.
        result["limitations"].append("unsampled_selection_group")
    elif denominator:
        result.update(status="bernoulli_estimate", false_elimination_rate=totals[False] / denominator,
                      uncertainty_method="Ratio of Horvitz-Thompson totals. Interval conditions on a nonzero valid population.")
    else:
        result["limitations"].append("no_observed_valid_denominator")


def _screen_view(result, page):
    if page is not None:
        for field in (
            "unvalidated_ids", "target_ids", "missed_ids", "zero_probability_ids",
            "missing_planned_validation_ids", "draw",
        ):
            if field in result:
                result[field.removesuffix("_ids") + "_count"] = len(result.pop(field))
    return result


def _split_id(value: object) -> str:
    if not is_identifier(value):
        raise ValueError("missing_calibration_split_identity")
    return value


def _observation_key(dft: Mapping[str, object]) -> str | None:
    """A frame identifier is local to its artifact, or global if supplied alone."""
    if "observation_id" not in dft:
        return None
    name = dft["observation_id"]
    if not is_identifier(name):
        raise ValueError("invalid_dft_observation_id")
    artifact = dft.get("artifact_sha256")
    if "artifact_sha256" in dft:
        if not isinstance(artifact, str) or not re.fullmatch("[0-9a-fA-F]{64}", artifact):
            raise ValueError("invalid_dft_artifact_sha256")
        artifact = artifact.lower()
    return json.dumps([artifact, name])


def _calibration_units(rows, held):
    """Link all declared families before filtering missing or failed observations."""
    if not isinstance(held, list):
        raise ValueError("invalid_holdout_metals")
    metals = {_split_id(v) for v in held}
    units = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid_comparison_frame")
        records = [item for item in (row, row.get("ml"), row.get("dft")) if isinstance(item, dict)]
        parent = candidate_parent(*records)
        metal = _split_id(row["metal"])
        if not parent:
            raise ValueError("missing_calibration_split_identity")
        linked = {}
        aliases = list(records)
        for record in records:
            if "identity_refs" in record:
                if not isinstance(record["identity_refs"], dict):
                    raise ValueError("invalid_calibration_identity_refs")
                aliases.append(record["identity_refs"])
        for field in ("metal", "material_id", "rotation_group", "sample_id", "facet", "adsorbate"):
            values = {_split_id(item[field]) for item in aliases if item.get(field) is not None}
            if len(values) > 1:
                raise ValueError("calibration_identity_conflict:" + field)
            linked[field] = next(iter(values), None)
        # Only the sample source links rows. The prediction and DFT files have distinct hashes.
        sources = {
            _split_id(item["source_sha256"]).lower()
            for item in (row, row.get("identity_refs", {})) if item.get("source_sha256") is not None
        }
        if len(sources) > 1:
            raise ValueError("calibration_identity_conflict:source_sha256")
        source = next(iter(sources), None)
        if source is not None and (
            not isinstance(source, str) or not re.fullmatch("[a-fA-F0-9]{64}", source)
        ):
            raise ValueError("invalid_calibration_source_sha256")
        splits = {_split_id(item["split"]).casefold() for item in aliases if "split" in item}
        if metal in metals and splits - {"test", "holdout", "held_out"}:
            raise ValueError("holdout_metal_split_leakage")
        units.append(SimpleNamespace(
            declared_train=splits == {"train"},
            parent_id=parent, source_sha256=source, split="test" if metal in metals else "other",
            dft_observation_key=_observation_key(row["dft"]) if isinstance(row.get("dft"), dict) else None,
            **linked,
        ))
    return zip(units, components(units), strict=True)


def _calibration_model(row):
    ml = row.get("ml", {})
    return tuple(ml.get(field) for field in (
        "weight_ref", "weights_sha256", "head", "model_modal", "config_sha256",
    ))


def _calibration(rows, frames, plan):
    """Empirical error by predeclared disagreement bin, using held-out metals only."""
    if not plan:
        return {"status": "not_evaluated"}
    if not all(_finite_scalar(x) for x in plan["edges"]):
        raise ValueError("invalid_calibration_bins")
    edges = np.asarray(plan["edges"], dtype=float)
    if edges.ndim != 1 or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
        raise ValueError("invalid_calibration_bins")
    units = _calibration_units(rows, plan["holdout_metals"])
    limit = plan.get("max_component_rmse")
    minimum = plan.get("min_parents")
    if limit is not None and (
        not _finite_scalar(limit)
        or limit < 0
        or type(minimum) is not int
        or minimum < 2
        or not isinstance(plan.get("rule_id"), str)
        or missing_group_label(plan["rule_id"])
    ):
        raise ValueError("invalid_group_error_rule")
    bins = defaultdict(dict)
    methods = {}
    unverified = defaultdict(int)
    conditions: dict[tuple[str, str, str | None, str, int], tuple[object, ...]] = {}
    mixed_conditions = set()
    other_metals = set()
    training = defaultdict(set)
    parent_metals = defaultdict(set)
    unsupported = set()
    observed: dict[tuple[str, str], tuple[tuple[object, ...], float, float]] = {}
    repeated = unkeyed = 0
    for row, result, (unit, parent) in zip(rows, frames, units, strict=True):
        parent_metals[parent].add(unit.metal)
        # Controls retain their family links above, but cannot prove training
        # support, claim a model's observation key or contribute to its errors.
        if result.get("prediction_scope", "ml_weight") != "ml_weight":
            continue
        # A holdout list (or a non-held-out row) is not a training manifest.
        # Count only explicit train rows of this weight with aligned reference evidence.
        aligned = (
            result.get("status") == "compared" and unit.dft_observation_key is not None
            and unit.metal in row["dft"].get("geometry", {}).get("species", ())
        )
        if unit.split != "test":
            other_metals.add(unit.metal)
            if (unit.declared_train and aligned and is_identifier(row.get("model_version"))
                    and not frame_state_issue(row["ml"], row["dft"])):
                sha = row["ml"].get("weights_sha256")
                if isinstance(sha, str) and re.fullmatch("[0-9a-fA-F]{64}", sha):
                    training[row["model_version"], json.dumps(_calibration_model(row))].add(unit.metal)
            continue
        if (
            "force_spread" not in row
            or "groups" not in result
            or result.get("force_basis", "raw") != "raw"
            or row["dft"].get("independent_label") is not True
        ):
            continue
        # Keep all family links in the split audit above. An artifact or parent
        # may contain multiple frames; neither is a substitute for a frame id.
        if unit.dft_observation_key is None:
            unkeyed += 1
            continue
        spread = row["force_spread"]
        if not _finite_scalar(spread) or spread < 0:
            raise ValueError("invalid_force_spread")
        key = (
            _split_id(row["model_version"]),
            unit.metal,
            _split_id(row["facet"]) if row.get("facet") is not None else None,
            _split_id(row["adsorbate"]),
            int(np.searchsorted(edges, spread, side="right")),
        )
        dft = row["dft"]
        method = (_calibration_model(row), dft.get("settings_hash"))
        if methods.setdefault(key[:-1], method) != method:
            raise ValueError("calibration_method_conflict")
        if not aligned:
            unsupported.add(key)
        state = tuple(dft.get(field) for field in STATE_FIELDS)
        if conditions.setdefault(key, state) != state:
            mixed_conditions.add(key)
        # Keep the split links and veto reweighting, but not the error of a
        # diagnostic-only row. It must not claim the key of a later valid vote.
        if result.get("status", "compared") != "compared" or (
            "ml" in row and frame_state_issue(row["ml"], row["dft"])
        ):
            unverified[key] += 1
            bins.setdefault(key, {})
            continue
        rmse = result["groups"][plan["group"]]["component_rmse"]
        # A relabelled replay must not move an observation to a different bin
        # or alter the mean error of its parent. Check state before deduplication.
        identity = (key[0], unit.dft_observation_key)
        value = (key, spread, rmse)
        if identity in observed:
            if observed[identity] != value:
                raise ValueError("calibration_observation_conflict")
            repeated += 1
            continue
        observed[identity] = value
        bins[key].setdefault(parent, []).append(rmse)
    # Compare like bins without pooling their errors. A single parent family
    # spanning two metal names cannot serve as a second validation domain.
    support = defaultdict(set)
    cohorts = {}
    for key, parents in bins.items():
        model, metal, facet, ads, index = key
        cohort = (model, facet, ads, index, json.dumps([methods[key[:-1]], conditions[key]], sort_keys=True))
        cohorts[key] = cohort
        if (
            limit is not None and len(parents) >= minimum
            and key not in unsupported and key not in unverified and key not in mixed_conditions
            and all(len(parent_metals[parent]) == 1 for parent in parents)
        ):
            support[cohort].add(metal)
    records = []
    for key, parents in bins.items():
        model, metal, facet, ads, index = key
        checked_metals = sorted(support[cohorts[key]])
        train_metals = sorted(training.get((model, json.dumps(methods[key[:-1]][0])), ()))
        errors = [float(np.mean(v)) for v in parents.values()]
        advice = None
        if key in unverified:
            reason = "unverified_state_or_reference"
        elif key in mixed_conditions:
            reason = "mixed_electronic_conditions"
        elif limit is None:
            reason = "no_error_rule"
        elif len(errors) < minimum:
            reason = "insufficient_independent_parents"
        elif min(errors) <= limit:
            reason = "not_persistently_above_limit"
        else:
            reason = None
            withheld = None
            if metal not in checked_metals or len(checked_metals) < 2:
                withheld = "insufficient_independent_holdout_metals"
            elif not train_metals:
                withheld = "no_matching_training_split_evidence"
            advice = dict(
                action="retain_alternatives_for_dft" if withheld else "reduce_group_weight_and_retain_alternatives",
                reweighting_withheld_reason=withheld,
                rule_id=plan["rule_id"],
                min_parents=minimum,
                max_component_rmse=limit,
                basis="Every supplied holdout parent mean exceeds the declared limit in this bin.",
                further_dft_validation=True,
            )
        records.append(
            dict(
                model_version=model,
                metal=metal,
                facet=facet,
                adsorbate=ads,
                group=plan["group"],
                advice=advice,
                advice_withheld_reason=reason,
                comparable_holdout_metals=checked_metals,
                matched_training_metals=train_metals,
                decision_weight=None,
                decision_state_verified=reason not in {
                    "unverified_state_or_reference", "mixed_electronic_conditions",
                },
                parent_rmse_range=[min(errors), max(errors)] if errors else None,
                bin=index,
                parents=len(errors),
                excluded_unverified_rows=unverified.get(key, 0),
                mean_rmse=float(np.mean(errors)) if errors else None,
            )
        )
    return {
        "status": "descriptive" if any(bins.values()) else "insufficient_evidence",
        "edges": edges.tolist(),
        "records": records,
        "holdout_metals": sorted(set(plan["holdout_metals"])),
        "other_metals_in_batch": sorted(other_metals),
        "repeated_observations": repeated,
        "unkeyed_observations": unkeyed,
        "training_exclusion_verified": False,
        "supplied_split_exclusion_verified": bool(records) and all(r["matched_training_metals"] for r in records),
        "scope": "Isolation only against supplied split=train frames with matching model_version and "
                 "ml.weights_sha256, not proof of complete training history. Reweighting requires at least "
                 "two comparable, independently grouped held-out metals. No automatic reweighting.",
        "reliability_probability": None,
    }


def _prediction_scope(row):
    """The historical 'ml' slot also accepts a method control, not necessarily learned weights."""
    ml = row.get("ml")
    if not isinstance(ml, dict):
        return "unidentified"
    from chem_compute_ml.mlip_model_selection import MODEL_DEFAULTS, _normalize_model

    # All explicit method claims must support ML attribution. A copied weight
    # reference or engine=ml cannot override an unrelated or unknown method.
    declarations = [source[field] for source in (row, ml)
                    for field in ("engine_family", "engine", "method_kind", "method") if field in source]
    for value in declarations:
        if not is_identifier(value):
            return "unidentified"
        if value.casefold() not in ("ml", "mlip") and _normalize_model(value) not in MODEL_DEFAULTS:
            return "method_control"
    if ml.get("weights_sha256") is not None:
        sha = ml["weights_sha256"]
        return "ml_weight" if isinstance(sha, str) and re.fullmatch("[0-9a-fA-F]{64}", sha) else "unidentified"
    if "weight_ref" in ml:
        return "ml_weight" if is_identifier(ml["weight_ref"]) else "unidentified"
    return "unidentified" if declarations else "anonymous"


def _dissociation_counts(scope, truth, votes, conflicts):
    """Report integer counts by method, never pooling methods as independent observations."""
    panels = {}
    for observation, predictions in votes.items():
        if observation in conflicts:
            continue
        positive = truth[observation]
        for model, correct in predictions.items():
            counts = panels.setdefault(model, dict(true_positives=0, false_negatives=0,
                                                   true_negatives=0, false_positives=0))
            if positive:
                counts["true_positives" if correct else "false_negatives"] += 1
            else:
                counts["true_negatives" if correct else "false_positives"] += 1
    for model, counts in sorted(panels.items()):
        positives = counts["true_positives"] + counts["false_negatives"]
        negatives = counts["true_negatives"] + counts["false_positives"]
        yield dict(prediction_scope=scope, **json.loads(model), **counts,
                   dft_dissociated=positives, dft_intact=negatives,
                   recall=counts["true_positives"] / positives if positives else None,
                   false_positive_rate=counts["false_positives"] / negatives if negatives else None)


def _endpoint_accuracy(
    rows: list[dict[str, object]], frames: list[dict[str, object]], metric: str, scope: str,
) -> tuple[dict[str, object], dict[str, int], list[dict]]:
    """Average distinct models per DFT observation, then weight observations equally."""
    truth: dict[str, object] = {}
    votes: dict[str, dict[str, bool]] = defaultdict(dict)
    conflicts: set[str] = set()
    unkeyed = unkeyed_correct = 0
    repeated = 0
    for row, frame in zip(rows, frames, strict=True):
        answer = frame.get(metric)
        if not isinstance(answer, bool):
            continue
        dft = row["dft"]
        ml = row["ml"]
        if not isinstance(dft, dict) or not isinstance(ml, dict):
            raise ValueError("invalid_comparison_frame")
        observation = _observation_key(dft)
        # A conflicting DFT label for the same observation is a source issue
        # across methods. Only the prediction votes are method-specific.
        if observation is not None:
            label = dft[metric.removesuffix("_correct")]
            if truth.setdefault(observation, label) != label:
                conflicts.add(observation)
        if frame.get("prediction_scope") != scope:
            continue
        if observation is None:
            unkeyed += 1
            unkeyed_correct += answer
            continue
        config = ml.get("config_sha256")
        if isinstance(config, str) and re.fullmatch("[0-9a-fA-F]{64}", config):
            config = config.lower()
        identity = dict(config_sha256=config, head=ml.get("head"), model_modal=ml.get("model_modal"))
        if scope == "method_control":
            # Never use a copied ML weight as the identifier of an external control.
            method = frame.get("method")
            if not is_identifier(method) or any(src.get("method", method) != method for src in (row, ml)):
                continue
            identity.update(method=method, engine=frame.get("engine"), model_version=row.get("model_version"))
        elif scope == "ml_weight" and ml.get("weights_sha256") is not None:
            # A version label or installation alias does not change the same weights.
            identity.update(weights_sha256=ml["weights_sha256"].lower())
        else:
            identity.update(weight_ref=ml.get("weight_ref"), model_version=row.get("model_version"))
        model = json.dumps(identity, sort_keys=True)
        predictions = votes[observation]
        if model in predictions:
            if predictions[model] != answer:
                conflicts.add(observation)
            else:
                repeated += 1
        predictions[model] = answer
    scores = [sum(v.values()) / len(v) for k, v in votes.items() if k not in conflicts]
    n = len(scores)
    return (
        {"n": n, "accuracy": fsum(scores) / n if n else None},
        {"observations": n, "unkeyed": unkeyed, "unkeyed_correct": unkeyed_correct,
         "repeated": repeated, "conflicting": len(conflicts)},
        list(_dissociation_counts(scope, truth, votes, conflicts)) if metric == "dissociated_correct" else [],
    )


def _state_review(ml, issue):
    """Separate a route limitation from a missing declaration; neither grants a score."""
    review = {}
    if issue == "unverified_ml_endpoint_convergence":
        review["optimization"] = (
            "not_converged" if ml.get("optimizer_converged") is False else "convergence_evidence_missing"
        )
    if issue in ("unverified_ml_endpoint_convergence", "unverified_magnetic_state"):
        app, caps = ml.get("applicability", {}), ml.get("state_capabilities", {})
        if any(scope.get(key) == "unsupported" for scope in (app, caps)
               for key in ("explicit_spin_control", "magnetic_state_control")):
            review["magnetic_state"] = "unsupported_by_model_route"
            review["next_step"] = "use_spin_conditioned_model_or_dft_not_metadata_backfill"
        elif "magnetic_state_uncontrolled" in app.get("limitations", ()):
            review["magnetic_state"] = "uncontrolled_in_this_run"
        elif issue == "unverified_magnetic_state":
            review["magnetic_state"] = "check_state_and_model_capability_evidence"
    return review


def validate_predictions(data):
    frames = []
    for row in data.get("frames", []):
        try:
            if not isinstance(row, dict):
                raise ValueError("invalid_comparison_frame")
            metrics = compare_frame(row)
            _observation_key(row["dft"])
            issue = frame_state_issue(
                row["ml"], row["dft"], require_metadata=False, endpoint=row.get("endpoint") is True,
            )
            if issue:
                if review := _state_review(row["ml"], issue):
                    metrics["state_review"] = review
                if row.get("endpoint"):
                    withhold_endpoint_scores(metrics)
                elif not descriptive_comparison(issue, row["dft"]):
                    raise ValueError(issue)
                frames.append(dict(metrics, status="geometry_only", reason=issue))
            else:
                frames.append(dict(metrics, status="compared"))
        except (KeyError, ValueError, IndexError, TypeError, ArithmeticError, AttributeError,
                np.linalg.LinAlgError) as exc:
            frames.append(
                {
                    **(exc.metrics if isinstance(exc, _InitialConstraintConflict) else {}),
                    "candidate_id": row.get("candidate_id") if isinstance(row, dict) else None,
                    "status": "not_evaluated",
                    "reason": str(exc),
                }
            )
    # The candidate alone is ambiguous when multiple models share a DFT frame.
    for row, frame in zip(data.get("frames", []), frames, strict=True):
        if isinstance(row, dict):
            frame["prediction_scope"] = _prediction_scope(row)
            for source, key in ((row, "model_version"), (row.get("ml"), "weight_ref"),
                                (row.get("dft"), "observation_id")):
                if isinstance(source, dict) and is_identifier(source.get(key)):
                    frame[key] = source[key]
            if isinstance(row.get("ml"), dict):
                for key in ("engine_family", "engine", "method_kind", "method"):
                    value = row["ml"].get(key, row.get(key))
                    if is_identifier(value):
                        frame[key] = value
    # Keep old, wholly anonymous comparisons readable without letting their
    # denominator depend on how many identified methods accompany them.
    scores = {}
    counts = {}
    rows = data.get("frames", [])
    dissociation = []
    for scope in ("ml_weight", "anonymous"):
        scores[scope], counts[scope] = {}, {}
        for key in ("site_correct", "dissociated_correct"):
            scores[scope][key], counts[scope][key], panels = _endpoint_accuracy(rows, frames, key, scope)
            dissociation.extend(panels)
    if any(f.get("prediction_scope") == "method_control" for f in frames):
        dissociation.extend(_endpoint_accuracy(rows, frames, "dissociated_correct", "method_control")[2])
    primary = "ml_weight" if any(f.get("prediction_scope") == "ml_weight" for f in frames) else "anonymous"
    return {
        "version": "mlip.dft.v1",
        "frames": frames,
        "independent_endpoints": scores[primary],
        "endpoint_observations": counts[primary],
        "dissociation_by_method": dissociation,
        "method_scope": {
            "independent_endpoints": primary,
            "endpoints_by_scope": scores,
            "scope": "Only ml_weight votes use declared weights. Anonymous comparisons are not model evidence. "
                     "Dissociation counts are per method; do not sum shared observations across methods. "
                     "Null recall means no eligible dissociated DFT examples. Named controls are diagnostic only. "
                     "An ML engine declaration alone does not identify weights or prove training.",
        },
        "calibration": _calibration(data.get("frames", []), frames, data.get("calibration")),
        "force_unit": "eV/angstrom",
        "screens": [screening(s) for s in data.get("screens", [])],
    }
