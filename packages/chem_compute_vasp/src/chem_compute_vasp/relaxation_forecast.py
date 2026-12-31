"""Advisory one-sided step intervals at a fixed, already observed ionic step."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from chem_compute_vasp.calculation_analysis import _read_endpoint, incar_values
from chem_compute_vasp.endpoint_identity import _distance_rows, image_distances
from chem_compute_vasp.force_metrics import poscar_mask_text

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from ase import Atoms
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Observation:
    parent: str
    outcar: str
    geometry: str
    cohort: str
    step: int


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def estimate(
    target: Observation, calibration: list[Observation], validation: list[Observation], coverage: float
) -> dict[str, Any]:
    """Use the corrected upper order statistic, conditional on surviving the landmark.

    The rank result requires exchangeability of the declared independent parents.
    Coverage on the separate holdout is a diagnostic, never a guarantee for this run.
    """
    if type(coverage) not in (float, int) or not 0 < coverage < 1:
        raise ValueError("invalid_coverage")
    probability = Fraction(str(coverage))
    point = target.step
    result: dict[str, Any] = dict(
        status="insufficient_evidence", prediction_interval=None, advisory_only=True,
        landmark=point, requested_coverage=coverage, method="upper_order_statistic.v1",
        scope="additional_ionic_steps_given_still_running_at_landmark",
        cohort_sha256=target.cohort, validation_coverage=None,
        independence="declared_parent_groups_with_duplicate_checks",
    )
    all_rows = [target, *calibration, *validation]
    if any(r.cohort != target.cohort for r in all_rows):
        return dict(result, reason="cohort_mismatch")
    for identities in ([r.parent.strip() for r in all_rows], [r.outcar for r in all_rows],
                       [r.geometry for r in all_rows]):
        if not all(identities) or len(set(identities)) != len(all_rows):
            return dict(result, reason="nonindependent_trajectories")
    # Earlier verified stops are outside the risk set. Unverified or
    # interrupted histories are rejected before reaching this function.
    sizes = sorted(r.step - point for r in calibration if r.step > point)
    held = [r.step - point for r in validation if r.step > point]
    rank = math.ceil((len(sizes) + 1) * probability)
    result.update(
        rank=rank, calibration_size=len(sizes), validation_size=len(held),
        finished_by_landmark={"calibration": len(calibration) - len(sizes),
                              "validation": len(validation) - len(held)},
        history_sha256=_digest([sorted((r.parent, r.outcar) for r in subset)
                                for subset in (calibration, validation)]),
    )
    if rank > len(sizes):
        return dict(result, reason="insufficient_calibration")
    if not held:
        return dict(result, reason="insufficient_validation")
    upper = sizes[rank - 1]
    hits = sum(step <= upper for step in held)
    result.update(validation_hits=hits, validation_coverage=hits / len(held))
    if hits < len(held) * probability:
        return dict(result, reason="holdout_coverage_below_requested")
    return dict(result, status="historical_estimate", reason="held_out_history",
                prediction_interval=[1, upper])


def observation(
    diagnosis: dict[str, Any], parent: str, *, poscar: str, incar: str,
    potentials: tuple[str, ...], historical: bool,
) -> Observation:
    """Use inputs and OUTCAR from one local, continuous fixed-cell relaxation."""
    import numpy as np

    health = diagnosis.get("trajectory_health") or {}
    out = diagnosis.get("outcar_summary") or {}
    method = diagnosis.get("method_check") or {}
    remaining = health.get("remaining_steps") or {}
    segments = health.get("segments") or []
    if (len(segments) != 1 or out.get("run_header_count") != 1 or not out.get("source_unchanged")
            or out.get("truncated") or not re.fullmatch("[a-f0-9]{64}", out.get("source_sha256") or "")):
        raise ValueError("incomplete_or_segmented_trajectory")
    segment = segments[0]
    progress = segment["progress"]
    step = progress.get("last_iteration")
    if {"relaxation_outcar_input_geometry_mismatch", "relaxation_outcar_input_cell_mismatch"}.intersection(
        diagnosis.get("structure_issues") or ()
    ):
        raise ValueError("trajectory_input_mismatch")
    if (not step or progress["first_iteration"] != 1 or step != progress["observed_steps"]
            or step != health.get("complete_steps") or step != out.get("last_ionic_iteration")
            or not health.get("latest_frame_confirmed") or not progress.get("scf_confirmed")
            or segment.get("nonconverged_steps") or segment.get("unknown_scf_steps")
            or out.get("error_markers") or diagnosis.get("structure_issues")):
        raise ValueError("unverified_ionic_or_electronic_history")
    if historical:
        if remaining.get("status") != "observed_converged" or remaining.get("terminal_iteration") != step:
            raise ValueError("unverified_history_endpoint")
    elif (step < 5 or out.get("completed") or out.get("reached_required_accuracy")
          or diagnosis.get("failure_class") not in {"partial_progress", "unknown", "convergence_unknown"}
          or not remaining.get("unused_nsw_after_complete_step")
          or health.get("endpoint_force_below_negative_ediffg") is not False):
        raise ValueError("live_relaxation_window_required")

    params = segment["parameters"]
    grid = health.get("kpoints") or {}
    declared = incar_values(incar)
    declared.pop("SYSTEM", None)
    limited = set(method.get("unverified") or ())
    rounded = set(method.get("precision_limited") or ()) & set(method.get("echo_only") or ())
    if (not potentials or grid.get("status") != "consistent" or not out.get("version_line")
            or method.get("conflicts") or limited - (rounded & {"EDIFFG"})
            or not {"IBRION", "NSW", "POTIM", "EDIFFG", "ISIF"}.issubset(params)
            or params["IBRION"] not in {"1", "2", "3"} or params["ISIF"] not in {"0", "1", "2"}
            or float(params["EDIFFG"].upper().replace("D", "E")) >= 0):
        raise ValueError("unverified_calculation_method")
    data = out.get("initial_geometry") or {}
    atoms = _read_endpoint(poscar)
    if atoms is None or not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError("trajectory_input_mismatch")
    initial = np.asarray(data.get("positions_direct"), dtype=float)
    cell = np.asarray(data.get("cell_ang"), dtype=float)
    if (initial.shape != atoms.positions.shape or cell.shape != (3, 3)
            or not np.isfinite(initial).all() or not np.allclose(cell, atoms.cell, atol=2e-5, rtol=0)
            or np.max(image_distances(initial @ atoms.cell - atoms.positions, atoms.cell)) > 2e-5):
        raise ValueError("trajectory_input_mismatch")
    masks = poscar_mask_text(poscar, project_lattice=True)
    symbols = atoms.get_chemical_symbols()
    atoms.set_scaled_positions(initial)
    cohort = _digest([out["version_line"], declared, params, potentials, grid, cell.tolist(), symbols, masks])
    return Observation(parent.strip(), out["source_sha256"], _geometry_key(atoms, symbols, masks), cohort, step)


def _distance_bins(distances: NDArray[np.float64]) -> list[int]:
    """Resolve round-off at half bins before rounding to the existing 1e-5 Å grid."""
    import numpy as np

    return [int(value) for value in np.rint(np.round(distances * 1e5, 5))]


def _geometry_key(atoms: Atoms, symbols: list[str], masks: tuple[tuple[bool, bool, bool], ...]) -> str:
    """Veto repeated starts, not a proof of structural equivalence."""
    import numpy as np

    tags = list(zip(symbols, masks, strict=True))
    groups = Counter(tags)
    # Never pick the first atom from interchangeable sites. Refine crowded
    # groups using local distances; the search radius is for indexing only.
    signatures = [_digest(tag) for tag in tags]
    if min(groups.values()) > 3:
        from ase.neighborlist import natural_cutoffs, neighbor_list

        neighbours: list[list[tuple[str, int]]] = [[] for _ in tags]
        cutoffs: Callable[[Atoms, float], list[float]] = natural_cutoffs
        pairs: Callable[
            [str, Atoms, list[float]], tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]
        ] = neighbor_list
        # Query slightly beyond the cutoff, then apply ASE's strict boundary
        # at 1e-10 Å to discard translation-dependent floating-point noise.
        radii = np.asarray(cutoffs(atoms, 1.2))
        rows, cols, distances = pairs("ijd", atoms, (radii + 1e-10).tolist())
        inside = np.round(distances, 10) < np.round(radii[rows] + radii[cols], 10)
        for i, j, distance in zip(rows[inside], cols[inside], _distance_bins(distances[inside]), strict=True):
            neighbours[i].append((signatures[j], distance))
        signatures = [_digest([tag, sorted(row)]) for tag, row in zip(tags, neighbours, strict=True)]
    # Use at most three complete anchor rows, sorting neighbours and anchors.
    # For highly symmetric starts with no small orbit keep the local signature
    # multiset alone: a collision withholds an estimate rather than admitting a duplicate.
    counts = Counter(signatures)
    centers: list[int] = []
    for key in sorted(counts, key=lambda item: (counts[item], item)):
        if len(centers) + counts[key] > 3:
            break
        centers.extend(i for i, signature in enumerate(signatures) if signature == key)
    fingerprints = sorted(
        _digest(sorted(zip(tags, _distance_bins(row), strict=True)))
        for row in _distance_rows(atoms, centers)
    )
    return _digest([sorted(signatures), fingerprints])
