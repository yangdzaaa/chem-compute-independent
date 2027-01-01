"""Read caller-supplied rigid height scans, not a VASP execution receipt."""

import math

import numpy as np


def review_height_scan(request: dict, parameters: dict) -> dict:
    if (request.keys() - {"axis", "request_id", "values", "energy_ev", "normal_force_ev_per_ang"}
            or parameters.keys() != {"policy", "derivative_tolerance_ev_per_ang", "force_tolerance_ev_per_ang"}
            or parameters["policy"] != "rigid-height-series.v1"):
        raise ValueError("height_scan_requires_rigid_height_policy_and_both_tolerances")
    tolerance = parameters["force_tolerance_ev_per_ang"]
    residual_limit = parameters["derivative_tolerance_ev_per_ang"]
    if any(type(v) not in (int, float) or not 0 < v < math.inf for v in (tolerance, residual_limit)):
        raise ValueError("height_scan_requires_positive_finite_tolerances")
    columns = [request.get(k) for k in ("values", "energy_ev", "normal_force_ev_per_ang")]
    if (not all(isinstance(col, list) and len(col) >= 3 for col in columns)
            or len({len(col) for col in columns}) != 1
            or any(type(v) not in (float, int) or not math.isfinite(v) for col in columns for v in col)):
        raise ValueError("height_scan_requires_three_aligned_finite_columns")
    z, energy, force = (np.asarray(col, dtype=float) for col in columns)
    if not np.all(z[1:] > z[:-1]):
        raise ValueError("height_scan_requires_increasing_heights")
    # Unequal spacing matters when points have been added near a minimum.
    # Do not use one-sided endpoint derivatives to certify stationarity.
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        gradient = np.gradient(energy - energy.min(), z)
        slopes = np.diff(energy) / np.diff(z)
        residual = gradient + force
        curvature = 2 * np.diff(slopes) / (z[2:] - z[:-2])
    points, minima, candidates, brackets = [], [], [], []
    for i in range(len(z)):
        interior = 0 < i < len(z) - 1
        points.append(dict(height_angstrom=float(z[i]), energy_ev=float(energy[i]),
                           normal_force_ev_per_ang=float(force[i]),
                           derivative_agreement=bool(abs(residual[i]) <= residual_limit) if interior else None,
                           force_plus_gradient_ev_per_ang=float(residual[i]) if interior else None))
        if i and force[i-1] > tolerance and force[i] < -tolerance:
            brackets.append([float(z[i-1]), float(z[i])])
        if not interior or energy[i] >= min(energy[i-1], energy[i+1]):
            continue
        checks = {
            "restoring_force": bool(force[i-1] > tolerance and force[i+1] < -tolerance),
            "weak_normal_force": bool(abs(force[i]) <= tolerance),
            "derivative_agreement": bool(abs(residual[i]) <= residual_limit),
        }
        accepted = all(checks.values())
        if accepted:
            candidates.append(float(z[i]))
        minima.append(dict(height_angstrom=float(z[i]), curvature_ev_per_angstrom2=float(curvature[i-1]),
                           checks=checks, candidate_for_review=accepted,
                           refine_interval_angstrom=z[i-1:i+2:2].tolist()))
    # A weak, flat suffix alone does not establish separation from the slab.
    tail = len(z) - 1
    while (tail and abs(slopes[tail-1]) <= tolerance
           and max(abs(force[tail-1]), abs(force[tail])) <= tolerance):
        tail -= 1
    flat = tail == 0
    edges = []
    for i, j, side, sign in ((0, 1, "lower", -1), (-1, -2, "higher", 1)):
        if energy[i] == energy.min() and energy[i] < energy[j] and not flat:
            edge = {"height_angstrom": float(z[i])}
            if sign * force[i] < -tolerance:
                edge["refine_interval_angstrom"] = sorted((float(z[i]), float(z[j])))
            else:
                edge["extend_toward"] = side
            edges.append(edge)
    actions = []
    if flat:
        actions.append("weak_flat_scan_not_binding_evidence_sample_closer_if_clear")
    if any("extend_toward" in edge for edge in edges):
        actions.append("extend_minimum_edge_if_clear_and_check_periodic_images")
    if any("refine_interval_angstrom" in edge for edge in edges):
        actions.append("force_points_inward_check_sign_and_refine_edge_interval")
    if brackets:
        actions.append("bisect_restoring_force_intervals")
    if any(not m["candidate_for_review"] for m in minima):
        actions.append("check_force_sign_energy_convention_and_refine_near_minimum")
    if candidates:
        actions.append("check_contacts_and_other_degrees_of_freedom_before_relaxation")
    return {
        "axis": "height", "policy": parameters, "points": points,
        "scope": "caller_supplied_rigid_scan_only_not_relaxation_or_binding_evidence",
        "source_verified": False, "candidate_heights_angstrom": candidates,
        "local_minima": minima, "minimum_edges": edges, "weak_flat_scan": flat,
        "weak_flat_tail_angstrom": [float(z[tail]), float(z[-1])] if tail < len(z) - 1 else None,
        "restoring_force_intervals_angstrom": brackets,
        "next_checks": actions or ["review_scan_range_and_force_direction"],
    }
