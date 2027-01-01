"""Finite-budget rigid perturbations on a single, caller-specified adsorption branch."""

from __future__ import annotations

from itertools import groupby, pairwise

import numpy as np
from scipy.spatial.transform import Rotation

from chem_compute_ml.adsorption import groups, unwrap
from chem_compute_ml.energy_ties import within_energy_limit

FIXED_COORDINATE_TOLERANCE = 1e-8


def frozen_fractional_shift(origin, positions, active_mask):
    """Measure direct-coordinate motion along fixed axes, modulo periodic images."""
    shifts = origin.cell.scaled_positions(np.asarray(positions, float) - origin.positions)
    shifts[:, origin.pbc] -= np.rint(shifts[:, origin.pbc])
    frozen = ~np.asarray(active_mask, dtype=bool)
    return float(np.max(np.abs(shifts[frozen]), initial=0))


def scan_positions(a, p, scan):
    ads, _, _, n = groups(a, p)
    z = np.array(scan["offsets_A"], float)
    if (
        z.ndim != 1
        or not 3 <= len(z) <= 128
        or not np.all(np.diff(z) > 0)
        or not np.isfinite(z).all()
    ):
        raise ValueError("require_3_to_128_strictly_increasing_offsets_A")
    budget = scan["budget"]
    for name in (
        "derivative_tolerance_eV_A",
        "minimum_tie_tolerance_eV",
        "min_lateral_image_distance",
        "lateral_limit_eV_A",
        "torque_limit_eV",
        "repulsion_eV_A",
    ):
        if name in scan and not 0 <= scan[name] < np.inf:
            raise ValueError("invalid_scan_limit:" + name)
    if "plateau" in scan:
        platform = scan["plateau"]
        if (
            type(platform["points"]) is not int
            or not 2 <= platform["points"] < len(z)
            or not 0 <= platform["spread_eV"] < np.inf
            or not 0 <= platform["max_force_eV_A"] < np.inf
        ):
            raise ValueError("invalid_plateau_contract")
    if (
        type(budget) is not int
        or not len(z) <= budget <= 128
        or len(z) + len(scan.get("perturbations", [])) > budget
    ):
        raise ValueError("invalid_scan_budget")
    steps = scan.get("surface_steps", 0)
    points = scan.get("perturbations", [])
    if (
        type(steps) is not int
        or not 0 <= steps <= budget - len(z) - len(points)
        or (
            steps
            and (
                scan.get("adaptive") is not True
                or not points
                or any(
                    p["z_A"] not in z or not (
                        p.get("angle_deg") or np.any(p.get("lateral_A", 0))
                        or np.any(p.get("rotation_vector_deg", 0))
                    )
                    for p in points
                )
            )
        )
    ):
        raise ValueError("invalid_surface_refinement_budget_or_anchor")
    xyz = unwrap(a, ads)
    image_shifts = a.positions[ads] - xyz
    center = np.average(xyz, axis=0, weights=a.get_masses()[ads])
    samples = [{"z_A": float(s)} for s in z]
    result = []
    for item in samples + scan.get("perturbations", []):
        if (
            set(item) - {"z_A", "angle_deg", "lateral_A", "rotation_vector_deg"}
            or not np.isfinite([item["z_A"], item.get("angle_deg", 0)]).all()
            or ("angle_deg" in item and "rotation_vector_deg" in item)
        ):
            raise ValueError("invalid_scan_coordinate_or_unit")
        # A zero height offset is the exact ordered input, including periodic image choices.
        if item["z_A"] == 0 and len(item) == 1:
            result.append(a.positions.tolist())
            continue
        shifted = xyz + item["z_A"] * n
        if "angle_deg" in item or "rotation_vector_deg" in item:
            vector = np.asarray(item.get("rotation_vector_deg", n * item.get("angle_deg", 0)), float)
            if (
                vector.shape != (3,) or not np.isfinite(vector).all()
                or ("rotation_vector_deg" in item and np.linalg.norm(vector) > 180)
            ):
                raise ValueError("invalid_scan_rotation_vector_deg")
            rotation = Rotation.from_rotvec(vector, degrees=True)
            shifted += rotation.apply(xyz - center) - (xyz - center)
        if "lateral_A" in item:
            delta = np.asarray(item["lateral_A"], float)
            if delta.shape != (3,) or not np.isfinite(delta).all() or not np.isclose(delta @ n, 0):
                raise ValueError("lateral_A_must_be_tangential")
            shifted += delta
        positions = a.positions.copy()
        positions[ads] = shifted + image_shifts
        result.append(positions.tolist())
    return result


def evaluate_scan(rows, scan):
    z = np.array(scan["offsets_A"], float)
    expected = len(z) + len(scan.get("perturbations", []))
    if len(rows) != expected or len(z) < 3:
        return dict(
            status="incomplete_window",
            expected=expected,
            observed=len(rows),
            local_minima=[],
            zero_crossings_A=[],
            plateau=dict(status="unknown"),
        )
    image_limit = scan.get("min_lateral_image_distance")

    def image_check(row):
        if image_limit is None:
            return "not_requested"
        distance = row["adsorption"].get("image_min_A")
        if distance is None:
            pbc = row.get("geometry", {}).get("pbc")
            return "not_applicable" if pbc is not None and not any(pbc[:2]) else "unavailable"
        return "below_limit" if distance < image_limit else "meets_limit"

    needs_image_review = {"below_limit", "unavailable"}
    samples = rows[: len(z)]
    energies = np.array([r["energy_ev"] for r in samples])
    derivative_energy = (
        np.array([r["free_energy_ev"] for r in rows])
        if all(r.get("free_energy_ev") is not None for r in rows) else None
    )
    work_energy = derivative_energy[:len(z)] if derivative_energy is not None else energies
    force = np.array([r["force_metrics"]["raw"]["normal"] for r in samples])
    normal = np.asarray(samples[0]["force_metrics"].get("normal", []), dtype=float)
    gradient = np.gradient(work_energy, z, edge_order=2)
    curvature = 2 * np.diff(np.diff(work_energy) / np.diff(z)) / (z[2:] - z[:-2])
    minima = []
    proposed = []
    points = []
    for i, row in enumerate(samples):
        g = row["adsorption"]
        raw = row["force_metrics"]["raw"]
        points.append(
            {
                "offset_A": float(z[i]),
                "candidate_id": row.get("candidate_id"),
                "height_A": g["com_height_A"],
                "energy_eV": float(energies[i]),
                "normal_eV_A": float(force[i]),
                "active_normal_eV_A": row["force_metrics"].get("active", {}).get("normal"),
                "constraint_compatible": row.get("scan_constraint_compatible"),
                "max_fixed_fractional_shift": row.get("scan_fixed_fractional_shift"),
                "force_plus_gradient_eV_A": float(force[i] + gradient[i]),
                "parallel_eV_A": raw["parallel"],
                "torque_eV": raw["torque_eV"],
                "internal_max_eV_A": raw.get("internal_max"),
                "review_actions": row["force_metrics"].get("advice", []),
                "min_distance_A": g["min_distance_A"],
                "image_min_A": g.get("image_min_A"),
                "lateral_image_check": image_check(row),
                "contacts": g["contacts"],
                "bonds": g["bonds"],
            }
        )
        if (
            0 < i < len(z) - 1
            and energies[i] < min(energies[i - 1], energies[i + 1])
            and curvature[i - 1] > 0
        ):
            bracket = bool(force[i - 1] > 0 > force[i + 1])
            values = {
                "derivative_tolerance_eV_A": abs(float(force[i] + gradient[i])),
                "lateral_limit_eV_A": float(np.linalg.norm(raw["parallel"])),
                "torque_limit_eV": float(np.linalg.norm(raw["torque_eV"])),
            }
            limits = {
                name: {
                    "observed": value,
                    "caller_limit": scan.get(name),
                    "within_limit": value <= scan[name] if name in scan else None,
                }
                for name, value in values.items()
            }
            fragments = g.get("fragment_contacts", [])
            contact_complete = all((fragment["coordination"] or 0) > 0 for fragment in fragments)
            valid = bool(
                bracket
                and not any(
                    action.get("quantity") in ("internal", "parallel", "torque_eV")
                    for action in row["force_metrics"].get("advice", [])
                )
                and all(r["within_limit"] is not False for r in limits.values())
                and g["contacts"]
                and contact_complete
                and points[i]["lateral_image_check"] not in needs_image_review
                and row.get("scan_constraint_compatible") is not False
                and not {"bonds", "contacts"}.intersection(g["incomplete"])
                and not g["short"]
                and not g["lost_contacts"]
                and g["bonds"] == samples[0]["adsorption"]["bonds"]
            )
            minima.append(
                {
                    "index": i,
                    "height_A": g["com_height_A"],
                    "curvature_eV_A2": float(curvature[i - 1]),
                    "force_bracket": bracket,
                    "lateral_image_check": points[i]["lateral_image_check"],
                    "checks": limits,
                    "fragment_contacts_complete": contact_complete,
                    "needs_dft": True,
                    "candidate_for_review": valid,
                    "well_depth_eV": None,
                }
            )
            proposed.extend([(z[i - 1] + z[i]) / 2, (z[i] + z[i + 1]) / 2])
    plateau = dict(status="not_requested", well_depth_qualified=False)
    if "plateau" in scan:
        policy = scan["plateau"]
        k = policy["points"]
        if not 2 <= k < len(z):
            raise ValueError("invalid_platform_size")
        peak = max(
            float(np.hypot(f, np.linalg.norm(r["force_metrics"]["raw"]["parallel"])))
            for f, r in zip(force[-k:], samples[-k:], strict=True)
        )
        complete = not any(
            {"contacts", "bonds"}.intersection(row["adsorption"]["incomplete"])
            for row in samples[-k:]
        )
        peak_fragment = max((
            np.linalg.norm(fragment["raw"]["net"])
            for row in samples[-k:]
            for fragment in row["force_metrics"].get("fragments", [])
        ), default=peak)
        checks = dict(
            flat=bool(np.ptp(energies[-k:]) <= policy["spread_eV"]),
            weak_net_force=peak <= policy["max_force_eV_A"],
            weak_fragment_forces=peak_fragment <= policy["max_force_eV_A"],
            constraint_compatible=all(row.get("scan_constraint_compatible") is not False for row in samples[-k:]),
            separated=all(
                g["coordination"] == 0
                and not g["short"]
                and not {"contacts", "bonds"}.intersection(g["incomplete"])
                and g["bonds"] == samples[0]["adsorption"]["bonds"]
                for g in [r["adsorption"] for r in samples[-k:]]
            ),
        )
        plateau = dict(
            status="unknown" if not complete else "supported" if all(checks.values()) else "unsupported",
            well_depth_qualified=complete and all(checks.values()),
            checks=checks,
            max_net_force_eV_A=peak,
            max_fragment_force_eV_A=float(peak_fragment),
            spread_eV=float(np.ptp(energies[-k:])),
        )
        # A flat tail of this periodic cell is still observed. It need not be
        # a usable reference for the caller's specified lateral isolation.
        if image_limit is not None:
            plateau["lateral_image_checks"] = [point["lateral_image_check"] for point in points[-k:]]
            if needs_image_review.intersection(plateau["lateral_image_checks"]):
                plateau["well_depth_qualified"] = False
        if plateau["well_depth_qualified"]:
            for item in minima:
                i = item["index"]
                if (
                    i < len(z) - k
                    and item["candidate_for_review"]
                    and energies[i] < min(energies[-k:])
                ):
                    item["well_depth_eV"] = float(energies[-k:].mean() - energies[i])
    budget = scan["budget"] - len(rows)
    perturbations = []
    for index, (point, row) in enumerate(zip(scan.get("perturbations", []), rows[len(z) :], strict=True), len(z)):
        i = np.where(z == point["z_A"])[0]
        delta = float(row["energy_ev"] - energies[i[0]]) if len(i) else None
        g = row["adsorption"]
        anchor = samples[i[0]]["adsorption"] if len(i) else None
        missing = set(g["incomplete"]) | set(anchor["incomplete"] if anchor else ())
        bonds_changed = g["bonds"] != anchor["bonds"] if anchor and "bonds" not in missing else None
        contacts_changed = g["contacts"] != anchor["contacts"] if anchor and "contacts" not in missing else None
        changed = True if True in (bonds_changed, contacts_changed) else (
            False if bonds_changed is False and contacts_changed is False else None
        )
        work = None
        rotated = bool(point.get("angle_deg") or np.any(point.get("rotation_vector_deg", 0)))
        if len(i) and "normal" in row["force_metrics"]:
            direction = np.array(row["force_metrics"]["normal"])

            def drive(sample, point=point, direction=direction):
                raw = sample["force_metrics"]["raw"]
                vector = point.get("rotation_vector_deg", direction * point.get("angle_deg", 0))
                return np.dot(raw["parallel"], point.get("lateral_A", [0, 0, 0])) + np.dot(
                    raw["torque_eV"], np.deg2rad(vector)
                )

            energy_delta = derivative_energy[index] - work_energy[i[0]] if derivative_energy is not None else delta
            work = float(energy_delta + 0.5 * (drive(samples[i[0]]) + drive(row)))
        perturbations.append(
            dict(
                **point,
                route="coupled" if rotated and np.any(point.get("lateral_A", 0))
                else "orientation" if rotated else "lateral",
                candidate_id=row.get("candidate_id"),
                constraint_compatible=row.get("scan_constraint_compatible"),
                max_fixed_fractional_shift=row.get("scan_fixed_fractional_shift"),
                delta_eV=delta,
                image_min_A=g.get("image_min_A"),
                lateral_image_check=image_check(row),
                delta_plus_trapezoid_work_eV=work,
                connectivity_changed=changed,
                identity=dict(
                    candidate_denticity=g.get("denticity"),
                    anchor_denticity=anchor.get("denticity") if anchor else None,
                    bonds_changed=bonds_changed,
                    contacts_changed=contacts_changed,
                    evidence_complete=changed is not None and not missing,
                ),
                normal_eV_A=row["force_metrics"]["raw"]["normal"],
                torque_eV=row["force_metrics"]["raw"]["torque_eV"],
                parallel_eV_A=row["force_metrics"]["raw"]["parallel"],
                review_actions=row["force_metrics"].get("advice", []),
                retain_for_review=bool(
                    changed is not False
                    or image_check(row) in needs_image_review
                    or delta is None
                    or delta < 0
                    or g["short"]
                    or g["incomplete"]
                    or row.get("scan_constraint_compatible") is False
                    or row["force_metrics"].get("advice")
                ),
            )
        )

    def crossings(level):
        # A zero plateau has no unique root. Only bracketed reversals support a root interval.
        off_level = np.flatnonzero(force != level)
        brackets = []
        for left, right in pairwise(off_level):
            if not force[left] > level > force[right]:
                continue
            if right > left + 1:
                low, high = z[left + 1], z[right - 1]
            else:
                low = high = z[left] + (z[right] - z[left]) * (
                    (force[left] - level) / (force[left] - force[right])
                )
            brackets.append([float(low), float(high)])
        return brackets

    repulsion = scan.get("repulsion_eV_A")
    intervals = np.diff(work_energy) + np.diff(z) * (force[:-1] + force[1:]) / 2
    alternatives = [p["candidate_id"] for p in perturbations if p["retain_for_review"]]
    derivative_limit = scan.get("derivative_tolerance_eV_A")
    conflicts = [
        point["candidate_id"] for point in points
        if derivative_limit is not None and abs(point["force_plus_gradient_eV_A"]) > derivative_limit
    ]
    alternatives.extend(conflicts)
    alternatives.extend(point["candidate_id"] for point in points
                        if point["lateral_image_check"] in needs_image_review)
    alternatives.extend(point["candidate_id"] for point in points
                        if point["constraint_compatible"] is False)
    alternatives.extend(points[entry["index"]]["candidate_id"] for entry in minima
                        if not entry["fragment_contacts_complete"])
    if len(minima) > 1:
        alternatives.extend(points[entry["index"]]["candidate_id"] for entry in minima)
    flat_minima = []
    start = 0
    for energy, run in groupby(energies):
        stop = start + sum(1 for _ in run)
        if (
            stop - start > 1 and start > 0 and stop < len(z)
            and energy < min(energies[start - 1], energies[stop])
        ):
            candidates = [p["candidate_id"] for p in points[start:stop]]
            flat_minima.append(dict(offset_interval_A=[float(z[start]), float(z[stop - 1])],
                                    candidate_ids=candidates, energy_eV=float(energy)))
            alternatives.extend(candidates)
            proposed.extend([(z[start - 1] + z[start]) / 2, (z[stop - 1] + z[stop]) / 2])
        start = stop
    minimum = energies.min()
    boundary = [points[i]["candidate_id"] for i in (0, len(points) - 1) if energies[i] == minimum]
    alternatives.extend(boundary)
    energy_ties = {}
    if "minimum_tie_tolerance_eV" in scan:
        tolerance = scan["minimum_tie_tolerance_eV"]
        tied = [
            point["candidate_id"] for point, energy in zip(points, energies, strict=True)
            if within_energy_limit(energy.item(), minimum.item(), tolerance)
        ]
        energy_ties = dict(minimum_tie_tolerance_eV=tolerance, grid_minimum_candidates=tied)
        if len(tied) > 1:
            alternatives.extend(tied)
    zero_brackets = crossings(0)
    repulsion_brackets = crossings(repulsion) if repulsion is not None else None
    return {
        "points": points,
        "min_lateral_image_distance": image_limit,
        "status": "evaluated",
        "plateau": plateau,
        "retain_alternatives": list(dict.fromkeys(alternatives)),
        "normal": normal.tolist() if normal.size else None,
        "derivative_conflicts": conflicts,
        "height_interval_work_residual_eV": intervals.tolist(),
        "derivative_energy_basis": "calculator_free_energy" if derivative_energy is not None else "reported_energy",
        **energy_ties,
        "minimum_status": "multiple" if len(minima) > 1 else "single" if minima else "unresolved",
        "route_counts": {
            "height": len(points),
            **{route: sum(p["route"] == route for p in perturbations)
               for route in ("orientation", "lateral", "coupled")},
        },
        "local_minima": minima,
        "flat_minimum_intervals": flat_minima,
        "minima_count": len(minima),
        "zero_crossings_A": [left for left, right in zero_brackets if left == right],
        "zero_crossing_brackets_A": zero_brackets,
        "repulsion_threshold_eV_A": repulsion,
        "repulsive_side_onset_offsets_A": (
            [left for left, right in repulsion_brackets if left == right] if repulsion_brackets is not None else None
        ),
        "perturbations": perturbations,
        "boundary_minimum": bool(boundary),
        "boundary_candidate_ids": boundary,
        "remaining_budget": budget,
        "suggested_refinement_offsets_A": sorted(set(proposed))[:budget],
        "scope": "Rigid MLIP proposals only. Work residual uses endpoint forces and torques along a straight translation and fixed-axis rotation. Check finite steps and connectivity before DFT.",
    }
