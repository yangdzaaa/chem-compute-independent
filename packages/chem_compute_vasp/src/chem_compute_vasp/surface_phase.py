"""Bounded CHE phase regions for pre-reviewed free energies of one surface."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    che_ph_coefficients,
    nernst_ev_per_ph,
)


def _phases(spec, potential_bounds, ph_bounds):
    baseline = spec["baseline"]
    reference = tuple(baseline[name] for name in ("reference_ref", "surface_ref", "method_ref", "solvent_ref"))
    if not all(item.strip() for item in reference):
        raise ValueError("surface_phase_baseline_reference_required")
    temperature = baseline["temperature_k"]
    convention = ElectrochemicalReservoirConvention(
        potential_scale=spec["potential_scale"], potential_reference_scale=baseline["potential_scale"],
    )
    origin = np.array([potential_bounds[0], ph_bounds[0]], dtype=float)
    span = np.array([potential_bounds[1], ph_bounds[1]], dtype=float) - origin
    nernst = nernst_ev_per_ph(temperature)
    if not all(math.isfinite(v) for v in (baseline["potential_v"], baseline["ph"], *span)):
        raise ValueError("surface_phase_finite_baseline_and_span_required")
    labels = set()
    phases = []
    responses = []
    for phase in spec["phases"]:
        label = phase["id"]
        if not label.strip() or label in labels or not phase["source_ref"].strip():
            raise ValueError("surface_phase_missing_or_duplicate_identity")
        labels.add(label)
        if (tuple(phase[name] for name in ("reference_ref", "surface_ref", "method_ref", "solvent_ref")) != reference
                or phase["temperature_k"] != temperature or phase["energy_model"] != "fixed_charge_che"):
            raise ValueError("surface_phase_incompatible_reference:" + label)
        area = phase["exposed_area_angstrom2"]
        if not 0 < area < math.inf:
            raise ValueError("surface_phase_positive_finite_area_required:" + label)
        electrons = phase["electrons_consumed"]
        target_ph, baseline_ph = che_ph_coefficients(convention, electrons, phase["protons_consumed"])
        # Analytical slopes preserve exact cancellation at fixed RHE voltage.
        response = np.array([phase["reference_surface_free_energy_ev"], electrons,
                             nernst * target_ph, nernst * baseline_ph]) / area
        intercept = response @ [1.0, origin[0] - baseline["potential_v"], origin[1], baseline["ph"]]
        slopes = response[1:3] * span
        if not np.isfinite([intercept, *slopes, intercept + sum(slopes)]).all():
            raise ValueError("surface_phase_energy_outside_numeric_range:" + label)
        phases.append((phase, np.asarray([intercept, *slopes])))
        responses.append(response)
    return phases, origin, span, np.asarray(responses)


def _boundary(left, right, coefficients, tolerance):
    """Clip the pairwise equality line to the box and to lower-envelope half-planes."""
    plane = coefficients[left] - coefficients[right]
    normal = plane[1:]
    length = math.hypot(*normal)
    if length == 0:
        return None
    unit = normal / length
    point = -plane[0] / length * unit
    direction = np.array([-unit[1], unit[0]])
    constraints = [np.array(row) for row in ((0, -1, 0), (-1, 1, 0), (0, 0, -1), (-1, 0, 1))]
    constraints.extend(coefficients[left] - coefficient for i, coefficient in enumerate(coefficients)
                       if i not in {left, right})
    lower, upper = -math.inf, math.inf
    for index, row in enumerate(constraints):
        value = float(row[0] + row[1:] @ point)
        slope = float(row[1:] @ direction)
        if abs(slope) <= 1e-14 * math.hypot(*row[1:]):
            if value > (1e-12 if index < 4 else tolerance):
                return None
            continue
        edge = -value / slope
        if slope > 0:
            upper = min(upper, edge)
        else:
            lower = max(lower, edge)
        if lower > upper:
            return None
    return np.clip(point + np.array([lower, upper])[:, None] * direction, 0, 1)


def review_surface_phase_diagram(spec: dict) -> dict:
    potential_bounds, ph_bounds = spec["potential_bounds_v"], spec["ph_bounds"]
    if any(not -math.inf < bounds[0] < bounds[1] < math.inf for bounds in (potential_bounds, ph_bounds)):
        raise ValueError("surface_phase_requires_increasing_finite_bounds")
    tolerance = spec["tie_tolerance_ev_per_angstrom2"]
    if not 0 <= tolerance < math.inf:
        raise ValueError("surface_phase_tie_tolerance_invalid")
    phases, origin, span, responses = _phases(spec, potential_bounds, ph_bounds)
    coefficients = [value for _, value in phases]
    boundaries = []
    coincident = []

    def location(point):
        potential, ph = point.tolist()
        return {"potential_v": potential, "ph": ph}

    for i, j in combinations(range(len(phases)), 2):
        labels = [phases[k][0]["id"] for k in (i, j)]
        difference = coefficients[i] - coefficients[j]
        if all(abs(difference[0] + difference[1] * x + difference[2] * y) <= tolerance
               for x, y in ((0, 0), (0, 1), (1, 0), (1, 1))):
            coincident.append(labels)
        elif (line := _boundary(i, j, coefficients, tolerance)) is not None:
            boundaries.append({"phases": labels, "endpoints": [location(origin + p * span) for p in line]})

    conditions = []
    upper = np.asarray([potential_bounds[1], ph_bounds[1]])
    baseline = spec["baseline"]
    for query in spec.get("conditions", []):
        xy = np.asarray([query["potential_v"], query["ph"]])
        if not np.isfinite(xy).all() or np.any(xy < origin) or np.any(xy > upper):
            conditions.append({**query, "status": "outside_review_bounds"})
            continue
        # Evaluate at the supplied point, without a round trip via unit-box coordinates.
        energies = responses @ [1.0, xy[0] - baseline["potential_v"], xy[1], baseline["ph"]]
        minimum = min(energies)
        conditions.append({**query, "status": "review",
                           "lowest_phase_ids": [phase["id"] for (phase, _), value in zip(phases, energies, strict=True)
                                                if value - minimum <= tolerance],
                           "surface_free_energies_ev_per_angstrom2": {
                               phase["id"]: float(value)
                               for (phase, _), value in zip(phases, energies, strict=True)
                           }})
    return {
        "status": "review", "scope": "declared_surface_states_fixed_charge_che",
        "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False,
        "baseline": spec["baseline"], "potential_scale": spec["potential_scale"],
        "potential_bounds_v": potential_bounds, "ph_bounds": ph_bounds, "boundaries": boundaries,
        "energetically_indistinguishable_pairs": coincident, "conditions": conditions,
        "source_refs": {phase["id"]: phase["source_ref"] for phase, _ in phases},
    }
