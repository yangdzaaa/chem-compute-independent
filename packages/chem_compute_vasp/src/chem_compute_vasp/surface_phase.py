"""Bounded CHE phase regions for pre-reviewed free energies of one surface."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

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
        "phases": spec["phases"], "tie_tolerance_ev_per_angstrom2": tolerance,
        "stoichiometry_scope": "declared_signed_counts_per_exposed_area_not_independently_balanced",
        **({"potential_series": _potential_series(spec, conditions)} if "potential_series_ph" in spec else {}),
    }


def _potential_series(spec: dict[str, Any], conditions: list[dict[str, Any]]) -> dict[str, Any]:
    """Export one isothermal pH slice, not a trajectory connecting different reservoirs."""
    import csv
    import hashlib
    import json
    from io import StringIO

    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSource,
        ScientificPlot,
    )

    ph = spec["potential_series_ph"]
    # Retain the original condition index. All repeats remain in the main report.
    selected: dict[float, tuple[int, dict[str, Any]]] = {}
    for i, row in enumerate(conditions, 1):
        if row["status"] == "review" and row["ph"] == ph:
            selected.setdefault(row["potential_v"], (i, row))
    if len(selected) < 2:
        return {"status": "unavailable", "ph": ph, "reason": "need_two_distinct_in_bounds_potentials_at_selected_ph"}

    declaration = hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()
    baseline = spec["baseline"]
    scale = spec["potential_scale"]
    unit = f"V vs {scale}"
    temperature = baseline["temperature_k"]
    tolerance = spec["tie_tolerance_ev_per_angstrom2"]
    table = StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow([
        "phase_id", "source_ref", "condition_1based", "potential_v", "potential_scale", "ph", "temperature_k",
        "surface_free_energy_ev_per_angstrom2", "among_lowest", "tie_tolerance_ev_per_angstrom2",
        "reference_surface_free_energy_ev", "exposed_area_angstrom2", "electrons_consumed", "protons_consumed",
        "baseline_potential_v", "baseline_potential_scale", "baseline_ph", "reference_ref", "surface_ref",
        "method_ref", "solvent_ref", "declaration_sha256",
    ])

    def text(value: str) -> str:
        return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value

    datasets = []
    for j, phase in enumerate(spec["phases"], 1):
        label = phase["id"]
        points = []
        for potential, (index, row) in sorted(selected.items()):
            value = row["surface_free_energies_ev_per_angstrom2"][label]
            points.append(PlotPoint(x=potential, y=value, point_id=f"condition-{index}"))
            writer.writerow([
                text(label), text(phase["source_ref"]), index, potential, scale, ph, temperature, value,
                label in row["lowest_phase_ids"], tolerance, phase["reference_surface_free_energy_ev"],
                phase["exposed_area_angstrom2"], phase["electrons_consumed"], phase["protons_consumed"],
                baseline["potential_v"], baseline["potential_scale"], baseline["ph"],
                *(text(baseline[k]) for k in ("reference_ref", "surface_ref", "method_ref", "solvent_ref")),
                declaration,
            ])
        datasets.append(PlotDataset(
            dataset_id=f"che-{declaration[:20]}-{j}", label=f"{label} (pH {ph}, {temperature} K)",
            x_unit=unit, y_unit="eV/Å²", points=points,
            source=PlotSource(
                engine="vasp", data_status="declared_surface_states_fixed_charge_che",
                source_ref={"phase": phase["source_ref"], "declaration_sha256": declaration},
                analysis_input_identity={"phase": phase, "baseline": baseline, "slice": {
                    "ph": ph, "potential_scale": scale, "tie_tolerance_ev_per_angstrom2": tolerance,
                }},
                data_note="Declared free energies and signed counts. No independent balance or constant-potential verification.",
            ),
        ))
    doc = ScientificPlot(
        figure_id=f"surface-che-{declaration[:20]}",
        title=f"Fixed-charge CHE, pH {ph}, {temperature} K",
        x_axis=PlotAxis(label="Potential", unit=unit),
        y_axis=PlotAxis(label="Surface free energy", unit="eV/Å²"), datasets=datasets,
    )
    data = table.getvalue()
    return {
        "status": "review", "ph": ph, "potential_scale": scale, "declaration_sha256": declaration,
        "csv": data, "csv_sha256": hashlib.sha256(data.encode()).hexdigest(),
        "document": doc.model_dump(mode="json", exclude_none=True), "figure_identity": doc.identity(),
    }
