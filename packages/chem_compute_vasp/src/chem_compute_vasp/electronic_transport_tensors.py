"""Dissipation checks and open-circuit reductions on the native transport grid."""

import csv
import math
from collections import Counter
from io import StringIO

import numpy as np

from chem_compute_vasp.electronic_transport_references import (
    CarrierReference,
    bracket,
    lattice_series,
)

# G18.10 native tables contain ten significant digits. Allow for rounding
# in both operands and in the derived difference, relative to tensor scale.
_PRINT_RTOL = 5e-9
_CHUNK_ROWS = 2048


def matrices(table, active, indices):
    axes = table["axes"]
    columns = [
        axes.index(left + right if left + right in axes else right + left)
        for left in active for right in active
    ]
    values = table["values"]
    rows = np.asarray([values[index] for index in indices], dtype=float)
    return rows[:, columns].reshape(-1, len(active), len(active))


def dissipation(matrix, scale=None):
    """Check the symmetric part without changing the supplied tensor."""
    scale = np.max(np.abs(matrix), axis=(-2, -1)) if scale is None else scale
    normalized = matrix / np.where(scale > 0, scale, 1)[..., None, None]
    symmetric = (normalized + normalized.swapaxes(-1, -2)) / 2
    eigenvalues = np.linalg.eigvalsh(symmetric)
    minimum = eigenvalues[..., 0]
    status = np.select(
        [minimum < -_PRINT_RTOL, minimum < 0, minimum <= _PRINT_RTOL],
        ["indefinite", "negative_within_roundoff", "singular_or_unresolved"],
        default="positive_definite",
    )
    return status, minimum


def conductivity_dissipation(table, active):
    counts = Counter()
    antisymmetric_rows = 0
    for start in range(0, len(table["values"]), _CHUNK_ROWS):
        batch = matrices(table, active, range(start, min(start + _CHUNK_ROWS, len(table["values"]))))
        status, _ = dissipation(batch)
        counts.update(status.tolist())
        scale = np.max(np.abs(batch), axis=(-2, -1))
        normalized = batch / np.where(scale > 0, scale, 1)[:, None, None]
        residual = np.max(np.abs(normalized - normalized.swapaxes(-1, -2)), axis=(-2, -1))
        antisymmetric_rows += int(np.count_nonzero(residual > _PRINT_RTOL))
    return {
        "active_cartesian_axes": list(active),
        "row_counts": dict(counts),
        "antisymmetric_rows": antisymmetric_rows,
        "relative_tolerance": _PRINT_RTOL,
    }


def reciprocal_reduction(conductivity, seebeck, heat, temperature):
    """Use B = sigma @ S and the reciprocal heat coupling B.T."""
    with np.errstate(over="ignore", invalid="ignore"):
        coupling = conductivity @ seebeck
        if not np.isfinite(coupling).all():
            return None, None, "transport_arithmetic_out_of_range"
        for tensor in (conductivity, coupling):
            scale = np.max(np.abs(tensor))
            normalized = tensor / (scale if scale else 1)
            if np.max(np.abs(normalized - normalized.T)) > _PRINT_RTOL:
                return None, None, "reciprocal_transport_coupling_unverified"
        power = seebeck.T @ coupling
        if not np.isfinite(power).all():
            return None, None, "transport_arithmetic_out_of_range"
        if heat is None:
            return power, None, "heat_current_coefficient_unavailable"
        correction = temperature * power
        kappa = heat - correction
        if not np.isfinite(kappa).all() or not np.isfinite(correction).all():
            return power, None, "transport_arithmetic_out_of_range"
        thermal_scale = max(np.max(np.abs(heat)), np.max(np.abs(correction)))
        status, _ = dissipation(kappa, thermal_scale)
        if status == "indefinite":
            return power, None, "indefinite_open_circuit_thermal_dissipation"
        if status == "negative_within_roundoff":
            return power, kappa, "negative_thermal_dissipation_within_roundoff"
        return power, kappa, None


def transport_page(tables, coordinates, inactive, options, *, artifact=None, artifact_issue=None):
    active = tuple(axis for axis in "xyz" if axis != inactive)
    vector = options.get("direction")
    direction = None
    full_direction = None
    if vector is not None:
        vector = np.asarray(vector, dtype=float)
        scale = np.max(np.abs(vector)) if vector.shape == (3,) else 0
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("transport_direction_must_be_finite_and_nonzero")
        direction = vector / scale
        direction /= np.linalg.norm(direction)
        if inactive and abs(direction["xyz".index(inactive)]) > 1e-12:
            raise ValueError("transport_direction_must_lie_in_periodic_plane")
        full_direction = direction.copy()
        direction = direction[["xyz".index(axis) for axis in active]]
        direction /= np.linalg.norm(direction)
    offset = options.get("offset", 0)
    limit = options.get("limit", 100)
    encoding = options.get("encoding", "json")
    if direction is None and encoding == "csv":
        raise ValueError("transport_csv_requires_direction")
    mu_window = options.get("chemical_potential_window_ev")
    temperature_window = options.get("temperature_window_k")
    temperatures, lattice_values, lattice_issue = lattice_series(
        options, artifact, full_direction, inactive,
    )
    lattice_issue = artifact_issue or lattice_issue
    lattice_interpolate = options.get("lattice_temperature_interpolation") == "linear"
    carrier = CarrierReference(options.get("carrier_reference"))
    sort_by = options.get("sort_by", "native")
    for window in (mu_window, temperature_window):
        if window is not None and (not np.isfinite(window).all() or window[0] > window[1]):
            raise ValueError("transport_window_bounds_invalid")
    indices = []
    matched_rows = 0
    for index, coordinate in enumerate(coordinates):
        mu, temperature = coordinate["chemical_potential_ev"], coordinate["temperature_k"]
        if mu_window is not None and not mu_window[0] <= mu <= mu_window[1]:
            continue
        if temperature_window is not None and not temperature_window[0] <= temperature <= temperature_window[1]:
            continue
        if sort_by != "native" or offset <= matched_rows < offset + limit:
            indices.append(index)
        matched_rows += 1
    if sort_by != "native":
        def sort_key(index):
            mu = coordinates[index]["chemical_potential_ev"]
            temperature = coordinates[index]["temperature_k"]
            if sort_by == "temperature":
                return temperature, mu
            _, concentration, _ = carrier.at(mu, temperature)
            return concentration is None, concentration or 0, temperature, mu

        indices = sorted(indices, key=sort_key)[offset:offset + limit]
    tensors = {name: matrices(table, active, indices) for name, table in tables.items()} if indices else {}
    rows = []
    for position, index in enumerate(indices):
        row = dict(coordinates[index])
        temperature = row["temperature_k"]
        carrier_type, concentration, carrier_match = carrier.at(row["chemical_potential_ev"], temperature)
        row["carrier_type"] = carrier_type
        row["carrier_concentration_cm3"] = concentration
        row["carrier_reference_match"] = carrier_type is not None
        row["carrier_match_method"] = carrier_match
        quantities = {name: values[position] for name, values in tensors.items()}
        sigma = quantities.get("conductivity")
        seebeck = quantities.get("seebeck")
        heat = quantities.get("heat_current_coefficient")
        power = kappa = None
        if sigma is None:
            status = "unavailable"
        else:
            status, _ = dissipation(sigma)
            status = status.item()
        row["conductivity_dissipation"] = status
        if status != "positive_definite":
            issue = "conductivity_" + status
        elif seebeck is None:
            issue = "seebeck_unavailable"
        else:
            power, kappa, issue = reciprocal_reduction(sigma, seebeck, heat, temperature)
        row["reduction_issue"] = issue
        match = bracket(temperatures, temperature, interpolate=lattice_interpolate)
        lattice_value = None
        row["lattice_temperature_match"] = None
        if match is not None:
            left, right, fraction = match
            lattice_value = float((1 - fraction) * lattice_values[left] + fraction * lattice_values[right])
            row["lattice_temperature_match"] = "exact" if left == right else "interpolated"
        row["lattice_thermal_conductivity_w_m_k"] = lattice_value
        row["total_zt"] = None
        row["total_zt_reason"] = lattice_issue or "lattice_temperature_unmatched"
        if direction is None:
            row["power_factor_tensor_w_m_k2"] = power.tolist() if power is not None else None
            row["open_circuit_kappa_tensor_w_m_k"] = kappa.tolist() if kappa is not None else None
        else:
            for name, tensor in (
                ("conductivity_s_m", sigma), ("seebeck_v_k", seebeck),
                ("heat_current_coefficient_w_m_k", heat), ("power_factor_w_m_k2", power),
                ("open_circuit_kappa_w_m_k", kappa),
            ):
                with np.errstate(over="ignore", invalid="ignore"):
                    value = float(direction @ tensor @ direction) if tensor is not None else None
                if name == "conductivity_s_m" and status != "positive_definite":
                    row["raw_directional_conductivity_s_m"] = (
                        value if value is not None and np.isfinite(value) else None
                    )
                    value = None
                row[name] = value if value is not None and np.isfinite(value) else None
            electronic_kappa, power_factor = row["open_circuit_kappa_w_m_k"], row["power_factor_w_m_k2"]
            if lattice_value is not None:
                row["total_zt_reason"] = issue or "open_circuit_electronic_transport_unavailable"
                if issue is None and electronic_kappa is not None and power_factor is not None:
                    total = electronic_kappa + lattice_value
                    row["total_zt_reason"] = "invalid_total_thermal_conductivity"
                    if math.isfinite(total) and total > 0 and electronic_kappa >= 0 and power_factor >= 0:
                        zt = temperature * power_factor / total
                        if math.isfinite(zt):
                            row["total_zt"] = zt
                            row["total_zt_reason"] = None
        if direction is None:
            row["total_zt_reason"] = "direction_required_for_total_zt"
        rows.append(row)
    result = {
        "active_cartesian_axes": list(active),
        "matched_rows": matched_rows,
        "offset": offset,
        "next_offset": offset + len(rows) if rows and offset + len(rows) < matched_rows else None,
        "encoding": encoding,
        "total_zt": None,
        "total_zt_reason": lattice_issue or "see_directional_rows",
        "rows_with_total_zt": sum(row["total_zt"] is not None for row in rows),
        "lattice_source_evidence": (
            {key: value for key, value in artifact.items() if key not in {"temperatures_k", "tensors_w_m_k"}}
            | {"material_pairing": "caller_declared", "material_id": options["lattice_phono3py"]["material_id"]}
            if artifact else None
        ),
        "rows_with_open_circuit_kappa": sum(
            row.get("open_circuit_kappa_w_m_k", row.get("open_circuit_kappa_tensor_w_m_k")) is not None
            for row in rows
        ),
        "reduction_issues": dict(Counter(row["reduction_issue"] for row in rows if row["reduction_issue"])),
    }
    if direction is not None:
        cartesian = dict(zip(active, direction.tolist(), strict=True))
        result["cartesian_unit_direction"] = [cartesian.get(axis, 0) for axis in "xyz"]
    if encoding == "csv":
        output = StringIO()
        columns = (
            "chemical_potential_ev", "temperature_k", "conductivity_dissipation", "reduction_issue",
            "conductivity_s_m", "raw_directional_conductivity_s_m", "seebeck_v_k", "heat_current_coefficient_w_m_k",
            "power_factor_w_m_k2", "open_circuit_kappa_w_m_k",
            "lattice_thermal_conductivity_w_m_k", "total_zt", "carrier_type",
            "carrier_concentration_cm3", "carrier_reference_match", "carrier_match_method",
            "total_zt_reason", "lattice_temperature_match",
        )
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        result["csv"] = output.getvalue()
    else:
        result["rows"] = rows
    return result
