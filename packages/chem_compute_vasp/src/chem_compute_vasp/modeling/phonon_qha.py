"""Quasi-harmonic volume and temperature analysis for reviewed phonon grids."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import pairwise
from typing import Any

import numpy as np


def _finite_array(values: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"phonon_qha_{label}_shape_or_finite_invalid")
    return array


def _temperatures(values: Any, minimum: int = 3) -> np.ndarray:
    temperatures = np.asarray(values, dtype=float)
    if (
        temperatures.ndim != 1
        or len(temperatures) < minimum
        or not np.isfinite(temperatures).all()
        or np.any(temperatures < 0)
        or any(left >= right for left, right in pairwise(temperatures.tolist()))
    ):
        raise ValueError("phonon_qha_temperatures_must_be_increasing_nonnegative")
    return temperatures


def _transport_handoff(points: list[dict[str, Any]], temperatures: np.ndarray, spec: dict[str, Any]) -> dict[str, Any]:
    handoff = spec.get("transport_handoff")
    if handoff is None:
        return {}
    source_ref = handoff.get("volume_source_ref")
    matching = [point for point in points if point.get("source_ref") == source_ref]
    if len(matching) != 1:
        raise ValueError("phonon_qha_transport_volume_source_missing")
    volume = handoff.get("volume_angstrom3")
    if not isinstance(volume, (int, float)) or not math.isfinite(volume):
        raise ValueError("phonon_qha_transport_volume_invalid")
    if not math.isclose(volume, matching[0]["volume_angstrom3"], rel_tol=0, abs_tol=1e-9):
        raise ValueError("phonon_qha_transport_volume_source_mismatch")
    transport_temperatures = _temperatures(handoff.get("temperature_k"), minimum=1)
    if not set(transport_temperatures).issubset(set(temperatures)):
        raise ValueError("phonon_qha_transport_temperature_grid_mismatch")
    tolerance = handoff.get("comparison_tolerance_w_m_k")
    if not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("phonon_qha_transport_comparison_tolerance_invalid")
    mesh_rows = handoff.get("mesh_results")
    if not isinstance(mesh_rows, list) or len(mesh_rows) < 2:
        raise ValueError("phonon_qha_transport_requires_two_mesh_results")
    rows = []
    for row in mesh_rows:
        mesh = row.get("mesh")
        if (
            not isinstance(mesh, list) or len(mesh) != 3
            or any(type(value) is not int or value < 1 for value in mesh)
        ):
            raise ValueError("phonon_qha_transport_mesh_invalid")
        tensor = np.asarray(row.get("kappa_tensors_w_m_k"), dtype=float)
        if tensor.shape != (len(transport_temperatures), 3, 3) or not np.isfinite(tensor).all():
            raise ValueError("phonon_qha_transport_tensor_shape_invalid")
        if not np.allclose(tensor, tensor.swapaxes(1, 2), rtol=0, atol=1e-10):
            raise ValueError("phonon_qha_transport_tensor_not_symmetric")
        if np.any(np.linalg.eigvalsh(tensor) < -1e-10):
            raise ValueError("phonon_qha_transport_tensor_not_positive_semidefinite")
        rows.append({"source_ref": row.get("source_ref"), "mesh": mesh, "tensor": tensor})
    reference = max(rows, key=lambda row: math.prod(row["mesh"]))
    compared = []
    for row in rows:
        differences = row["tensor"] - reference["tensor"]
        spectral = float(max(np.max(np.abs(np.linalg.eigvalsh(matrix))) for matrix in differences))
        compared.append({
            "source_ref": row["source_ref"],
            "mesh": row["mesh"],
            "max_tensor_spectral_difference_w_m_k": spectral,
            "within_tolerance": spectral <= tolerance,
        })
    return {
        "status": "review" if all(row["within_tolerance"] for row in compared) else "partial",
        "volume_source_ref": source_ref,
        "volume_angstrom3": float(volume),
        "temperature_k": transport_temperatures.tolist(),
        "comparison_tolerance_w_m_k": float(tolerance),
        "reference_mesh": reference["mesh"],
        "mesh_convergence_status": "review" if all(row["within_tolerance"] for row in compared) else "not_converged",
        "rows": compared,
        "scope": "fixed_qha_volume_transport_mesh_comparison",
    }


def solve_qha(spec: dict[str, Any]) -> dict[str, Any]:
    """Run Phonopy's QHA over same-cell volume points.

    Static energies are eV per cell. Phonon free energies are kJ/mol of the
    same cell, while entropy and heat capacity are J/(mol K). QHA returns
    Gibbs and equilibrium-volume curves per cell, with pressure in GPa.
    """

    from phonopy.api_qha import QHA

    points = spec.get("volume_points")
    if not isinstance(points, list) or len(points) < 5:
        raise ValueError("phonon_qha_requires_at_least_five_volume_points")
    volumes = np.asarray([point.get("volume_angstrom3") for point in points], dtype=float)
    energies = np.asarray([point.get("static_energy_ev") for point in points], dtype=float)
    if any(not isinstance(point.get("source_ref"), str) or not point["source_ref"] for point in points):
        raise ValueError("phonon_qha_source_ref_required")
    structure_hashes = [point.get("structure_sha256") for point in points]
    if any(
        value is not None and (
            not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in value)
        )
        for value in structure_hashes
    ):
        raise ValueError("phonon_qha_structure_digest_invalid")
    if (
        not np.isfinite(volumes).all()
        or np.any(volumes <= 0)
        or any(left >= right for left, right in pairwise(volumes.tolist()))
        or len(set(volumes.tolist())) != len(volumes)
    ):
        raise ValueError("phonon_qha_volumes_must_be_increasing_distinct_positive")
    temperatures = _temperatures(spec.get("temperatures_k"))
    atom_counts = [point.get("unit_cell_atoms") for point in points]
    if any(type(value) is not int or value < 1 for value in atom_counts) or len(set(atom_counts)) != 1:
        raise ValueError("phonon_qha_unit_cell_atom_count_mismatch")
    if not np.isfinite(energies).all():
        raise ValueError("phonon_qha_static_energies_invalid")
    energy_reference = spec.get("energy_reference", "same_unit_cell_total")
    if energy_reference != "same_unit_cell_total":
        raise ValueError("phonon_qha_energy_reference_must_be_same_unit_cell_total")
    point_references = [point.get("reference_ref") for point in points if point.get("reference_ref")]
    if point_references and len(set(point_references)) != 1:
        raise ValueError("phonon_qha_reference_state_mismatch")
    reference_ref = spec.get("reference_ref")
    if reference_ref and point_references and point_references[0] != reference_ref:
        raise ValueError("phonon_qha_reference_state_mismatch")

    shape = (len(temperatures), len(points))
    retry_points = [
        {
            "source_ref": point.get("source_ref"),
            "reason": "phonon_qha_volume_point_thermal_arrays_missing_or_incomplete",
            "required": ["free_energy_kj_mol", "entropy_j_mol_k", "heat_capacity_j_mol_k"],
        }
        for point in points
        if any(
            not isinstance(point.get(name), list) or len(point.get(name, [])) != len(temperatures)
            for name in ("free_energy_kj_mol", "entropy_j_mol_k", "heat_capacity_j_mol_k")
        )
    ]
    if retry_points:
        return {
            "status": "incomplete",
            "scientific_qualification_status": "not_evaluated",
            "retry_points": retry_points,
            "volume_angstrom3": volumes.tolist(),
            "temperature_k": temperatures.tolist(),
            "scope": "quasi_harmonic_fixed_cell_phonon_grids_with_static_electronic_energy",
        }
    free_energy = _finite_array(
        [point.get("free_energy_kj_mol") for point in points], shape[::-1], "free_energy"
    ).T
    entropy = _finite_array(
        [point.get("entropy_j_mol_k") for point in points], shape[::-1], "entropy"
    ).T
    heat_capacity = _finite_array(
        [point.get("heat_capacity_j_mol_k") for point in points], shape[::-1], "heat_capacity"
    ).T
    imaginary = np.asarray(
        [point.get("imaginary_mode_count", 0) for point in points], dtype=int
    )
    if np.any(imaginary < 0):
        raise ValueError("phonon_qha_imaginary_mode_count_invalid")
    if "pressure_gpa" in spec and (
        not isinstance(spec["pressure_gpa"], (int, float))
        or not math.isfinite(spec["pressure_gpa"])
    ):
        raise ValueError("phonon_qha_pressure_invalid")
    eos = spec.get("eos", "vinet")
    if eos not in {"vinet", "murnaghan", "birch_murnaghan"}:
        raise ValueError("phonon_qha_eos_unsupported")
    pressure = spec.get("pressure_gpa")
    if pressure is not None and pressure < 0:
        raise ValueError("phonon_qha_pressure_must_be_nonnegative")
    if "t_max" in spec and (
        not isinstance(spec["t_max"], (int, float))
        or not math.isfinite(spec["t_max"])
        or spec["t_max"] <= temperatures[0]
        or spec["t_max"] > temperatures[-1]
    ):
        raise ValueError("phonon_qha_t_max_outside_temperature_grid")

    payload = {
        "volume_points": points,
        "temperatures_k": temperatures.tolist(),
        "pressure_gpa": pressure,
        "eos": eos,
        "t_max": spec.get("t_max"),
    }
    source_sha256 = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    qha = QHA(
        volumes,
        energies,
        temperatures,
        heat_capacity,
        entropy,
        free_energy,
        pressure=pressure,
        eos=eos,
        t_max=spec.get("t_max"),
    )
    qha.run()
    volume_temperature = np.asarray(qha.volume_temperature, dtype=float)
    n_temperatures = len(volume_temperature)
    output_temperatures = np.asarray(qha._temperatures[:n_temperatures], dtype=float)
    if n_temperatures == 0 or not np.isfinite(volume_temperature).all():
        raise ValueError("phonon_qha_equilibrium_volume_unavailable")
    if not np.isfinite(qha.gibbs_temperature).all():
        raise ValueError("phonon_qha_gibbs_temperature_nonfinite")
    blockers = []
    if np.any(imaginary):
        blockers.append("imaginary_modes_require_anharmonic_review")
    if not (volumes[0] < volume_temperature[0] < volumes[-1]):
        blockers.append("zero_temperature_equilibrium_volume_outside_bracket")
    result = {
        "status": "blocked" if blockers else "review",
        "scientific_qualification_status": "not_evaluated",
        "blockers": blockers,
        "source_sha256": source_sha256,
        "eos": eos,
        "pressure_gpa": pressure,
        "pressure_volume_ev_per_cell": (
            (volumes * float(pressure) / 160.217733).tolist() if pressure is not None else [0.0] * len(volumes)
        ),
        "unit_cell_atoms": atom_counts[0],
        "volume_angstrom3": volumes.tolist(),
        "static_energy_ev_per_cell": energies.tolist(),
        "temperature_k": output_temperatures.tolist(),
        "equilibrium_volume_angstrom3": volume_temperature.tolist(),
        "gibbs_free_energy_ev_per_cell": np.asarray(qha.gibbs_temperature, dtype=float).tolist(),
        "bulk_modulus_gpa": np.asarray(qha.bulk_modulus_temperature, dtype=float).tolist(),
        "thermal_expansion_per_k": np.asarray(qha.thermal_expansion, dtype=float).tolist(),
        "heat_capacity_p_j_mol_k": np.asarray(qha.heat_capacity_P_numerical, dtype=float).tolist(),
        "gruneisen_parameter": np.asarray(qha.gruneisen_temperature, dtype=float).tolist(),
        "helmholtz_volume_ev_per_cell": np.asarray(qha.helmholtz_volume, dtype=float).tolist(),
        "point_imaginary_mode_count": imaginary.tolist(),
        "volume_point_sources": [
            {"source_ref": point["source_ref"], **({"structure_sha256": point["structure_sha256"]}
             if point.get("structure_sha256") else {})}
            for point in points
        ],
        "phonon_input_units": {
            "free_energy": "kJ/mol",
            "entropy": "J/(mol K)",
            "heat_capacity": "J/(mol K)",
        },
        "scope": "quasi_harmonic_fixed_cell_phonon_grids_with_static_electronic_energy",
        "phase_stability_comparison": {
            "criterion": "minimum_gibbs_free_energy_at_each_temperature",
            "reference": "volume_points_same_composition_and_unit_cell",
        },
    }
    if point_references or reference_ref:
        result["reference_ref"] = reference_ref or point_references[0]
    result["energy_reference"] = energy_reference
    result["transport_handoff"] = _transport_handoff(points, temperatures, spec)
    if result["transport_handoff"].get("status") == "partial":
        result["blockers"].append("transport_mesh_not_converged")
        result["status"] = "partial"
    if np.any(imaginary):
        result["retry_points"] = [
            {
                "source_ref": points[index]["source_ref"],
                "reason": "imaginary_modes_require_anharmonic_review",
                "recovery": "recollect_force_set_or_use_anharmonic_phonon_method",
            }
            for index in np.flatnonzero(imaginary)
        ]
    return result
