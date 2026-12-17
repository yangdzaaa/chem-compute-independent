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


def _temperatures(values: Any) -> np.ndarray:
    temperatures = np.asarray(values, dtype=float)
    if (
        temperatures.ndim != 1
        or len(temperatures) < 3
        or not np.isfinite(temperatures).all()
        or np.any(temperatures < 0)
        or any(left >= right for left, right in pairwise(temperatures.tolist()))
    ):
        raise ValueError("phonon_qha_temperatures_must_be_increasing_nonnegative")
    return temperatures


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
    return {
        "status": "blocked" if blockers else "review",
        "scientific_qualification_status": "not_evaluated",
        "blockers": blockers,
        "source_sha256": source_sha256,
        "eos": eos,
        "pressure_gpa": pressure,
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
