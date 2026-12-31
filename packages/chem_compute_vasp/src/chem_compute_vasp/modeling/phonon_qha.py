"""Quasi-harmonic volume and temperature analysis for reviewed phonon grids."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

_THERMAL_FIELDS = ("free_energy_kj_mol", "entropy_j_mol_k", "heat_capacity_j_mol_k")


def _collected_series(root, spec, points, temperatures):
    from chem_compute_vasp.modeling.phonon_native import collect_qha_volume

    force_spec = {**spec["force_series"], "temperatures_k": temperatures.tolist()}
    reference_settings = None
    ready, waiting, observations = [], [], []
    for point in points:
        ref = point["source_ref"]
        try:
            directory = Path(point["force_directory"])
            target = root / directory
            if directory.is_absolute() or ".." in directory.parts or target.is_symlink() or (
                not target.resolve().is_relative_to(root)
            ):
                raise ValueError("phonon_qha_force_directory_must_be_under_workdir")
            options = {**force_spec}
            if "born_sha256" in point:
                options["born_sha256"] = point["born_sha256"]
            collected = collect_qha_volume(target, options, point, spec.get("comparison_mesh"))
            observations.append({"source_ref": ref, **collected})
            if collected["status"] != "review":
                reason = (collected["harmonic"]["thermal_status"] if collected["status"] == "blocked"
                          else "collection_incomplete")
                waiting.append({"source_ref": ref, "reason": reason, "retry_points": collected["retry_points"]})
                continue
            settings = [collected[key] for key in ("symbols", "masses_amu", "static_settings", "force_settings")]
            if reference_settings is None:
                reference_settings = settings
            if settings != reference_settings:
                raise ValueError("phonon_qha_volume_series_method_species_or_mass_mismatch")
            harmonic = collected["harmonic"]
            if harmonic["temperature_k"] != temperatures.tolist():
                raise ValueError("phonon_qha_force_temperature_axis_mismatch")
            row = {**point, "static_energy_ev": collected["static_energy_ev"],
                   "structure_sha256": collected["unitcell_sha256"], "imaginary_mode_count": 0,
                   **{key: harmonic[key] for key in _THERMAL_FIELDS}}
            ready.append(row)
        except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
            waiting.append({"source_ref": ref, "reason": str(exc)})
    return ready, waiting, observations


def _eos_sensitivity(volumes, rows_ev, temperatures, source_refs, eos, pressure, spec):
    from phonopy.physical_units import get_physical_units
    from phonopy.qha.eos import fit_to_eos, get_eos

    units = get_physical_units()
    comparisons = [
        (model, pressure, None) for model in spec.get("comparison_eos", []) if model != eos
    ] + [
        (eos, value, None) for value in spec.get("comparison_pressures_gpa", []) if value != pressure
    ]
    if spec.get("leave_one_volume_out"):
        comparisons += [(eos, pressure, index) for index in range(len(volumes))]
    results = []
    for model, load, omit in comparisons:
        mask = np.arange(len(volumes)) != omit if omit is not None else slice(None)
        selected = volumes[mask]
        fit_model = get_eos(model)
        rows = []
        for temperature, energies in zip(temperatures, rows_ev, strict=True):
            row = {"temperature_k": float(temperature)}
            if len(selected) < 5:
                rows.append(dict(row, status="insufficient_volumes"))
                continue
            observable = energies[mask] + selected * load / units.EVAngstromToGPa
            try:
                fit = fit_to_eos(selected, observable, fit_model)
                if fit is None:
                    raise ValueError("fit_failed")
                gibbs, modulus, _, volume = fit
                if not np.isfinite(fit).all() or not selected[0] < volume < selected[-1] or modulus <= 0:
                    raise ValueError("unbracketed_or_unstable_minimum")
                residual = np.max(np.abs(fit_model(selected, *fit) - observable))
                rows.append(dict(row, status="review", equilibrium_volume_angstrom3=float(volume),
                                 bulk_modulus_gpa=float(modulus * units.EVAngstromToGPa),
                                 gibbs_free_energy_ev_per_cell=float(gibbs), max_fit_residual_ev=float(residual)))
            except (ValueError, RuntimeError, TypeError, ArithmeticError) as exc:
                rows.append(dict(row, status="unavailable", reason=str(exc)))
        results.append({"eos": model, "pressure_gpa": load,
                        "omitted_source_ref": None if omit is None else source_refs[omit], "rows": rows})
    return results


def _equilibrium_conditions(targets, temperatures, equilibrium, supported, volumes, refs, omitted):
    rows = []
    for value in targets:
        row = {"temperature_k": value}
        index = int(np.searchsorted(temperatures, value))
        exact = index < len(temperatures) and temperatures[index] == value
        left = index if exact else index - 1
        if left < 0 or index == len(temperatures):
            rows.append(dict(row, status="outside_temperature_grid"))
            continue
        if not supported[left] or not supported[index]:
            rows.append(dict(row, status="unbracketed_equilibrium_fit"))
            continue
        if np.any((omitted > temperatures[left]) & (omitted < temperatures[index])):
            rows.append(dict(row, status="interpolation_crosses_failed_eos_fit"))
            continue
        volume = float(np.interp(value, temperatures, equilibrium))
        upper = int(np.searchsorted(volumes, volume))
        lower = upper if volumes[upper] == volume else upper - 1
        rows.append(dict(row, status="exact_temperature" if exact else "interpolated_temperature",
                         equilibrium_volume_angstrom3=volume,
                         temperature_bracket_k=[float(temperatures[left]), float(temperatures[index])],
                         sampled_volume_bracket_angstrom3=[float(volumes[lower]), float(volumes[upper])],
                         sampled_volume_source_refs=[refs[lower], refs[upper]],
                         transport_scope="target_volume_requires_matching_transport_cell"))
    return rows


def _fixed_volume_comparison(report, index, fixed, declared_volume, tolerance):
    volume = fixed["primitive_cell"]["primitive_volume_angstrom3"]
    if declared_volume is not None and (
        not math.isfinite(declared_volume) or abs(volume - declared_volume) > tolerance
    ):
        raise ValueError("transport_fixed_volume_mismatch")
    temperature = report["temperature_k"][index]
    if temperature not in fixed["temperature_k"]:
        raise ValueError("phono3py_fixed_volume_temperature_missing")
    for field, reason in (("solver_evidence", "solver"), ("mesh", "mesh"),
                          ("sigma_thz", "sigma"), ("sigma_cutoff_width", "sigma_cutoff")):
        if report[field] != fixed[field]:
            raise ValueError(f"transport_fixed_{reason}_mismatch")
    fixed_index = fixed["temperature_k"].index(temperature)
    difference = (np.asarray(report["kappa_tensors_w_m_k"][index])
                  - np.asarray(fixed["kappa_tensors_w_m_k"][fixed_index]))
    return {
        "status": "review", "fixed_volume_angstrom3": volume,
        "source_sha256": fixed["source_sha256"],
        "tensor_difference_w_m_k": difference.tolist(),
        "spectral_difference_w_m_k": float(np.linalg.norm(difference, ord=2)),
        "scope": "same_temperature_and_declared_cell_convention",
    }


def _match_equilibrium_transport(workdir, conditions, requests, tolerance):
    from chem_compute_vasp.phonon_transport import read_thermal_conductivity

    by_temperature = {row["temperature_k"]: row for row in requests}
    counts = Counter(row["temperature_k"] for row in requests)
    sources = {}

    def read_once(request):
        key = json.dumps(request, sort_keys=True)
        if key not in sources:
            sources[key] = read_thermal_conductivity(workdir, request)
        return sources[key]

    for condition in conditions:
        temperature = condition["temperature_k"]
        if counts[temperature] > 1:
            condition["transport"] = {
                "status": "unavailable", "reason": "phonon_qha_transport_temperatures_must_be_distinct",
            }
            continue
        if "equilibrium_volume_angstrom3" not in condition:
            condition["transport"] = {"status": "unavailable", "reason": condition["status"]}
            continue
        request = by_temperature[temperature]["phono3py"]
        try:
            report = read_once(request)
            actual = report["primitive_cell"]["primitive_volume_angstrom3"]
            target = condition["equilibrium_volume_angstrom3"]
            if abs(actual - target) > tolerance:
                condition["transport"] = {"status": "unavailable", "reason": "transport_equilibrium_volume_mismatch",
                                          "observed_volume_angstrom3": actual, "target_volume_angstrom3": target}
                continue
            temperatures = report["temperature_k"]
            if temperature not in temperatures:
                raise ValueError("phono3py_requested_temperature_missing")
            index = temperatures.index(temperature)
            digest = report["source_sha256"]
            reference = {
                "source": {"id": f"phonon-{digest[:16]}", "path": request["kappa_file"], "source_sha256": digest},
                "unit": "W/m/K",
            }
            if "solver" in request:
                reference["solver"] = request["solver"]
            condition["transport"] = {
                "status": "review", "observed_volume_angstrom3": actual, "volume_difference_angstrom3": actual - target,
                "mesh": report["mesh"], "tensor_w_m_k": report["kappa_tensors_w_m_k"][index],
                "solver_evidence": report["solver_evidence"], "lattice_phono3py": reference,
            }
        except (ImportError, OSError, ValueError, ArithmeticError) as exc:
            condition["transport"] = {"status": "unavailable", "reason": str(exc)}
            continue
        fixed_request = by_temperature[temperature].get("fixed_volume_phono3py")
        if fixed_request is not None:
            try:
                comparison = _fixed_volume_comparison(
                    report, index, read_once(fixed_request), by_temperature[temperature].get("fixed_volume_angstrom3"),
                    fixed_request["primitive_cell"]["volume_tolerance_angstrom3"],
                )
            except (ImportError, OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                comparison = {"status": "unavailable", "reason": str(exc)}
                condition["transport"]["status"] = "partial"
            condition["transport"]["fixed_volume_comparison"] = comparison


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
    if len({tuple(row["mesh"]) for row in rows}) != len(rows):
        raise ValueError("phonon_qha_transport_meshes_must_be_distinct")
    if len({row["source_ref"] for row in rows}) != len(rows):
        raise ValueError("phonon_qha_transport_sources_must_be_distinct")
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


_Row = dict[str, Any]
_MeshReader = Callable[[Path, list[float], _Row], _Row]


def _mesh_series(
    root: Path, spec: _Row, temperatures: list[float], read_mesh: _MeshReader
) -> tuple[list[_Row], list[_Row]]:
    """Convert the unpressurized harmonic terms only. QHA adds static energy and pressure."""
    from phonopy.physical_units import get_physical_units

    factor = get_physical_units().EvTokJmol
    ready: list[_Row] = []
    retry: list[_Row] = []
    reference = None
    seen: set[str] = set()
    for point in spec["volume_points"]:
        try:
            if (
                not all(k in point for k in ("mesh_file", "mesh_source_sha256", "static_energy_ev"))
                or any(k in point for k in (*_THERMAL_FIELDS, "imaginary_mode_count"))
            ):
                raise ValueError("phonon_qha_expected_mesh_digest_and_static_energy_without_manual_arrays")
            source = Path(point["mesh_file"])
            path = root / source
            if source.is_absolute() or ".." in source.parts or path.resolve() != path:
                raise ValueError("phonon_qha_mesh_must_be_local_without_symlinks")
            digest = point["mesh_source_sha256"].lower()
            if digest in seen:
                raise ValueError("phonon_qha_duplicate_mesh")
            mesh = read_mesh(path, temperatures, {
                "mesh_source_sha256": digest, "bind_primitive_lattice": True, "_qha_identity": True,
                "soft_mode_threshold_thz": spec.get("mesh_soft_mode_threshold_thz", 0),
            })
            if mesh.get("blockers"):
                raise ValueError(mesh["blockers"][0])
            volume = float(abs(np.linalg.det(mesh["primitive_lattice_angstrom"])))
            count = point["unit_cell_atoms"]
            if (not math.isfinite(volume) or volume <= 0 or count != mesh["_natom"]
                    or not math.isclose(volume, point["volume_angstrom3"], rel_tol=1e-6)):
                raise ValueError("phonon_qha_volume_or_cell_count_mismatch")
            sites = mesh["_points"]
            if not isinstance(sites, list) or len(sites) != count or any(
                not isinstance(site, dict) or not isinstance(site.get("symbol"), str) or not site["symbol"]
                or type(site.get("mass")) not in (float, int) or not math.isfinite(site["mass"])
                or site["mass"] <= 0 for site in sites
            ):
                raise ValueError("phonon_qha_mesh_species_or_masses_missing")
            identity = ([(site["symbol"], site["mass"]) for site in sites], mesh["mesh"], mesh["_sampling"])
            if reference is not None and identity != reference:
                raise ValueError("phonon_qha_mesh_species_masses_or_sampling_mismatch")
            reference = identity
            seen.add(digest)
            rows = mesh["thermal_rows"]
            ready.append({
                **{key: value for key, value in point.items() if key != "mesh_file"},
                "mesh_source_sha256": digest, "imaginary_mode_count": 0,
                "excluded_gamma_zero_modes": mesh["excluded_gamma_zero_modes"],
                "free_energy_kj_mol": [r["helmholtz_ev"] * factor for r in rows],
                "entropy_j_mol_k": [r["entropy_ev_k"] * factor * 1000 for r in rows],
                "heat_capacity_j_mol_k": [r["heat_capacity_ev_k"] * factor * 1000 for r in rows],
            })
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RuntimeError) as exc:
            retry.append({"source_ref": point["source_ref"], "reason": str(exc)})
    return ready, retry


def solve_qha(
    spec: dict[str, Any], *, workdir: Path | None = None, mesh_reader: _MeshReader | None = None
) -> dict[str, Any]:
    """Run Phonopy's QHA over same-cell volume points.

    Static energies are eV per cell. Phonon free energies are kJ/mol of the
    same cell, while entropy and heat capacity are J/(mol K). QHA returns
    Gibbs and equilibrium-volume curves per cell, with pressure in GPa.
    """

    from phonopy.api_qha import QHA
    from phonopy.physical_units import get_physical_units

    points = spec.get("volume_points")
    if not isinstance(points, list) or len(points) < 5:
        raise ValueError("phonon_qha_requires_at_least_five_volume_points")
    volumes = np.asarray([point.get("volume_angstrom3") for point in points], dtype=float)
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
    refs = [point["source_ref"] for point in points]
    if len(set(refs)) != len(refs):
        raise ValueError("phonon_qha_volume_source_refs_must_be_distinct")
    atom_counts = [point.get("unit_cell_atoms") for point in points]
    if any(type(value) is not int or value < 1 for value in atom_counts) or len(set(atom_counts)) != 1:
        raise ValueError("phonon_qha_unit_cell_atom_count_mismatch")
    energy_reference = spec.get("energy_reference", "same_unit_cell_total")
    if energy_reference != "same_unit_cell_total":
        raise ValueError("phonon_qha_energy_reference_must_be_same_unit_cell_total")
    point_references = [point.get("reference_ref") for point in points if point.get("reference_ref")]
    if point_references and len(set(point_references)) != 1:
        raise ValueError("phonon_qha_reference_state_mismatch")
    reference_ref = spec.get("reference_ref")
    if reference_ref and point_references and point_references[0] != reference_ref:
        raise ValueError("phonon_qha_reference_state_mismatch")
    collected = None
    from_mesh = "mesh_soft_mode_threshold_thz" in spec or any(
        "mesh_file" in p or "mesh_source_sha256" in p for p in points
    )
    if from_mesh and "force_series" in spec:
        raise ValueError("phonon_qha_mesh_and_force_series_are_distinct_inputs")
    if "force_series" in spec:
        if workdir is None:
            raise ValueError("phonon_qha_force_series_requires_workdir")
        directories = [point.get("force_directory") for point in points]
        if None in directories or len(set(directories)) != len(directories) or any(
            "force_plan_sha256" not in point or any(key in point for key in (*_THERMAL_FIELDS, "static_energy_ev"))
            for point in points
        ):
            raise ValueError("phonon_qha_force_series_requires_distinct_directories_and_plan_digests")
        mesh = spec.get("comparison_mesh")
        if mesh is not None and (
            3 * atom_counts[0] * math.prod(mesh) > 65536 or math.prod(mesh) > 4096
            or mesh == spec["force_series"]["mesh"]
            or not 0 < spec.get("comparison_tolerance_ev_per_cell", 0) < math.inf
        ):
            raise ValueError("phonon_qha_comparison_requires_distinct_bounded_mesh_and_positive_tolerance")
        points, retry, collected = _collected_series(workdir, spec, points, temperatures)
        if retry:
            blocked = any(row["reason"].startswith("blocked_by_imaginary") for row in retry)
            return {"status": "blocked" if blocked else "incomplete",
                    "retry_points": retry, "volume_observations": collected,
                    "scientific_qualification_status": "not_evaluated"}
    elif "comparison_mesh" in spec or any(
        any(key in point for key in ("force_directory", "force_plan_sha256", "born_sha256")) for point in points
    ):
        raise ValueError("phonon_qha_collected_options_require_force_series")
    elif from_mesh:
        if workdir is None or mesh_reader is None:
            raise ValueError("phonon_qha_mesh_requires_local_reader")
        threshold = spec.get("mesh_soft_mode_threshold_thz", 0)
        if not 0 <= threshold < math.inf:
            raise ValueError("phonon_qha_mesh_soft_threshold_invalid")
        points, retry = _mesh_series(workdir, spec, temperatures.tolist(), mesh_reader)
        if retry:
            return {"status": "blocked", "retry_points": retry, "scientific_qualification_status": "not_evaluated"}
    # The lattice is part of each unit-cell structure, so one file cannot
    # substantiate multiple distinct volumes in the same series.
    known_hashes = [point["structure_sha256"].lower() for point in points if point.get("structure_sha256")]
    if len(set(known_hashes)) != len(known_hashes):
        raise ValueError("phonon_qha_duplicate_volume_structure")
    energies = np.asarray([point.get("static_energy_ev") for point in points], dtype=float)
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
    imaginary = [point.get("imaginary_mode_count") for point in points]
    if any(count is not None and (type(count) is not int or count < 0) for count in imaginary):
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
        "force_series": spec.get("force_series"),
        "force_observations": None if collected is None else [
            {key: row[key] for key in ("static_xml_sha256", "force_xml_sha256", "nac")} for row in collected
        ],
    }
    if from_mesh:
        payload["mesh_soft_mode_threshold_thz"] = spec.get("mesh_soft_mode_threshold_thz", 0)
    source_sha256 = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if any(imaginary):
        return {
            "status": "blocked", "source_sha256": source_sha256,
            "blockers": ["imaginary_modes_require_anharmonic_review"],
            "point_imaginary_mode_count": imaginary, "volume_angstrom3": volumes.tolist(),
            "static_energy_ev_per_cell": energies.tolist(), "scientific_qualification_status": "not_evaluated",
            "retry_points": [{"source_ref": refs[index], "reason": "imaginary_modes_require_anharmonic_review",
                              "recovery": "recollect_force_set_or_use_anharmonic_phonon_method"}
                             for index, count in enumerate(imaginary) if count],
        }
    qha = QHA(
        volumes.tolist(),
        energies.tolist(),
        temperatures.tolist(),
        heat_capacity.tolist(),
        entropy.tolist(),
        free_energy.tolist(),
        pressure=pressure,
        eos=eos,
        t_max=spec.get("t_max"),
    )
    try:
        qha.run()
    except (IndexError, TypeError) as exc:
        raise ValueError("phonon_qha_native_eos_fit_failed") from exc
    volume_temperature = np.asarray(qha.volume_temperature, dtype=float)
    n_temperatures = len(volume_temperature)
    output_temperatures = np.asarray(qha._temperatures[:n_temperatures], dtype=float)
    if n_temperatures == 0 or not np.isfinite(volume_temperature).all():
        raise ValueError("phonon_qha_equilibrium_volume_unavailable")
    if not np.isfinite(qha.gibbs_temperature).all():
        raise ValueError("phonon_qha_gibbs_temperature_nonfinite")
    units = get_physical_units()
    pv = volumes * (pressure or 0) / units.EVAngstromToGPa
    supported = (volume_temperature > volumes[0]) & (volume_temperature < volumes[-1]) & (
        np.asarray(qha.bulk_modulus_temperature) > 0
    )
    expected_temperatures = temperatures[:-1]
    if "t_max" in spec:
        expected_temperatures = expected_temperatures[expected_temperatures <= spec["t_max"]]
    omitted = np.setdiff1d(expected_temperatures, output_temperatures)
    blockers = [] if supported.all() else ["equilibrium_volume_unbracketed_or_unstable"]
    if omitted.size:
        blockers.append("native_eos_fit_temperatures_missing")

    def qualified(values, mask=supported):
        return [float(value) if usable and math.isfinite(value) else None
                for value, usable in zip(values, mask, strict=True)]

    # Phonopy keeps one additional fitted temperature for central differences.
    support = qha._equiv_volumes
    derivative_mask = supported.copy()
    derivative_mask[0] = supported[0] and output_temperatures[0] == 0
    native_indices = np.searchsorted(temperatures, qha._temperatures)
    derivative_mask[1:] &= (supported[:-1] & (support[2:] > volumes[0]) & (support[2:] < volumes[-1])
                            & (np.diff(native_indices)[:-1] == 1) & (np.diff(native_indices)[1:] == 1))
    helmholtz = energies + free_energy / units.EvTokJmol
    selected = output_temperatures <= spec.get("t_max", math.inf)
    usable = supported & selected

    def select(values, mask=supported):
        return qualified(np.asarray(values)[selected], mask[selected])

    result = {
        "status": ("partial" if usable.any() else "blocked") if blockers else "review",
        "scientific_qualification_status": "not_evaluated",
        "blockers": blockers,
        "source_sha256": source_sha256,
        "eos": eos,
        "pressure_gpa": pressure,
        "pressure_volume_ev_per_cell": pv.tolist(),
        "unit_cell_atoms": atom_counts[0],
        "volume_angstrom3": volumes.tolist(),
        "static_energy_ev_per_cell": energies.tolist(),
        "temperature_k": output_temperatures[selected].tolist(),
        "equilibrium_volume_angstrom3": select(volume_temperature),
        "gibbs_free_energy_ev_per_cell": select(qha.gibbs_temperature),
        "bulk_modulus_gpa": select(qha.bulk_modulus_temperature),
        "thermal_expansion_per_k": select(qha.thermal_expansion, derivative_mask),
        "heat_capacity_p_j_mol_k": select(qha.heat_capacity_P_numerical, derivative_mask),
        "gruneisen_parameter": select(qha.gruneisen_temperature, derivative_mask),
        "helmholtz_volume_ev_per_cell": helmholtz[np.searchsorted(temperatures, output_temperatures[selected])].tolist(),
        "retry_temperatures_k": np.union1d(omitted, output_temperatures[selected & ~supported]).tolist(),
        "point_imaginary_mode_count": imaginary,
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
    if from_mesh:
        result["mesh_input"] = {
            "normalization": "per_primitive_cell", "static_energy_identity": "caller_declared",
            "soft_mode_threshold_thz": spec.get("mesh_soft_mode_threshold_thz", 0),
            "mesh_convergence_verified": False,
        }
        for row, point in zip(result["volume_point_sources"], points, strict=True):
            row.update(mesh_source_sha256=point["mesh_source_sha256"],
                       excluded_gamma_zero_modes=point["excluded_gamma_zero_modes"])
    if point_references or reference_ref:
        result["reference_ref"] = reference_ref or point_references[0]
    result["energy_reference"] = energy_reference
    try:
        result["transport_handoff"] = _transport_handoff(points, temperatures, spec)
    except (ValueError, np.linalg.LinAlgError) as exc:
        # A separate fixed-volume transport comparison cannot invalidate
        # the thermal volume fit. Never promote the failed comparison.
        result["transport_handoff"] = {"status": "unavailable", "reason": str(exc)}
        result["reason"] = str(exc)
        result["blockers"].append(str(exc))
        if result["status"] == "review":
            result["status"] = "partial"
    if result["transport_handoff"].get("status") == "partial":
        result["blockers"].append("transport_mesh_not_converged")
        if result["status"] == "review":
            result["status"] = "partial"
    if collected is not None:
        result["volume_observations"] = collected
        if "comparison_mesh" in spec:
            result["phonon_mesh_comparison"] = _mesh_comparison(collected, spec, temperatures)
    if spec.get("equilibrium_temperatures_k"):
        result["equilibrium_conditions"] = _equilibrium_conditions(
            spec["equilibrium_temperatures_k"], output_temperatures[selected], volume_temperature[selected],
            supported[selected], volumes, refs, omitted,
        )
    if options := spec.get("equilibrium_transport"):
        if workdir is None:
            raise ValueError("phonon_qha_equilibrium_transport_requires_workdir")
        requests = options["sources"]
        tolerance = options["volume_tolerance_angstrom3"]
        if not 0 <= tolerance < math.inf:
            raise ValueError("phonon_qha_transport_volume_tolerance_invalid")
        conditions = _equilibrium_conditions(
            list(dict.fromkeys(row["temperature_k"] for row in requests)),
            output_temperatures[selected], volume_temperature[selected],
            supported[selected], volumes, refs, omitted,
        )
        _match_equilibrium_transport(workdir, conditions, requests, tolerance)
        result["equilibrium_transport"] = conditions
        if result["status"] == "review" and any(row["transport"]["status"] != "review" for row in conditions):
            result["status"] = "partial"
    if options := spec.get("sensitivity"):
        result["eos_sensitivity"] = _eos_sensitivity(volumes, helmholtz, temperatures, refs, eos, pressure or 0, options)
    return result


def _mesh_comparison(observations, spec, temperatures):
    from phonopy.physical_units import get_physical_units

    tolerance = spec["comparison_tolerance_ev_per_cell"]
    rows = []
    for point in observations:
        reference = point["harmonic"]
        comparison = point["comparison_harmonic"]
        row = {"source_ref": point["source_ref"], "mesh": comparison["mesh"]}
        if comparison["thermal_status"] != "review" or comparison["temperature_k"] != temperatures.tolist():
            rows.append(dict(row, status="unavailable", reason=comparison.get("reason", comparison["thermal_status"])))
            continue
        difference = np.asarray(comparison["free_energy_kj_mol"]) - reference["free_energy_kj_mol"]
        maximum = float(np.max(np.abs(difference)) / get_physical_units().EvTokJmol)
        rows.append(dict(row, status="review", max_helmholtz_difference_ev_per_cell=maximum,
                         within_tolerance=maximum <= tolerance))
    return {"reference_mesh": spec["force_series"]["mesh"], "tolerance_ev_per_cell": tolerance, "rows": rows}
