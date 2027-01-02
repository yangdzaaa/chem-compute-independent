"""Finite static-displacement/strain/neutral-defect handoffs for existing analyzers.

This module adds no scientific solver. Candidate geometry and analysis remain
owned by the existing modeling APIs; pymatgen reads VASP's final ionic step.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from io import StringIO
from itertools import pairwise
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray

from chem_compute_vasp.execution_settings import canonical_precision
from chem_compute_vasp.modeling._generated_geometry import _surface_image_shifts
from chem_compute_vasp.modeling.adapters import snapshot_to_ase
from chem_compute_vasp.modeling.defects import DefectModelingRequest, enumerate_defect_candidates
from chem_compute_vasp.modeling.elastic import ElasticStrainRequest, build_elastic_strain_candidates
from chem_compute_vasp.modeling.phonon import PhononDisplacementRequest, build_phonon_displacements
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot
from chem_compute_vasp.periodic_sampling import grid_problems

SPECIALIZED_POLICY = "static-specialized-series.v1"
_METHOD_TAGS = (
    "ENCUT", "PREC", "ISMEAR", "SIGMA", "EDIFF", "ISPIN", "GGA", "METAGGA",
    "LHFCALC", "HFSCREEN", "LSOL", "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ", "IVDW",
    "LASPH", "LREAL", "AEXX", "LDIPOL", "IDIPOL", "EFIELD", "LSORBIT",
    "LNONCOLLINEAR", "SAXIS", "EB_K", "TAU", "LAMBDA_D_K", "DIPOL", "ISOL", "EFERMI_REF", "NUPDOWN",
)


def _positive(value: Any) -> bool:
    return type(value) in (int, float) and np.isfinite(value) and value > 0


def _snapshot_with_constraints(atoms: Any, key: str) -> LocalStructureSnapshot:
    from chem_compute_vasp.modeling.adapters import snapshot_from_ase

    fixed = tuple(sorted(int(i) for constraint in atoms.constraints for i in constraint.get_indices()))
    return snapshot_from_ase(atoms, structure_id=key, constraints=(fixed,) if fixed else ())


def _mapped_clean(frozen: LocalStructureSnapshot, spec: dict[str, Any], key: str) -> LocalStructureSnapshot:
    if not isinstance(spec.get("relaxation_ref"), str) or not spec["relaxation_ref"].strip():
        raise ValueError("clean_relaxation_source_required")
    relaxed = LocalStructureSnapshot.model_validate(spec["structure"])
    order = spec["indices_in_clean_order_1based"]
    if (len(relaxed.species) != len(frozen.species) or not isinstance(order, list)
            or any(type(i) is not int for i in order) or sorted(order) != list(range(1, len(frozen.species) + 1))):
        raise ValueError("clean_atom_mapping_invalid")
    if relaxed.pbc != frozen.pbc or not np.allclose(
        relaxed.lattice_angstrom, frozen.lattice_angstrom, atol=2e-6, rtol=0
    ):
        raise ValueError("clean_cell_mismatch")
    mapped = _snapshot_with_constraints(snapshot_to_ase(relaxed)[np.asarray(order) - 1], key)
    if mapped.species != frozen.species:
        raise ValueError("clean_atom_species_mismatch")
    if mapped.constraints != frozen.constraints:
        raise ValueError("clean_constraint_mismatch")
    delta = np.asarray(mapped.fractional_coordinates) - frozen.fractional_coordinates
    for group in frozen.constraints:
        fixed = delta[list(group)]
        if not np.allclose((fixed - np.rint(fixed)) @ frozen.lattice_angstrom, 0, atol=2e-6):
            raise ValueError("clean_fixed_atom_moved")
    return mapped


def _review_parameters(axis: str, parameters: dict[str, Any]) -> set[str]:
    optional = {"expected_settings", "max_additional_values", "maximum_reciprocal_spacing_inv_angstrom"} & parameters.keys()
    if "force_tolerance_ev_per_ang" in parameters:
        if axis not in ("kpoints", "encut") or parameters.get("observable"):
            raise ValueError("force_tolerance_requires_fixed_geometry_kpoints_or_encut")
        if not _positive(parameters["force_tolerance_ev_per_ang"]):
            raise ValueError("positive_force_tolerance_required")
        optional.add("force_tolerance_ev_per_ang")
    if "maximum_reciprocal_spacing_inv_angstrom" in optional:
        limits = parameters["maximum_reciprocal_spacing_inv_angstrom"]
        if (not isinstance(limits, list) or len(limits) != 3 or all(value is None for value in limits)
                or any(value is not None and not _positive(value) for value in limits)):
            raise ValueError("invalid_convergence_reciprocal_spacing_limit")
    if "max_additional_values" in optional:
        budget = parameters["max_additional_values"]
        if axis == "volume" or type(budget) is not int or not 0 <= budget <= 32:
            raise ValueError("invalid_convergence_refinement_budget")
    if "expected_settings" in optional:
        settings = parameters["expected_settings"]
        supported = {"ENCUT", "ISPIN", "ISMEAR", "SIGMA", "LSOL", "EFIELD", "mesh", "scheme", "shift"}
        scanned = {"encut": {"ENCUT"}, "kpoints": {"mesh"}, "encut_kpoints": {"ENCUT", "mesh"}}.get(axis, set())
        if (not isinstance(settings, dict) or not settings or settings.keys() - supported
                or scanned.intersection(settings) or any(value is None for value in settings.values())):
            raise ValueError("invalid_convergence_expected_settings")
    return optional


def _scan_sampling(source: LocalStructureSnapshot, axis: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Only fixed-cell scans can reuse physical axes without a geometry transform."""
    if not source.species:
        raise ValueError("periodic_source_required")
    if all(source.pbc):
        return {}
    if (axis not in ("kpoints", "encut", "encut_kpoints") or parameters.get("observable")
            or (not any(source.pbc) and axis != "encut")):
        raise ValueError("periodic_source_required")
    if np.linalg.matrix_rank(source.lattice_angstrom) != 3:
        raise ValueError("convergence_requires_full_supercell")
    limits = parameters.get("maximum_reciprocal_spacing_inv_angstrom")
    if limits and any(not active and limit is not None for active, limit in zip(source.pbc, limits, strict=True)):
        raise ValueError("vacuum_axis_spacing_limit_must_be_null")
    expected = parameters.get("expected_settings", {})
    shift = expected.get("shift", [0, 0, 0])
    if (not isinstance(shift, list) or len(shift) != 3
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in shift)
            or expected.get("scheme", "Gamma") not in ("Gamma", "Monkhorst")):
        raise ValueError("convergence_invalid_scheme_or_shift")
    sampling: dict[str, Any] = {}
    if "shift" in expected:
        sampling["shift"] = shift
    if "scheme" in expected:
        sampling["kpoints_strategy"] = expected["scheme"].lower()
    if axis == "encut":
        mesh = expected.get("mesh")
        if not isinstance(mesh, list) or len(mesh) != 3 or any(type(n) is not int or n < 1 for n in mesh):
            raise ValueError("convergence_encut_requires_expected_settings_mesh")
        sampling["kpoints"] = mesh
    if issues := grid_problems(source.pbc, sampling.get("kpoints", [1, 1, 1]), shift):
        raise ValueError(issues[0])
    return {"fixed_sampling": sampling} if sampling else {}


def _convergence_series(request: dict[str, Any], parameters: dict[str, Any], *,
                        read_mesh_pair: bool = False) -> list[dict[str, Any]]:
    from math import prod

    axis, values = request["axis"], request["values"]
    if axis == "volume":
        return _volume_series(request, parameters)
    if axis == "encut_kpoints":
        return _cutoff_mesh_series(request, parameters)
    if axis not in ("encut", "kpoints", "vacuum", "layers", "supercell"):
        raise ValueError("unsupported_convergence_axis")
    allowed = {"request_id", "source_structure", "axis", "values"}
    if axis == "layers":
        allowed.add("vacuum_angstrom")
        if not _positive(request.get("vacuum_angstrom")):
            raise ValueError("layers_require_fixed_vacuum_angstrom")
    observable = parameters.get("observable")
    if axis in ("encut", "kpoints") and not observable:
        allowed.add("selective_dynamics_flags")
    required = {"policy"}
    tolerance_key = "tolerance_ev_per_atom"
    if observable in ("surface_energy", "adsorption_energy"):
        if "relaxed_clean_references" in parameters:
            required.update({"relaxed_clean_references", "relaxed_force_threshold_ev_per_ang"})
            refs = parameters["relaxed_clean_references"]
            if not isinstance(refs, list) or len(refs) != len(values) or not all(isinstance(r, dict) for r in refs):
                raise ValueError("one_relaxed_clean_reference_per_point_required")
            if not _positive(parameters.get("relaxed_force_threshold_ev_per_ang")):
                raise ValueError("relaxed_force_threshold_required")
        if "clean_reference" in parameters:
            required.add("clean_reference")
            if parameters["clean_reference"] not in {"frozen", "relaxed"} or (
                parameters["clean_reference"] == "relaxed" and "relaxed_clean_references" not in parameters
            ):
                raise ValueError("invalid_clean_reference")
        required.update({"observable", "reference_structure", "reference_kpoints"})
        mesh = parameters.get("reference_kpoints")
        if not isinstance(mesh, list) or len(mesh) != 3 or not all(type(n) is int and n > 0 for n in mesh):
            raise ValueError("explicit_reference_mesh_required")
        if axis == "supercell" and isinstance(values, list) and any(
            not isinstance(v, list) or len(v) != 3 or v[2] != 1 for v in values
        ):
            raise ValueError("surface_supercell_requires_in_plane_repeats")
        if observable == "surface_energy":
            required.add("surface_faces")
            if "surface_terminations" in parameters:
                required.add("surface_terminations")
                names = parameters["surface_terminations"]
                if (not isinstance(names, list) or len(names) != 2
                        or any(not isinstance(name, str) or not name.strip() for name in names)
                        or (parameters.get("surface_faces") == "symmetric" and names[0] != names[1])):
                    raise ValueError("inconsistent_surface_terminations")
                if "reservoirs" not in parameters:
                    required.add("surface_reference_in_plane_matrix")
            if "reservoirs" in parameters:
                required.add("reservoirs")
            if parameters.get("surface_faces") not in ("symmetric", "asymmetric_average"):
                raise ValueError("surface_faces_require_symmetric_or_asymmetric_average")
            tolerance_key = "tolerance_ev_per_angstrom2"
        else:
            if axis == "layers":
                raise ValueError("cannot_repeat_adsorbate_inside_slab")
            required.add("adsorbate_indices_1based")
            if "adsorption_reservoirs" in parameters:
                required.add("adsorption_reservoirs")
            if "adsorbed_faces" in parameters:
                required.add("adsorbed_faces")
                if type(parameters["adsorbed_faces"]) is not int or parameters["adsorbed_faces"] not in (1, 2):
                    raise ValueError("adsorbed_faces_must_be_one_or_two")
            tolerance_key = "tolerance_ev_per_adsorbate"
    if set(request) - allowed or set(parameters) - _review_parameters(axis, parameters) != required | {tolerance_key}:
        raise ValueError("unexpected_convergence_inputs")
    if not _positive(parameters[tolerance_key]):
        raise ValueError("positive_energy_tolerance_required")
    minimum = 2 if read_mesh_pair and axis == "kpoints" and not observable else 3
    if not isinstance(values, list) or not minimum <= len(values) <= 32:
        raise ValueError("convergence_requires_3_to_32_points")
    source = LocalStructureSnapshot.model_validate(request["source_structure"])
    sampling = _scan_sampling(source, axis, parameters)
    if observable:
        reference = LocalStructureSnapshot.model_validate(parameters["reference_structure"])
        if not all(reference.pbc) or not reference.species:
            raise ValueError("periodic_reference_cell_required")
        if observable == "surface_energy" and ("surface_terminations" in parameters or "reservoirs" in parameters):
            matrix = (parameters["reservoirs"]["in_plane_matrix"] if "reservoirs" in parameters
                      else parameters.get("surface_reference_in_plane_matrix"))
            matrix = np.asarray(matrix)
            if (matrix.shape != (2, 2) or matrix.dtype.kind not in "iu" or np.linalg.det(matrix) <= 0
                    or not np.allclose(matrix @ np.asarray(reference.lattice_angstrom)[:2],
                                       np.asarray(source.lattice_angstrom)[:2], atol=2e-6, rtol=0)):
                raise ValueError("surface_reference_strain_mismatch")
        indices = parameters.get("adsorbate_indices_1based", [])
        if observable == "adsorption_energy" and (
            not isinstance(indices, list) or not indices or len(indices) >= len(source.species)
            or any(type(n) is not int or not 1 <= n <= len(source.species) for n in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("invalid_adsorbate_indices")
        if observable == "adsorption_energy":
            # Removing one of several declared adsorbates creates a covered
            # reference. Its energy difference is not the bare-slab average.
            selected = set(indices)
            for row, atom in enumerate(source.atom_identity, 1):
                if atom.role == "substrate" and row in selected:
                    raise ValueError("adsorbate_selection_includes_declared_substrate")
                if atom.role == "adsorbate" and row not in selected:
                    raise ValueError(
                        "adsorbate_selection_leaves_covered_reference:"
                        "select_all_adsorbates_for_mean_or_compare_matched_coverages_for_increment"
                    )
    series = []
    previous = None
    for index, value in enumerate(values):
        if axis in ("kpoints", "supercell"):
            if not isinstance(value, list) or len(value) != 3 or any(type(n) is not int or n < 1 for n in value):
                raise ValueError("positive_integer_triplet_required")
            if issues := grid_problems(source.pbc, value, (0, 0, 0)):
                raise ValueError(issues[0])
            point = value
        else:
            if not _positive(value) or (axis == "layers" and type(value) is not int):
                raise ValueError("invalid_convergence_value")
            point = [value]
        if previous is not None and (point == previous or any(a < b for a, b in zip(point, previous, strict=True))):
            raise ValueError("convergence_values_must_increase")
        previous = point
        key = f"point-{index:03d}"
        snapshot = source
        if axis in ("vacuum", "layers", "supercell") or observable:
            atoms = snapshot_to_ase(source)
            if observable:
                atoms.set_tags([int(i + 1 in indices) for i in range(len(atoms))])
            repeat = value if axis == "supercell" else (1, 1, value if axis == "layers" else 1)
            if prod(repeat) * len(atoms) > 10000:
                raise ValueError("convergence_structure_too_large")
            atoms = atoms.repeat(repeat)
            if axis == "vacuum":
                shifts = _surface_image_shifts(atoms.cell.array, atoms.positions)
                atoms.positions += shifts[:, None] * atoms.cell[2]
            if axis in ("layers", "vacuum"):
                gap = value if axis == "vacuum" else request["vacuum_angstrom"]
                atoms.center(vacuum=gap / 2, axis=2)
            atoms = atoms[sorted(range(len(atoms)), key=lambda i: source.species.index(atoms[i].symbol))]
            snapshot = _snapshot_with_constraints(atoms, key)
        meta = {"role": "scan", "axis": axis, "value": value, **sampling}
        if observable:
            area = float(np.linalg.norm(np.cross(*atoms.cell.array[:2])))
            if not np.isfinite(area) or area <= 0:
                raise ValueError("invalid_surface_area")
            counted = atoms if observable == "surface_energy" else atoms[atoms.get_tags() == 1]
            coefficient = len(counted) / len(reference.species)
            if "reservoirs" in parameters:
                spec = parameters["reservoirs"]
                bulk = Counter(reference.species)
                slab = Counter(counted.get_chemical_symbols())
                anchor = spec["anchor"]
                if not bulk[anchor] or not slab[anchor] or not spec["reference_ref"].strip():
                    raise ValueError("invalid_bulk_anchor_or_reference")
                coefficient = slab[anchor] / bulk[anchor]
                excess = {s: slab[s] - coefficient*bulk[s] for s in sorted(set(bulk) | set(slab))
                          if slab[s]*bulk[anchor] != slab[anchor]*bulk[s]}
                if not excess or not _reservoirs_cover(excess, spec):
                    raise ValueError("excess_species_and_finite_bounds_required")
                meta["excess_atoms"] = excess
            elif "adsorption_reservoirs" in parameters:
                spec = parameters["adsorption_reservoirs"]
                count = spec["molecules_in_source"]
                if type(count) is not int or count < 1:
                    raise ValueError("positive_adsorption_reservoir_molecule_count_required")
                coefficient = count * prod(repeat)
                delta = Counter(counted.get_chemical_symbols())
                delta.subtract({element: coefficient * n for element, n in Counter(reference.species).items()})
                excess = {element: n for element, n in delta.items() if n}
                if not excess or not _reservoirs_cover(excess, spec):
                    raise ValueError("adsorption_excess_species_and_finite_bounds_required")
                meta["excess_atoms"] = excess
            elif any(n * len(reference.species) != Counter(reference.species)[symbol] * len(counted)
                   for symbol, n in Counter(counted.get_chemical_symbols()).items()):
                raise ValueError("reference_stoichiometry_mismatch")
            if observable == "adsorption_energy" and not coefficient.is_integer():
                raise ValueError("whole_adsorbate_references_required")
            if coefficient < parameters.get("adsorbed_faces", 0):
                raise ValueError("adsorbed_faces_exceed_molecule_count")
            meta.update(area_angstrom2=area, reference_coefficient=coefficient)
        if "selective_dynamics_flags" in request:
            meta["selective_dynamics_flags"] = request["selective_dynamics_flags"]
        series.append(_entry(key, snapshot, meta))
        if observable == "adsorption_energy":
            clean = _snapshot_with_constraints(atoms[atoms.get_tags() == 0], key + "-clean")
            series.append(_entry(key + "-clean", clean, dict(meta, role="clean")))
        if "relaxed_clean_references" in parameters:
            spec = parameters["relaxed_clean_references"][index]
            relaxed = _mapped_clean(snapshot if observable == "surface_energy" else clean, spec, key + "-relaxed")
            series.append(_entry(key + "-relaxed", relaxed, dict(
                meta, role="relaxed_clean", relaxation_ref=spec["relaxation_ref"],
                mapping=spec["indices_in_clean_order_1based"],
                force_threshold=parameters["relaxed_force_threshold_ev_per_ang"])))
        if observable:
            series.append(_entry(key + "-reference", reference, dict(
                meta, role="reference", reference_kpoints=parameters["reference_kpoints"])))
    return series


def _reservoirs_cover(excess, spec):
    mu, bounds = spec["chemical_potentials_ev"], spec["bounds_ev"]
    return (bool(spec["reference_ref"].strip()) and set(excess) == set(mu) == set(bounds)
            and all(len(bounds[s]) == 2 and -np.inf < bounds[s][0] <= mu[s] <= bounds[s][1] < np.inf
                    for s in mu))


def _cutoff_mesh_series(request: dict[str, Any], parameters: dict[str, Any]) -> list[dict[str, Any]]:
    from itertools import product

    tolerances = {"tolerance_ev_per_atom", "interaction_tolerance_ev_per_atom"}
    if (set(request) - {"selective_dynamics_flags"} != {"request_id", "source_structure", "axis", "values"}
            or set(parameters) - _review_parameters("encut_kpoints", parameters) != {"policy", *tolerances}
            or any(not _positive(parameters[key]) for key in tolerances)):
        raise ValueError("invalid_cutoff_mesh_review_parameters")
    values = request["values"]
    if not isinstance(values, dict) or set(values) != {"encut", "kpoints"}:
        raise ValueError("cutoff_mesh_requires_two_cutoffs_and_two_meshes")
    cutoffs, meshes = values["encut"], values["kpoints"]
    if (not isinstance(cutoffs, list) or len(cutoffs) != 2 or not all(map(_positive, cutoffs))
            or cutoffs[0] >= cutoffs[1]):
        raise ValueError("cutoff_mesh_requires_two_increasing_cutoffs")
    if (not isinstance(meshes, list) or len(meshes) != 2 or any(
        not isinstance(mesh, list) or len(mesh) != 3 or any(type(n) is not int or n < 1 for n in mesh)
        for mesh in meshes
    ) or meshes[0] == meshes[1] or any(a > b for a, b in zip(*meshes, strict=True))):
        raise ValueError("cutoff_mesh_requires_two_increasing_meshes")
    source = LocalStructureSnapshot.model_validate(request["source_structure"])
    sampling = _scan_sampling(source, "encut_kpoints", parameters)
    for mesh in meshes:
        if issues := grid_problems(source.pbc, mesh, (0, 0, 0)):
            raise ValueError(issues[0])
    constraints = {k: request[k] for k in ("selective_dynamics_flags",) if k in request}
    return [_entry(f"point-{index:03d}", source, {
        **constraints, **sampling,
        "role": "scan", "axis": "encut_kpoints", "value": {"encut": cutoff, "kpoints": mesh},
    }) for index, (cutoff, mesh) in enumerate(product(cutoffs, meshes))]


def _volume_series(request: dict[str, Any], parameters: dict[str, Any]) -> list[dict[str, Any]]:
    """Scale lattice vectors isotropically while preserving fractional coordinates."""
    if set(request) - {"request_id", "source_structure", "axis", "values"}:
        raise ValueError("unexpected_eos_request")
    if (set(parameters) - _review_parameters("volume", parameters) != {"policy", "eos_model", "max_fit_residual_ev"}
            or parameters["eos_model"] not in {"birchmurnaghan", "vinet", "murnaghan"}
            or not _positive(parameters["max_fit_residual_ev"])):
        raise ValueError("eos_requires_explicit_supported_model_and_positive_energy_residual_limit")
    volumes = request["values"]
    if (not isinstance(volumes, list) or not 5 <= len(volumes) <= 32
            or any(not _positive(volume) for volume in volumes)
            or any(right <= left for left, right in pairwise(volumes))):
        raise ValueError("eos_requires_5_to_32_increasing_positive_volumes_angstrom3")
    source = LocalStructureSnapshot.model_validate(request["source_structure"])
    atoms = snapshot_to_ase(source)
    source_volume = float(atoms.get_volume())
    if not source.species or not all(source.pbc) or not _positive(source_volume):
        raise ValueError("eos_requires_nonempty_three_dimensional_periodic_source")
    return [
        _volume_entry(atoms, source_volume, volume, index)
        for index, volume in enumerate(volumes)
    ]


def _volume_entry(atoms: Any, source_volume: float, volume: float, index: int) -> dict[str, Any]:
    key = f"point-{index:03d}"
    scaled = atoms.copy()
    scaled.set_cell(atoms.cell * (volume / source_volume) ** (1 / 3), scale_atoms=True)
    return _entry(key, _snapshot_with_constraints(scaled, key), {
        "role": "scan", "axis": "volume", "value": volume,
    })


def fit_static_eos(volumes: list[float], energies: list[float], model: str) -> dict[str, Any]:
    """Check an ASE EOS fit using the original per-cell energies and sampled volume interval."""
    from ase.eos import EquationOfState
    from ase.units import GPa

    if (len(volumes) != len(energies) or len(volumes) < 5 or len(set(volumes)) != len(volumes)
            or any(not _positive(volume) for volume in volumes) or not np.isfinite(energies).all()):
        raise ValueError("five_or_more_distinct_finite_volume_energy_pairs_required")
    eos = EquationOfState(volumes, energies, eos=model)
    volume, energy, modulus = eos.fit()
    residual = eos.func(np.asarray(volumes), *eos.eos_parameters) - np.asarray(energies)
    if not np.isfinite(residual).all():
        raise ValueError("nonfinite_eos_residual")
    if not min(volumes) < volume < max(volumes) or modulus <= 0 or not np.isfinite([volume, energy, modulus]).all():
        raise ValueError("unbracketed_or_unstable_eos")
    return {
        "model": model, "volume_angstrom3": float(volume), "minimum_energy_ev": float(energy),
        "bulk_modulus_gpa": float(modulus / GPa),
        "energy_rmse_ev": float(np.sqrt(np.mean(residual**2))),
        "predicted_minus_observed_ev": residual.tolist(),
        "max_abs_residual_ev": float(np.max(np.abs(residual))),
    }


def _volume_report(rows: list[dict[str, Any]], parameters: dict[str, Any]) -> dict[str, Any]:
    volumes = [item["metadata"]["value"] for item in rows]
    energies = [item["energy_ev"] for item in rows]
    result = {"axis": "volume", "volume_angstrom3": volumes, "energy_ev_per_cell": energies,
              "energy_kind": "e_0_energy", "status": "fit_unavailable"}
    if any(not item.get("fixed_settings") or item["fixed_settings"] != rows[0]["fixed_settings"] for item in rows):
        return {**result, "status": "incomparable_settings"}
    try:
        fit = fit_static_eos(volumes, energies, parameters["eos_model"])
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return {**result, "fit_blocker": str(exc)}
    tolerance = parameters["max_fit_residual_ev"]
    return {**result, "status": "review" if fit["max_abs_residual_ev"] <= tolerance else "fit_residual_exceeded",
            "max_fit_residual_ev": tolerance, "fit": fit}


def point_input(entry: dict[str, Any]) -> dict[str, Any]:
    axis = entry["metadata"]["axis"]
    value = entry["metadata"]["value"]
    if entry["metadata"]["role"] == "reference":
        args = {"kpoints": entry["metadata"]["reference_kpoints"]}
        if axis == "encut":
            args["incar_overrides"] = {"ENCUT": value}
        return args
    flags = entry.get("structure", {}).get("pbc")
    sampling = dict(entry["metadata"].get("fixed_sampling", {}))
    if flags and not all(flags):
        sampling["periodic_boundary_flags"] = list(flags)
    if axis == "encut":
        return {**sampling, "incar_overrides": {"ENCUT": value}}
    if axis == "kpoints":
        return {**sampling, "kpoints": value}
    if axis == "encut_kpoints":
        return {**sampling, "incar_overrides": {"ENCUT": value["encut"]}, "kpoints": value["kpoints"]}
    return {"poscar_content": entry["poscar"]}


def _surface_report(rows: list[dict[str, Any]], parameters: dict[str, Any],
                    series: list[dict[str, Any]]) -> dict[str, Any]:
    surface = parameters["observable"] == "surface_energy"
    paired = "relaxed_clean_references" in parameters
    selected_reference = parameters.get("clean_reference", "frozen")
    width = (2 if surface else 3) + int(paired)
    unit = "ev_per_angstrom2" if surface else "ev_per_adsorbate"
    tolerance = parameters["tolerance_" + unit]
    values, numbers, components = [], [], []
    baseline = {}
    reservoir = parameters.get("reservoirs" if surface else "adsorption_reservoirs")
    for index in range(0, len(rows), width):
        group = rows[index:index + width]
        meta = group[0]["metadata"]
        common = None
        potentials = {}
        spin_constraints = {}
        for row in group:
            role = row["metadata"]["role"]
            fixed = dict(row["fixed_settings"])
            stable = dict(fixed)
            if meta["axis"] == "encut":
                stable.pop("ENCUT", None)
            if meta["axis"] == "kpoints" and role != "reference":
                stable.pop("mesh", None)
            if baseline.setdefault(role, stable) != stable:
                return {"status": "incomparable_settings", "recommended_value": None}
            if fixed.get("EFERMI_REF") not in (None, 0, "0"):
                return {"status": "incomparable_settings", "recommended_value": None,
                        "reason": "surface_observable_requires_fixed_charge_energies"}
            # Total spin can be extensive. Compare its explicit constraint
            # between two geometries of the same clean reference.
            spin_constraints[role] = fixed.pop("NUPDOWN", None)
            for title in fixed.pop("potcar", []):
                parts = title.split()
                element = parts[1].split("_")[0] if len(parts) > 1 else title
                if potentials.setdefault(element, title) != title:
                    return {"status": "incomparable_settings", "recommended_value": None}
            if role == "reference":
                for name in ("mesh", "scheme", "shift"):
                    fixed.pop(name, None)
                    common.pop(name, None)
            if common is None:
                common = fixed
            elif common != fixed:
                return {"status": "incomparable_settings", "recommended_value": None}
        clean_role = "scan" if surface else "clean"
        if paired and spin_constraints[clean_role] != spin_constraints["relaxed_clean"]:
            return {"status": "incomparable_settings", "recommended_value": None,
                    "reason": "clean_reference_spin_constraint_mismatch"}
        coefficient = meta["reference_coefficient"]
        difference = group[0]["energy_ev"] - coefficient * group[-1]["energy_ev"]
        if "excess_atoms" in meta:
            mu = reservoir["chemical_potentials_ev"]
            difference -= sum(n * mu[s] for s,n in meta["excess_atoms"].items())
        if not surface:
            difference -= group[1]["energy_ev"]
        denominator = 2 * meta["area_angstrom2"] if surface else coefficient
        frozen_value = difference / denominator
        component = {"frozen_value": frozen_value, "denominator": denominator,
                     "denominator_unit": "angstrom2" if surface else "molecules"}
        if not surface:
            faces = parameters.get("adsorbed_faces")
            component.update(adsorbed_faces=faces, molecules_per_cell=int(coefficient),
                             molecules_per_projected_angstrom2=coefficient / meta["area_angstrom2"],
                             adsorbates_per_angstrom2=coefficient / (faces * meta["area_angstrom2"]) if faces else None)
        if paired:
            relaxed_row = group[-2]
            cost = group[0 if surface else 1]["energy_ev"] - relaxed_row["energy_ev"]
            component.update(deformation_ev=cost, deformation_normalized=cost / denominator,
                             relaxed_value=frozen_value + (-cost if surface else cost) / denominator,
                             relaxation_ref=relaxed_row["metadata"]["relaxation_ref"],
                             mapping=relaxed_row["metadata"]["mapping"],
                             active_max_force_ev_per_ang=relaxed_row["active_max_force_ev_per_ang"])
        numbers.append(component[selected_reference + "_value"])
        if not surface:
            # Use the same clean reference and any excess-species terms as the
            # per-molecule observable. A projected cell can expose two faces.
            per_cell = numbers[-1] * coefficient
            projected = per_cell / meta["area_angstrom2"]
            component["adsorption_energy"] = {
                "clean_reference": selected_reference, "energy_kind": "e_0_energy",
                "ev_per_cell": per_cell, "ev_per_molecule": numbers[-1],
                "ev_per_projected_angstrom2": projected,
                "ev_per_adsorbed_angstrom2": projected / faces if faces else None,
            }
        if "excess_atoms" in meta:
            shifts = [[-n*(x-mu[s])/denominator for x in reservoir["bounds_ev"][s]]
                      for s,n in meta["excess_atoms"].items()]
            component.update(excess_atoms=meta["excess_atoms"],
                             reservoir_range=[numbers[-1]+sum(map(fn,shifts)) for fn in (min,max)])
            if not surface:
                component["excess_atoms_per_projected_angstrom2"] = {
                    s: n / meta["area_angstrom2"] for s, n in meta["excess_atoms"].items()
                }
        values.append(meta["value"])
        components.append({**component, "energies_ev": {item["key"]: item["energy_ev"] for item in group},
                           "reference_coefficient": coefficient, "area_angstrom2": meta["area_angstrom2"]})
    spans = [max(numbers[i:]) - min(numbers[i:]) for i in range(len(numbers))]
    if reservoir:
        from itertools import permutations

        slopes = [{s: -n/c["denominator"] for s,n in c["excess_atoms"].items()} for c in components]
        for i in range(len(numbers)-1):
            spans[i] = max(numbers[j]-numbers[k]+sum(
                max((slopes[j][s]-slopes[k][s])*(v-mu[s]) for v in reservoir["bounds_ev"][s])
                for s in mu) for j,k in permutations(range(i,len(numbers)),2))
    selected = next((i for i, span in enumerate(spans[:-2]) if span <= tolerance), None)
    result = {"observable": parameters["observable"], "unit": unit, "observable_values": numbers,
              "components": components, "remaining_range": spans, "tolerance": tolerance,
              "axis": rows[0]["metadata"]["axis"], "values": values,
              "status": "extend_series", "recommended_value": None,
              "scope": "mean_over_two_exposed_faces" if surface else "frozen_slab_per_reference_molecule"}
    if surface:
        result["surface_faces"] = parameters["surface_faces"]
        if "surface_terminations" in parameters:
            result["surface_terminations"] = parameters["surface_terminations"]
    elif selected_reference == "relaxed":
        result["scope"] = "relaxed_slab_per_reference_molecule"
    if not surface and result["axis"] == "supercell":
        result["coverage_scope"] = "fixed_coverage_repeating_both_slab_and_adsorbates_not_a_dilution_test"
    result["clean_reference"] = selected_reference
    result["definition"] = ("(E_clean - n_bulk E_bulk) / (2 A)" if surface else
                            "(E_covered - E_clean - N E_molecule) / N")
    if paired:
        result["deformation_definition"] = "E_clean_frozen - E_clean_relaxed"
        result["relaxation_evidence"] = "supplied_geometry_with_static_residual_force_check"
        result["reference_ranges"] = {}
        for name in ("frozen", "relaxed"):
            data = [component[name + "_value"] for component in components]
            result["reference_ranges"][name] = [max(data[i:]) - min(data[i:]) for i in range(len(data))]
    if reservoir:
        definition = ("(E_slab - n E_bulk - sum(excess * mu)) / (2 A)" if surface else
                      "(E_covered - E_clean - N E_molecule - sum(excess * mu)) / N")
        result.update(reservoirs=reservoir, definition=definition,
                      convergence_scope="worst_case_over_independent_chemical_bounds")
    if selected is not None:
        entry = series[selected * width]
        if paired:
            relaxed = series[selected * width + width - 2]
            result["relaxed_clean_key"] = relaxed["key"]
            if surface and selected_reference == "relaxed":
                entry = relaxed
        result.update(status="plateau", recommended_value=values[selected], selected_key=entry["key"],
                      recommended_input=point_input(entry), selected_structure_sha256=entry["structure"]["content_sha256"])
    return result


def _refinement(spans: list[float], tolerance: float, parameters: dict[str, Any],
                force_spans: list[float] | None = None) -> dict[str, Any]:
    stable = sum(span <= tolerance and (force_spans is None or force_spans[i] <= parameters["force_tolerance_ev_per_ang"])
                 for i, span in enumerate(spans))
    minimum = max(0, 3 - stable)
    budget = parameters.get("max_additional_values")
    return {"stable_suffix_points": stable, "minimum_additional_values": minimum,
            "max_additional_values": budget, "fits_budget": None if budget is None else minimum <= budget}


def _cutoff_mesh_report(rows: list[dict[str, Any]], parameters: dict[str, Any]) -> dict[str, Any]:
    if not rows[0]["fixed_settings"].get("potcar"):
        return {"status": "incomparable_settings", "axis": "encut_kpoints", "reason": "missing_potential_readback"}
    e00, e01, e10, e11 = [row["energy_ev"] / len(row["forces"]) for row in rows]
    cutoff_shifts = [e10 - e00, e11 - e01]
    mesh_shifts = [e01 - e00, e11 - e10]
    interaction = cutoff_shifts[1] - cutoff_shifts[0]
    maximum = max(map(abs, cutoff_shifts + mesh_shifts))
    tolerance = parameters["tolerance_ev_per_atom"]
    interaction_tolerance = parameters["interaction_tolerance_ev_per_atom"]
    accepted = maximum <= tolerance and abs(interaction) <= interaction_tolerance
    return {
        "axis": "encut_kpoints", "status": "review" if accepted else "extend_series",
        "scope": "two_level_cutoff_mesh_interaction_at_fixed_geometry",
        "cutoff_shifts_ev_per_atom": cutoff_shifts, "mesh_shifts_ev_per_atom": mesh_shifts,
        "shift_pairs_from_to": {
            "cutoff": [[rows[i]["key"], rows[i + 2]["key"]] for i in (0, 1)],
            "mesh": [[rows[i]["key"], rows[i + 1]["key"]] for i in (0, 2)],
        },
        "interaction_ev_per_atom": interaction, "tolerance_ev_per_atom": tolerance,
        "interaction_tolerance_ev_per_atom": interaction_tolerance,
        "point_keys": [row["key"] for row in rows], "fixed_settings": rows[0]["fixed_settings"],
    }


def _comparable_point_groups(rows: list[dict[str, Any]]) -> dict[str, Any]:
    settings_sets = []
    point_groups = []
    for row in rows:
        settings = row.get("fixed_settings") or {}
        if settings not in settings_sets:
            settings_sets.append(settings)
            point_groups.append([])
        point_groups[settings_sets.index(settings)].append(row["key"])
    if len(settings_sets) < 2:
        return {}
    first = settings_sets[0]
    differing = {
        key for other in settings_sets[1:] for key in first.keys() | other.keys()
        if key not in first or key not in other or first[key] != other[key]
    }
    return {"comparable_point_groups": point_groups, "differing_settings": sorted(differing)}


def _force_spans(rows: list[dict[str, Any]]) -> list[float]:
    """Largest same-site vector difference over every pair in each suffix."""
    if any(row.get("force_unit") != "eV/angstrom" for row in rows):
        raise ValueError("convergence_force_units_mismatch")
    arrays = [np.asarray(row["forces"]) for row in rows]
    if any(a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 or a.shape != arrays[0].shape
           or a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in arrays):
        raise ValueError("convergence_force_vectors_invalid")
    vectors = [a.astype(float, copy=False) for a in arrays]
    spans = [0.0] * len(rows)
    for i in range(len(rows) - 2, -1, -1):
        largest = max(float(np.linalg.norm(vectors[i] - other, axis=1).max()) for other in vectors[i + 1:])
        if not np.isfinite(largest):
            raise ValueError("convergence_force_difference_nonfinite")
        spans[i] = max(spans[i + 1], largest)
    return spans


def convergence_report(observations: list[dict[str, Any]], tolerance: float | dict[str, Any],
                       series: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Require two refinements and bound the entire remaining energy range."""
    parameters = tolerance if isinstance(tolerance, dict) else {}
    if limits := parameters.get("maximum_reciprocal_spacing_inv_angstrom"):
        misses = {}
        for row in observations:
            if row["metadata"]["role"] == "reference":
                continue
            observed = row.get("reciprocal_mesh_spacing_inv_angstrom")
            failures = [axis for axis, limit in enumerate(limits, start=1) if limit is not None and
                        (observed is None or not np.isfinite(observed[axis - 1]) or observed[axis - 1] > limit)]
            if failures:
                misses[row["key"]] = failures
        if misses:
            return {
                "status": "incomparable_settings", "recommended_value": None,
                "maximum_reciprocal_spacing_inv_angstrom": limits,
                "reciprocal_spacing_mismatches": misses,
            }
    if expected := parameters.get("expected_settings"):
        mismatches = {}
        for row in observations:
            actual = row.get("fixed_settings") or {}
            reference = row["metadata"]["role"] == "reference"
            keys = sorted(key for key, value in expected.items()
                          if (not reference or key not in {"mesh", "shift", "scheme"}) and actual.get(key) != value)
            if keys:
                mismatches[row["key"]] = keys
        if mismatches:
            return {"status": "incomparable_settings", "recommended_value": None, "settings_mismatches": mismatches}
    if not parameters.get("observable") and (groups := _comparable_point_groups(observations)):
        return {"status": "incomparable_settings", "recommended_value": None,
                "axis": observations[0]["metadata"]["axis"], **groups,
                "fixed_settings": [row.get("fixed_settings") for row in observations]}
    if isinstance(tolerance, dict):
        if observations[0]["metadata"]["axis"] == "volume":
            return _volume_report(observations, tolerance)
        if observations[0]["metadata"]["axis"] == "encut_kpoints":
            return _cutoff_mesh_report(observations, tolerance)
        if tolerance.get("observable") and series:
            result = _surface_report(observations, tolerance, series)
            if "remaining_range" in result:
                result["refinement"] = _refinement(result["remaining_range"], result["tolerance"], parameters)
            return result
        tolerance = float(tolerance["tolerance_ev_per_atom"])
    energies = [item["energy_ev"] / len(item["forces"]) for item in observations]
    spans = [max(energies[i:]) - min(energies[i:]) for i in range(len(energies))]
    values = [item["metadata"]["value"] for item in observations]
    force_spans = _force_spans(observations) if "force_tolerance_ev_per_ang" in parameters else None
    refinement = _refinement(spans, tolerance, parameters, force_spans)
    count = refinement["stable_suffix_points"]
    selected = values[-count] if count >= 3 else None
    handoff: dict[str, Any] = {}
    scope = "static energy per atom only, no inference for surface or adsorption energies"
    if force_spans is not None:
        handoff.update(force_tolerance_ev_per_ang=parameters["force_tolerance_ev_per_ang"],
                       remaining_max_force_difference_ev_per_ang=force_spans)
        scope = "static energy per atom and Cartesian force differences on all sites, not relaxation convergence"
    if series and selected is not None:
        entry = series[values.index(selected)]
        handoff.update(recommended_input=point_input(entry), selected_key=entry["key"],
                       selected_structure_sha256=entry["structure"]["content_sha256"])
    return {**handoff, "axis": observations[0]["metadata"]["axis"], "values": values,
            "energy_ev_per_atom": energies, "remaining_range_ev_per_atom": spans,
            "tolerance_ev_per_atom": tolerance, "recommended_value": selected,
            "refinement": refinement,
            "status": "plateau" if selected is not None else "extend_series",
            "scope": scope}


def replay_observation(
    directory: Path, identity_parts: list[Any], cache: Any, stamps: dict[str, Any],
    compute: Callable[[], dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    import hashlib
    import json
    from tempfile import NamedTemporaryFile

    def verify_files() -> None:
        for name, stamp in stamps.items():
            stat = (directory / name).stat()
            if (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != stamp:
                raise ValueError("changed_during_point_review:" + name)

    if cache is None:
        data = compute()
        verify_files()
        return data, False
    folder, version = cache
    identity = json.dumps([version, identity_parts], sort_keys=True).encode()
    key = hashlib.sha256(identity).hexdigest()
    target = folder / (key + ".json")
    try:
        record = json.loads(target.read_bytes())
        body = record["data"]
        if hashlib.sha256(key.encode() + body.encode()).hexdigest() == record["digest"]:
            data = json.loads(body)
            verify_files()
            return data, True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    data = compute()
    verify_files()
    if data.get("status", "ok") != "ok":
        return data, False
    temp = None
    try:
        body = json.dumps(data, allow_nan=False)
        digest = hashlib.sha256(key.encode() + body.encode()).hexdigest()
        with NamedTemporaryFile(mode="w", dir=folder, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(dict(data=body, digest=digest), stream)
        temp.replace(target)
    except (OSError, TypeError, ValueError):
        pass
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return data, False


def inspect_convergence(root: Path, request: dict[str, Any], parameters: dict[str, Any],
                        preflight: bool, *, workers: int = 1, reuse: bool = False,
                        input_sha256_by_point: dict[str, Any] | None = None) -> dict[str, Any]:
    import gzip
    import hashlib
    import os
    import re
    from concurrent.futures import ThreadPoolExecutor
    from importlib.metadata import version
    from xml.etree.ElementTree import ParseError

    try:
        # Read two existing fixed-geometry meshes without weakening either the
        # three-point planning contract or the two-refinement plateau rule.
        pair = (not preflight and request.get("axis") == "kpoints" and not parameters.get("observable")
                and isinstance(request.get("values"), list) and len(request["values"]) == 2
                and parameters.get("policy") == SPECIALIZED_POLICY)
        series = (_convergence_series(request, parameters, read_mesh_pair=True) if pair
                  else build_specialized_series("convergence", request, parameters))
        if input_sha256_by_point is not None and (
            not isinstance(input_sha256_by_point, dict)
            or input_sha256_by_point.keys() != {entry["key"] for entry in series}
            or any(
                not isinstance(files, dict) or files.keys() != {"POSCAR", "INCAR", "KPOINTS", "POTCAR"}
                or any(not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)
                       for digest in files.values())
                for files in input_sha256_by_point.values()
            )
        ):
            raise ValueError("input_sha256_requires_all_planned_points_and_four_inputs")
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return {"task_family": "convergence", "status": "needs_attention", "blockers": [str(exc)],
                "details": {}, "points": [], "can_promote_to_success": False,
                "scientific_qualification_status": "not_evaluated"}
    points = []
    ready_points = []
    retry_points = []
    blockers = []
    observations = []
    cache = None
    if reuse and not preflight and os.getenv("CHEM_COMPUTE_EVIDENCE_ROOT"):
        folder = Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]).resolve() / "vasp-convergence-v1"
        try:
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not folder.is_symlink():
                from chem_compute_vasp import (
                    calculation_analysis,
                    execution_settings,
                    force_metrics,
                    input_validation,
                    periodic_sampling,
                    text_output,
                )

                digest = hashlib.sha256()
                for source in (__file__, input_validation.__file__, force_metrics.__file__, text_output.__file__,
                               execution_settings.__file__, periodic_sampling.__file__, calculation_analysis.__file__):
                    digest.update(Path(source).read_bytes())
                cache = (folder, (digest.hexdigest(),
                                  version("pymatgen"), version("ase"), np.__version__))
        except (OSError, ImportError):
            cache = None

    def evaluate(entry):
        key = entry["key"]
        point = {"key": key, "value": entry["metadata"]["value"], "role": entry["metadata"]["role"],
                 "structure_sha256": entry["structure"]["content_sha256"]}
        if "selective_dynamics_flags" in entry["metadata"]:
            point["selective_dynamics_flags"] = entry["metadata"]["selective_dynamics_flags"]
        if preflight:
            point["input_bundle_arguments"] = {"poscar_content": entry["poscar"], **point_input(entry)}
            return point, None, False, None, 0
        hashed_bytes = 0
        try:
            directory = root / key
            if directory.is_symlink():
                raise ValueError("convergence_point_directory_is_symlink")
            xml_name = _static_xml_name(directory)
            stamps = {}
            devices = {}
            expected_inputs = input_sha256_by_point[key] if input_sha256_by_point is not None else {}
            files = ("POSCAR", "INCAR", "KPOINTS", "CONTCAR", "OUTCAR", xml_name)
            if expected_inputs:
                files = (*files, "POTCAR")
            for name in files:
                path = directory / name
                if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file() or not path.stat().st_size:
                    raise ValueError("missing_or_invalid:" + name)
                stat = path.stat()
                stamps[name] = stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
                devices[name] = stat.st_dev

            def measure():
                nonlocal hashed_bytes
                digests = {}
                for name, stamp in stamps.items():
                    if name in ("OUTCAR", xml_name):
                        continue
                    with (directory / name).open("rb") as stream:
                        opened = os.fstat(stream.fileno())
                        if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns
                                ) != (devices[name], *stamp):
                            raise ValueError("changed_during_point_review:" + name)
                        digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
                        hashed_bytes += stamp[1]
                    if name in expected_inputs and digests[name] != expected_inputs[name]:
                        raise ValueError("convergence_input_sha256_mismatch:" + name)
                hashed_bytes += stamps["OUTCAR"][1]
                def count_xml_bytes(count):
                    nonlocal hashed_bytes
                    hashed_bytes += count

                observation = read_specialized_observation(str(directory), entry, observe_xml_read=count_xml_bytes)
                # All four-input pins were checked above. Identical XML dataset
                # labels alone cannot establish that two pinned POTCARs match.
                if (expected_inputs and not parameters.get("observable")
                        and request["axis"] in ("encut", "kpoints", "encut_kpoints")):
                    observation["fixed_settings"]["potcar_sha256"] = digests["POTCAR"]
                digests["OUTCAR"] = observation["outcar_sha256"]
                digests[xml_name] = observation["xml_sha256"]
                return {"artifact_sha256": digests, "observation": observation}

            record, hit = replay_observation(
                directory, [str(directory), entry, devices, stamps, expected_inputs], cache, stamps, measure,
            )
            observed = record["observation"]
            point.update(artifact_sha256=record["artifact_sha256"], energy_ev=observed["energy_ev"],
                         energy_kind=observed["energy_kind"],
                         electronic_free_energy_ev=observed["electronic_free_energy_ev"],
                         reciprocal_mesh_spacing_inv_angstrom=observed["reciprocal_mesh_spacing_inv_angstrom"],
                         executed_scan_settings=observed["executed_scan_settings"],
                         fixed_settings=observed["fixed_settings"])
            if "scan_review" in observed:
                point["scan_review"] = observed["scan_review"]
            if expected_inputs:
                point["input_binding"] = "collected_files_match_declared_sha256"
            return point, observed, hit, None, hashed_bytes
        except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, ParseError) as exc:
            reason = str(exc) or type(exc).__name__
            if isinstance(exc, _ScanConflict):
                point["diagnostic_only"] = exc.diagnostic
                review_artifacts = ["OUTCAR", xml_name, "KPOINTS" if reason.endswith("kpoints_mismatch") else "INCAR"]
            elif reason.startswith(("missing_or_invalid:", "changed_during_point_review:", "convergence_input_sha256_mismatch:")):
                review_artifacts = [reason.split(":", 1)[1]]
            elif isinstance(exc, (ParseError, EOFError, gzip.BadGzipFile)):
                review_artifacts = [xml_name]
            elif reason in {"specialized_outcar_xml_sigma0_mismatch", "specialized_outcar_xml_toten_mismatch"}:
                review_artifacts = ["OUTCAR", xml_name]
            elif reason.startswith("convergence_collected_kpoints_mismatch") or reason == "convergence_actual_mesh_mismatch":
                review_artifacts = ["KPOINTS", xml_name]
            elif reason.startswith("convergence_collected_incar_mismatch") or reason == "convergence_actual_encut_mismatch":
                review_artifacts = ["INCAR", xml_name]
            elif reason == "invalid_selective_dynamics_flags":
                review_artifacts = ["POSCAR", "CONTCAR"]
            elif reason.startswith("specialized_output_") and reason.endswith("mismatch"):
                review_artifacts = ["POSCAR", "CONTCAR", xml_name]
            else:
                review_artifacts = []
            point.update(blocker=reason, review_artifacts=review_artifacts,
                         input_bundle_arguments={"poscar_content": entry["poscar"], **point_input(entry)})
            return point, None, False, f"{key}:{reason}", hashed_bytes
    if workers > 1 and not preflight:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(evaluate, series))
    else:
        results = list(map(evaluate, series))
    hits = hashed_bytes = 0
    for point, observation, hit, error, point_bytes in results:
        points.append(point)
        hits += int(hit)
        hashed_bytes += point_bytes
        if error:
            blockers.append(error)
            retry_points.append(point["key"])
        if observation:
            observations.append(observation)
            ready_points.append(point["key"])
    report = {}
    if not blockers and not preflight:
        report = convergence_report(observations, parameters, series)
        if pair and report["status"] == "extend_series":
            coarse, fine = report["energy_ev_per_atom"]
            report.update(finer_minus_coarser_ev_per_atom=fine - coarse,
                          comparison_scope="Two static grids only; another refinement is required to test a plateau.")
        if report["status"] not in {"plateau", "review"}:
            blockers.append(report["status"])
    elif blockers and not parameters.get("observable"):
        report.update(_comparable_point_groups(observations))
    if retry_points and request["axis"] != "encut_kpoints":
        values_to_recover = []
        for point in points:
            if "blocker" in point and point["value"] not in values_to_recover:
                values_to_recover.append(point["value"])
        report["recovery"] = {"planned_values": values_to_recover, "required_artifact_sets": len(retry_points)}
    if request["axis"] == "encut_kpoints" and not preflight:
        budget = parameters.get("max_additional_values")
        # A mixed finite difference needs every corner. A complete rectangle
        # outside tolerance gives no model-independent count for another rectangle.
        needed = len(retry_points) if retry_points or report.get("status") == "review" else None
        report["completion"] = {"minimum_missing_observations": needed, "max_additional_values": budget,
                                "fits_budget": needed <= budget if needed is not None and budget is not None else None}
    replay = {"replay": {"enabled": cache is not None, "hits": hits, "workers": workers,
                         "artifact_hash_bytes_read": hashed_bytes}} if reuse else {}
    return {**replay, "task_family": "convergence", "workdir": str(root), "points": points,
            "ready_points": ready_points, "retry_points": retry_points,
            "details": report, "status": "needs_attention" if blockers else "ok",
            "blockers": blockers, "scientific_qualification_status": "not_evaluated",
            "can_promote_to_success": False}


def inspect_periodic_workflow(root: Path, request: dict[str, Any], parameters: dict[str, Any],
                              preflight: bool, checks: dict[str, Any],
                              thermal: dict[str, Any] | None, *, workers: int = 1, reuse: bool = False,
                              input_sha256_by_point: dict[str, Any] | None = None) -> dict[str, Any]:
    """Replay independent scans without silently combining their settings."""
    result = inspect_convergence(root, request, parameters, preflight, workers=workers, reuse=reuse,
                                input_sha256_by_point=input_sha256_by_point)
    if not checks and thermal is None:
        return result
    missing = [] if result["status"] == "ok" else [request.get("axis", "primary")]
    result["axis_checks"] = {}
    result["missing_steps"] = missing
    for axis, spec in checks.items():
        try:
            if axis == request["axis"] or axis not in {"encut", "kpoints", "supercell", "layers", "vacuum"}:
                raise ValueError("invalid_or_duplicate_axis")
            directory = (root / axis).resolve()
            if not directory.is_relative_to(root) or directory == root:
                raise ValueError("invalid_axis_directory")
            model = dict(request, axis=axis, values=spec["values"])
            model.pop("vacuum_angstrom", None)
            if axis == "layers":
                model["vacuum_angstrom"] = spec["vacuum_angstrom"]
            params = dict(parameters)
            params.pop("interaction_tolerance_ev_per_atom", None)
            if axis not in ("kpoints", "encut"):
                params.pop("force_tolerance_ev_per_ang", None)
            expected = dict(params.get("expected_settings", {}))
            expected.pop({"encut": "ENCUT", "kpoints": "mesh"}.get(axis), None)
            expected.update(spec.get("expected_settings", {}))
            if expected:
                params["expected_settings"] = expected
            else:
                params.pop("expected_settings", None)
            key = next(k for k in params if k.startswith("tolerance_ev_per_"))
            params[key] = spec["tolerance"]
            for option in ("max_additional_values", "maximum_reciprocal_spacing_inv_angstrom",
                           "force_tolerance_ev_per_ang"):
                if option in spec:
                    params[option] = spec[option]
            if "relaxed_clean_references" in params:
                params["relaxed_clean_references"] = spec["relaxed_clean_references"]
            scan = inspect_convergence(directory, model, params, preflight, workers=workers, reuse=reuse,
                                       input_sha256_by_point=spec.get("input_sha256_by_point"))
        except (ValueError, KeyError, TypeError, StopIteration) as exc:
            scan = {"status": "needs_attention", "blockers": [str(exc)]}
        result["axis_checks"][axis] = scan
        if scan["status"] != "ok":
            missing.append(axis)
            result["blockers"].append("axis_incomplete:" + axis)
    if thermal is not None and not preflight:
        try:
            if missing:
                raise ValueError("complete_requested_scans_first")
            result["free_energy"] = _surface_free_energy(root, result, thermal, reuse=reuse)
        except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
            missing.append("free_energy")
            result["blockers"].append("free_energy:" + str(exc))
    if missing:
        result["status"] = "needs_attention"
    return result


def _surface_free_energy(root: Path, result: dict[str, Any], spec: dict[str, Any], *, reuse: bool = False) -> dict[str, Any]:
    import hashlib
    import os
    from functools import partial

    from ase.geometry import find_mic
    from ase.io.vasp import read_vasp
    from chem_compute_core.electrochemistry import (
        ElectrochemicalReservoirConvention,
        electrochemical_reservoir_corrections,
    )

    from chem_compute_vasp import calculation_analysis, text_output
    from chem_compute_vasp.calculation_analysis import (
        evaluate_outcar_spectrum,
        read_outcar_spectrum,
    )
    from chem_compute_vasp.force_metrics import (
        check_hessian_subspace,
        displacement_review,
        poscar_mask_text,
    )

    report = result["details"]
    if report.get("observable") not in {"surface_energy", "adsorption_energy"}:
        raise ValueError("requires_surface_or_adsorption_energy_scan")
    is_surface = report["observable"] == "surface_energy"
    allowed = {"temperature_k", "reference_ref", "states", "require_active_mode_count",
               "minimum_frequency_cm1", "reservoir_ref", "reservoir_temperature_k"}
    allowed |= ({"reference_adjustment_ev_per_bulk_cell", "temperatures_k", "reservoir_chemical_potentials_ev"}
                if is_surface else {"reference_adjustment_ev_per_molecule", "che", "solution", "gas_reference"})
    if extra := spec.keys() - allowed:
        raise ValueError("unsupported_surface_thermal_fields:" + ",".join(sorted(extra)))
    if "solution" in spec and "gas_reference" in spec:
        raise ValueError("choose_one_molecular_standard_state_shift")
    i = report["values"].index(report["recommended_value"])
    component = report["components"][i]
    temperature = spec["temperature_k"]
    if not isinstance(spec["reference_ref"], str) or not spec["reference_ref"].strip():
        raise ValueError("explicit_standard_state_reference_required")
    states = {}
    corrections = {}
    frequency_files = set()
    replay = {}
    cache = None
    if reuse and (evidence := os.getenv("CHEM_COMPUTE_EVIDENCE_ROOT")):
        folder = Path(evidence).resolve() / "vasp-surface-frequency"
        try:
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not folder.is_symlink():
                digest = hashlib.sha256()
                for module in (calculation_analysis, text_output):
                    digest.update(Path(module.__file__).read_bytes())
                cache = (folder, digest.hexdigest())
        except OSError:
            pass
    for point in result["points"]:
        if point["value"] != report["recommended_value"]:
            continue
        role = point["role"]
        # The calling review keeps its original blocker codes. On an early exit,
        # locate the failed role even for errors raised by the spectrum parser.
        result["frequency_review_point"] = {
            "role": role, "key": point["key"], "structure_sha256": point["structure_sha256"],
            "frequency_directory": point["key"] + "/vib",
        }
        binding = spec["states"][role]
        if binding.keys() != {"structure_sha256", "expected_mode_count"}:
            raise ValueError("frequency_binding_requires_only_structure_and_mode_count:" + role)
        if binding["structure_sha256"] != point["structure_sha256"]:
            raise ValueError("frequency_structure_mismatch:" + role)
        directory = root / point["key"]
        path = (directory / "vib" / "OUTCAR").resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError("missing_frequency:" + role)
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in frequency_files:
            raise ValueError("repeated_frequency_reference:" + role)
        frequency_files.add(identity)
        observed = directory / "vib" / "POSCAR"
        if observed.is_symlink() or not observed.is_file() or not observed.resolve().is_relative_to(directory):
            raise ValueError("missing_frequency_geometry:" + role)
        measured = (directory / "POSCAR").read_bytes()
        if hashlib.sha256(measured).hexdigest() != point["artifact_sha256"]["POSCAR"]:
            raise ValueError("frequency_parent_geometry_changed:" + role)
        frequency_bytes = observed.read_bytes()
        static, frequency = (read_vasp(StringIO(raw.decode("utf-8"))) for raw in (measured, frequency_bytes))
        mask = poscar_mask_text(frequency_bytes.decode("utf-8"), project_lattice=True)
        if (not np.array_equal(static.numbers, frequency.numbers)
                or not np.allclose(static.cell, frequency.cell, rtol=0, atol=2e-6)
                or np.max(find_mic(frequency.positions - static.positions, static.cell)[1]) > 2e-5
                or poscar_mask_text(measured.decode("utf-8"), project_lattice=True)
                != mask):
            raise ValueError("frequency_geometry_conflict:" + role)
        active = sum(sum(row) for row in mask)
        incar_path = path.with_name("INCAR")
        settings = calculation_analysis.incar_values(incar_path.read_text()) if incar_path.is_file() else {}
        use_active = binding["expected_mode_count"] == "active_dof"
        expected = active if use_active else binding["expected_mode_count"]
        if not isinstance(expected, int) or isinstance(expected, bool) or expected < 1:
            raise ValueError("frequency_expected_positive_mode_count_required:" + role)
        if spec.get("require_active_mode_count") and expected != active:
            raise ValueError("frequency_expected_modes_do_not_match_active_dof:" + role)
        geometry_sha256 = hashlib.sha256(frequency_bytes).hexdigest()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        spectrum, reused = replay_observation(
            path.parent, [str(path), stat.st_dev, stamp, geometry_sha256], cache, {path.name: stamp},
            partial(read_outcar_spectrum, path),
        )
        if observed.read_bytes() != frequency_bytes or (directory / "POSCAR").read_bytes() != measured:
            raise ValueError("frequency_geometry_changed_during_read:" + role)
        # Recheck the current INCAR against the run even on a spectrum cache hit.
        requested = settings.get("IBRION")
        executed = spectrum.get("executed_ibrion")
        if spectrum.get("executed_nions") not in (None, len(frequency)):
            raise ValueError("frequency_executed_atom_count_mismatch:" + role)
        if executed is not None and requested is not None and str(executed) != requested:
            raise ValueError("frequency_executed_ibrion_mismatch:" + role)
        if use_active and executed not in (5, 6):
            raise ValueError("frequency_active_dof_requires_executed_finite_differences:" + role)
        ibrion = str(executed) if executed is not None else requested
        if ibrion in {"5", "6"}:
            review = displacement_review(
                frequency_bytes.decode("utf-8"), ibrion, observed_modes=len(spectrum["modes"]),
            )
            if review["blockers"]:
                raise ValueError(review["blockers"][0] + ":" + role)
        else:
            check_hessian_subspace(mask, frequency.cell, ibrion)
        replay[role] = {"reused": reused, "outcar_bytes_read": 0 if reused else stat.st_size}
        states[role] = evaluate_outcar_spectrum(
            spectrum, temperature=temperature, expected_mode_count=expected,
            temperatures=spec.get("temperatures_k"), minimum_frequency_cm1=spec.get("minimum_frequency_cm1"),
        )
        states[role]["parent_point"] = {
            "key": point["key"], "structure_sha256": point["structure_sha256"],
            "poscar_sha256": point["artifact_sha256"]["POSCAR"],
        }
        states[role]["executed_ibrion"] = executed
        states[role]["executed_nions"] = spectrum.get("executed_nions")
        states[role]["frequency_poscar_sha256"] = geometry_sha256
        states[role]["active_dof"] = active
        states[role]["expected_mode_count"] = expected
        states[role]["mode_count_source"] = "active_dof" if use_active else "declared"
        corrections[role] = states[role]["frequency_correction_ev"]
        del result["frequency_review_point"]
    if "reservoirs" in report and (
        spec.get("reservoir_temperature_k") != temperature or spec.get("reservoir_ref") != report["reservoirs"]["reference_ref"]
    ):
        raise ValueError("reservoir_free_energy_temperature_or_reference_mismatch")
    if is_surface:
        out = _surface_thermal_result(states, corrections, report, component, spec)
        if reuse:
            out["frequency_replay"] = replay
        return out
    n = component["molecules_per_cell"]
    adjustment = spec["reference_adjustment_ev_per_molecule"]
    if not np.isfinite(adjustment):
        raise ValueError("nonfinite_molecular_reference")
    che = dict(spec["che"])
    convention = ElectrochemicalReservoirConvention.model_validate(che.pop("convention"))
    electron, proton = electrochemical_reservoir_corrections(
        convention=convention, temperature_k=temperature, **che
    )
    molecular = corrections["reference"] + adjustment
    solution_shift = 0.0
    if "solution" in spec:
        from scipy.constants import Boltzmann, electron_volt

        solution = spec["solution"]
        if (solution["temperature_k"] != temperature or solution["reference_ref"] != spec["reference_ref"]
                or not _positive(solution["activity"]) or not _positive(solution["reference_activity"])):
            raise ValueError("invalid_solution_activity_or_standard_state")
        solution_shift = float(Boltzmann/electron_volt * temperature * (
            np.log(solution["activity"]) - np.log(solution["reference_activity"])))
        molecular += solution_shift
    gas_shift = 0.0
    if "gas_reference" in spec:
        from scipy.constants import Boltzmann, electron_volt

        gas = spec["gas_reference"]
        if (not isinstance(gas, dict)
                or gas.keys() != {"temperature_k", "reference_ref", "pressure_bar", "reference_pressure_bar"}
                or gas["temperature_k"] != temperature or gas["reference_ref"] != spec["reference_ref"]
                or not _positive(gas["pressure_bar"]) or not _positive(gas["reference_pressure_bar"])):
            raise ValueError("invalid_ideal_gas_pressure_or_standard_state")
        gas_shift = float(Boltzmann / electron_volt * temperature * (
            np.log(gas["pressure_bar"]) - np.log(gas["reference_pressure_bar"])))
        molecular += gas_shift
    common = -molecular + electron + proton
    frozen = component["frozen_value"] + (corrections["scan"] - corrections["clean"]) / n + common
    output = {"temperature_k": temperature, "che": spec["che"], "reference_ref": spec["reference_ref"],
              "reference_adjustment_ev_per_molecule": adjustment, "states": states,
              "electron_shift_ev_per_molecule": electron, "proton_shift_ev_per_molecule": proton,
              "frozen_ev_per_molecule": frozen, "molecules_per_cell": n,
              "adsorbates_per_angstrom2": component["adsorbates_per_angstrom2"],
              "scope": "fixed_geometry_harmonic_plus_declared_standard_state_and_reservoir_shifts",
              "frequency_binding": "observed_poscar_same_cell_species_order_positions_and_mask"}
    if "relaxed_clean" in corrections:
        cost = component["deformation_ev"] + corrections["clean"] - corrections["relaxed_clean"]
        relaxed = component["relaxed_value"] + (corrections["scan"] - corrections["relaxed_clean"]) / n + common
        output.update(relaxed_ev_per_molecule=relaxed, deformation_free_energy_ev=cost,
                      closure_error_ev=(relaxed - frozen) * n - cost)
    output["clean_reference"] = report["clean_reference"]
    output["selected_ev_per_molecule"] = output[report["clean_reference"] + "_ev_per_molecule"]
    output["solution_shift_ev_per_molecule"] = -solution_shift
    if "gas_reference" in spec:
        output["gas_pressure_shift_ev_per_molecule"] = -gas_shift
    if "reservoirs" in report:
        thermal_shift = output["selected_ev_per_molecule"] - component[report["clean_reference"] + "_value"]
        output["reservoir_range_ev_per_molecule"] = [value + thermal_shift for value in component["reservoir_range"]]
    output["reaction_per_cell"] = {
        "molecules": n, "electrons_consumed": n * che["electrons_consumed"],
        "protons_consumed": n * che["protons_consumed"],
        "reservoir_shift_ev": n * (electron + proton),
        "delta_g_ev": n * output["selected_ev_per_molecule"],
        "constant_potential_verified": False,
    }
    from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint

    points = {p["role"]: p for p in result["points"] if p["value"] == report["recommended_value"]}
    covered = points["scan"]
    clean_role = "clean" if report["clean_reference"] == "frozen" else "relaxed_clean"
    fingerprint = parse_neb_structure_fingerprint(
        (root / covered["key"] / "POSCAR").read_text(), source_file="POSCAR"
    )
    if fingerprint is None:
        raise ValueError("endpoint_structure_missing")
    output["path_endpoint"] = {
        "structure_representation_sha256": fingerprint.structure_representation_sha256,
        "frequency_sha256": states["scan"]["outcar_sha256"],
        "frequency_poscar_sha256": states["scan"]["frequency_poscar_sha256"],
        "energy_ev": covered["energy_ev"],
        "energy_convention": "sigma_to_zero",
        "neb_reference": {"energy_convention": "toten", "energy_ev": covered["electronic_free_energy_ev"]},
        "adsorption_free_energy_ev_per_cell": output["selected_ev_per_molecule"] * n,
        "conditions": {key: output[key] for key in (
            "temperature_k", "che", "reference_ref", "reference_adjustment_ev_per_molecule",
            "molecules_per_cell", "adsorbates_per_angstrom2",
        )},
        "fixed_settings": covered["fixed_settings"], "clean_reference": clean_role,
        "reference_states": {
            role: {"poscar_sha256": points[role]["artifact_sha256"]["POSCAR"],
                   "energy_ev": points[role]["energy_ev"], "correction_ev": corrections[role]}
            for role in (clean_role, "reference")
        },
    }
    if "solution" in spec:
        output["path_endpoint"]["conditions"]["solution"] = spec["solution"]
    if "gas_reference" in spec:
        output["path_endpoint"]["conditions"]["gas_reference"] = spec["gas_reference"]
    if "reservoirs" in report:
        output["path_endpoint"]["conditions"]["extra_species_reservoirs"] = report["reservoirs"]
    if reuse:
        output["frequency_replay"] = replay
    return output


def _surface_thermal_result(states, corrections, report, component, spec):
    adjustment = spec["reference_adjustment_ev_per_bulk_cell"]
    if not np.isfinite(adjustment):
        raise ValueError("nonfinite_bulk_reference")
    temperature = spec["temperature_k"]
    area = component["denominator"]
    selected = report["clean_reference"]
    reservoirs = report.get("reservoirs")

    def evaluate(t, terms, potentials):
        bulk = component["reference_coefficient"] * (terms["reference"] + adjustment)
        reservoir_shift = 0.0
        if reservoirs:
            baseline = reservoirs["chemical_potentials_ev"]
            bounds = reservoirs["bounds_ev"]
            if (not isinstance(potentials, dict) or potentials.keys() != baseline.keys()
                    or any(not bounds[s][0] <= potentials[s] <= bounds[s][1] for s in baseline)):
                raise ValueError("surface_temperature_chemical_potential_outside_declared_bounds")
            if t == temperature and potentials != baseline:
                raise ValueError("surface_primary_temperature_chemical_potential_mismatch")
            reservoir_shift = sum(n * (potentials[s] - baseline[s]) for s, n in component["excess_atoms"].items())
        row = {"temperature_k": t, "frozen_ev_per_angstrom2": component["frozen_value"]
               + (terms["scan"] - bulk - reservoir_shift) / area}
        if "relaxed_clean" in terms:
            row["relaxed_ev_per_angstrom2"] = component["relaxed_value"] + (
                terms["relaxed_clean"] - bulk - reservoir_shift) / area
            row["deformation_free_energy_ev"] = component["deformation_ev"] + terms["scan"] - terms["relaxed_clean"]
        row["selected_ev_per_angstrom2"] = row[selected + "_ev_per_angstrom2"]
        # A CHE phase uses a whole-slab excess energy, not the normalized
        # mean or an inferred single-face value. The user supplies the
        # voltage/pH baseline, source and stoichiometry after review.
        row["phase_fields"] = {
            "temperature_k": t, "exposed_area_angstrom2": area,
            "reference_surface_free_energy_ev": row["selected_ev_per_angstrom2"] * area,
        }
        if reservoirs:
            thermal_shift = row["selected_ev_per_angstrom2"] - component[selected + "_value"] + reservoir_shift / area
            row["reservoir_range_ev_per_angstrom2"] = [value + thermal_shift for value in component["reservoir_range"]]
            row["chemical_potentials_ev"] = potentials
        return row

    primary = reservoirs["chemical_potentials_ev"] if reservoirs else None
    result = {**evaluate(temperature, corrections, primary), "states": states, "reference_ref": spec["reference_ref"],
              "reference_adjustment_ev_per_bulk_cell": adjustment, "exposed_area_angstrom2": area,
              "surface_faces": report["surface_faces"], "clean_reference": selected,
              "scope": "fixed_geometry_harmonic_surface_mean",
              "face_resolution": "mean_only" if report["surface_faces"] == "asymmetric_average" else "equivalent_face"}
    if reservoirs:
        result["reservoirs"] = reservoirs
    grid = spec.get("temperatures_k")
    potentials = spec.get("reservoir_chemical_potentials_ev")
    if (reservoirs and grid is not None and (not isinstance(potentials, list) or len(potentials) != len(grid))) or (
        potentials is not None and (reservoirs is None or grid is None)
    ):
        raise ValueError("one_reservoir_composition_per_surface_temperature_required")
    if grid is not None:
        result["temperature_rows"] = [
            evaluate(t, {role: state["temperature_rows"][i]["frequency_correction_ev"] for role, state in states.items()},
                     potentials[i] if reservoirs else None)
            for i, t in enumerate(grid)
        ]
    return result


def build_specialized_series(kind: str, request: dict[str, Any], parameters: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive a bounded, ordered series. Inputs cannot supply their own task graph."""
    if parameters.get("policy") != SPECIALIZED_POLICY:
        raise ValueError("specialized_policy_must_be_explicit_static-specialized-series.v1")
    if kind == "convergence":
        return _convergence_series(request, parameters)
    allowed = {
        "phonon": {"policy", "mesh", "temperatures_k", "cutoff_frequency_cm1", "pretend_real",
                   "force_constant_calculator", "imaginary_frequency_tolerance_cm1"},
        "elastic": {"policy"},
        "defect": {"policy", "chemical_potentials_ev", "chemical_potential_set_ref", "reference_structures"},
    }[kind]
    if set(parameters) - allowed:
        raise ValueError("specialized_analysis_parameters_unsupported_or_supplied_results")
    models: dict[str, Any] = {"phonon": PhononDisplacementRequest, "elastic": ElasticStrainRequest,
              "defect": DefectModelingRequest}
    model = models[kind].model_validate(request)
    source = model.source_structure
    if source.pbc != (True, True, True) or not source.species:
        raise ValueError("specialized_series_requires_nonempty_periodic_source")
    if kind == "phonon":
        candidates = build_phonon_displacements(model)
    elif kind == "elastic":
        # In the legacy lattice convention F - I only coincides with a
        # Cartesian strain for an aligned cubic basis in the general case.
        cell = np.asarray(source.lattice_angstrom)
        if model.deformation_convention == "lattice_left" and (
            not np.allclose(cell, np.eye(3) * cell[0, 0], atol=1e-8, rtol=0) or cell[0, 0] <= 0
        ):
            raise ValueError("elastic_series_v1_requires_axis_aligned_cubic_source_cell")
        if len(model.strain_matrices) > 31:
            raise ValueError("specialized_series_v1_maximum_32_calculations")
        if len(model.strain_matrices) < 6:
            raise ValueError("elastic_series_requires_six_independent_strain_directions")
        strains = []
        for deformation in model.strain_matrices:
            array = np.asarray(deformation)
            strain = array - np.eye(3)
            if not np.allclose(array, array.T, atol=1e-10, rtol=0) or np.max(np.abs(strain)) > 0.02 + 1e-14:
                raise ValueError("elastic_series_v1_requires_symmetric_small_deformations_le_0.02")
            strains.append([strain[0, 0], strain[1, 1], strain[2, 2],
                            strain[1, 2], strain[0, 2], strain[0, 1]])
        if np.linalg.matrix_rank(strains) < 6:
            raise ValueError("elastic_series_requires_six_independent_strain_directions")
        candidates = build_elastic_strain_candidates(model)
    else:
        if model.charge_states != (0,):
            raise ValueError("defect_series_v1_supports_neutral_defects_only")
        for name in ("chemical_potentials_ev", "chemical_potential_set_ref", "reference_structures"):
            if not parameters.get(name):
                raise ValueError("defect_series_requires_explicit_" + name)
        candidates = enumerate_defect_candidates(model)
    if not candidates:
        raise ValueError("specialized_series_has_no_candidates")
    series = []
    if kind in {"elastic", "defect"}:
        series.append(_entry("host", source, {"role": "host"}))
    for index, candidate in enumerate(candidates):
        snapshot = candidate.structure
        if not snapshot.species:
            raise ValueError("specialized_series_empty_defect_structure")
        metadata: dict[str, Any] = {"role": "candidate", "index": index,
                    "candidate_id": candidate.candidate_id, "candidate": candidate.model_dump(mode="json")}
        if kind == "defect":
            site = candidate.metadata.get("site_index")
            if not isinstance(site, int) or not 0 <= site < len(source.species):
                raise ValueError("defect_series_requires_explicit_valid_source_site_index")
            species = list(source.species)
            positions = list(source.fractional_coordinates)
            if species[site] != model.target_species:
                raise ValueError("defect_target_source_site_species_mismatch")
            if model.defect_kind == "vacancy":
                del species[site]
                del positions[site]
            else:
                species[site] = model.substitute_species
            if (list(snapshot.species) != species
                or not np.allclose(snapshot.lattice_angstrom, source.lattice_angstrom, atol=1e-8)
                or not np.allclose(snapshot.fractional_coordinates, positions, atol=1e-8)):
                raise ValueError("defect_generated_geometry_source_site_or_order_mismatch")
            delta = Counter(snapshot.species)
            delta.subtract(Counter(source.species))
            metadata["atom_count_deltas"] = {s: n for s, n in delta.items() if n}
            if set(metadata["atom_count_deltas"]) != set(parameters["chemical_potentials_ev"]):
                raise ValueError("defect_chemical_potential_species_mismatch")
        series.append(_entry(f"candidate-{index:03d}", snapshot, metadata))
    if kind == "defect":
        references = parameters["reference_structures"]
        if set(references) != set(parameters["chemical_potentials_ev"]):
            raise ValueError("defect_reference_species_mismatch")
        for index, (species, raw) in enumerate(sorted(references.items())):
            reference = LocalStructureSnapshot.model_validate(raw)
            if not reference.species or set(reference.species) != {species}:
                raise ValueError("defect_reference_v1_requires_matching_elemental_structure")
            if not np.isfinite(parameters["chemical_potentials_ev"][species]):
                raise ValueError("defect_chemical_potential_must_be_finite")
            series.append(_entry(f"reference-{index:03d}", reference,
                                 {"role": "reference", "species": species}))
    if len(series) > 32:
        raise ValueError("specialized_series_v1_maximum_32_calculations")
    return series


def _entry(key: Any, snapshot: Any, metadata: Any) -> Any:
    from ase.io.vasp import write_vasp

    output = StringIO()
    atoms = snapshot_to_ase(snapshot)
    if "selective_dynamics_flags" in metadata:
        from ase.constraints import FixScaled

        # LocalStructureSnapshot binds whole fixed atoms. Additional axis
        # masks are meaningful only on scans with unchanged atom order.
        flags = np.asarray(metadata["selective_dynamics_flags"], dtype=object)
        if (flags.shape != (len(atoms), 3) or any(type(v) is not bool for v in flags.flat)
                or set(np.flatnonzero(~flags.astype(bool).any(axis=1)))
                != {i for group in snapshot.constraints for i in group}):
            raise ValueError("invalid_selective_dynamics_flags")
        # ASE accepts a site index and a fixed-axis mask. VASP uses True for mobile.
        scaled_constraint: Callable[[int, tuple[bool, bool, bool]], FixScaled] = FixScaled
        partial = [
            scaled_constraint(i, (not a, not b, not c))
            for i, (a, b, c) in enumerate(flags)
            if (a or b or c) and not (a and b and c)
        ]
        atoms.set_constraint([*atoms.constraints, *partial])
    # Keep the exact generated atom order, including repeated element blocks.
    write_vasp(output, atoms, direct=True, sort=False)
    return {"key": key, "structure": snapshot.model_dump(mode="json"),
            "poscar": output.getvalue(), "metadata": metadata}


def _static_xml_name(root: Path) -> str:
    plain, archive = root / "vasprun.xml", root / "vasprun.xml.gz"
    if plain.exists() and archive.exists():
        raise ValueError("ambiguous_static_xml_plain_and_gzip")
    return archive.name if archive.exists() else plain.name


def _check_final_calculation_xml(path: Path, observe_read=None) -> str:
    import gzip
    import hashlib

    digest = hashlib.sha256()

    class HashingReader:
        def read(self, size=-1):
            data = stream.read(size)
            digest.update(data)
            if observe_read is not None:
                observe_read(len(data))
            return data

    with path.open("rb") as stream:
        reader = HashingReader()
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=reader) as archive:
                _check_final_xml_records(archive)
        else:
            _check_final_xml_records(reader)
    return digest.hexdigest()


def _check_final_xml_records(stream) -> None:
    """Check XML framing and final-step record cardinality without retaining a tree."""
    stack: list[ElementTree.Element] = []
    calculation: dict[str, list[str | None]] | None = None
    last: dict[str, list[str | None]] | None = None
    for event, element in ElementTree.iterparse(stream, events=("start", "end")):
        if event == "start":
            stack.append(element)
            if len(stack) == 2 and element.tag == "calculation" and stack[0].tag == "modeling":
                calculation = {key: [] for key in ("forces", "stress", "energy", "structure", "e_0_energy")}
            continue
        if calculation is not None:
            if len(stack) == 2:
                last, calculation = calculation, None
            elif len(stack) == 3:
                if element.tag in {"energy", "structure"}:
                    calculation[element.tag].append(None)
                if element.tag == "varray" and (name := element.get("name")) in {"forces", "stress"}:
                    calculation[name].append(element.get("unit"))
            elif (len(stack) == 4 and stack[-2].tag == "energy"
                  and element.tag == "i" and element.get("name") == "e_0_energy"):
                calculation["e_0_energy"].append(element.get("unit"))
        stack.pop()
        if stack:
            stack[-1].remove(element)
        element.clear()
    if last is None:
        raise ValueError("specialized_final_calculation_missing")
    for name, unit in (("forces", "eV/angstrom"), ("stress", "kbar")):
        if last[name] not in ([None], [unit]):
            raise ValueError("specialized_final_" + name + "_array_or_unit_invalid")
    if last["energy"] != [None] or last["structure"] != [None]:
        raise ValueError("specialized_final_energy_or_structure_ambiguous")
    if last["e_0_energy"] not in ([None], ["eV"]):
        raise ValueError("specialized_final_energy_value_or_unit_invalid")


def _scan_setting(tag: str, value: Any) -> Any:
    if tag == "PREC" and isinstance(value, str):
        return canonical_precision(value).capitalize()
    if tag == "MAGMOM" and value is not None:
        import hashlib

        # pymatgen can expose per-site Magmom objects or a flat XML vector.
        # Preserve direction and order without returning an array per mesh.
        moments = np.asarray([getattr(item, "moment", item) for item in value], dtype="<f8").ravel()
        if not moments.size or not np.isfinite(moments).all():
            raise ValueError("convergence_invalid_magnetic_seed")
        moments[moments == 0] = 0.0
        return {"components": int(moments.size), "sha256": hashlib.sha256(moments.tobytes()).hexdigest()}
    return value


def collect_static_responses(
    root: Path, entries: list[dict[str, Any]], label: str, cache: Any, workers: int,
) -> list[tuple[str, dict[str, Any], bool]]:
    """Replay only planned directories, retaining ordered failures for incomplete series."""
    from concurrent.futures import ThreadPoolExecutor

    def evaluate(entry: dict[str, Any]) -> tuple[str, dict[str, Any], bool]:
        key = entry["key"]
        entry["metadata"][label + "_series"] = True
        try:
            directory = root / key
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError(label + "_directory_missing_or_invalid")
            xml = _static_xml_name(directory)
            names = ("POSCAR", "INCAR", "KPOINTS", "POTCAR", "CONTCAR", "OUTCAR", xml)
            stamps = {}
            devices = {}
            for name in names:
                path = directory / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError(label + "_artifact_missing_or_invalid:" + name)
                s = path.stat()
                stamps[name] = (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                devices[name] = s.st_dev
            row, hit = replay_observation(directory, [str(directory), entry, stamps, devices], cache, stamps,
                                           lambda: read_specialized_observation(str(directory), entry))
            return key, row, hit
        except (OSError, ValueError, TypeError, KeyError, ElementTree.ParseError) as exc:
            return key, {"blocker": str(exc) or type(exc).__name__}, False

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            observed = list(pool.map(evaluate, entries))
    else:
        observed = list(map(evaluate, entries))
    return observed


class _ScanConflict(ValueError):
    """Expose unpaired raw observations, not values eligible for a scan or cache."""

    def __init__(self, reason: str, diagnostic: dict[str, Any]):
        super().__init__(reason)
        self.diagnostic = diagnostic


def _scan_review(grid, log, run, fixed, outcar, xml_sha256, energy):
    from chem_compute_vasp.calculation_analysis import check_executed_method

    # The collected KPOINTS and XML generation have already been checked
    # against each other. NKPTS counts listed points, not the mesh product.
    sampling = grid.compare({"mesh": list(run.kpoints.kpts[0]), "shift": list(run.kpoints.kpts_shift),
                             "centering": run.kpoints.style.name}, "KPOINTS")
    listed = len(run.actual_kpoints) if run.actual_kpoints else None
    sampling["xml_kpoint_count"] = listed
    if listed and grid.nkpts is not None and listed != grid.nkpts:
        sampling.update(status="mismatch", listed_count_conflict=True)
    # Compare numeric settings already read back from XML, including ENCUT
    # reported as ENMAX. Don't equate missing output with a successful check.
    settings = {k: str(fixed[k]) for k in ("ENCUT", "EDIFF", "ISMEAR", "SIGMA", "ISPIN", "ISYM", "NELECT")
                if fixed.get(k) is not None}
    settings.update(NSW="0", IBRION="-1")
    check = check_executed_method(settings, log, outcar["ionic_settings"])
    conflicts = [dict(item, reference="vasprun.xml") for item in check["conflicts"] if item["tag"] in settings]
    review = {"kpoints": sampling, "checked_against_xml": check["checked"],
              "unverified": check["unverified"], "precision_limited": check["precision_limited"],
              "method_conflicts": conflicts}
    if sampling["status"] == "mismatch" or conflicts:
        raise _ScanConflict(
            "convergence_outcar_kpoints_mismatch" if sampling["status"] == "mismatch"
            else "convergence_outcar_setting_mismatch:" + conflicts[0]["tag"],
            {"scan_review": review, "xml_e_0_energy_ev": energy, "outcar_sigma0_ev": outcar["energy_sigma0_ev"],
             "xml_sha256": xml_sha256, "outcar_sha256": outcar["source_sha256"]},
        )
    return review


def read_specialized_observation(directory: str, entry: dict[str, Any], *, observe_xml_read: Any = None) -> dict[str, Any]:
    """Read complete final-step data, never borrow a prior step's missing array.

    VASP XML forces are eV/Angstrom; XML stress is compressive kbar. The existing
    elastic analyzer consumes tensile GPa, hence the explicit -0.1 conversion.
    All v1 calculations are static and must retain their prescribed geometry.
    """
    from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar
    from pymatgen.io.vasp.outputs import Vasprun

    from chem_compute_vasp.force_metrics import max_mobile_force
    from chem_compute_vasp.structure_review_vasp_input import validate_vasp_selective_flags

    root = Path(directory)
    expected = LocalStructureSnapshot.model_validate(entry["structure"])
    from chem_compute_vasp.execution_settings import OutcarSettings
    from chem_compute_vasp.periodic_sampling import OutcarGrid
    from chem_compute_vasp.text_output import stream_outcar_summary

    scan = entry["metadata"].get("axis") in {"encut", "kpoints", "encut_kpoints"}
    outcar_grid, log = OutcarGrid(), OutcarSettings()
    outcar = stream_outcar_summary(root / "OUTCAR", grid_observer=outcar_grid if scan else None,
                                   observe=log.consume if scan else None)
    if (not outcar["completed"] or outcar["run_header_count"] != 1
            or outcar["truncated"] or not outcar["source_unchanged"] or outcar["error_markers"]):
        raise ValueError("specialized_outcar_incomplete_or_multiple_runs")
    if outcar["nelm_reached"] or (outcar["electronic_cycles"]["cycles"]
                                and not outcar["electronic_cycles"]["all_cycles_converged"]):
        raise ValueError("specialized_outcar_electronic_unconverged")
    xml_path = root / _static_xml_name(root)
    xml_sha256 = _check_final_calculation_xml(xml_path, observe_xml_read)

    def read_poscar(name: str) -> Poscar:
        raw = (root / name).read_bytes()
        validate_vasp_selective_flags(raw.splitlines())
        return Poscar.from_str(raw.decode("utf-8"))

    poscar = read_poscar("POSCAR")
    run = Vasprun(xml_path, parse_dos=False, parse_eigen=False,
                  parse_projected_eigen=False, parse_potcar_file=False,
                  exception_on_bad_xml=True)
    if not run.ionic_steps or not run.ionic_steps[-1].get("electronic_steps") or not run.converged_electronic:
        raise ValueError("specialized_final_electronic_step_missing_or_unconverged")
    if int(run.parameters.get("NSW", -1)) != 0 or int(run.parameters.get("IBRION", 0)) != -1:
        raise ValueError("specialized_v1_requires_static_NSW0_IBRIONminus1")
    last = run.ionic_steps[-1]
    metadata = entry["metadata"]
    elastic_series = metadata.get("elastic_stress_series", False)
    static_response = metadata.get("phonon_force_series", False) or elastic_series
    axis = metadata.get("axis")
    value = metadata.get("value")
    cutoff = value["encut"] if axis == "encut_kpoints" else value if axis == "encut" else None
    # In VASP 6 the effective plane-wave cutoff can be named ENMAX in
    # <parameters>. The <incar> echo alone cannot verify an executed scan.
    executed = dict(run.parameters)
    if "axis" in metadata or static_response:
        effective = executed.get("ENCUT", executed.get("ENMAX"))
        if effective is not None or cutoff is not None:
            if not _positive(effective) or any(
                other is not None and other != effective
                for other in (executed.get("ENMAX"), run.incar.get("ENCUT"), cutoff)
            ):
                raise ValueError("convergence_actual_encut_mismatch")
            executed["ENCUT"] = effective
    if ("axis" in metadata or static_response) and not getattr(run, "kpoints", None):
        raise ValueError("convergence_actual_mesh_missing")
    expected_mesh = metadata.get("reference_kpoints", metadata.get("value") if metadata.get("axis") == "kpoints" else None)
    if axis == "encut_kpoints":
        expected_mesh = value["kpoints"]
    if expected_mesh and list(run.kpoints.kpts[0]) != expected_mesh:
        raise ValueError("convergence_actual_mesh_mismatch")
    fixed = {}
    if "axis" in metadata or static_response:
        written = Incar.from_file(root / "INCAR")
        tags: tuple[str, ...] = _METHOD_TAGS
        if elastic_series:
            if executed.get("ISIF", run.incar.get("ISIF", 2)) in (0, 1):
                raise ValueError("elastic_requires_full_stress_tensor")
            tags = (*tags, "ISIF", "PSTRESS")
        if elastic_series or (axis in ("encut", "kpoints", "encut_kpoints") and "reference_coefficient" not in metadata):
            tags = (*tags, "ISYM", "NELECT", "MAGMOM")
        for tag in ("NSW", "IBRION", *tags):
            actual = _scan_setting(tag, executed.get(tag, run.incar.get(tag)))
            if tag in written and _scan_setting(tag, written[tag]) != actual:
                raise ValueError("convergence_collected_incar_mismatch:" + tag)
            if tag in tags:
                fixed[tag] = actual
        planned_mesh = Kpoints.from_file(root / "KPOINTS")
        if (planned_mesh.style.name not in {"Gamma", "Monkhorst"}
                or planned_mesh.style != run.kpoints.style
                or not np.array_equal(planned_mesh.kpts, run.kpoints.kpts)
                or not np.allclose(planned_mesh.kpts_shift, run.kpoints.kpts_shift, rtol=0, atol=1e-10)):
            raise ValueError("convergence_collected_kpoints_mismatch")
        if axis in ("kpoints", "encut", "encut_kpoints") and not all(expected.pbc):
            for grid in (planned_mesh, run.kpoints):
                if issues := grid_problems(expected.pbc, grid.kpts[0], grid.kpts_shift):
                    raise ValueError(issues[0])
    contcar = read_poscar("CONTCAR")

    def constraint_mask(structure_file: Poscar) -> NDArray[np.bool_]:
        if structure_file.selective_dynamics is None:
            return np.ones((len(structure_file.structure), 3), dtype=bool)
        return np.asarray(structure_file.selective_dynamics, dtype=bool)

    mask = constraint_mask(Poscar.from_str(entry["poscar"]))
    if any(not np.array_equal(mask, constraint_mask(structure_file)) for structure_file in (poscar, contcar)):
        raise ValueError("specialized_output_constraint_mismatch")
    for structure in (poscar.structure, contcar.structure, run.initial_structure, last.get("structure"), run.final_structure):
        if structure is None or [str(site.specie) for site in structure] != list(expected.species):
            raise ValueError("specialized_output_atom_order_mismatch")
        if not np.allclose(structure.lattice.matrix, expected.lattice_angstrom, atol=2e-6, rtol=0):
            raise ValueError("specialized_output_cell_mismatch")
        delta = structure.frac_coords - np.asarray(expected.fractional_coordinates)
        if not np.allclose((delta - np.rint(delta)) @ structure.lattice.matrix, 0, atol=2e-6):
            raise ValueError("specialized_output_prescribed_geometry_mismatch")
    forces = np.asarray(last.get("forces"), dtype=float)
    stress = np.asarray(last.get("stress"), dtype=float)
    energy = float(run.final_energy)
    if forces.shape != (len(expected.species), 3) or not np.isfinite(forces).all():
        raise ValueError("specialized_final_forces_missing_or_invalid")
    if stress.shape != (3, 3) or not np.isfinite(stress).all():
        raise ValueError("specialized_final_stress_missing_or_invalid")
    if not np.allclose(stress, stress.T, rtol=0, atol=1e-5):
        raise ValueError("specialized_final_stress_tensor_not_symmetric")
    if not np.isfinite(energy):
        raise ValueError("specialized_final_sigma0_energy_missing_or_invalid")
    sigma0 = outcar["energy_sigma0_ev"]
    if sigma0 is not None and not np.isclose(sigma0, energy, rtol=0, atol=1e-6):
        raise ValueError("specialized_outcar_xml_sigma0_mismatch")
    electronic_free_energy = last.get("e_fr_energy")
    toten = outcar["total_energy_ev"]
    if toten is not None and (
        electronic_free_energy is None or not np.isclose(toten, electronic_free_energy, rtol=0, atol=1e-6)
    ):
        raise ValueError("specialized_outcar_xml_toten_mismatch")
    evidence = {}
    if scan:
        evidence["scan_review"] = _scan_review(outcar_grid, log, run, fixed, outcar, xml_sha256, energy)
    if metadata["role"] == "relaxed_clean":
        if not mask.any():
            raise ValueError("clean_reference_no_active_atoms")
        maximum = max_mobile_force(forces, mask, expected.lattice_angstrom)
        if maximum >= metadata["force_threshold"]:
            raise ValueError("relaxed_clean_residual_force_too_large")
        evidence["active_max_force_ev_per_ang"] = maximum
    if "axis" in metadata or static_response:
        evidence["executed_scan_settings"] = {"ENCUT": fixed["ENCUT"], "mesh": list(run.kpoints.kpts[0])}
        fixed["potcar"] = list(run.potcar_symbols or [])
        if axis in {"encut", "encut_kpoints"} and "reference_coefficient" not in metadata:
            fixed.pop("ENCUT")
        if run.kpoints is not None:
            fixed["scheme"] = str(run.kpoints.style)
            fixed["shift"] = list(run.kpoints.kpts_shift)
            mesh = np.asarray(run.kpoints.kpts[0])
            if mesh.shape != (3,) or not np.isfinite(mesh).all() or np.any(mesh <= 0):
                raise ValueError("convergence_invalid_mesh_readback")
            reciprocal = run.final_structure.lattice.reciprocal_lattice.matrix
            evidence["reciprocal_mesh_spacing_inv_angstrom"] = (np.linalg.norm(reciprocal, axis=1) / mesh).tolist()
            if axis not in {"kpoints", "encut_kpoints"} or "reference_coefficient" in metadata:
                fixed["mesh"] = list(run.kpoints.kpts[0])
        if (axis == "volume" or static_response) and (
            not _positive(fixed["ENCUT"]) or not fixed["potcar"] or not fixed.get("mesh")
        ):
            raise ValueError(("elastic" if elastic_series else "phonon" if static_response else "eos")
                             + "_requires_effective_cutoff_potential_and_k_mesh_evidence")
        if static_response:
            import hashlib

            with (root / "POTCAR").open("rb") as stream:
                fixed["potcar_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        evidence["fixed_settings"] = fixed
    return {**evidence, "key": entry["key"], "structure_sha256": expected.content_sha256,
            "metadata": entry["metadata"], "final_step_index": len(run.ionic_steps) - 1,
            "forces": forces.tolist(), "force_unit": "eV/angstrom",
            "stress": (-0.1 * stress).tolist(), "stress_unit": "GPa",
            "stress_conversion": "vasp_compressive_kbar_to_tensile_GPa:-0.1.v1",
            "energy_ev": energy, "energy_kind": "e_0_energy", "energy_unit": "eV",
            "outcar_sha256": outcar["source_sha256"], "xml_sha256": xml_sha256,
            "electronic_free_energy_ev": electronic_free_energy}


def specialized_analysis_calls(kind: str, request: dict[str, Any], parameters: dict[str, Any],
                               observations: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Construct existing public analysis inputs in generated candidate order."""
    source = request["source_structure"]
    base = {"request_id": request["request_id"] + ".analysis", "source_structure": source}
    candidates = [item for item in observations if item["metadata"]["role"] == "candidate"]
    if kind == "phonon":
        options = {k: v for k, v in parameters.items() if k != "policy"}
        if set(options) & {"forces", "source_structure", "supercell_matrix", "request_id"}:
            raise ValueError("specialized_analysis_cannot_override_collected_data")
        return [("vasp_modeling_phonon_analyze", {
            **base, **options, "supercell_matrix": request["supercell_matrix"],
            "displacement_distance_angstrom": request.get("displacement_distance_angstrom", 0.01),
            "forces": [item["forces"] for item in candidates],
        })]
    if kind == "elastic":
        gradients = request["strain_matrices"]
        if isinstance(gradients, dict):
            gradients = ElasticStrainRequest.model_validate(request).strain_matrices
        if (
            not observations or observations[0]["metadata"]["role"] != "host"
            or len(candidates) != len(gradients)
            or len(observations) != len(candidates) + 1
            or any(item["metadata"].get("index") != i for i, item in enumerate(candidates))
        ):
            raise ValueError("elastic_observations_must_match_generated_series_order")
        host = observations[0]
        return [("vasp_modeling_elastic_analyze", {
            **base, "strain_matrices": [(np.asarray(d) - np.eye(3)).tolist()
                                        for d in gradients],
            "stress_tensors": [(np.asarray(item["stress"]) - np.asarray(host["stress"])).tolist()
                               for item in candidates], "stress_unit": "GPa",
        })]
    host = observations[0]
    references = [item for item in observations if item["metadata"]["role"] == "reference"]
    refs = [f"calculated-reference:{item['key']}:{item['structure_sha256']}:"
            f"{item['artifact_hashes']['vasprun.xml']}" for item in references]
    return [("vasp_modeling_defect_formation_energy", {
        "request_id": base["request_id"] + "." + item["key"],
        "defect_candidate_ref": item["metadata"]["candidate_id"],
        "defect_total_energy_ev": item["energy_ev"], "pristine_total_energy_ev": host["energy_ev"],
        "atom_count_deltas": item["metadata"]["atom_count_deltas"],
        "chemical_potentials_ev": parameters["chemical_potentials_ev"],
        "chemical_potential_set_ref": parameters["chemical_potential_set_ref"],
        "reference_state_refs": refs, "charge_state": 0,
        "correction_terms_ev": [], "correction_evidence_refs": [],
    }) for item in candidates]


def inspect_elastic_series(
    root: Path, request: dict[str, Any], *, preflight: bool, cache: Any, workers: int,
    point_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Replay the host and prescribed cells; fit clamped-ion stress changes only."""
    from chem_compute_vasp.modeling.elastic import (
        ElasticAnalysisRequest,
        analyze_elastic_stress_strain,
    )
    from chem_compute_vasp.modeling.elastic_export import elastic_tables

    parameters = {"policy": SPECIALIZED_POLICY}
    entries = build_specialized_series("elastic", request, parameters)
    if point_keys is not None:
        if not preflight:
            raise ValueError("elastic_point_keys_only_for_preflight")
        selected = set(point_keys)
        if not selected or len(selected) != len(point_keys) or selected - {e["key"] for e in entries}:
            raise ValueError("elastic_point_keys_unknown_or_duplicate")
        entries = [entry for entry in entries if entry["key"] in selected]
    points: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "task_family": "elastic_eos", "workdir": str(root), "status": "ok", "blockers": [],
        "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False,
        "response": "static_clamped_ion", "stress_convention": "tensile_positive_GPa",
        "points": points, "mode": "preflight" if preflight else "acceptance",
    }
    for entry in entries:
        point: dict[str, Any] = {
            "key": entry["key"], "structure_sha256": entry["structure"]["content_sha256"],
        }
        if candidate := entry["metadata"].get("candidate"):
            point["candidate_id"] = candidate["candidate_id"]
            point["strain_tensor"] = (
                np.asarray(candidate["metadata"]["strain_matrix"]) - np.eye(3)
            ).tolist()
        if preflight:
            point["input_bundle_arguments"] = {
                "poscar_content": entry["poscar"], "incar_overrides": {"NSW": 0, "IBRION": -1, "ISIF": 2},
            }
        points.append(point)
    if preflight:
        return report

    observed = collect_static_responses(root, entries, "elastic_stress", cache, workers)
    ready, retry = [], []
    settings = {}
    for point, (key, row, hit) in zip(points, observed, strict=True):
        if "blocker" in row:
            retry.append(key)
            point.update(status="needs_attention", blocker=row["blocker"])
            continue
        ready.append(row)
        settings[key] = row["fixed_settings"]
        point.update(
            status="collected", reused=hit, stress_gpa=row["stress"],
            stress_conversion=row["stress_conversion"], final_step_index=row["final_step_index"],
            outcar_sha256=row["outcar_sha256"], xml_sha256=row["xml_sha256"],
        )
    report.update(ready_points=list(settings), retry_points=retry,
                  reused_points=[item["key"] for item in points if item.get("reused")])
    if retry:
        report["blockers"].append("elastic_stress_series_incomplete")
    if settings and any(item != next(iter(settings.values())) for item in settings.values()):
        report["blockers"].append("elastic_stress_series_method_mismatch")
    if report["blockers"]:
        return dict(report, status="needs_attention", fixed_settings_by_point=settings)

    [(_, args)] = specialized_analysis_calls("elastic", request, parameters, ready)
    for point, delta in zip(points[1:], args["stress_tensors"], strict=True):
        point["stress_change_gpa"] = delta

    def fit(payload: dict[str, Any]) -> dict[str, Any]:
        result = analyze_elastic_stress_strain(ElasticAnalysisRequest.model_validate(payload))
        return result.model_dump(mode="json")

    report.update(fixed_settings=settings["host"], analysis=fit(args))
    report.update(elastic_tables(points, report["analysis"]))
    design = request["strain_matrices"]
    if isinstance(design, dict) and len(design["paired_cartesian_amplitudes"]) > 1:
        report["fits_by_amplitude"] = []
        for index, amplitude in enumerate(design["paired_cartesian_amplitudes"]):
            group = slice(index * 12, (index + 1) * 12)
            subset = {name: args[name][group] for name in ("strain_matrices", "stress_tensors")}
            report["fits_by_amplitude"].append({
                "engineering_amplitude": amplitude, "keys": list(settings)[1:][group],
                "analysis": fit({**args, **subset}),
            })
    return report
