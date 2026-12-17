"""Local Phonopy and phono3py workflows over ordered VASP force outputs."""

from __future__ import annotations

import hashlib
import json
import math
import os
from io import BytesIO, StringIO
from pathlib import Path
from xml.etree.ElementTree import ParseError

import numpy as np

from chem_compute_vasp.modeling.phonon_force_series import _force_series_cache
from chem_compute_vasp.modeling.specialized import (
    _entry,
    _static_xml_name,
    read_specialized_observation,
    replay_observation,
)
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot


def _source(root: Path, name: str) -> bytes:
    path = root / name
    if (Path(name).is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(root)
            or not path.is_file()):
        raise ValueError("phonon_source_must_be_local_to_workdir")
    with path.open("rb") as stream:
        data = stream.read(1_048_577)
    if len(data) > 1_048_576:
        raise ValueError("phonon_source_exceeds_1_mib")
    return data


def _plan(root, spec):
    from ase.io.vasp import read_vasp
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    if ("born_file" in spec) != ("born_sha256" in spec):
        raise ValueError("phonon_born_requires_file_and_digest")
    raw = _source(root, spec["unitcell_poscar"])
    atoms = read_vasp(StringIO(raw.decode("utf-8")))
    if atoms.constraints:
        raise ValueError("phonon_requires_unconstrained_unitcell")
    source = hashlib.sha256(raw).hexdigest()
    matrix = np.asarray(spec["supercell_matrix"], dtype=np.int64)
    rta = spec.get("rta")
    separate_fc2 = "harmonic_supercell_matrix" in spec
    if separate_fc2 and not rta:
        raise ValueError("phonon_separate_harmonic_supercell_requires_transport")
    harmonic_matrix = np.asarray(spec.get("harmonic_supercell_matrix", matrix), dtype=np.int64)
    for transform, atom_limit in ((matrix, 32 if rta else 128), (harmonic_matrix, 128)):
        determinant = round(np.linalg.det(transform))
        if determinant <= 0 or not 1 <= determinant * len(atoms) <= atom_limit:
            raise ValueError("phonon_supercell_determinant_or_size_outside_local_budget")
    transport_meshes = [spec["mesh"], *rta.get("comparison_meshes", [])] if rta else []
    if rta and rta.get("comparison_meshes") and not 0 < rta.get("comparison_tolerance_w_m_k", 0) < math.inf:
        raise ValueError("phonon_transport_comparison_requires_positive_tolerance")
    limit = 64 if rta and rta.get("solver") == "lbte" else 216
    if math.prod(spec["mesh"]) > 4096 or any(math.prod(mesh) > limit for mesh in transport_meshes):
        raise ValueError("phonon_mesh_outside_local_budget")
    if len(set(map(tuple, transport_meshes))) != len(transport_meshes):
        raise ValueError("phonon_transport_meshes_must_be_distinct")
    if 3 * len(atoms) * math.prod(spec["mesh"]) > 65536:
        raise ValueError("phonon_mesh_output_exceeds_local_budget")
    masses = spec.get("masses_amu")
    if masses is not None and (len(masses) != len(atoms) or not np.isfinite(masses).all() or min(masses) <= 0):
        raise ValueError("phonon_masses_must_match_ordered_unitcell")
    cell = PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=atoms.cell.array,
                        scaled_positions=atoms.get_scaled_positions(), masses=masses)
    phonon = Phonopy(cell, harmonic_matrix, primitive_matrix=np.eye(3), calculator="vasp")
    engine = phonon
    distance = spec["displacement_angstrom"]
    if rta:
        from phono3py import Phono3py

        engine = Phono3py(cell, matrix, primitive_matrix=np.eye(3), calculator="vasp",
                          phonon_supercell_matrix=harmonic_matrix if separate_fc2 else None,
                          cutoff_frequency=rta["cutoff_frequency_thz"])
        engine.generate_displacements(distance=distance, is_plusminus=True)
        solver = {"name": "phono3py", "version": engine.version}
    if not rta or separate_fc2:
        phonon.generate_displacements(distance=distance, is_plusminus="auto")
    if not rta:
        solver = {"name": "phonopy", "version": phonon.version}
    entries = _displacement_entries(engine.supercells_with_displacements, "disp")
    harmonic_entries = _displacement_entries(phonon.supercells_with_displacements, "harmonic-disp") if separate_fc2 else []
    if spec.get("subtract_residual_forces"):
        entries.append(_image_entry("reference", engine.supercell))
        if separate_fc2:
            harmonic_entries.append(_image_entry("harmonic-reference", phonon.supercell))
    plan = {"unitcell_sha256": source, "supercell_matrix": matrix.tolist(), "displacement_angstrom": distance,
            "solver": solver, "masses_amu": cell.masses.tolist(),
            "points": [_point(entry) for entry in entries]}
    if separate_fc2:
        plan["harmonic_supercell_matrix"] = harmonic_matrix.tolist()
        plan["harmonic_points"] = [_point(entry) for entry in harmonic_entries]
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return phonon, engine, entries, harmonic_entries, {**plan, "plan_sha256": digest}


def _displacement_entries(images, prefix):
    if not images or len(images) > 512 or any(image is None for image in images):
        raise ValueError("phonon_displacement_count_outside_local_budget")
    return [_image_entry(f"{prefix}-{index:04d}", image) for index, image in enumerate(images, 1)]


def _image_entry(key, image):
    snapshot = LocalStructureSnapshot.from_payload(
        structure_id=key, species=image.symbols, lattice_angstrom=image.cell.tolist(),
        fractional_coordinates=image.scaled_positions.tolist(),
    )
    return _entry(key, snapshot, {"role": "candidate", "phonon_force_series": True})


def _point(entry):
    return {"id": entry["key"], "poscar": entry["poscar"],
            "structure_sha256": entry["structure"]["content_sha256"]}


def _force_observations(root, entries, cache):
    ready, retry, reused = [], {}, []
    bytes_reviewed = 0
    for entry in entries:
        key = entry["key"]
        directory = root / key
        try:
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError("displacement_directory_missing_or_invalid")
            names = ("POSCAR", "INCAR", "KPOINTS", "POTCAR", "CONTCAR", "OUTCAR", _static_xml_name(directory))
            stamps, devices = {}, {}
            for name in names:
                path = directory / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError("displacement_artifact_missing:" + name)
                stat = path.stat()
                devices[name] = stat.st_dev
                stamps[name] = _stamp(path)
            result, hit = replay_observation(
                directory, [str(directory), entry, stamps, devices], cache, stamps,
                _read_force_observation(directory, entry),
            )
            if any(_stamp(directory / name) != identity for name, identity in stamps.items()):
                raise ValueError("displacement_artifact_changed_during_read")
        except (OSError, EOFError, ValueError, KeyError, TypeError, ParseError) as exc:
            retry[key] = {"reason": str(exc), "directory": str(directory),
                          "input_bundle_arguments": {"poscar_content": entry["poscar"],
                                                     "incar_overrides": {"NSW": 0, "IBRION": -1}}}
        else:
            ready.append(result)
            if hit:
                reused.append(key)
            else:
                bytes_reviewed += sum(stamp[1] for stamp in stamps.values())
    return ready, retry, {"reused_points": reused, "reviewed_artifact_size_bytes": bytes_reviewed}


def _stamp(path):
    stat = path.lstat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_force_observation(directory, entry):
    return lambda: read_specialized_observation(str(directory), entry)


def _nac(root, spec, phonon, engine):
    from phonopy.exception import BORNFileParseError
    from phonopy.file_IO import parse_BORN_from_strings
    from phonopy.physical_units import get_calculator_physical_units

    if "born_file" not in spec:
        return {"status": "not_requested"}
    raw = _source(root, spec["born_file"])
    digest = hashlib.sha256(raw).hexdigest()
    if digest != spec["born_sha256"]:
        raise ValueError("phonon_born_source_digest_mismatch")
    try:
        params = parse_BORN_from_strings(raw.decode("utf-8"), phonon.primitive)
    except (BORNFileParseError, ValueError) as exc:
        raise ValueError("phonon_born_file_invalid") from exc
    born = np.asarray(params["born"])
    dielectric = np.asarray(params["dielectric"])
    if (not np.isfinite(born).all() or not np.isfinite(dielectric).all()
            or not np.allclose(dielectric, dielectric.T, rtol=0, atol=1e-8)
            or min(np.linalg.eigvalsh(dielectric)) <= 0):
        raise ValueError("phonon_born_or_dielectric_invalid")
    if params.get("factor") is None:
        params["factor"] = get_calculator_physical_units("vasp").nac_factor
    if not 0 < params["factor"] < np.inf:
        raise ValueError("phonon_nac_factor_invalid")
    phonon.nac_params = params
    if engine is not phonon:
        engine.nac_params = params
    return {"status": "applied", "source_sha256": digest,
            "charge_neutrality_max_abs_e": float(np.max(np.abs(born.sum(axis=0)))),
            "primitive_symbols": phonon.primitive.symbols}


def _harmonic(phonon, spec, *, compact=False):
    fc2 = phonon.force_constants
    phonon.run_mesh(spec["mesh"], is_gamma_center=True)
    mesh = phonon.get_mesh_dict()
    frequencies = np.asarray(mesh["frequencies"])
    if not np.isfinite(frequencies).all():
        raise ValueError("phonon_frequencies_nonfinite")
    gamma = phonon.get_frequencies([0, 0, 0])
    tolerance = spec["imaginary_tolerance_thz"]
    imaginary = int(np.count_nonzero(frequencies < -tolerance))
    result = {
        "mesh": spec["mesh"], "imaginary_sampled_modes": imaginary,
        "gamma_three_lowest_abs_thz": sorted(map(abs, gamma))[:3],
        "fc2_shape": list(fc2.shape), "fc2_max_acoustic_sum_residual_ev_per_angstrom2":
            float(np.max(np.abs(fc2.sum(axis=1)))),
    }
    if not compact:
        phonon.run_total_dos(sigma=spec["dos_sigma_thz"], use_tetrahedron_method=False)
        dos = phonon.get_total_dos_dict()
        result.update(weights=mesh["weights"].tolist(), qpoints=mesh["qpoints"].tolist(),
                      frequencies_thz=frequencies.tolist(),
                      dos={"frequency_thz": dos["frequency_points"].tolist(),
                           "states_per_thz_per_primitive_cell": dos["total_dos"].tolist()})
    if path := spec.get("q_path"):
        dispersion = _dispersion(phonon, path, tolerance)
        result["dispersion"] = dispersion
        if dispersion["imaginary_modes"]:
            result["thermal_status"] = "blocked_by_imaginary_modes_on_path"
            return result
    if imaginary:
        result["thermal_status"] = "blocked_by_imaginary_modes"
        return result
    phonon.run_thermal_properties(temperatures=spec["temperatures_k"], cutoff_frequency=tolerance)
    thermal = phonon.get_thermal_properties_dict()
    result.update(thermal_status="review", normalization="per_mole_of_primitive_cells",
                  temperature_k=thermal["temperatures"].tolist(),
                  free_energy_kj_mol=thermal["free_energy"].tolist(),
                  heat_capacity_j_mol_k=thermal["heat_capacity"].tolist(),
                  entropy_j_mol_k=thermal["entropy"].tolist())
    return result


def _dispersion(phonon, path, tolerance):
    paths = [np.linspace(segment["start"], segment["end"], segment["points"]) for segment in path]
    if any(not np.isfinite(points).all() or np.array_equal(points[0], points[-1]) for points in paths):
        raise ValueError("phonon_q_path_requires_distinct_finite_endpoints")
    if sum(len(points) for points in paths) * 3 * len(phonon.primitive) > 32768:
        raise ValueError("phonon_q_path_output_exceeds_local_budget")
    phonon.run_band_structure(paths)
    bands = phonon.get_band_structure_dict()
    output = []
    imaginary = 0
    for index, segment in enumerate(path):
        frequencies = bands["frequencies"][index]
        imaginary += int(np.count_nonzero(frequencies < -tolerance))
        distances = bands["distances"][index]
        output.append({"labels": segment.get("labels"), "qpoints_reduced": paths[index].tolist(),
                       "distance_inv_angstrom": ((distances - distances[0]) * (2 * np.pi)).tolist(),
                       "frequencies_thz": frequencies.tolist()})
    return {"segments": output, "imaginary_modes": imaginary,
            "nac_direction_convention": "phonopy_segment_direction_at_gamma"}


def _matched_supercells(first, second):
    return (first.symbols == second.symbols
            and np.allclose(first.cell, second.cell, rtol=0, atol=1e-9)
            and np.allclose(first.scaled_positions, second.scaled_positions, rtol=0, atol=1e-9)
            and np.array_equal(first.masses, second.masses))


def _prepare_forces(rows, subtract):
    if any(row["fixed_settings"] != rows[0]["fixed_settings"] for row in rows[1:]):
        raise ValueError("phonon_displacement_effective_method_mismatch")
    if any(row["force_unit"] != "eV/angstrom" for row in rows):
        raise ValueError("phonon_requires_vasp_ev_per_angstrom")
    forces = np.asarray([row["forces"] for row in rows])
    if not np.isfinite(forces).all():
        raise ValueError("phonon_forces_nonfinite")
    residual = None
    if subtract:
        reference = forces[-1]
        residual = {"source": rows[-1]["key"], "max_atom_force_ev_per_angstrom":
                    float(np.linalg.norm(reference, axis=1).max())}
        forces = forces[:-1] - reference
    return forces, residual


def _fit_fc2(phonon, forces, spec):
    phonon.produce_force_constants(forces, fc_calculator="traditional", show_drift=False)
    if spec["enforce_acoustic_sum_rule"]:
        phonon.symmetrize_force_constants(show_drift=False)


def collect_qha_volume(root, spec, point, comparison_mesh):
    """Read one preplanned FC2 series and its undisplaced static energy."""
    phonon, _, entries, _, plan = _plan(root, spec)
    if point["force_plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("phonon_displacement_plan_digest_mismatch")
    if point.get("structure_sha256", plan["unitcell_sha256"]).lower() != plan["unitcell_sha256"]:
        raise ValueError("phonon_qha_unitcell_poscar_digest_mismatch")
    cell = phonon.unitcell
    if len(cell) != point["unit_cell_atoms"] or not math.isclose(
        cell.volume, point["volume_angstrom3"], rel_tol=0, abs_tol=1e-5
    ):
        raise ValueError("phonon_qha_volume_or_cell_count_mismatch")
    cache = _force_series_cache(__file__) if spec.get("reuse_observations") else None
    static = _image_entry("static", cell)
    static_rows, static_retry, static_replay = _force_observations(root, [static], cache)
    ready, retry, replay = _force_observations(root, entries, cache)
    result = {
        "unitcell_sha256": plan["unitcell_sha256"], "force_plan_sha256": plan["plan_sha256"],
        "symbols": cell.symbols, "masses_amu": cell.masses.tolist(),
        "retry_points": {**static_retry, **retry},
        "reviewed_artifact_size_bytes": replay["reviewed_artifact_size_bytes"]
        + static_replay["reviewed_artifact_size_bytes"],
        "reused_points": static_replay["reused_points"] + replay["reused_points"],
    }
    if static_rows:
        result["static_energy_ev"] = static_rows[0]["energy_ev"]
        result["static_xml_sha256"] = static_rows[0]["xml_sha256"]
        result["static_outcar_sha256"] = static_rows[0]["outcar_sha256"]
    if retry or static_retry:
        return dict(result, status="incomplete")
    forces, result["residual_forces"] = _prepare_forces(ready, spec.get("subtract_residual_forces", False))
    static_settings, force_settings = static_rows[0]["fixed_settings"], ready[0]["fixed_settings"]
    tags = (static_settings.keys() | force_settings.keys()) - {"mesh", "shift", "scheme"}
    if any(static_settings.get(tag) != force_settings.get(tag) for tag in tags):
        raise ValueError("phonon_qha_static_force_method_mismatch")
    result.update(static_settings=static_settings, force_settings=force_settings,
                  force_xml_sha256=[row["xml_sha256"] for row in ready])
    result["nac"] = _nac(root, spec, phonon, phonon)
    _fit_fc2(phonon, forces, spec)
    result["harmonic"] = _harmonic(phonon, spec, compact=True)
    if comparison_mesh is not None:
        try:
            result["comparison_harmonic"] = _harmonic(phonon, {**spec, "mesh": comparison_mesh}, compact=True)
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            result["comparison_harmonic"] = {
                "mesh": comparison_mesh, "thermal_status": "unavailable", "reason": str(exc),
            }
    return dict(result, status="review" if result["harmonic"]["thermal_status"] == "review" else "blocked")


def solve_collected_phonons(root: Path, spec: dict) -> dict:
    """Preview native displacement geometries or fit and solve a complete collected series."""
    phonon, engine, entries, harmonic_entries, plan = _plan(root, spec)
    base = {"plan_sha256": plan["plan_sha256"], "unitcell_sha256": plan["unitcell_sha256"],
            "scientific_qualification_status": "not_evaluated",
            "mesh_convergence_verified": False, "temperature_convergence_verified": False}
    if spec["operation"] == "plan":
        return dict(plan, **{key: value for key, value in base.items() if key not in plan}, status="planned")
    if spec.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("phonon_displacement_plan_digest_mismatch")
    cache = _force_series_cache(__file__) if spec.get("reuse_observations") else None
    ready, retry, replay = _force_observations(root, entries, cache)
    bindings = [{key: row[key] for key in ("key", "structure_sha256", "xml_sha256", "outcar_sha256")} for row in ready]
    base.update(force_sources=bindings, retry_points=retry, solver=plan["solver"], masses_amu=plan["masses_amu"])
    if spec.get("reuse_observations"):
        base["force_replay"] = {**replay, "cache_enabled": cache is not None}
    base["force_unit"] = "eV/angstrom"
    subtract = spec.get("subtract_residual_forces", False)
    if harmonic_entries:
        fc2_ready, fc2_retry, fc2_replay = _force_observations(root, harmonic_entries, cache)
        base["harmonic_force_sources"] = [
            {key: row[key] for key in ("key", "structure_sha256", "xml_sha256", "outcar_sha256")} for row in fc2_ready
        ]
        base["retry_points"].update(fc2_retry)
        if spec.get("reuse_observations"):
            base["harmonic_force_replay"] = {**fc2_replay, "cache_enabled": cache is not None}
        if fc2_retry:
            return dict(base, status="incomplete")
    elif retry:
        return dict(base, status="incomplete")

    base["nac"] = _nac(root, spec, phonon, engine)
    if harmonic_entries:
        try:
            fc2_forces, base["harmonic_residual_forces"] = _prepare_forces(fc2_ready, subtract)
        except ValueError as exc:
            return dict(base, status="blocked", reason=str(exc),
                        settings_by_point={row["key"]: row["fixed_settings"] for row in fc2_ready})
        _fit_fc2(phonon, fc2_forces, spec)
        base["harmonic"] = _harmonic(phonon, spec)
        if retry:
            return dict(base, status="incomplete")
        if base["harmonic"]["thermal_status"] != "review":
            return dict(base, status="blocked")
    try:
        forces, base["residual_forces"] = _prepare_forces(ready, subtract)
        if harmonic_entries:
            first, second = ready[0]["fixed_settings"], fc2_ready[0]["fixed_settings"]
            if any(first.get(tag) != second.get(tag) for tag in (first.keys() | second.keys()) - {"mesh"}):
                raise ValueError("phonon_harmonic_and_transport_method_mismatch")
            base["electronic_mesh_by_series"] = {"fc2": second["mesh"], "fc3": first["mesh"]}
            base["electronic_mesh_spacing_inv_angstrom_by_series"] = {
                "fc2": fc2_ready[0]["reciprocal_mesh_spacing_inv_angstrom"],
                "fc3": ready[0]["reciprocal_mesh_spacing_inv_angstrom"],
            }
        if engine is phonon:
            _fit_fc2(phonon, forces, spec)
    except ValueError as exc:
        return dict(base, status="blocked", reason=str(exc),
                    settings_by_point={row["key"]: row["fixed_settings"] for row in ready})
    if engine is not phonon:
        engine.forces = forces
        try:
            engine.produce_fc3(symmetrize_fc3r=spec["enforce_acoustic_sum_rule"], is_compact_fc=False)
            if not _matched_supercells(engine.phonon_supercell, phonon.supercell):
                raise ValueError("phonon_fc2_supercell_mapping_mismatch")
            if harmonic_entries:
                engine.fc2 = phonon.force_constants
            else:
                phonon.force_constants = engine.fc2
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            return dict(base, status="partial" if harmonic_entries else "blocked", transport_reason=str(exc))
    harmonic = base.get("harmonic") or _harmonic(phonon, spec)
    base["harmonic"] = harmonic
    if harmonic["thermal_status"] != "review":
        return dict(base, status="blocked")
    if rta := spec.get("rta"):
        base["fc3_shape"] = list(engine.fc3.shape)
        if not np.isfinite(engine.fc3).all():
            return dict(base, status="partial", transport_reason="phonon_fc3_nonfinite")
        solver = rta.get("solver", "rta")
        try:
            base[solver] = _run_transport(engine, spec["mesh"], rta)
        except (ImportError, OSError, RuntimeError, ValueError, ArithmeticError) as exc:
            return dict(base, status="partial", transport_reason=str(exc))
        if meshes := rta.get("comparison_meshes"):
            comparison = _compare_transport_meshes(phonon, engine, spec, rta, meshes, base[solver])
            base["transport_mesh_comparison"] = comparison
            if comparison["status"] == "partial":
                return dict(base, status="partial")
    return dict(base, status="review")


def _compare_transport_meshes(phonon, engine, spec, transport, meshes, reference):
    tolerance = transport["comparison_tolerance_w_m_k"]
    reference_tensors = np.asarray(reference["kappa_tensors_w_m_k"])
    rows = []
    for mesh in meshes:
        row = {"mesh": mesh}
        try:
            phonon.run_mesh(mesh, is_gamma_center=True)
            frequencies = phonon.get_mesh_dict()["frequencies"]
            if (not np.isfinite(frequencies).all() or
                    np.min(frequencies) < -spec["imaginary_tolerance_thz"]):
                raise ValueError("phonon_comparison_mesh_has_invalid_or_imaginary_modes")
            report = _run_transport(engine, mesh, transport)
            if report["temperature_k"] != reference["temperature_k"]:
                raise ValueError("phonon_transport_temperature_grid_mismatch")
            difference = np.asarray(report["kappa_tensors_w_m_k"]) - reference_tensors
            # The spectral norm of a symmetric tensor bounds the difference along any unit direction.
            maximum = float(np.max(np.abs(np.linalg.eigvalsh(difference))))
            row.update(status="review", source_sha256=report["source_sha256"], source=report["source"],
                       readback_arguments=report["readback_arguments"],
                       max_tensor_spectral_difference_w_m_k=maximum, within_tolerance=maximum <= tolerance)
        except (ImportError, OSError, RuntimeError, ValueError, ArithmeticError) as exc:
            row.update(status="unavailable", reason=str(exc))
        rows.append(row)
    complete = all(row["status"] == "review" for row in rows)
    return {
        "status": "review" if complete else "partial", "reference_mesh": spec["mesh"],
        "tolerance_w_m_k": tolerance, "rows": rows,
        "all_pairs_within_tolerance": all(row["within_tolerance"] for row in rows) if complete else None,
        "mesh_convergence_status": (
            "review" if complete and all(row["within_tolerance"] for row in rows)
            else "not_converged" if complete else "incomplete"
        ),
        "scope": "finite_mesh_pair_comparison_at_fixed_temperatures_and_parameters",
    }


def _publish_transport_artifact(output, filename, raw):
    from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes

    with PinnedOutputDirectory(output) as pinned:
        try:
            publish_new_bytes(Path(filename), raw, parent_fd=pinned.fd)
        except FileExistsError:
            existing, _ = pinned.read_bytes(filename, max_bytes=len(raw))
            if existing != raw:
                raise ValueError("phonon_transport_existing_artifact_conflict") from None


def _run_transport(engine, mesh, spec):
    import h5py

    from chem_compute_vasp.phonon_transport import read_thermal_conductivity

    configured = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not configured:
        raise ValueError("phonon_transport_evidence_root_required")
    output = Path(configured).resolve()
    solver = spec.get("solver", "rta")
    is_lbte = solver == "lbte"
    engine.mesh_numbers = mesh
    engine.sigmas = [spec["sigma_thz"]]
    engine.init_phph_interaction()
    engine.run_thermal_conductivity(
        is_LBTE=is_lbte, temperatures=spec["temperatures_k"], boundary_mfp=spec.get("boundary_mfp_micrometre"),
        write_kappa=False, log_level=0,
    )
    native = engine.thermal_conductivity
    if native is None or native.kappa is None:
        raise ValueError("phonon_transport_missing_native_conductivity")
    kappa, gamma = native.kappa[0], native.gamma[0]
    if not np.isfinite(kappa).all() or not np.isfinite(gamma).all():
        raise ValueError("phonon_transport_nonfinite_native_result")
    values = {
        "version": np.bytes_(engine.version), "temperature": native.temperatures, "mesh": mesh,
        "kappa": kappa, "gamma": gamma, "sigma": spec["sigma_thz"],
    }
    if is_lbte:
        if native.kappa_RTA is None or not np.isfinite(native.kappa_RTA).all():
            raise ValueError("phonon_transport_missing_lbte_rta_companion")
        values["kappa_RTA"] = native.kappa_RTA[0]
    cell = engine.primitive
    metadata = {
        "physical_unit": {"length": "angstrom"},
        "primitive_cell": {"lattice": cell.cell.tolist(), "points": [
            {"symbol": symbol, "coordinates": position.tolist(), "mass": float(mass)}
            for symbol, position, mass in zip(cell.symbols, cell.scaled_positions, cell.masses, strict=True)
        ]},
    }
    # JSON is valid YAML and yields a deterministic companion for the public reader.
    metadata_bytes = json.dumps(metadata, sort_keys=True).encode()
    metadata_digest = hashlib.sha256(metadata_bytes).hexdigest()
    metadata_filename = f"phonon-cell-{metadata_digest}.yaml"
    buffer = BytesIO()
    with h5py.File(buffer, "w") as artifact:
        for name, value in values.items():
            artifact.create_dataset(name, data=value, track_times=False)
        artifact.attrs["chem_compute_solver"] = f"phono3py {solver.upper()}"
        artifact.attrs["chem_compute_primitive_sha256"] = metadata_digest
    raw = buffer.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    filename = f"phonon-{solver}-{digest}.hdf5"
    _publish_transport_artifact(output, filename, raw)
    _publish_transport_artifact(output, metadata_filename, metadata_bytes)
    request = {
        "kappa_file": filename, "thermal_conductivity_unit": "W/m/K", "expected_mesh": mesh,
        "expected_temperature_k": native.temperatures.tolist(), "expected_sigma_thz": spec["sigma_thz"],
        "primitive_cell": {"phono3py_yaml": metadata_filename, "yaml_sha256": metadata_digest,
                           "kappa_sha256": digest, "volume_angstrom3": float(cell.volume),
                           "volume_tolerance_angstrom3": 1e-9},
    }
    if is_lbte:
        request["solver"] = "lbte"
    if "cartesian_direction" in spec:
        request["cartesian_direction"] = spec["cartesian_direction"]
    report = read_thermal_conductivity(output, request)
    report.update(native_solver=f"phono3py_{solver}", gamma_shape=list(gamma.shape),
                  gamma_max_thz=float(gamma.max()), gamma_convention="native_linewidth_gamma",
                  boundary_mfp_micrometre=spec.get("boundary_mfp_micrometre"), readback_arguments=request)
    report["lattice_phono3py"] = {
        "source": {"id": f"phonon-{digest[:16]}", "path": filename, "source_sha256": digest}, "unit": "W/m/K",
        **({"solver": "lbte"} if is_lbte else {}),
    }
    return report
