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
    if Path(name).is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(root):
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

    raw = _source(root, spec["unitcell_poscar"])
    atoms = read_vasp(StringIO(raw.decode("utf-8")))
    if atoms.constraints:
        raise ValueError("phonon_requires_unconstrained_unitcell")
    source = hashlib.sha256(raw).hexdigest()
    matrix = np.asarray(spec["supercell_matrix"], dtype=np.int64)
    determinant = round(np.linalg.det(matrix))
    rta = spec.get("rta")
    if math.prod(spec["mesh"]) > (216 if rta else 4096):
        raise ValueError("phonon_mesh_outside_local_budget")
    if determinant <= 0 or determinant * len(atoms) > (32 if rta else 128):
        raise ValueError("phonon_supercell_determinant_or_size_outside_local_budget")
    masses = spec.get("masses_amu")
    if masses is not None and (len(masses) != len(atoms) or not np.isfinite(masses).all() or min(masses) <= 0):
        raise ValueError("phonon_masses_must_match_ordered_unitcell")
    cell = PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=atoms.cell.array,
                        scaled_positions=atoms.get_scaled_positions(), masses=masses)
    phonon = Phonopy(cell, matrix, primitive_matrix=np.eye(3), calculator="vasp")
    engine = phonon
    distance = spec["displacement_angstrom"]
    if rta:
        from phono3py import Phono3py

        engine = Phono3py(cell, matrix, primitive_matrix=np.eye(3), calculator="vasp",
                          cutoff_frequency=rta["cutoff_frequency_thz"])
        engine.generate_displacements(distance=distance, is_plusminus=True)
        solver = {"name": "phono3py", "version": engine.version}
    else:
        phonon.generate_displacements(distance=distance, is_plusminus="auto")
        solver = {"name": "phonopy", "version": phonon.version}
    images = engine.supercells_with_displacements
    if not images or len(images) > 512 or any(image is None for image in images):
        raise ValueError("phonon_displacement_count_outside_local_budget")
    entries = []
    for index, image in enumerate(images, 1):
        key = f"disp-{index:04d}"
        snapshot = LocalStructureSnapshot.from_payload(
            structure_id=key, species=image.symbols, lattice_angstrom=image.cell.tolist(),
            fractional_coordinates=image.scaled_positions.tolist(),
        )
        entries.append(_entry(key, snapshot, {"role": "candidate", "phonon_force_series": True}))
    plan = {"unitcell_sha256": source, "supercell_matrix": matrix.tolist(), "displacement_angstrom": distance,
            "solver": solver, "masses_amu": cell.masses.tolist(),
            "points": [{"id": entry["key"], "poscar": entry["poscar"],
                        "structure_sha256": entry["structure"]["content_sha256"]} for entry in entries]}
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return phonon, engine, entries, {**plan, "plan_sha256": digest}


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
            retry[key] = {"reason": str(exc), "directory": str(directory)}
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
    from phonopy.file_IO import parse_BORN_from_strings
    from phonopy.physical_units import get_calculator_physical_units

    if "born_file" not in spec:
        return {"status": "not_requested"}
    raw = _source(root, spec["born_file"])
    digest = hashlib.sha256(raw).hexdigest()
    if digest != spec["born_sha256"]:
        raise ValueError("phonon_born_source_digest_mismatch")
    params = parse_BORN_from_strings(raw.decode("utf-8"), phonon.primitive)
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


def _harmonic(phonon, spec):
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
        "mesh": spec["mesh"], "weights": mesh["weights"].tolist(), "qpoints": mesh["qpoints"].tolist(),
        "frequencies_thz": frequencies.tolist(), "imaginary_sampled_modes": imaginary,
        "gamma_three_lowest_abs_thz": sorted(map(abs, gamma))[:3],
        "fc2_shape": list(fc2.shape), "fc2_max_acoustic_sum_residual_ev_per_angstrom2":
            float(np.max(np.abs(fc2.sum(axis=1)))),
    }
    phonon.run_total_dos(sigma=spec["dos_sigma_thz"], use_tetrahedron_method=False)
    dos = phonon.get_total_dos_dict()
    result["dos"] = {"frequency_thz": dos["frequency_points"].tolist(),
                     "states_per_thz_per_primitive_cell": dos["total_dos"].tolist()}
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


def solve_collected_phonons(root: Path, spec: dict) -> dict:
    """Preview native displacement geometries or fit and solve a complete collected series."""
    phonon, engine, entries, plan = _plan(root, spec)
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
    if retry:
        return dict(base, status="incomplete")
    if any(row["fixed_settings"] != ready[0]["fixed_settings"] for row in ready[1:]):
        return dict(base, status="blocked", reason="phonon_displacement_effective_method_mismatch",
                    settings_by_point={row["key"]: row["fixed_settings"] for row in ready})
    forces = np.asarray([row["forces"] for row in ready])
    if not np.isfinite(forces).all():
        raise ValueError("phonon_forces_nonfinite")
    base["force_unit"] = "eV/angstrom"
    base["nac"] = _nac(root, spec, phonon, engine)
    if engine is phonon:
        phonon.produce_force_constants(forces, fc_calculator="traditional", show_drift=False)
        if spec["enforce_acoustic_sum_rule"]:
            phonon.symmetrize_force_constants(show_drift=False)
    else:
        engine.forces = forces
        engine.produce_fc3(symmetrize_fc3r=spec["enforce_acoustic_sum_rule"], is_compact_fc=False)
        if (engine.supercell.symbols != phonon.supercell.symbols
                or not np.allclose(engine.supercell.cell, phonon.supercell.cell, rtol=0, atol=1e-9)
                or not np.allclose(engine.supercell.scaled_positions, phonon.supercell.scaled_positions,
                                   rtol=0, atol=1e-9)):
            raise ValueError("phonon_fc2_supercell_mapping_mismatch")
        phonon.force_constants = engine.fc2
    harmonic = _harmonic(phonon, spec)
    base["harmonic"] = harmonic
    if rta := spec.get("rta"):
        base["fc3_shape"] = list(engine.fc3.shape)
        if not np.isfinite(engine.fc3).all():
            raise ValueError("phonon_fc3_nonfinite")
        if not harmonic["imaginary_sampled_modes"]:
            base["rta"] = _run_rta(engine, spec["mesh"], rta)
    return dict(base, status="blocked" if harmonic["imaginary_sampled_modes"] else "review")


def _run_rta(engine, mesh, spec):
    import h5py
    from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes

    from chem_compute_vasp.phonon_transport import read_thermal_conductivity

    configured = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not configured:
        raise ValueError("phonon_transport_evidence_root_required")
    output = Path(configured).resolve()
    engine.mesh_numbers = mesh
    engine.sigmas = [spec["sigma_thz"]]
    engine.init_phph_interaction()
    engine.run_thermal_conductivity(
        is_LBTE=False, temperatures=spec["temperatures_k"], boundary_mfp=spec.get("boundary_mfp_micrometre"),
        write_kappa=False, log_level=0,
    )
    native = engine.thermal_conductivity
    kappa, gamma = native.kappa[0], native.gamma[0]
    if not np.isfinite(kappa).all() or not np.isfinite(gamma).all():
        raise ValueError("phonon_transport_nonfinite_native_result")
    buffer = BytesIO()
    with h5py.File(buffer, "w") as artifact:
        for name, value in {
            "version": np.bytes_(engine.version), "temperature": native.temperatures, "mesh": mesh,
            "kappa": kappa, "gamma": gamma, "sigma": spec["sigma_thz"],
        }.items():
            artifact.create_dataset(name, data=value, track_times=False)
        artifact.attrs["chem_compute_solver"] = "phono3py RTA"
    raw = buffer.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    filename = f"phonon-rta-{digest}.hdf5"
    with PinnedOutputDirectory(output) as pinned:
        try:
            publish_new_bytes(Path(filename), raw, parent_fd=pinned.fd)
        except FileExistsError:
            existing, _ = pinned.read_bytes(filename, max_bytes=len(raw))
            if existing != raw:
                raise ValueError("phonon_transport_existing_artifact_conflict") from None
    request = {"kappa_file": filename, "thermal_conductivity_unit": "W/m/K"}
    if "cartesian_direction" in spec:
        request["cartesian_direction"] = spec["cartesian_direction"]
    report = read_thermal_conductivity(output, request)
    report.update(native_solver="phono3py_rta", gamma_shape=list(gamma.shape),
                  gamma_max_thz=float(gamma.max()), gamma_convention="native_linewidth_gamma",
                  boundary_mfp_micrometre=spec.get("boundary_mfp_micrometre"), readback_arguments=request)
    return report
