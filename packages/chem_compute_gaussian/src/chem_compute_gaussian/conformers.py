"""Bounded xTB/CREST molecular preparation for subsequent Gaussian calculations."""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, cast

from chem_compute_core.local_installation import read_local_installation
from chem_compute_core.local_process import local_science_environment, run_local_process
from chem_compute_core.runtime_support import ToolSpec, object_schema

from chem_compute_gaussian.state_values import explicit_state, state_integer
from chem_compute_gaussian.toolkit import candidate_length_factor, render_gaussian_input


def tools() -> Any:
    return [
        ToolSpec(
            name="gaussian_prepare_conformers",
            description="Prepare a molecule with xTB and optional CREST. Screen ordered connectivity before returning XYZ candidates and Gaussian inputs. Changed frames stay in the native ensemble. Preview by default.",
            input_schema=object_schema(
                {
                    "structure": {"type": "string"},
                    "project_root": {"type": "string"},
                    "workdir": {"type": "string"},
                    "charge": {"type": "integer"},
                    "multiplicity": {"type": "integer", "minimum": 1},
                    "search": {"type": "boolean"},
                    "threads": {
                        "type": "integer", "minimum": 1, "maximum": 2, "default": 2,
                        "description": "Thread budget for each sequential xTB and CREST stage.",
                    },
                    "export_molden": {
                        "type": "boolean",
                        "description": "Write GFN2-xTB Molden for the initial optimized geometry, before CREST.",
                    },
                    "dry_run": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 1800},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 32},
                    "rmsd_angstrom": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                    "bond_scale": {
                        "type": "number", "exclusiveMinimum": 0, "default": 1.2,
                        "description": "Multiplier of summed ASE covalent radii for nonperiodic connectivity review.",
                    },
                    "md_length_ps": {"type": "number", "exclusiveMinimum": 0, "maximum": 5},
                    "gaussian_route": {
                        "type": "string",
                        "description": "Single Cartesian route. XYZ is in angstrom. Units=Bohr converts the generated GJF coordinates.",
                    },
                },
                required=["structure", "project_root", "workdir", "charge", "multiplicity"],
            ),
            handler=prepare_conformers,
        )
    ]


def _digest(path: Any) -> Any:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _revision(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _xtb_state(log: str, charge: int, multiplicity: int) -> dict[str, int | None]:
    """xTB 6.8 prints the same electronic configuration before and after optimization."""
    fields = {"# electrons": "represented_electron_count", "net charge": "charge",
              "unpaired electrons": "unpaired_electrons"}
    values: dict[str, int | None] = dict.fromkeys(fields.values())
    for row in re.finditer(
        r"(?im)^[ \t]*:[ \t]*(# electrons|net charge|unpaired electrons)\b([^\r\n]*)", log,
    ):
        key = fields[row[1].lower()]
        token = row[2].strip().removesuffix(":").strip()
        try:
            value = state_integer(token, "charge" if key == "charge" else "electron_count")
        except ValueError as exc:
            raise ValueError("xtb_invalid_" + key) from exc
        if values[key] not in (None, value):
            raise ValueError("xtb_conflicting_" + key)
        values[key] = value
    count = values["represented_electron_count"]
    unpaired = multiplicity - 1
    if (values["charge"] not in (None, charge) or values["unpaired_electrons"] not in (None, unpaired)
            or (count is not None and (count < unpaired or (count - unpaired) % 2))):
        raise ValueError("xtb_requested_state_mismatch")
    return values


def prepare_conformers(arguments: Any) -> Any:
    receipt = {}
    try:
        return _prepare_conformers(arguments, receipt)
    except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
        return {**receipt, "status": "failed", "blockers": [str(exc)], "publication_ready": False}


def _prepare_conformers(arguments: Any, result: dict) -> Any:
    import numpy as np
    from ase import Atoms
    from ase.build import minimize_rotation_and_translation
    from ase.io import iread, read, write
    from chem_compute_core.molecular_irc import molecular_bonds, species_changes
    from chem_compute_core.project_structure_io import declared_state, read_xyz_record

    root = Path(arguments["project_root"]).expanduser().resolve(strict=True)
    source = Path(arguments["structure"]).expanduser().resolve(strict=True)
    workdir = Path(arguments["workdir"]).expanduser().resolve(strict=False)
    if not source.is_relative_to(root) or not workdir.is_relative_to(root):
        raise ValueError("conformer_paths_must_be_within_project")
    if workdir.exists() or not workdir.parent.is_dir():
        raise ValueError("conformer_workdir_must_be_new_with_existing_parent")
    revision = _revision(source)
    if source.suffix.lower() in {".xyz", ".extxyz"}:
        # ASE alone selects the last frame and collapses repeated metadata.
        content = source.read_bytes()
        molecule, _ = read_xyz_record(content, None)
        input_sha256 = hashlib.sha256(content).hexdigest()
    else:
        molecule = cast(Atoms, read(source))
        input_sha256 = _digest(source)
    if _revision(source) != revision:
        raise ValueError("conformer_source_changed_during_read")
    if molecule.constraints:
        raise ValueError("conformer_constraints_not_supported")
    try:
        charge, multiplicity = explicit_state(arguments)
    except ValueError as exc:
        raise ValueError("invalid_charge_or_multiplicity") from exc
    requested = {"charge": charge, "multiplicity": multiplicity}
    for key, value in declared_state(molecule).items():
        if value != requested[key]:
            raise ValueError("conformer_" + key + "_mismatch")
    if any(molecule.pbc) or not 1 <= len(molecule) <= 128:
        raise ValueError("conformer_preparation_requires_nonperiodic_1_to_128_atoms")
    if not np.isfinite(molecule.positions).all():
        raise ValueError("conformer_nonfinite_input_geometry")
    scale = arguments.get("bond_scale", 1.2)
    if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid_conformer_bond_scale")
    numbers = molecule.numbers.tolist()
    if any(n < 1 for n in numbers):
        raise ValueError("invalid_conformer_element")
    expected = molecular_bonds(numbers, molecule.positions, scale)
    electrons = int(molecule.numbers.sum()) - charge
    if electrons < multiplicity - 1 or (electrons - multiplicity + 1) % 2:
        raise ValueError("charge_multiplicity_electron_parity_mismatch")
    route = arguments.get("gaussian_route")
    factor = candidate_length_factor(route) if route is not None else 1.0
    threads = arguments.get("threads", 2)
    if type(threads) is not int or threads not in (1, 2):
        raise ValueError("conformer_budget_out_of_range")
    _config_path, _config, facts = read_local_installation()
    native = {item["name"]: item for item in facts["native_tools"]}
    search = arguments.get("search", True)
    for name in ["xtb", "crest"] if search else ["xtb"]:
        if _digest(native[name]["binary_path"]) != native[name]["binary_sha256"]:
            raise ValueError(f"{name}_binary_sha256_mismatch")
    timeout = int(arguments.get("timeout_seconds", 600))
    top_k = arguments.get("top_k", 8)
    md_length = arguments.get("md_length_ps", 0.2)
    threshold = arguments.get("rmsd_angstrom", 0.1)
    if not 1 <= timeout <= 1800 or type(top_k) is not int or not 1 <= top_k <= 32:
        raise ValueError("conformer_budget_out_of_range")
    if not 0 < md_length <= 5 or not 0 < threshold <= 1:
        raise ValueError("conformer_search_settings_out_of_range")
    xtb_command = [
        native["xtb"]["launcher"],
        "input.xyz",
        "--gfn",
        "2",
        "--opt",
        "tight",
        "--cycles",
        "100",
        "--chrg",
        str(charge),
        "--uhf",
        str(multiplicity - 1),
        "--parallel",
        str(threads),
    ]
    if arguments.get("export_molden"):
        xtb_command.append("--molden")
    commands = [xtb_command]
    if search:
        commands.append([
            native["crest"]["launcher"],
            "input.xyz",
            "--gfn2",
            "--mquick",
            "--mdlen",
            str(md_length),
            "--mddump",
            "10",
            "--norotmd",
            "--nocross",
            "--chrg",
            str(charge),
            "--uhf",
            str(multiplicity - 1),
            "-T",
            str(threads),
            "-xnam",
            native["xtb"]["launcher"],
        ])
    result.update({
        "status": "preview",
        "protocol_version": "chem.conformer-preparation.v1",
        "species_screen": {"version": "ase.covalent_radii.v1", "bond_scale": scale,
                           "reference_bonds": expected, "index_base": 0, "bond_order_assessed": False},
        "excluded_species_count": 0,
        "excluded_species": [],
        "input_sha256": input_sha256,
        "workdir": str(workdir),
        "charge": charge,
        "multiplicity": multiplicity,
        "commands": commands,
        "resource_limits": {"cpu_threads": threads, "timeout_per_stage_seconds": timeout},
        "publication_ready": False,
        "stages": [],
        "source_mode": "preview",
        "backend": "local",
        "execution_requested": not arguments.get("dry_run", True),
        "execution_performed": False,
        "process_started": False,
    })
    if arguments.get("dry_run", True):
        return result
    if not os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT"):
        raise ValueError("CHEM_COMPUTE_EVIDENCE_ROOT_required")
    workdir.mkdir()
    result.update(source_mode="real.local", files_written=True)
    xtb_dir = workdir / "xtb"
    xtb_dir.mkdir()
    write(xtb_dir / "input.xyz", molecule, format="xyz")

    def execute(name: Any, command: Any, directory: Any) -> Any:
        try:
            completed = run_local_process(
                command, timeout=timeout, cwd=directory, env=local_science_environment(threads)
            )
        except subprocess.TimeoutExpired as exc:
            record(name, directory, None, exc.stdout, exc.stderr, timed_out=True)
            raise ValueError(f"{name}_timeout") from exc
        record(name, directory, completed.returncode, completed.stdout, completed.stderr)
        if completed.returncode:
            raise ValueError(f"{name}_failed:{completed.stderr[-1000:]}")
        return completed.stdout

    def record(name, directory, exit_code, stdout, stderr, *, timed_out=False):
        result.update(execution_performed=True, process_started=True)
        log = directory / f"{name}.log"
        output = [part.decode(errors="replace") if isinstance(part, bytes) else part or ""
                  for part in (stdout, stderr)]
        log.write_text("\n".join(output), encoding="utf-8")
        result["stages"].append(
            {
                "tool": name,
                "version": native[name]["version"],
                "binary_sha256": native[name]["binary_sha256"],
                "exit_code": exit_code,
                "timed_out": timed_out,
                "log": str(log),
                "log_sha256": _digest(log),
            }
        )

    def same_species(frame: Atoms, path: Path, digest: str, index: int) -> bool:
        if any(frame.pbc):
            raise ValueError("native_conformer_periodic_geometry")
        if not np.isfinite(frame.positions).all():
            raise ValueError("native_conformer_nonfinite_geometry")
        observed = frame.numbers.tolist()
        edges = molecular_bonds(numbers, frame.positions, scale) if observed == numbers else []
        change = species_changes(numbers, expected, observed, edges)
        if change["status"] == "same_connectivity":
            return True
        result["excluded_species_count"] += 1
        if len(result["excluded_species"]) < 32:
            result["excluded_species"].append({
                **change, "excluded_from_target": True, "path": str(path),
                "sha256": digest, "native_frame_index": index,
            })
        if numbers != observed:
            raise ValueError("native_conformer_changed_atom_order_or_composition")
        return False

    def distinct_from(frame, previous):
        aligned = frame.copy()
        minimize_rotation_and_translation(previous, aligned)
        rmsd = np.linalg.norm(aligned.positions - previous.positions) / math.sqrt(len(frame))
        return rmsd >= threshold

    xtb_stdout = execute("xtb", xtb_command, xtb_dir)
    if "GEOMETRY OPTIMIZATION CONVERGED" not in xtb_stdout.upper():
        raise ValueError("xtb_optimization_not_converged")
    result["xtb_state"] = _xtb_state(xtb_stdout, charge, multiplicity)
    best = xtb_dir / "xtbopt.xyz"
    optimized_revision = _revision(best)
    optimized = cast(Atoms, read(best))
    if not same_species(optimized, best, _digest(best), 0):
        raise ValueError("xtb_target_connectivity_changed")
    if arguments.get("export_molden"):
        wave = xtb_dir / "molden.input"
        if not wave.is_file() or not wave.stat().st_size:
            raise ValueError("xtb_molden_missing")
        from ase.units import Bohr
        from chem_compute_core.multiwfn_backend import inspect_wavefunction

        wave_revision = _revision(wave)
        meta = inspect_wavefunction(wave)
        if [a["atomicNumber"] for a in meta["atoms"]] != optimized.numbers.tolist():
            raise ValueError("xtb_molden_atom_order_mismatch")
        distances = [
            math.dist([v * Bohr for v in a["positionBohr"]], xyz)
            for a, xyz in zip(meta["atoms"], optimized.positions, strict=True)
        ]
        if any(not math.isfinite(d) or d > 1e-5 for d in distances):
            raise ValueError("xtb_molden_geometry_mismatch")
        occupations = [o["occupation"] for o in meta["orbitals"]]
        if not occupations or any(not 0 <= v <= 2 for v in occupations):
            raise ValueError("xtb_molden_invalid_occupation")
        occupation_sum = math.fsum(occupations)
        count = result["xtb_state"]["represented_electron_count"]
        # GFN2-xTB Molden occupations have eight decimal places. Compare
        # only to the represented count, never to the all-electron total.
        if count is not None and abs(occupation_sum - count) > 5e-9 * len(occupations) + 1e-10:
            raise ValueError("xtb_molden_electron_count_mismatch")
        wave_digest = _digest(wave)
        geometry_digest = _digest(best)
        if _revision(wave) != wave_revision:
            raise ValueError("xtb_molden_changed_during_read")
        if _revision(best) != optimized_revision:
            raise ValueError("xtb_geometry_changed_during_read")
        result["wavefunction"] = {
            "max_coordinate_error_angstrom": max(distances),
            "occupation_sum": occupation_sum,
            "fractional_occupations": any(abs(v-round(v)) > 1e-7 for v in occupations),
            "format": "molden",
            "path": str(wave),
            "sha256": wave_digest,
            "geometry_sha256": geometry_digest,
            "scope": "xtb_before_crest",
            "method": "GFN2-xTB",
        }
    ensemble = best
    frames = iter([optimized])
    if search:
        if _revision(best) != optimized_revision:
            raise ValueError("xtb_geometry_changed_during_read")
        crest_dir = workdir / "crest"
        crest_dir.mkdir()
        write(crest_dir / "input.xyz", optimized, format="xyz")
        crest_stdout = execute("crest", commands[1], crest_dir)
        if "CREST TERMINATED NORMALLY" not in crest_stdout.upper():
            raise ValueError("crest_normal_termination_not_found")
        ensemble = crest_dir / "crest_conformers.xyz"
        frames = iread(ensemble, index=":")
    ensemble_revision = _revision(ensemble) if search else optimized_revision
    ensemble_sha256 = _digest(ensemble)
    retained: list[Atoms] = []
    clusters = []
    unassigned = 0
    count = 0
    for index, frame in enumerate(frames):
        count += 1
        if search and not same_species(frame, ensemble, ensemble_sha256, index):
            continue
        for previous, cluster in zip(retained, clusters, strict=True):
            if not distinct_from(frame, previous):
                cluster["observed_members"] += 1
                break
        else:
            if len(retained) == top_k:
                unassigned += 1
                continue
            # xTB comments are not typed ExtXYZ fields. Keep them in the native
            # ensemble instead of exporting fragments such as "(conda-forge)=T".
            frame = Atoms(numbers=frame.numbers, positions=frame.positions)
            frame.info.update(charge=charge, spin=multiplicity, multiplicity=multiplicity,
                              native_ensemble_sha256=f"sha256:{ensemble_sha256}", native_frame_index=index)
            retained.append(frame)
            clusters.append({"candidate_index": len(retained) - 1, "native_frame_index": index, "observed_members": 1})
    if _revision(ensemble) != ensemble_revision:
        raise ValueError("native_conformer_source_changed_during_read")
    if not retained:
        if result["excluded_species_count"]:
            raise ValueError("no_conformers_with_target_connectivity")
        raise ValueError("native_conformer_frames_missing")
    output = workdir / "candidates.extxyz"
    write(output, retained, format="extxyz")
    gaussian_inputs = []
    if route:
        for index, frame in enumerate(retained):
            coordinates = "\n".join(
                f"{s} {x:.12f} {y:.12f} {z:.12f}"
                for s, (x, y, z) in zip(frame.symbols, frame.positions / factor, strict=True)
            )
            rendered = render_gaussian_input(
                "opt",
                {
                    "route": route,
                    "charge": charge,
                    "multiplicity": multiplicity,
                    "coordinates": coordinates,
                },
            )
            gjf = workdir / f"candidate-{index}.gjf"
            gjf.write_text(rendered.text, encoding="utf-8")
            gaussian_inputs.append({"path": str(gjf), "sha256": _digest(gjf)})
    result.update(
        {
            "status": "ok",
            "output": str(output),
            "output_sha256": _digest(output),
            "generated_count": count,
            "retained_count": len(retained),
            "ensemble_source": {"path": str(ensemble), "sha256": ensemble_sha256,
                                "engine": "crest" if search else "xtb"},
            "clusters": clusters,
            "unassigned_after_limit": unassigned,
            "ranking_source": "native_search_order",
            "gaussian_inputs": gaussian_inputs,
            "next_step": "mlip_score_structure with execution_site=local, all_frames=true, structure=output",
            "execution_completed": True,
            "output_parsed": True,
            "integrity_passed": True,
        }
    )
    return result
