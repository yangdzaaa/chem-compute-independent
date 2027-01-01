"""Native VASP project actions using the existing scientific parsers."""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Mapping
from io import BytesIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from chem_compute_core.contracts import ArtifactReceipt
from chem_compute_core.project_engine import NativeProjectEngine, project_source, resource_blockers
from chem_compute_core.runtime_support import quote_linux

from chem_compute_vasp.endpoint_identity import classify_endpoint
from chem_compute_vasp.endpoint_identity import parent_geometry as check_parent_geometry
from chem_compute_vasp.execution_settings import OutcarSettings, XmlSettings
from chem_compute_vasp.input_validation import (
    check_relax,
    check_static,
    infer_ionic_family,
    launch_limits,
    normalize_task_family,
    parse_potcar_metadata_bytes,
    potcar_dataset_identities,
    render_vasp_slurm_script,
    valid_stack_limit,
)
from chem_compute_vasp.live_log import OszicarSteps
from chem_compute_vasp.parse import VaspRealOutputDirectoryRequest, parse_vasp_real_output_directory
from chem_compute_vasp.periodic_sampling import (
    OutcarGrid,
    grid_problems,
    kspacing_review,
    native_spacing_prediction,
    periodic_flags,
)
from chem_compute_vasp.terminal_energy import terminal_energy_review
from chem_compute_vasp.text_output import ionic_stop_check, stream_outcar_summary

_BASE_OUTPUTS = ("OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml", "vasp.out", "vasp.err", "DOSCAR", "EIGENVAL")
_ELECTRONIC_OUTPUTS = ("CHGCAR", "WAVECAR", "PROCAR", "LOCPOT", "AECCAR0", "AECCAR1", "AECCAR2",
                       "ELFCAR", "WAVEDER", "vaspwave.h5", "vaspout.h5")
_ELECTRONIC_INPUTS = {"CHGCAR", "WAVECAR"}
_FAMILY_OUTPUTS = {
    "aimd": ("XDATCAR", "REPORT"),
    "dimer": ("DIMCAR",),
    "defect": ("LOCPOT",),
    "implicit_solvent": ("LOCPOT",),
    "electric_field": ("LOCPOT",),
    "constant_potential": ("LOCPOT",),
}
_FREQUENCY_FAMILIES = {"phonon", "frequency", "ts_frequency", "dfpt"}
_RELAXATION_FAMILIES = {"relax", "cell_relax", "dimer", "slab", "adsorption"}
_NATIVE_FAMILIES = (_FREQUENCY_FAMILIES | _RELAXATION_FAMILIES | {
    "static", "band", "dos", "charge_post", "bader", "elf", "locpot", "aimd", "defect",
    "dft_u", "hse", "hybrid", "soc_magnetism", "elastic_eos", "implicit_solvent",
    "electric_field", "constant_potential",
})


def project_endpoint_scalars(
    summary: dict[str, Any], *, fallback_energy: float | None = None,
    prepared_settings: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Keep raw finite-difference steps out of single-structure observations."""
    settings = {**(prepared_settings or {}), **(summary.get("ionic_settings") or {})}
    if str(settings.get("IBRION")) in {"5", "6"} and str(settings.get("NSW")) != "0":
        return {"energy_ev": None, "max_force_ev_per_ang": None,
                "scalar_scope": "finite_difference_series"}
    energy = summary.get("total_energy_ev")
    if energy is None and summary.get("run_header_count", 0) <= 1:
        energy = fallback_energy
    return {"energy_ev": energy, "max_force_ev_per_ang": summary.get("max_force_ev_per_ang")}


def _project_family(arguments: Mapping[str, object], *, incar: Mapping[str, object] | None = None) -> str:
    family = str(arguments.get("task_family") or "default").lower()
    if family == "default":
        if incar is None:
            preparation = arguments.get("_project_preparation_plan")
            plan = preparation.get("check") if isinstance(preparation, dict) else None
            if isinstance(plan, dict) and plan.get("task_family_source") == "INCAR":
                prepared = plan.get("prepared_task_family")
                if not isinstance(prepared, str) or prepared not in {"static", "relax", "cell_relax"}:
                    raise ValueError("vasp_task_family_changed_check_stale")
                return prepared
        else:
            return infer_ionic_family(incar) or "unspecified"
    if family == "surface_adsorption":
        return "adsorption"
    if family in {"band", "dos", "hse", "bader", "elf", "locpot"}:
        return family
    if family in {"default", "sp", "single_point"}:
        return "static"
    if family in {"opt", "optimization"}:
        return "relax"
    return normalize_task_family(family)


def _native_method_blockers(family: str, incar: Any, structure: Any, arguments: Any) -> list[str]:
    """Validate the sealed run's method without selecting scientific defaults."""
    def finite(name: str) -> bool:
        value = incar.get(name)
        return type(value) in {int, float} and math.isfinite(value)

    ibrion = incar.get("IBRION")
    nsw = incar.get("NSW", 0)
    isif = incar.get("ISIF")
    blockers = []
    if family == "cell_relax" and (ibrion not in {1, 2, 3} or isif not in {3, 4, 5, 6, 7, 8}):
        blockers.append("cell_relax_requires_variable_cell_and_optimizer")
    if family == "dimer" and (ibrion != 44 or isif != 2 or not finite("EDIFFG") or incar["EDIFFG"] >= 0):
        blockers.append("dimer_requires_ibrion44_fixed_cell_and_force_target")
    if family == "dimer":
        import numpy as np

        mode = np.asarray(structure.velocities, dtype=float)
        if (mode.shape != (len(structure.structure), 3) or not np.isfinite(mode).all()
                or not np.any(mode)):
            blockers.append("dimer_requires_explicit_poscar_mode_vector")
        elif structure.selective_dynamics is not None:
            direct_mode = structure.structure.lattice.get_fractional_coords(mode)
            if np.any(np.abs(direct_mode[~np.asarray(structure.selective_dynamics, dtype=bool)]) > 1e-8):
                blockers.append("dimer_mode_moves_fixed_coordinate")
    if family in _FREQUENCY_FAMILIES:
        if nsw < 1 or ibrion not in ({7, 8} if family == "dfpt" else {5, 6, 7, 8}):
            blockers.append("frequency_requires_ionic_step_and_selected_vibrational_method")
        if ibrion in {5, 6} and (incar.get("NFREE") not in {2, 4} or not finite("POTIM") or incar["POTIM"] <= 0):
            blockers.append("finite_displacement_requires_nfree_and_positive_potim")
    if family == "aimd":
        if ibrion != 0 or nsw < 1 or not finite("POTIM") or incar["POTIM"] <= 0:
            blockers.append("aimd_requires_ibrion0_positive_nsw_and_timestep")
        for name in ("MDALGO", "ISIF", "TEBEG", "TEEND"):
            if not finite(name) or incar[name] < 0:
                blockers.append("aimd_explicit_control_required:" + name)
    if family in {"hse", "hybrid"} and (
        incar.get("LHFCALC") is not True or (family == "hse" and (not finite("HFSCREEN") or incar["HFSCREEN"] <= 0))
    ):
        blockers.append("explicit_exact_exchange_settings_required")
    if family == "dft_u":
        fields = [incar.get(name) for name in ("LDAUL", "LDAUU", "LDAUJ")]
        if (incar.get("LDAU") is not True or not finite("LDAUTYPE")
                or any(not isinstance(field, list) or len(field) != len(structure.site_symbols) for field in fields)):
            blockers.append("explicit_ldau_type_and_parameters_in_potcar_order_required")
    if family == "soc_magnetism":
        noncollinear = incar.get("LSORBIT") is True or incar.get("LNONCOLLINEAR") is True
        if "MAGMOM" not in incar:
            blockers.append("explicit_magnetic_initialization_required")
        if noncollinear:
            executable = str(arguments.get("executable") or os.environ.get("CHEM_COMPUTE_VASP_EXECUTABLE") or "")
            if not executable or Path(executable).name in {"vasp_std", "vasp_gam"}:
                blockers.append("noncollinear_vasp_executable_required")
            if incar.get("LSORBIT") is True and "SAXIS" not in incar:
                blockers.append("explicit_soc_spin_axis_required")
    if family in {"implicit_solvent", "constant_potential"} and incar.get("LSOL") is not True:
        blockers.append("lsol_required")
    if family == "constant_potential" and (
        not finite("EFERMI_REF") or incar["EFERMI_REF"] >= 0
    ):
        blockers.append("negative_vaspsolpp_reference_required")
    if family == "electric_field" and (
        not finite("EFIELD") or incar["EFIELD"] == 0
        or incar.get("IDIPOL") not in {1, 2, 3} or incar.get("LDIPOL") is not True
    ):
        blockers.append("slab_field_requires_explicit_dipole_direction_and_correction")
    for route, tag in {"bader": "LAECHG", "elf": "LELF", "locpot": "LVTOT"}.items():
        if family == route and incar.get(tag) is not True and not (route == "locpot" and incar.get("LVHAR") is True):
            blockers.append("explicit_output_flag_required:" + tag)
    if family == "elastic_eos":
        static_stress = isif in {2, 3, 4, 6, 7, 8} and nsw == 0
        finite_strain = isif == 3 and ibrion == 6 and nsw >= 1
        if not (static_stress or finite_strain):
            blockers.append("elastic_eos_requires_stress_capable_static_or_ibrion6_isif3")
    return blockers


def _defect_charge_evidence(contents: dict[str, bytes], spec: dict[str, Any],
                            incar: Any, structure: Any) -> dict[str, Any]:
    if "defect_charge_state" not in spec and "NELECT" not in incar:
        return {}
    charge = spec.get("defect_charge_state")
    if type(charge) is not int:
        raise ValueError("explicit_integer_defect_charge_state_required_with_nelect")
    datasets = potcar_dataset_identities(contents["POTCAR"])
    neutral_electrons = sum(dataset["zval"] * count for dataset, count in
                            zip(datasets, structure.natoms, strict=True))
    expected = neutral_electrons - charge
    observed = incar.get("NELECT")
    if expected <= 0 or (charge != 0 and observed is None) or (
        observed is not None and not math.isclose(float(observed), expected, rel_tol=0, abs_tol=1e-6)
    ):
        raise ValueError("defect_nelect_does_not_match_neutral_valence_minus_charge")
    return {"charge_state": charge, "neutral_valence_electrons": neutral_electrons,
            "expected_nelect": expected, "potential_datasets": datasets}


def _electronic_inputs(contents: dict[str, bytes], arguments: Any, incar: Any, structure: Any,
                       kpoints: Any, family: str) -> dict[str, Any]:
    spec = arguments.get("scientific_spec") or {}
    if not isinstance(spec, dict):
        raise ValueError("vasp_scientific_spec_must_be_an_object")
    expected = spec.get("vasp_parent_artifacts", {})
    if not isinstance(expected, dict) or expected.keys() - _ELECTRONIC_INPUTS:
        raise ValueError("vasp_parent_artifacts_must_map_chgcar_or_wavecar_to_sha256")
    selected = _ELECTRONIC_INPUTS & contents.keys()
    istart = incar.get("ISTART", 0)
    icharg = incar.get("ICHARG", 2)
    required = set()
    if istart in {1, 2, 3}:
        required.add("WAVECAR")
    if icharg in {1, 11}:
        required.add("CHGCAR")
    if istart == 3:
        raise ValueError("vasp_istart3_requires_specialized_tmpcar_restart")
    line_mode = kpoints is not None and kpoints.style.name.lower() == "line_mode"
    if family == "band" and (icharg != 11 or not line_mode):
        raise ValueError("vasp_band_requires_icharg11_and_line_mode_kpoints")
    if family == "dos" and line_mode:
        raise ValueError("vasp_dos_requires_brillouin_zone_sampling")
    if required - selected:
        raise ValueError("vasp_electronic_input_missing:" + ",".join(sorted(required - selected)))
    if selected != expected.keys() or selected != required:
        raise ValueError("vasp_electronic_inputs_require_matching_parent_hashes_and_incar")
    observed = {}
    for name in sorted(selected):
        raw = contents[name]
        digest = hashlib.sha256(raw).hexdigest()
        if not raw or expected[name] != digest:
            raise ValueError("vasp_parent_artifact_hash_mismatch:" + name)
        write_tag = {"CHGCAR": "LCHARG", "WAVECAR": "LWAVE"}[name]
        if incar.get(write_tag) is not False:
            raise ValueError("vasp_parent_input_requires_explicit_no_overwrite:" + write_tag)
        observed[name] = {"sha256": digest, "bytes": len(raw)}
    if "CHGCAR" in selected:
        import numpy as np
        from ase import Atoms
        from ase.io import ParseError
        from ase.io.vasp import read_vasp_configuration
        from numpy.typing import NDArray

        read_parent: Callable[[TextIOWrapper], Atoms] = read_vasp_configuration
        try:
            with TextIOWrapper(BytesIO(contents["CHGCAR"]), encoding="utf-8") as stream:
                parent = read_parent(stream)
                grid = next(line.split() for line in stream if line.strip())
                if len(grid) != 3 or any(int(size) <= 0 for size in grid):
                    raise ValueError("invalid_grid")
                if icharg == 11 and family in {"dos", "band"}:
                    from chem_compute_vasp.checkpoint_probe import consume_charge_grids

                    spinor = bool(incar.get("LSORBIT") or incar.get("LNONCOLLINEAR"))
                    grids, _ = consume_charge_grids(stream, grid, len(parent), spinor=spinor)
                else:
                    grids = None
                    first_value = next(line.split()[0] for line in stream if line.strip())
                    if not math.isfinite(float(first_value)):
                        raise ValueError("invalid_grid_data")
        except (IndexError, StopIteration, ValueError, ParseError) as exc:
            if str(exc).startswith("chgcar_"):
                raise ValueError("vasp_" + str(exc)) from exc
            raise ValueError("vasp_chgcar_geometry_or_grid_header_invalid") from exc
        if grids is not None and grids != (4 if spinor else int(incar.get("ISPIN", 1))):
            raise ValueError("vasp_chgcar_spin_grid_count_mismatch")
        if (list(parent.symbols) != [site.specie.symbol for site in structure.structure]
                or not np.allclose(parent.cell.array, structure.structure.lattice.matrix, rtol=0, atol=1e-6)):
            raise ValueError("vasp_chgcar_cell_or_species_mismatch")
        scaled: Callable[[bool], NDArray[np.float64]] = parent.get_scaled_positions
        delta = scaled(False) - structure.structure.frac_coords
        if np.any(abs(delta - np.rint(delta)) > 1e-5):
            raise ValueError("vasp_chgcar_geometry_mismatch")
    return observed


def _setting_text(value: object) -> str:
    # Pymatgen represents noncollinear MAGMOM as one xyz list per atom.
    if isinstance(value, (list, tuple)):
        return " ".join(_setting_text(item) for item in value)
    return str(value)


def _execution_conflicts(summary: dict[str, Any]) -> list[str]:
    conflicts = summary.get("method_check", {}).get("conflicts", ())
    issues = set(summary.get("terminal_energy_review", {}).get("blockers", []))
    if summary.get("kpoints", {}).get("status") == "mismatch":
        issues.add("outcar_kpoints_mismatch")
    issues.update("effective_setting_mismatch:" + item["tag"] for item in conflicts)
    return sorted(issues)


def _native_method_observation(workdir: Path, family: str, prepared: dict[str, Any], summary: dict[str, Any],
                               contents: dict[str, bytes], *, scientific_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Report evidence for a single run without assigning series or scientific qualification."""
    blockers = _execution_conflicts(summary)
    result: dict[str, Any] = {
        "task_family": family, "blockers": blockers, "qualification_ceiling": "not_qualified",
    }
    incar = prepared.get("incar_tags") or {}
    trajectory: dict[str, Any] = {}
    if family == "aimd" and contents.get("OUTCAR"):
        from chem_compute_vasp.aimd_trajectory import aimd_method_tags, analyze_collected_aimd

        trajectory = analyze_collected_aimd(workdir, incar, contents, summary)
        result["trajectory"] = trajectory
        blockers.extend(trajectory["blockers"])
        incar = aimd_method_tags(incar, trajectory)
    if prepared.get("parent_geometry"):
        result["parent_geometry"] = prepared["parent_geometry"]
    if not contents.get("OUTCAR"):
        blockers.append("specialized_verified_outcar_bytes_unavailable")
    elif (not summary["completed"] or summary.get("truncated") or summary["error_markers"]
          or summary["run_header_count"] > 1):
        blockers.append("specialized_output_incomplete")
    elif not summary["electronic_cycles"]["all_cycles_converged"]:
        blockers.append("specialized_electronic_cycles_unverified")
    if not incar:
        blockers.append("specialized_prepared_incar_unavailable")
    elif contents.get("OUTCAR"):
        from chem_compute_vasp.calculation_analysis import compare_outcar_method

        tags = {key: _setting_text(value) for key, value in incar.items()}
        readback: dict[str, Any] = {"details": {}, "blockers": [], "warnings": []}
        with TextIOWrapper(BytesIO(contents["OUTCAR"]), errors="replace") as lines:
            compare_outcar_method(lines, tags, readback)
        result.update(readback["details"], method_readback_warnings=readback["warnings"])
        blockers.extend(item for item in readback["blockers"] if item not in blockers)
        if charge := prepared.get("defect_charge_evidence"):
            nelect = result["effective_settings"].get("NELECT")
            if nelect is None or not math.isclose(float(nelect), charge["expected_nelect"], abs_tol=1e-6):
                blockers.append("defect_executed_nelect_unverified")
        if family == "constant_potential":
            result["constant_potential_verified"] = False
            if "EFERMI_REF" not in result["effective_settings"]:
                blockers.append("constant_potential_reference_readback_missing")
    if family in _RELAXATION_FAMILIES:
        if not contents.get("CONTCAR"):
            blockers.append("collected_final_geometry_unavailable")
        elif contents.get("POSCAR") and contents.get("OUTCAR"):
            from chem_compute_vasp.calculation_analysis import (
                _check_relaxation_geometry,
                compare_geometry_text,
            )

            step = dict(summary.get("final_ionic_step") or {})
            if not step.get("force_table_is_final") or not step.get("force_table_complete"):
                blockers.append("final_geometry_force_frame_unavailable")
            else:
                initial, final = (contents[name].decode("utf-8") for name in ("POSCAR", "CONTCAR"))
                variable_cell = incar.get("ISIF") in {3, 4, 5, 6, 7, 8}
                # Parse only in-memory identity rules. Reading external parent
                # paths belongs to the separate, source-bound assessment.
                rules = {k: v for k, v in (scientific_spec or {}).items()
                         if k in {"bonds", "hydrogen_owners", "adsorbate_indices_1based", "surface_contact"}}
                if "surface_contact" in rules and scientific_spec and "periodic_boundary_flags" in scientific_spec:
                    rules["periodic_boundary_flags"] = scientific_spec["periodic_boundary_flags"]
                geometry = compare_geometry_text(initial, final, rules, allow_cell_change=variable_cell)
                result["endpoint_identity"] = classify_endpoint(geometry, scientific_spec or {})
                result["endpoint_identity"].update(
                    reference_sha256=hashlib.sha256(contents["POSCAR"]).hexdigest(),
                    source_poscar_sha256=hashlib.sha256(contents["CONTCAR"]).hexdigest(),
                )
                if rules:
                    result["endpoint_checks"] = geometry
                blockers.extend(geometry["blockers"])
                blockers.extend(_check_relaxation_geometry(step, initial, final, allow_cell_change=variable_cell))
                result["final_geometry"] = {key: step.get(key) for key in (
                    "ionic_iteration", "input_geometry_matches", "input_cell_matches", "cell_source",
                    "max_position_delta_ang",
                )}
        else:
            blockers.append("collected_force_frame_or_prepared_poscar_unavailable")
        if "EDIFFG" in incar and contents.get("OUTCAR"):
            stop = ionic_stop_check(float(incar["EDIFFG"]), summary["ionic_stop"], summary)
            result["ionic_stop"] = stop
            blockers.extend(stop["blockers"])
        else:
            blockers.append("recorded_ionic_stop_unavailable")
        if family == "dimer":
            result["next_scientific_step"] = "Match a TS frequency calculation to the final saddle geometry."
        if not blockers:
            final_bytes = contents["CONTCAR"]
            result["frequency_child_source"] = {
                "artifact_name": "CONTCAR",
                "task_family": "ts_frequency" if family == "dimer" else "frequency",
                "vasp_parent_geometry": {
                    "sha256": hashlib.sha256(final_bytes).hexdigest(), "bytes": len(final_bytes),
                },
            }
    if family in _FREQUENCY_FAMILIES and contents.get("OUTCAR"):
        if parent := prepared.get("parent_geometry"):
            geometry_blockers = _frequency_parent_geometry(summary.get("initial_geometry"), contents.get("POSCAR"), parent)
            result["parent_geometry_matches_output"] = not geometry_blockers
            blockers.extend(geometry_blockers)
        mode_count = summary["frequency_mode_count"]
        imaginary_count = summary["frequency_imaginary_mode_count"]
        result.update(mode_count=mode_count, imaginary_count=imaginary_count,
                      imaginary_frequencies_cm1=summary["frequency_imaginary_modes_cm1"])
        expected = prepared.get("expected_frequency_modes")
        if not mode_count:
            blockers.append("frequency_modes_missing")
        elif expected is None or mode_count != expected:
            blockers.append("frequency_mode_count_unverified")
        result["expected_mode_count"] = expected
        blockers.extend(summary.get("frequency_mode_blockers", []))
        if summary.get("frequency_zero_mode_count") and "zero_frequency_requires_explicit_method" not in blockers:
            blockers.append("zero_frequency_requires_explicit_method")
        if family == "ts_frequency" and imaginary_count != 1:
            blockers.append("single_saddle_imaginary_mode_required")
        elif imaginary_count and family != "ts_frequency":
            blockers.append("imaginary_modes_require_stability_review")
    if family == "aimd" and not blockers and trajectory.get("trajectory_segment_parameters"):
        result["trajectory_handoff"] = {
            "segment": {
                **trajectory["trajectory_segment_parameters"],
                "path": str(workdir / "XDATCAR"), "thermo_path": str(workdir / "OSZICAR"),
                "log_path": str(workdir / "OUTCAR"),
            },
            "source_sha256": {name: hashlib.sha256(contents[name]).hexdigest()
                              for name in ("XDATCAR", "OSZICAR", "OUTCAR")},
        }
    result["status"] = "partial" if blockers else "observed"
    return result


def _frequency_parent_geometry(
    observed: dict[str, Any] | None, poscar: bytes | None, parent: dict[str, Any],
) -> list[str]:
    from chem_compute_vasp.calculation_analysis import frequency_reference_blockers

    if not poscar or len(poscar) != parent["bytes"] or hashlib.sha256(poscar).hexdigest() != parent["sha256"]:
        return ["frequency_parent_input_hash_mismatch"]
    if not observed or observed["cell_ang"] is None or observed["positions_direct"] is None:
        return ["frequency_parent_executed_geometry_unavailable"]
    return frequency_reference_blockers(observed, poscar.decode("utf-8"))


def _static_parent_observation(prepared: dict[str, Any], contents: dict[str, bytes],
                               summary: dict[str, Any]) -> dict[str, Any]:
    from chem_compute_vasp.calculation_analysis import (
        _check_relaxation_geometry,
        compare_geometry_text,
        compare_outcar_method,
    )

    parent = prepared["parent_geometry"]
    blockers = _execution_conflicts(summary)
    step = dict(summary.get("final_ionic_step") or {})
    if not contents.get("OUTCAR") or not contents.get("POSCAR") or not step.get("force_table_is_final"):
        blockers.append("static_parent_final_force_geometry_unavailable")
    else:
        poscar = contents["POSCAR"]
        if len(poscar) != parent["bytes"] or hashlib.sha256(poscar).hexdigest() != parent["sha256"]:
            blockers.append("static_parent_input_hash_mismatch")
        initial = poscar.decode("utf-8")
        blockers.extend(_check_relaxation_geometry(step, initial, initial, allow_cell_change=False))
        if final := contents.get("CONTCAR"):
            blockers.extend(compare_geometry_text(initial, final.decode("utf-8"), {})["blockers"])
            blockers.extend(_check_relaxation_geometry(
                dict(summary["final_ionic_step"]), initial, final.decode("utf-8"), allow_cell_change=False))
        readback: dict[str, Any] = {"details": {}, "blockers": [], "warnings": []}
        tags = {key: _setting_text(value) for key, value in prepared["incar_tags"].items()}
        with TextIOWrapper(BytesIO(contents["OUTCAR"]), errors="replace") as lines:
            compare_outcar_method(lines, tags, readback)
        blockers.extend(readback["blockers"])
        effective = readback["details"]["effective_settings"]
        if "NSW" in effective and effective["NSW"] != "0":
            blockers.append("static_parent_executed_with_ionic_steps")
    if (not summary["completed"] or not summary["source_unchanged"] or summary["truncated"]
            or summary["error_markers"] or summary["run_header_count"] > 1
            or not summary["electronic_cycles"]["all_cycles_converged"]):
        blockers.append("static_parent_executed_evidence_incomplete")
    return {"status": "partial" if blockers else "observed", "blockers": list(dict.fromkeys(blockers)),
            "parent_geometry": parent, "outcar_sha256": summary["source_sha256"],
            "max_position_delta_ang": step.get("max_position_delta_ang")}


class VaspProjectEngine(NativeProjectEngine):
    engine_id = "vasp"
    adapter_version = "chem.compute.vasp.native-project.v1"
    analysis_version = "vasp.output.real_directory.v2.native-method.v8"
    analysis_reads_bytes = True
    analysis_input_files = ("POSCAR",)
    capabilities: ClassVar[dict[str, Any]] = {
        "input_mode": "complete_local_native_bundle",
        "supported_task_families": sorted(_NATIVE_FAMILIES | {"single_point", "optimization"}),
        "recovery_modes": ["original", "final_geometry"],
        "limitations": ["Requires POSCAR, INCAR, POTCAR and either KPOINTS or explicit INCAR KSPACING; POTCAR content is never returned.",
            "Remote VASPKIT POTCAR generation and specialized NEB/restart workflows retain the existing MCP adapter.",
            "Engine software availability is not established by registration."],
    }

    def call(self, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
        plan = (arguments.get("_project_preparation_plan") or {}).get("check", {})
        if action in {"submit", "collect", "analyze"} and plan.get("prepared_task_family") not in {
            None, _project_family(arguments)
        }:
            return {"status": "blocked", "blockers": ["vasp_task_family_changed_check_stale"], "can_submit": False}
        if action == "collect" and not arguments.get("artifact_names"):
            arguments = {**arguments,
                         "artifact_names": [*_BASE_OUTPUTS, *_FAMILY_OUTPUTS.get(_project_family(arguments), ())]}
        return super().call(action, arguments)

    @staticmethod
    def _source_directory(arguments: Any) -> Path | None:
        if arguments.get("source_directory"):
            return project_source(arguments, arguments["source_directory"])
        selected = arguments.get("input_path") or arguments.get("input_file")
        return project_source(arguments, selected).parent if selected else None

    def sources(self, arguments: Any) -> Any:
        root = self._source_directory(arguments)
        if root is None:
            raise ValueError("vasp_source_directory_or_poscar_required")
        selected = arguments.get("input_path") or arguments.get("input_file")
        files = {name: root / name for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")}
        # The restored plan's input_file is the sealed basename, not a new
        # project-root source. An explicit input_path still selects a structure.
        if selected and not (arguments.get("source_directory") and not arguments.get("input_path")
                             and selected == "POSCAR" and arguments.get("_project_preparation_plan")):
            structure = project_source(arguments, selected)
            if structure.name not in {"POSCAR", "CONTCAR"} and structure.suffix.lower() not in {".vasp", ".poscar"}:
                raise ValueError("vasp_selected_native_structure_required")
            files["POSCAR"] = structure
        if not files["POTCAR"].is_file():
            raise ValueError("native_vasp_remote_potcar_preparation_not_connected_supply_complete_local_bundle")
        for value in arguments.get("input_paths") or []:
            path = project_source(arguments, value)
            if path.name in files and path != files[path.name]:
                raise ValueError("input_basename_conflict")
            if path.name == "KPOINTS" and not path.is_file():
                raise ValueError("vasp_native_input_missing:KPOINTS")
            files[path.name] = path
        if not files["KPOINTS"].exists() and not files["KPOINTS"].is_symlink():
            del files["KPOINTS"]
        return files

    def check(self, contents: Any, arguments: Any) -> Any:
        from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

        required = {"POSCAR", "INCAR", "POTCAR"}
        blockers = ["vasp_native_input_missing:" + name for name in sorted(required - contents.keys())]
        if blockers:
            return {"blockers": blockers}
        structure = Poscar.from_str(contents["POSCAR"].decode("utf-8"))
        incar = Incar.from_str(contents["INCAR"].decode("utf-8"))
        scientific_spec = arguments.get("scientific_spec") or {}
        if not isinstance(scientific_spec, dict) or not isinstance(scientific_spec.get("require_kspacing", False), bool):
            raise ValueError("vasp_scientific_spec_invalid")
        prediction = None
        if "KPOINTS" in contents:
            if scientific_spec.get("require_kspacing"):
                raise ValueError("incar_kspacing_requires_absent_kpoints")
            kpoints = Kpoints.from_str(contents["KPOINTS"].decode("utf-8"))
        else:
            if "KSPACING" not in incar:
                return {"blockers": ["vasp_native_input_missing:KPOINTS"]}
            kpoints = None
            source = self._source_directory(arguments) if arguments.get("project_root") else None
            for directory in (Path(arguments["workdir"]), source):
                if directory and ((directory / "KPOINTS").exists() or (directory / "KPOINTS").is_symlink()):
                    raise ValueError("incar_kspacing_requires_absent_kpoints")
            prediction = native_spacing_prediction(
                contents["INCAR"], structure.structure.lattice.matrix.tolist(), structure.structure.frac_coords.tolist(),
            )
            flags = periodic_flags(scientific_spec.get("periodic_boundary_flags"))
            if flags:
                blockers.extend(grid_problems(flags, prediction["mesh"], prediction["shift"]))
        potential = parse_potcar_metadata_bytes(contents["POTCAR"])
        if potential["symbols"] != structure.site_symbols or potential["dataset_end_count"] != len(structure.site_symbols):
            blockers.append("potcar_order_or_dataset_count_mismatch")
        if int(incar.get("IMAGES", 0)):
            blockers.append("neb_requires_existing_specialized_project_handler")
        family = _project_family(arguments, incar=incar)
        if family == "unspecified":
            blockers.append("explicit_task_family_required")
        elif family not in _NATIVE_FAMILIES:
            blockers.append("native_vasp_project_task_family_not_connected")
        family_outputs = _FAMILY_OUTPUTS.get(family, ())
        conflicts = contents.keys() & (set((*_BASE_OUTPUTS, *_ELECTRONIC_OUTPUTS, *family_outputs)) - _ELECTRONIC_INPUTS)
        if conflicts:
            blockers.append("vasp_prepared_input_conflicts_with_output:" + ",".join(sorted(conflicts)))
        parent_inputs = _electronic_inputs(contents, arguments, incar, structure, kpoints, family)
        parent_geometry = check_parent_geometry(contents["POSCAR"], scientific_spec.get("vasp_parent_geometry"))
        charge_evidence = (_defect_charge_evidence(contents, scientific_spec, incar, structure)
                           if family == "defect" else {})
        method_errors = _native_method_blockers(family, incar, structure, arguments)
        expected_modes = None
        displacement = None
        warnings: list[str] = []
        if family in _FREQUENCY_FAMILIES:
            if structure.selective_dynamics is None:
                expected_modes = 3 * len(structure.structure)
            elif incar.get("IBRION") in {5, 6}:
                from chem_compute_vasp.force_metrics import displacement_review

                displacement = displacement_review(contents["POSCAR"].decode(), str(incar["IBRION"]))
                for reason in displacement["blockers"]:
                    # A standalone Cartesian Hessian need not match a relaxation
                    # subspace. Do not infer a parent from flags alone.
                    if not parent_geometry and reason == "cartesian_hessian_differs_from_relaxation_subspace":
                        warnings.append(reason)
                    else:
                        method_errors.append(reason)
                if displacement["requested_components"] and incar["IBRION"] == 5:
                    expected_modes = displacement["requested_components"]
            declared_modes = scientific_spec.get("expected_frequency_modes")
            if declared_modes is not None:
                if (type(declared_modes) is not int or not 1 <= declared_modes <= 3 * len(structure.structure)
                        or (expected_modes is not None and declared_modes != expected_modes)):
                    method_errors.append("frequency_expected_mode_count_inconsistent_with_structure")
                else:
                    expected_modes = declared_modes
        checker = None
        if family in _RELAXATION_FAMILIES:
            checker = check_relax
        elif family in {"static", "dos", "band", "bader", "elf", "locpot", "charge_post"}:
            checker = check_static
        if checker:
            task_family_check = checker(
                Path(arguments["workdir"]), {key: str(value) for key, value in incar.items()}, {},
                {"failure_class": "not_enough_output"}, "preflight")
        else:
            task_family_check = {"blockers": [], "warnings": [], "details": {}}
        if displacement:
            task_family_check["details"]["displacement_review"] = displacement
            task_family_check["warnings"].extend(warnings)
        if prediction:
            task_family_check["details"]["sampling_review"] = prediction
        elif "KSPACING" in incar:
            style = kpoints.style.name
            regular = style in {"Gamma", "Monkhorst"} and kpoints.num_kpts == 0
            sampling = kspacing_review(incar, {
                "mode": "Line-mode" if style == "Line_mode" else style,
                "mesh": list(kpoints.kpts[0]) if regular else None,
                "shift": list(kpoints.kpts_shift) if regular else None,
            })
            if sampling:
                task_family_check["details"]["sampling_review"] = sampling
                task_family_check["warnings"].append(sampling["code"])
                warnings.append(sampling["code"])
        task_family_check["blockers"].extend(method_errors)
        blockers.extend(task_family_check.get("blockers") or [])
        resources = resource_blockers(arguments)
        if not valid_stack_limit(arguments.get("stack_limit")):
            resources.append("stack_limit_invalid")
        if not resources and not arguments.get("remote_workdir"):
            resources.append("explicit_remote_workdir_required")
        script = self.script(arguments, require_kspacing=prediction is not None) if not resources else None
        return {"blockers": blockers, "warnings": warnings, "can_submit": not blockers and not resources,
                "configuration_blockers": resources, "engine_adapter_version": self.adapter_version,
                "input_file": "POSCAR", "atom_count": len(structure.structure),
                "task_family_check": task_family_check,
                "prepared_task_family": family,
                "task_family_source": "INCAR" if str(arguments.get("task_family") or "default").lower() == "default"
                else "explicit",
                "expected_frequency_modes": expected_modes,
                "parent_artifact_inputs": parent_inputs,
                "parent_geometry": parent_geometry,
                "defect_charge_evidence": charge_evidence,
                "species": structure.site_symbols, "incar_tags": dict(incar),
                "kpoints_style": prediction["centering"] if prediction else str(kpoints.style),
                **({"require_kspacing": True} if prediction else {}),
                "potential_metadata": {key: potential[key] for key in ("symbols", "dataset_end_count", "potential_family")},
                "slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest() if script else None}

    def script(self, arguments: Any, *, require_kspacing: bool | None = None) -> Any:
        resources = arguments["resources"]
        name = str(arguments.get("job_name") or arguments["task_id"])
        module = str(arguments.get("module") or os.environ.get("CHEM_COMPUTE_VASP_MODULE") or "")
        executable = str(arguments.get("executable") or os.environ.get("CHEM_COMPUTE_VASP_EXECUTABLE") or "vasp_std")
        if require_kspacing is None:
            check = (arguments.get("_project_preparation_plan") or {}).get("check", {})
            require_kspacing = check.get("require_kspacing") is True
        script = render_vasp_slurm_script(workdir=arguments["remote_workdir"], job_name=name,
            partition=resources["partition"], node="", runtime=resources, module=module, executable=executable,
            require_kspacing=require_kspacing)
        script = script.replace("#SBATCH --nodelist=\n", "")
        script = script.replace("set -euo pipefail\n", "\n".join([
            *(["#SBATCH --exclusive"] if resources.get("exclusive") is True else []),
            f"#SBATCH --mem={str(resources['mem']).upper().removesuffix('B')}", "#SBATCH --output=vasp.out",
            "#SBATCH --error=vasp.err", "set -euo pipefail", ""]))
        if not module:
            script = script.replace("module load \n", "")
        launcher = str(arguments.get("launcher") or "srun")
        if launcher not in {"srun", "mpirun"}:
            raise ValueError("launcher_must_be_srun_or_mpirun")
        launch = [launcher]
        if launcher == "srun" and arguments.get("mpi_type"):
            launch.append("--mpi=" + arguments["mpi_type"])
        if launcher == "mpirun":
            launch.extend(["-np", str(resources["ntasks"])])
        launch.append(executable)
        script = script.replace("srun " + executable, launch_limits(arguments.get("stack_limit"), executable)
                                + " ".join(quote_linux(value) for value in launch))
        if arguments.get("mpi_library"):
            script = script.replace("set -euo pipefail\n", "set -euo pipefail\nexport I_MPI_PMI_LIBRARY=" + quote_linux(arguments["mpi_library"]) + "\n")
        return script

    def output_names(self, arguments: Any) -> Any:
        plan = (arguments.get("_project_preparation_plan") or {}).get("check", {})
        parent_inputs = plan.get("parent_artifact_inputs", {})
        family_outputs = _FAMILY_OUTPUTS.get(_project_family(arguments), ())
        return sorted(set((*_BASE_OUTPUTS, *_ELECTRONIC_OUTPUTS, *family_outputs)) - parent_inputs.keys())

    def log_names(self, arguments: Any) -> Any:
        return ["OSZICAR", "OUTCAR", "vasp.out", "vasp.err"]

    def recovery_artifact_name(self, arguments: Any) -> Any:
        return "CONTCAR"

    def recover_geometry(self, arguments: dict[str, Any], source: dict[str, Any],
                         record: dict[str, Any]) -> dict[str, Any]:
        family = _project_family(source)
        if family == "aimd" and "incar_overrides" in arguments:
            return {"status": "blocked", "blockers": ["aimd_continuation_cannot_change_relaxation_settings"],
                    "can_submit": False}
        if family == "dimer":
            return {"status": "blocked", "blockers": ["dimer_continuation_requires_verified_mode_vector"],
                    "can_submit": False}
        return super().recover_geometry(arguments, source, record)

    def adjust_recovery_inputs(self, inputs: Any, arguments: Any) -> Any:
        from chem_compute_vasp.calculation_analysis import (
            adjust_relaxation_incar,
            relaxation_overrides,
        )

        raw, changes = adjust_relaxation_incar(inputs["INCAR"], relaxation_overrides(arguments))
        return {**inputs, "INCAR": raw}, changes

    def final_geometry_inputs(self, inputs: Any, output: Any, arguments: Any) -> Any:
        import numpy as np
        from pymatgen.io.vasp.inputs import Incar, Poscar

        original = Poscar.from_str(inputs["POSCAR"].decode("utf-8"))
        observed_bytes = output.read_bytes()
        observed = Poscar.from_str(observed_bytes.decode("utf-8"))
        if ([str(site.specie) for site in original.structure] !=
            [str(site.specie) for site in observed.structure]):
            raise ValueError("vasp_final_geometry_site_mapping_mismatch")
        if (not np.isfinite(observed.structure.cart_coords).all()
            or not np.isfinite(observed.structure.lattice.matrix).all()
            or observed.structure.volume <= 0):
            raise ValueError("vasp_final_geometry_invalid")
        # CONTCAR preserves VASP's site order. A geometry continuation must
        # preserve its selective-dynamics mask as well as the element order.
        original_mask = (np.asarray(original.selective_dynamics, dtype=bool)
                         if original.selective_dynamics is not None
                         else np.ones((len(original.structure), 3), dtype=bool))
        observed_mask = (np.asarray(observed.selective_dynamics, dtype=bool)
                         if observed.selective_dynamics is not None
                         else np.ones((len(observed.structure), 3), dtype=bool))
        if not np.array_equal(original_mask, observed_mask):
            raise ValueError("vasp_final_geometry_constraints_changed")
        incar = Incar.from_str(inputs["INCAR"].decode("utf-8"))
        if _project_family(arguments) == "aimd":
            velocities = np.asarray(observed.velocities, dtype=float)
            if velocities.shape != (len(observed.structure), 3) or not np.isfinite(velocities).all():
                raise ValueError("aimd_continuation_requires_collected_ionic_velocities")
            if incar.get("ISIF") in {3, 4, 5, 6, 7, 8}:
                raise ValueError("aimd_variable_cell_continuation_requires_specialized_lattice_state")
            if not np.allclose(original.structure.lattice.matrix, observed.structure.lattice.matrix,
                               rtol=0, atol=1e-6):
                raise ValueError("aimd_fixed_cell_continuation_cell_changed")
        if (int(incar.get("ISTART", 0)) > 0 or int(incar.get("ICHARG", 2)) in {1, 11}
            or incar.get("LPARD", False)
            or set(inputs) & {"WAVECAR", "CHGCAR", "WAVEDER", "TMPCAR"}):
            raise ValueError("vasp_final_geometry_electronic_restart_requires_specialized_route")
        return {**inputs, "POSCAR": observed_bytes}

    def progress(self, logs: Any, arguments: Any) -> Any:
        from chem_compute_vasp.calculation_analysis import incar_values
        from chem_compute_vasp.oszicar_electronic import parse_oszicar_electronic_history

        texts = {item["name"]: item.get("text", "") for item in logs}
        oszicar: dict[str, Any] = next((item for item in logs if item.get("name") == "OSZICAR"), {})
        history = {"status": "unavailable", "reason": "oszicar_not_observed"}
        if oszicar.get("status") == "observed":
            text = texts.get("OSZICAR", "")
            if not text:
                history["reason"] = "oszicar_empty"
            elif oszicar.get("truncated"):
                history["reason"] = "oszicar_tail_requires_complete_header"
            else:
                # The source-bound parser accepts verified artifacts, not raw
                # text. Materialize only this bounded observation temporarily;
                # an empty/partial log must never prevent the log view itself.
                data = text.encode("utf-8")
                parent = arguments.get("evidence_root") or os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
                with TemporaryDirectory(prefix="vasp-log-observation-", dir=parent) as directory:
                    path = Path(directory) / "OSZICAR"
                    path.write_bytes(data)
                    artifact = ArtifactReceipt(artifact_id="workbench-oszicar-observation",
                        uri=str(path), sha256=hashlib.sha256(data).hexdigest(), byte_size=len(data),
                        media_type="text/plain", role="observation")
                    try:
                        history = parse_oszicar_electronic_history(artifact)
                    except ValueError as exc:
                        history = {"status": "unavailable", "reason": str(exc)}
        return {"status": "observed", "percentage": None, "electronic_history": history,
                "source_files": [{key: item[key] for key in ("name", "tail_sha256", "mtime_ns", "truncated") if key in item} for item in logs],
                "observed_incar": incar_values(texts.get("OUTCAR", ""))}

    def parse(self, workdir: Path, arguments: Any) -> Any:
        contents = arguments.get("_analysis_bytes") or {}
        family = _project_family(arguments)
        prepared = (arguments.get("_project_preparation_plan") or {}).get("check", {})
        bound_static = family == "static" and bool(prepared.get("parent_geometry"))
        log = OutcarSettings()
        review = (
            family in _RELAXATION_FAMILIES | _FREQUENCY_FAMILIES | {"static", "dos", "band"}
            and bool(contents.get("OUTCAR")) and bool(prepared.get("incar_tags"))
        )
        xml = XmlSettings()
        package = parse_vasp_real_output_directory(
            VaspRealOutputDirectoryRequest(
                task_id=arguments["task_id"], run_label=workdir.name, output_directory=str(workdir),
            ),
            contents=contents, method_out=xml if review else None,
        )
        payload = package.model_dump(mode="json")
        grid = OutcarGrid()

        summary = stream_outcar_summary(
            workdir / "OUTCAR", poscar_path=workdir / "POSCAR", contents=contents.get("OUTCAR"),
            capture_relaxation_step=(family in _RELAXATION_FAMILIES or bound_static) and bool(contents.get("OUTCAR")),
            capture_initial_geometry=family in _FREQUENCY_FAMILIES and bool(prepared.get("parent_geometry")),
            observe=log.consume if review else None, grid_observer=grid,
        )
        scalars = project_endpoint_scalars(
            summary, prepared_settings=prepared.get("incar_tags") if family in _FREQUENCY_FAMILIES else None,
        )
        analysis = {**scalars, "outcar_summary": summary,
            "convergence": payload["parsed_result"]["data"].get("convergence_summary"),
            "scientific_warnings": list(payload.get("parser_quality_gate", {}).get("blockers") or []),
            "qualification_ceiling": "not_qualified"}
        if contents.get("OUTCAR"):
            prediction = prepared.get("task_family_check", {}).get("details", {}).get("sampling_review")
            source = "INCAR.KSPACING" if prepared.get("require_kspacing") else "KPOINTS" if prepared.get("kpoints_style") else None
            summary["kpoints"] = grid.compare(prediction, source)
            summary["kpoints"]["comparison_basis"] = "prepared_plan" if source else None
        if review:
            from chem_compute_vasp.calculation_analysis import check_executed_method

            tags = {key: _setting_text(value) for key, value in prepared["incar_tags"].items()}
            summary["method_check"] = check_executed_method(tags, log, summary["ionic_settings"], xml.snapshot())
        terminal_families = _RELAXATION_FAMILIES | {"static", "frequency", "ts_frequency", "dos", "band"}
        if contents.get("OUTCAR") and family in terminal_families:
            # Only compare retained bytes. A local sibling may belong to another run.
            parsed_xml = payload["parsed_result"]["data"]["vasprun_summary"]
            companion = parsed_xml if contents.get("vasprun.xml") and parsed_xml.get("xml_valid") else None
            history = OszicarSteps(live=True)
            if raw := contents.get("OSZICAR"):
                with TextIOWrapper(BytesIO(raw), errors="replace") as lines:
                    history.consume(lines)
            stage = "relax" if family in _RELAXATION_FAMILIES else "static"
            if family in _FREQUENCY_FAMILIES:
                stage = "frequency"
            step_index = summary.get("last_ionic_iteration") or summary["electronic_cycles"]["cycles"]
            energy = terminal_energy_review(summary, companion, history.result(), stage, step_index)
            if raw and (not raw.endswith(b"\n") or history.pending or history.segment != 1 or not history.steps):
                energy["blockers"].append("oszicar_final_cycle_unverified")
            summary["terminal_energy_review"] = energy
        analysis["scientific_warnings"].extend(_execution_conflicts(summary))
        if analysis.get("scalar_scope") == "finite_difference_series":
            analysis["scientific_warnings"].append("vasp_finite_difference_no_endpoint")
        if family not in {"static", "band", "dos", "charge_post", "bader", "elf", "locpot"}:
            observation = _native_method_observation(
                workdir, family, prepared, summary, contents, scientific_spec=arguments.get("scientific_spec"))
            analysis["specialized_observation"] = observation
            if "endpoint_identity" in observation:
                analysis["endpoint_identity"] = observation["endpoint_identity"]
                analysis["original_species_metric_eligible"] = False
                analysis["scientific_warnings"].extend(
                    observation.get("endpoint_checks", {}).get("blockers", [])
                )
        if "kpoints" in summary:
            analysis["kpoints"] = summary.pop("kpoints")
        if bound_static:
            analysis["parent_geometry_observation"] = _static_parent_observation(prepared, contents, summary)
        if review:
            analysis["method_check"] = summary.pop("method_check")
        summary.pop("initial_geometry", None)
        if step := summary.get("final_ionic_step"):
            step.pop("positions_ang", None)
            step.pop("input_positions_direct", None)
        geometry = workdir / "CONTCAR"
        snapshot = contents.get("CONTCAR")
        if ("_analysis_bytes" not in arguments and not geometry.is_symlink()
                and geometry.is_file() and geometry.stat().st_size <= 2_000_000):
            snapshot = geometry.read_bytes()
        structures = ([{"role": "observed", "format": "vasp", "source_name": "CONTCAR",
                        "data": snapshot.decode("utf-8")}]
                      if snapshot and len(snapshot) <= 2_000_000 else [])
        return {"status": "analyzed", "result": payload, "details": {"analysis": payload},
                "analysis_result": analysis,
                "visualization_structures": structures,
                "output_parsed": True, "parser_contract": "vasp.output.real_directory.v2",
                "warnings": payload.get("limitations", [])}
