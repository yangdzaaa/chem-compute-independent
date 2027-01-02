"""Existing output summaries and explicit convergence evaluation."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from chem_compute_vasp.calculation_analysis import (
    check_executed_method,
    incar_values,
    recovered_force_endpoint,
    terminal_geometry_review,
)
from chem_compute_vasp.diagnostic_trends import summarize_output_trends
from chem_compute_vasp.execution_settings import OutcarSettings, within_print_resolution
from chem_compute_vasp.input_validation import int_or_none as int_or_none
from chem_compute_vasp.live_log import OszicarLocations
from chem_compute_vasp.terminal_energy import (
    oszicar_conflicts,
    oszicar_matches,
    outcar_footer_conflicts,
    relaxation_cycle_conflicts,
    xml_conflicts,
)
from chem_compute_vasp.text_output import (
    ionic_stop_check,
    parse_poscar_summary_text,
    parse_runbook_summary,
    parse_vasp_stderr,
    stream_outcar_summary,
    stream_vasprun_summary,
)
from chem_mcp_shared import JsonDict, optional_string


def vasp_parse_outcar_summary(arguments: JsonDict, *, observe: Callable[[str], None] | None = None) -> JsonDict:
    from servers.vasp_parser_snapshots import (
        _remote_parser_result,
        _remote_parser_snapshot,
        live_observation_page,
        live_parser_result,
        local_vasp_parser_input,
        project_local_vasp_parser_result,
    )

    if "observation_page" in arguments:
        return live_observation_page(arguments)
    if arguments.get("incremental"):
        return live_parser_result(arguments, "OUTCAR")
    raw_path = str(arguments["path"])
    remote_path, transport_payload, remote_blocker = _remote_parser_snapshot(
        arguments, logical_name="OUTCAR"
    )
    if remote_blocker is not None:
        return remote_blocker
    if remote_path is not None and transport_payload is not None:
        local_payload = vasp_parse_outcar_summary(
            {"path": str(remote_path), "max_bytes": arguments.get("max_bytes")}
        )
        return _remote_parser_result(
            local_payload,
            raw_path=raw_path,
            transport_payload=transport_payload,
        )
    path, blocker = local_vasp_parser_input(raw_path, logical_name="OUTCAR")
    if blocker is not None:
        return blocker
    assert path is not None
    return project_local_vasp_parser_result(
        {
            "status": "ok",
            "path": str(path),
            **stream_outcar_summary(
                path,
                int(arguments.get("max_bytes") or 2_000_000),
                health_options=arguments.get("_health_options"),
                capture_relaxation_step=bool(arguments.get("_capture_site_geometry")),
                capture_initial_geometry=bool(arguments.get("_forecast_initial_geometry")),
                poscar_path=arguments.get("_poscar_path"),
                require_observed_lattice=arguments.get("_require_observed_lattice"),
                observe=observe,
            ),
        },
        raw_path=raw_path,
        path=path,
        logical_name="OUTCAR",
    )


def vasp_parse_vasprun(arguments: JsonDict) -> JsonDict:
    from servers.vasp_parser_snapshots import (
        _remote_parser_result,
        _remote_parser_snapshot,
        local_vasp_parser_input,
        project_local_vasp_parser_result,
    )

    raw_path = str(arguments["path"])
    compare = arguments.get("compare_local_outputs", False)
    if "force_groups" in arguments and not compare:
        return {"status": "BLOCK", "blockers": ["xml_force_groups_require_local_crosscheck"]}
    if compare and arguments.get("backend", "local") != "local":
        return {"status": "BLOCK", "blockers": ["xml_crosscheck_requires_local_outputs"]}
    remote_path, transport_payload, remote_blocker = _remote_parser_snapshot(
        arguments, logical_name="vasprun.xml"
    )
    if remote_blocker is not None:
        return remote_blocker
    if remote_path is not None and transport_payload is not None:
        local_payload = vasp_parse_vasprun(
            {"path": str(remote_path), "max_bytes": arguments.get("max_bytes"),
             "ionic_steps": arguments.get("ionic_steps")}
        )
        return _remote_parser_result(
            local_payload,
            raw_path=raw_path,
            transport_payload=transport_payload,
        )
    path, blocker = local_vasp_parser_input(raw_path, logical_name="vasprun.xml")
    if blocker is not None:
        return blocker
    assert path is not None
    steps = arguments.get("ionic_steps", [] if compare else None)
    sibling_inputs = tuple(
        path.parent / name for name in ("OUTCAR", "OSZICAR", "POSCAR", "CONTCAR", "INCAR")
    ) if compare else ()
    before = {item: _xml_source_stamp(item) for item in (path, *sibling_inputs)} if compare else {}
    payload = stream_vasprun_summary(path, int(arguments.get("max_bytes") or 2_000_000), ionic_steps=steps)
    if steps is not None:
        _xml_thermodynamic_evidence(payload)
    if compare:
        crosscheck = _compare_xml_outputs(path.parent, payload, arguments.get("force_groups", {}))
        changed = [item.name for item, stamp in before.items() if _xml_source_stamp(item) != stamp]
        payload["output_crosscheck"] = (
            {"status": "incomplete", "issues": ["sibling_artifacts_changed_during_crosscheck"], "changed_files": changed}
            if changed else crosscheck
        )
    payload.pop("method_settings", None)
    return project_local_vasp_parser_result(
        {"path": str(path), **payload},
        raw_path=raw_path,
        path=path,
        logical_name="vasprun.xml",
    )


def _xml_thermodynamic_evidence(payload: JsonDict) -> None:
    import math

    if payload["status"] != "ok" or not payload["last_complete_ionic_frame"]:
        return
    settings = payload["executed_ionic_settings"]
    sigma = settings.get("SIGMA")
    if settings.get("ISMEAR") == -1 and sigma is not None and sigma > 0:
        from scipy.constants import Boltzmann, electron_volt

        temperature = sigma / (Boltzmann / electron_volt)
        if math.isfinite(temperature):
            payload["electronic_smearing"] = {"scheme": "fermi_dirac", "sigma_ev": sigma,
                                              "electronic_temperature_k": temperature}
    if not settings.get("LEPSILON"):
        return
    import numpy as np

    frame = payload["last_complete_ionic_frame"]
    result = {"status": "unavailable", "source_sha256": payload["source_sha256"], "unit": "relative_permittivity"}
    payload["dfpt_dielectric"] = result
    electronic = np.asarray(frame.get("epsilon"))
    ionic = np.asarray(frame.get("epsilon_ion", np.zeros((3, 3))))
    if any(tensor.shape != (3, 3) or not np.allclose(tensor, tensor.T, atol=1e-6, rtol=0)
           for tensor in (electronic, ionic)):
        result["reason"] = "missing_or_nonsymmetric_dfpt_dielectric_tensor"
        return
    effective = electronic + ionic
    if (not np.isfinite(effective).all() or np.linalg.eigvalsh(effective).min() <= 0
            or np.linalg.eigvalsh(electronic).min() <= 0):
        result["reason"] = "nonpositive_dfpt_dielectric_tensor"
        return
    result.update(status="review", electronic_tensor=electronic.tolist(), scope="ion_clamped")
    if "epsilon_ion" in frame:
        result.update(ionic_tensor=ionic.tolist(), static_tensor=effective.tolist(), scope="electronic_plus_ionic")


def _xml_source_stamp(path: Path) -> tuple[int, ...] | None:
    try:
        stamp = path.stat()
    except OSError:
        return None
    return stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns


def _xml_outcar_frame_alignment(xml: JsonDict, source: JsonDict, issues: list[str]) -> JsonDict:
    """Compare evaluated frames directly. A later CONTCAR may instead be a proposed step."""
    import numpy as np
    from ase.geometry import find_mic

    frame = xml["last_complete_ionic_frame"]
    step = source.get("final_ionic_step") or {}
    species = xml.get("ordered_species") or []
    blocks = (source.get("initial_geometry") or {}).get("species_blocks") or []
    gaps = []
    if not species or not blocks:
        gaps.append("xml_outcar_atom_order_unverified")
    elif (sum(n for _, n in blocks) != len(species)
          or [symbol for symbol, n in blocks for _ in range(n)] != species):
        issues.append("xml_outcar_atom_order_mismatch")

    delta = None
    cell = np.asarray(frame.get("cell_angstrom"), dtype=float)
    lattice = np.asarray(step.get("cell_ang"), dtype=float)
    xyz = np.asarray(step.get("positions_ang"), dtype=float)
    fractional = np.asarray(frame.get("fractional_positions"), dtype=float)
    variable = xml["executed_ionic_settings"].get("ISIF") in {3, 4, 5, 6, 7, 8}
    if (cell.shape != (3, 3) or lattice.shape != cell.shape or not np.isfinite(cell).all()
            or not np.isfinite(lattice).all() or np.linalg.matrix_rank(cell) != 3
            or (variable and not step.get("cell_from_force_iteration"))):
        gaps.append("xml_outcar_final_cell_unverified")
    elif not np.allclose(cell, lattice, atol=2e-5, rtol=0):
        issues.append("xml_outcar_final_cell_mismatch")
    elif (not species or fractional.shape != (len(species), 3) or xyz.shape != fractional.shape
          or len(frame["forces_ev_per_angstrom"]) != len(species)
          or not np.isfinite(fractional).all() or not np.isfinite(xyz).all()):
        gaps.append("xml_outcar_final_positions_unverified")
    else:
        try:
            delta = float(np.max(find_mic(fractional @ cell - xyz, cell)[1]))
            if not np.isfinite(delta):
                raise ValueError
            if delta > 2e-5:
                issues.append("xml_outcar_final_positions_mismatch")
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            delta = None
            gaps.append("xml_outcar_final_positions_unverified")

    markers = source.get("electronic_cycles") or {}
    if (not frame["electronic_steps"] or markers.get("cycles") != frame["step"]
            or source.get("last_ionic_iteration") != frame["step"]):
        gaps.append("xml_outcar_cycle_sequence_unverified")
    if step.get("energy_footer_count") != 1:
        gaps.append("outcar_unique_ionic_footer_unverified")
    issues.extend(outcar_footer_conflicts(source))
    return {
        "scope": "last_complete_ionic_frame vs OUTCAR force table; not restart or convergence qualification",
        "status": "unverified" if issues or gaps else "matched",
        "issues": [*issues, *gaps],
        "xml_step": frame["step"], "outcar_step": step.get("ionic_iteration"),
        "outcar_force_table_line": step.get("force_table_line"),
        "outcar_energy_footer_line": step.get("energy_footer_line"),
        "max_position_delta_ang": delta,
        "outcar_last_cycle_ediff_reached": markers.get("last_cycle_converged"),
        "outcar_ionic_accuracy_marker": step.get("ionic_accuracy_reached"),
    }


def _compare_xml_outputs(directory: Path, xml: JsonDict, groups: JsonDict) -> JsonDict:
    import math

    import numpy as np
    from ase.geometry import find_mic
    from chem_compute_core.log_stream import scan_text_log
    from chem_compute_vasp.force_metrics import max_mobile_force, poscar_free_mask
    from chem_compute_vasp.live_log import OszicarSteps
    from chem_compute_vasp.periodic_sampling import OutcarGrid
    from pymatgen.io.vasp.inputs import Poscar

    frame = xml["last_complete_ionic_frame"]
    if xml["status"] != "ok" or frame is None:
        return {"status": "incomplete", "issues": ["xml_final_frame_unverified"]}
    issues = [f"vasprun_final_{error}" for error in xml.get("energy_value_errors", [])]
    digests = {"vasprun.xml": xml["source_sha256"]}
    settings = xml["executed_ionic_settings"]
    ediffg = settings.get("EDIFFG")
    static = settings.get("IBRION") == -1 or (
        settings.get("NSW") == 0 and settings.get("IBRION") is None
    )
    if static and settings.get("NSW") == 0 and frame["step"] != 1:
        issues.append("static_vasprun_step_count_mismatch")
    oszicar_steps = None
    active_force = None
    force_groups = {}
    method_check = None
    grid = OutcarGrid()
    try:
        log = OutcarSettings()
        source = stream_outcar_summary(directory / "OUTCAR", capture_relaxation_step=True, history_limit=1,
                                       project_lattice_forces=True, include_final_force_vectors=True, capture_initial_geometry=True,
                                       observe=log.consume, grid_observer=grid)
        xml_mesh = xml.get("kpoints_generation", {}).get("observed_mesh")
        if xml_mesh and grid.mesh and xml_mesh != grid.mesh:
            issues.append("xml_outcar_kpoints_mesh_mismatch")
        digests["OUTCAR"] = source["source_sha256"]
        incar_path = directory / "INCAR"
        declared = None
        duplicate_keys: set[str] = set()
        if incar_path.is_symlink():
            issues.append("incar_unavailable")
        elif incar_path.is_file():
            try:
                with incar_path.open("rb") as handle:
                    raw = handle.read(2_000_001)
                if len(raw) > 2_000_000:
                    raise ValueError("incar_too_large")
                digests["INCAR"] = hashlib.sha256(raw).hexdigest()
                declared = incar_values(raw.decode("utf-8"), conflicts=duplicate_keys)
            except (OSError, ValueError):
                issues.append("incar_unavailable")
        method_check = check_executed_method(declared, log, source["ionic_settings"], xml, duplicate_keys=duplicate_keys)
        for tag in sorted({item["tag"] for item in method_check["conflicts"]}):
            issues.append("method_setting_mismatch:" + tag)
        for key in ("NSW", "IBRION"):
            if key == "NSW" and "finite_difference_steps" in method_check:
                continue
            actual = source["ionic_settings"].get(key)
            if actual is not None and key in settings and actual != settings[key]:
                issues.append("xml_outcar_setting_mismatch:" + key)
        step = source["final_ionic_step"]
        if not source["source_unchanged"] or not source["completed"] or not step.get("force_table_is_final"):
            issues.append("outcar_final_force_frame_unverified")
        if source["error_markers"]:
            issues.append("outcar_runtime_error")
        if step.get("ionic_iteration") != frame["step"] or source["run_header_count"] > 1:
            issues.append("xml_outcar_ionic_step_mismatch")
        if source["last_electronic_iteration"] != frame["electronic_steps"]:
            issues.append("xml_outcar_electronic_step_mismatch")
        total = step.get("energies_ev", {}).get("free_energy_ev")
        if total is None or frame["free_energy_ev"] is None:
            issues.append("xml_outcar_final_toten_missing")
        if step.get("ionic_iteration") == frame["step"]:
            for conflict in xml_conflicts(step.get("energies_ev", {}), frame, "xml_outcar_final"):
                issues.append(conflict.replace("_energy_mismatch", "_toten_mismatch"))
        printed_forces = np.asarray(step.get("forces_ev_per_angstrom") or [])
        xml_forces = np.asarray(frame["forces_ev_per_angstrom"])
        if not printed_forces.size or not xml_forces.size or not step.get("force_table_is_final"):
            issues.append("xml_outcar_final_force_evidence_missing")
        elif printed_forces.shape != xml_forces.shape or not np.allclose(
            printed_forces, xml_forces, atol=2e-5, rtol=0,
        ):
            issues.append("xml_outcar_final_force_vectors_mismatch")
    except (OSError, ValueError, KeyError):
        source, step = {}, {}
        issues.append("outcar_unavailable")
    # Keep direct observations separate from the stricter whole-directory checks.
    alignment = _xml_outcar_frame_alignment(xml, source, issues)
    try:
        history = OszicarSteps(live=True)

        def consume_oszicar(block: str) -> None:
            lines = block.splitlines(keepends=True)
            if lines and not lines[-1].endswith("\n"):
                lines.pop()
                issues.append("oszicar_trailing_record_incomplete")
            history.consume(lines)

        identity = scan_text_log(directory / "OSZICAR", consume_oszicar)
        digests["OSZICAR"] = identity["source_sha256"]
        rows = history.result()["ionic_steps"]
        oszicar_steps = history.last_completed_cycle_electronic_steps
        if history.segment > 1:
            issues.append("oszicar_contains_restarted_segments")
        if history.pending:
            issues.append("oszicar_newer_electronic_cycle_pending")
        if oszicar_steps and oszicar_steps != frame["electronic_steps"]:
            issues.append("xml_oszicar_electronic_step_mismatch")
        elif not oszicar_steps:
            issues.append("oszicar_final_electronic_steps_unknown")
        if not identity["source_unchanged"] or not rows or rows[-1]["step"] != frame["step"]:
            issues.append("xml_oszicar_ionic_step_mismatch")
        elif rows[-1]["free_energy"] is None or frame["free_energy_ev"] is None:
            issues.append("xml_oszicar_final_toten_missing")
        else:
            if not oszicar_matches(frame["free_energy_ev"], rows[-1]["free_energy"]):
                issues.append("xml_oszicar_final_toten_mismatch")
            if frame.get("energy_sigma0_ev") is not None:
                if rows[-1]["e0"] is None:
                    issues.append("xml_oszicar_final_sigma0_missing")
                elif not oszicar_matches(frame["energy_sigma0_ev"], rows[-1]["e0"]):
                    issues.append("xml_oszicar_final_sigma0_mismatch")
        if not static and settings.get("IBRION") != 0 and ediffg is not None and ediffg > 0:
            adjacent = xml["recent_ionic_free_energies_ev"]
            previous = rows[-2] if len(rows) >= 2 else {}
            if (len(adjacent) != 2 or any(energy is None for energy in adjacent)
                    or previous.get("step") != frame["step"] - 1 or previous.get("free_energy") is None):
                issues.append("adjacent_xml_oszicar_energy_unverified")
            elif not oszicar_matches(adjacent[0], previous["free_energy"]):
                issues.append("xml_oszicar_previous_toten_mismatch")
            else:
                outcar_delta = (source.get("ionic_stop") or {}).get("absolute_energy_change_ev")
                if outcar_delta is None or not math.isclose(outcar_delta, abs(adjacent[1] - adjacent[0]),
                                                           abs_tol=4e-5, rel_tol=0):
                    issues.append("xml_outcar_adjacent_energy_change_mismatch")
    except (OSError, ValueError):
        issues.append("oszicar_unavailable")
    try:
        initial, final = (Poscar.from_file(directory / name, check_for_potcar=False).structure
                          for name in ("POSCAR", "CONTCAR"))
        if initial.species != final.species or poscar_free_mask(
            directory / "POSCAR", project_lattice=True
        ) != poscar_free_mask(directory / "CONTCAR", project_lattice=True):
            issues.append("poscar_contcar_species_or_constraints_mismatch")
        if xml["ordered_species"] is None:
            issues.append("xml_atom_order_unavailable")
        elif xml["ordered_species"] != [site.specie.symbol for site in final]:
            issues.append("xml_contcar_atom_order_mismatch")
        cell = final.lattice.matrix
        positions = np.asarray(frame["fractional_positions"], dtype=float)
        if (positions.shape != final.frac_coords.shape or np.shape(frame["cell_angstrom"]) != (3, 3)
                or not np.allclose(frame["cell_angstrom"], cell, atol=2e-5, rtol=0)
                or np.max(find_mic((positions - final.frac_coords) @ cell, cell)[1]) > 2e-5):
            issues.append("xml_contcar_final_geometry_mismatch")
        force_positions = np.asarray(step.get("positions_ang", []))
        if (force_positions.shape != final.cart_coords.shape
                or np.max(find_mic(force_positions - final.cart_coords, cell)[1]) > 2e-5):
            issues.append("outcar_contcar_final_geometry_mismatch")
        executed_cell = step.get("cell_ang")
        if executed_cell is None and (
            settings.get("ISIF") in {3, 4, 5, 6, 7, 8}
            or not np.allclose(initial.lattice.matrix, cell, atol=2e-5, rtol=0)
        ):
            issues.append("outcar_final_cell_missing")
        elif executed_cell is not None and not np.allclose(executed_cell, cell, atol=2e-5, rtol=0):
            issues.append("outcar_contcar_final_cell_mismatch")
        mask = np.asarray(poscar_free_mask(directory / "CONTCAR", project_lattice=True))
        relative_displacement = final.frac_coords - initial.frac_coords
        if static and (not np.allclose(initial.lattice.matrix, cell, atol=2e-5, rtol=0)
                       or np.max(find_mic(relative_displacement @ cell, cell)[1]) > 2e-5):
            issues.append("static_input_geometry_mismatch")
        fixed_delta = relative_displacement[~mask]
        if np.any(np.abs(fixed_delta - np.rint(fixed_delta)) > 2e-5):
            issues.append("fixed_fractional_coordinate_moved")
        forces = np.asarray(frame["forces_ev_per_angstrom"])
        if forces.shape == (len(final), 3) and np.isfinite(forces).all():
            active_force = max_mobile_force(forces, mask, cell) if mask.any() else None
            for group, indices in groups.items():
                if not indices or min(indices) < 1 or max(indices) > len(final):
                    issues.append("force_group_atom_index_out_of_range:" + group)
                    continue
                selected = np.asarray(indices) - 1
                group_mask = mask[selected]
                peak = max_mobile_force(forces[selected], group_mask, cell) if group_mask.any() else None
                force_groups[group] = {"atom_indices_1based": indices, "active_max_force_ev_per_ang": peak}
    except (OSError, ValueError, TypeError, IndexError):
        issues.append("poscar_or_contcar_unavailable")
    if issues:
        active_force, force_groups = None, {}
    ionic = None
    if settings.get("IBRION") == 0:
        ionic = {"criterion": "not_applicable_md"}
    elif static:
        ionic = {"criterion": "not_applicable_static"}
    elif ediffg == 0:
        nsw = settings.get("NSW")
        ionic = {"criterion": "step_count", "requested_steps": nsw, "completed_steps": frame["step"],
                 "step_budget_reached": None if issues or not nsw else frame["step"] >= nsw}
    elif ediffg is not None and source:
        ionic = ionic_stop_check(
            ediffg, source.get("ionic_stop", {}), {**source, "active_max_force_ev_per_ang": active_force},
        )
        if active_force is None and "active_force_not_converged" in ionic["blockers"]:
            ionic["blockers"].remove("active_force_not_converged")
            ionic["blockers"].append("active_force_unverified")
    markers = source.get("electronic_cycles") or {}
    nelm = settings.get("NELM")
    electronic = {
        "xml_steps": frame["electronic_steps"], "outcar_steps": source.get("last_electronic_iteration"),
        "oszicar_steps": oszicar_steps, "nelm": nelm,
        "nelm_contact": frame["electronic_steps"] >= nelm if nelm and frame["electronic_steps"] else None,
        "status": "unverified",
    }
    if not issues and markers.get("last_cycle_converged") and not source.get("nelm_reached"):
        electronic["status"] = "converged"
    if electronic["status"] != "converged" and ionic and "blockers" in ionic:
        ionic["blockers"].append("final_electronic_or_artifact_alignment_unverified")
    return {"status": "attention" if issues else "consistent", "issues": issues, "source_sha256": digests,
            "frame_alignment": alignment, "method_check": method_check, "outcar_grid": grid.compare(None, None),
            "electronic_cycles": source.get("electronic_cycles"), "ionic_stop": source.get("ionic_stop"),
            "ionic_stop_review": ionic, "final_electronic_review": electronic, "force_groups": force_groups,
            "outcar_last_reported_total_moment_mu_b": None if issues else source.get("last_reported_total_moment_mu_b"),
            "active_max_force_ev_per_ang": active_force}


def _outcar_progress_action(health: JsonDict) -> str:
    """Explain an incomplete local observation without assuming the job is still running."""
    pending = health.get("outcar_iteration_without_force_frame")
    if pending:
        if pending["scf_converged"] is False:
            return "Inspect the explicit SCF failure before interpreting ionic motion or changing the optimizer."
        if pending["scf_converged"] is True:
            return "SCF reached EDIFF but its complete force table is missing. Check output growth or recollect OUTCAR."
        return "Check job activity and the next SCF marker. An unfinished electronic cycle does not establish a stall."
    reason = health["trajectory_advice"]["reason"]
    return {
        "fewer_than_five_contiguous_steps": "Too few steps for a five-step force trend. Check activity and collect more complete frames.",
        "declining_recent_active_force": "Recent active force is declining. Verify the job is active and compare the next complete force window.",
        "review_electronic_cycles_first": "Check electronic convergence in this segment before interpreting ionic motion.",
        "check_terminal_evidence_before_acceptance": "Check the ionic stop marker and matching final geometry before accepting the run.",
        "configured_step_limit_reached": "Check the NSW limit and the final force criterion before considering further relaxation.",
    }.get(reason, "Check job activity, SCF and displacement alongside recent forces before changing the optimizer.")


def vasp_diagnose_convergence(arguments: JsonDict, *, observe_outcar: Callable[[str], None] | None = None) -> JsonDict:
    from chem_compute_vasp.calculation_analysis import variable_cell

    from servers.vasp_incar_profiles import normalize_incar_value, normalize_profile
    from servers.vasp_parser_snapshots import vasp_parse_oszicar

    workdir = optional_string(arguments.get("workdir"))
    oszicar_path = Path(
        str(arguments.get("oszicar") or (Path(workdir) / "OSZICAR" if workdir else ""))
    )
    outcar_path = Path(
        str(arguments.get("outcar") or (Path(workdir) / "OUTCAR" if workdir else ""))
    )
    err_path = Path(
        str(arguments.get("vasp_err") or (Path(workdir) / "vasp.err" if workdir else ""))
    )
    contcar_path = Path(
        str(arguments.get("contcar") or (Path(workdir) / "CONTCAR" if workdir else ""))
    )
    runbook_path = Path(
        str(arguments.get("runbook") or (Path(workdir) / "runbook.md" if workdir else ""))
    )
    trace = arguments.get("_oszicar_trace")
    locations = OszicarLocations() if isinstance(trace, dict) and not outcar_path.is_file() else None
    oszicar = vasp_parse_oszicar(
        {"path": str(oszicar_path)}, locations=locations, cycle_ends_only=arguments.get("_compact_recovery") is True,
    ) if oszicar_path.is_file() else None
    duplicate_keys: set[str] = set()
    input_path = Path(workdir) / "INCAR" if workdir else None
    raw_input = input_path.read_bytes() if input_path and input_path.is_file() else b""
    incar = incar_values(raw_input.decode("utf-8", errors="replace"), conflicts=duplicate_keys)
    # Private collector: the advice and method check must use the same bytes.
    collector = arguments.get("_static_input_collector")
    if isinstance(collector, dict) and raw_input and input_path and not input_path.is_symlink():
        collector.update(values=incar, sha256=hashlib.sha256(raw_input).hexdigest())
    if not incar and arguments.get("incar_text"):
        incar = incar_values(str(arguments["incar_text"]), conflicts=duplicate_keys)
    if locations and oszicar is not None and isinstance(trace, dict):
        # Private recovery handoff; INCAR is a declaration, not the executed setting.
        trace.update(locations=locations, nelm_conflict="NELM" in duplicate_keys)
    normalized_task_type = normalize_profile(optional_string(arguments.get("task_type")) or "")
    inferred_frequency = (
        normalize_incar_value(incar["IBRION"])
        in {
            "5",
            "6",
            "7",
            "8",
        }
        if "IBRION" in incar
        else False
    )
    frequency_task = normalized_task_type in {"phonon", "frequency", "freq", "ts_frequency"} or inferred_frequency
    log = OutcarSettings()

    def collect_settings(block: str) -> None:
        log.consume(block)
        if observe_outcar:
            observe_outcar(block)

    try:
        outcar = vasp_parse_outcar_summary(
            {
                "path": str(outcar_path),
                "max_bytes": 2_000_000,
                "_health_options": {**arguments, "_all_imaginary_modes": True,
                                    "_review_terminal_geometry": True},
                "_capture_site_geometry": arguments.get("_capture_site_geometry"),
                "_forecast_initial_geometry": frequency_task or arguments.get("_forecast_initial_geometry"),
                "_require_observed_lattice": variable_cell(incar),
                "_poscar_path": Path(arguments["poscar"]) if arguments.get("poscar") else None,
            },
            observe=collect_settings,
        ) if outcar_path.is_file() else None
    except ValueError as exc:
        if str(exc) not in {"bond_atom_index_invalid", "adsorbate_index_out_of_range",
                            "trajectory_bonds_invalid", "trajectory_bond_rule_invalid",
                            "adsorbate_indices_must_be_one_based", "finite_nonzero_surface_normal_required"}:
            raise
        return {"status": "blocked", "blockers": [str(exc)]}
    stderr_summary = parse_vasp_stderr(err_path) if err_path.is_file() else None
    contcar_summary = None
    structure_issues = ["outcar_poscar_species_mismatch"] if (outcar or {}).get("species_conflict") else []
    check = check_executed_method(
        incar or None, log, (outcar or {}).get("ionic_settings") or {}, duplicate_keys=duplicate_keys,
    )
    geometry_review = None
    terminal_frame = (outcar or {}).pop("_terminal_frame", None) or (outcar or {}).get("final_ionic_step")
    # Private handoff from this same parse; do not truncate the history or publish positions.
    handoff = arguments.get("_continuation_frame")
    if isinstance(handoff, dict):
        handoff.update(incar=incar, frame=terminal_frame)
    if contcar_path.is_file():
        from chem_compute_vasp.parse import collected_structure_issues

        poscar = Path(arguments["poscar"]) if arguments.get("poscar") else contcar_path.with_name("POSCAR")
        raw_contcar = contcar_path.read_bytes()
        text = raw_contcar.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        original = poscar.read_text(encoding="utf-8", errors="replace") if poscar.is_file() else None
        structure_issues.extend(collected_structure_issues(text, original))
        if outcar and terminal_frame and original and not structure_issues:
            geometry_review = terminal_geometry_review(
                outcar, terminal_frame, incar, original, text, log=log, method_check=check,
            )
            if geometry_review:
                geometry_review["contcar_sha256"] = hashlib.sha256(raw_contcar).hexdigest()
                structure_issues.extend(geometry_review["blockers"])
        summary = parse_poscar_summary_text(text)
        if summary and not structure_issues:
            contcar_summary = {"path": str(contcar_path), **summary}
    ionic_mode = ((outcar or {}).get("ionic_settings") or {}).get("IBRION", incar.get("IBRION"))
    if outcar and not frequency_task and (str(ionic_mode) in {"1", "2", "3"} or outcar.get("species_conflict")):
        if outcar.get("fixed_coordinate_conflict_atom_1based"):
            structure_issues.append("fixed_coordinate_moved_in_force_frame")
        mask_issues = [issue for issue in structure_issues if issue in {
            "selective_dynamics_mask_changed", "frozen_parent_coordinates_changed", "fixed_coordinate_moved_in_force_frame",
            "outcar_poscar_species_mismatch",
        }]
        if mask_issues:
            # Retain the arithmetic projection as a diagnostic, not a verified active force.
            outcar["force_constraint_conflicts"] = mask_issues
            outcar["active_force_available"] = False
            for field in ("max_force_ev_per_ang", "max_force_atom_1based", "degrees_of_freedom", "atom_count"):
                outcar["poscar_projected_" + field] = outcar.get("active_" + field)
                outcar["active_" + field] = None
            if health := outcar.get("trajectory_health"):
                health["endpoint_force_below_negative_ediffg"] = None
                health["active_force_scope"] = (
                    "unavailable_species_mismatch" if outcar.get("species_conflict")
                    else "conditional_on_conflicting_poscar_mask"
                )
                health["trajectory_advice"].update(action="review_geometry", reason="force_constraints_unverified")
    elif outcar:
        outcar.pop("fixed_coordinate_conflict_atom_1based", None)
    runbook_summary = parse_runbook_summary(runbook_path) if runbook_path.is_file() else None
    convergence = classify_vasp_convergence(
        task_type=optional_string(arguments.get("task_type")),
        incar=incar,
        oszicar_summary=oszicar or {},
        outcar_summary=outcar or {},
        observed_settings=log,
    )
    conflicts = check["conflicts"] if incar else []
    if not incar and not frequency_task and log.parameters.get("IBRION") in {"1", "2", "3"}:
        # Even without a submitted file, the INCAR echo may contradict the
        # very settings used to check the collected relaxation.
        conflicts = [item for item in check["conflicts"] if item["tag"] in {"IBRION", "NSW", "EDIFFG"}]
    if conflicts and incar.get("IBRION") != "0":
        reasons = sorted({"effective_setting_mismatch:" + item["tag"] for item in conflicts})
        if convergence["mode"] == "output_alignment":
            convergence["evidence"]["blockers"].extend(reasons)
        else:
            convergence = {
                "status": "unknown", "mode": "output_alignment",
                "evidence": {"blockers": reasons, "outcar_completed": bool((outcar or {}).get("completed"))},
                "before_method_check": convergence,
            }
        convergence["reason"] = ", ".join(convergence["evidence"]["blockers"])
    frequency_review = frequency_science_review(
        arguments,
        outcar or {},
        is_frequency=frequency_task,
    )
    if frequency_review is not None:
        from chem_compute_vasp.force_metrics import observed_displacements

        structure = Path(arguments["poscar"]) if arguments.get("poscar") else outcar_path.parent / "POSCAR"
        review = observed_displacements(structure, outcar or {}, requested_ibrion=incar.get("IBRION"))
        if review:
            frequency_review["displacement_review"] = review
            if review["blockers"]:
                frequency_review["status"] = "needs_review"
                frequency_review["blockers"].extend(review["blockers"])
        if outcar and not arguments.get("_forecast_initial_geometry"):
            outcar.pop("initial_geometry", None)
    # The public preview is bounded. Threshold counts above use the entire spectrum.
    if outcar and outcar.get("frequency_imaginary_modes_cm1"):
        outcar["frequency_imaginary_modes_cm1"] = outcar["frequency_imaginary_modes_cm1"][:20]
    requires_contcar = normalized_task_type not in {"phonon"} and not inferred_frequency
    failure_class = "unknown"
    action = "inspect OUTCAR/OSZICAR and rerun parser with full files"
    if "disk_full" in (stderr_summary or {}).get("markers", []) or "disk_full" in (
        outcar or {}
    ).get("error_markers", []):
        failure_class = "disk_full"
        action = "restore free space and verify output and checkpoint integrity before recovery"
    elif stderr_summary and stderr_summary["markers"]:
        failure_class = "stderr_runtime_error"
        action = "inspect vasp.err/stdout before restarting or accepting outputs"
    elif outcar and outcar["error_markers"]:
        failure_class = "runtime_error_marker"
        action = "open repair branch and inspect OUTCAR error markers"
    elif convergence["mode"] == "output_alignment":
        failure_class = "output_alignment_unverified"
        action = "separate concatenated runs or recollect matching OUTCAR and OSZICAR before comparison"
        if check["conflicts"]:
            action = "recover the submitted INCAR and matching run outputs before method or restart qualification"
    elif outcar and (outcar["nelm_reached"] or convergence.get("mode") == "failed_final_scf"):
        failure_class = "electronic_nonconvergence"
        action = "inspect NELM/ALGO/MIXING/EDIFF settings and restart policy"
    elif (outcar or {}).get("force_constraint_conflicts"):
        failure_class = "force_constraints_unverified"
        action = "核对同次 POSCAR 固定方向、OUTCAR 受力步和末态约束。不要按有冲突的活动力判断是否续算。"
        if outcar.get("species_conflict"):
            action = "核对同次 OUTCAR 的 VRHFIN、ions per type 和 POSCAR 元素顺序。核实后再使用约束及吸附物分区。"
    elif convergence["status"] == "converged" and outcar and outcar["completed"]:
        failure_class = "converged"
        action = "collect final artifacts and run acceptance check"
        if requires_contcar and not contcar_summary:
            failure_class = "converged_invalid_contcar" if structure_issues else "converged_missing_contcar"
            action = "verify final structure artifact before accepting the run"
    elif outcar and outcar["completed"] and convergence["status"] == "not_converged":
        failure_class = "completed_without_required_accuracy"
        action = "inspect convergence criteria and final ionic/electronic state"
    elif outcar and outcar["completed"]:
        failure_class = "convergence_unknown"
        action = "collect the missing convergence evidence before qualification"
    elif oszicar and oszicar["ionic_step_count"] > 0:
        failure_class = "partial_progress"
        action = "check the job state and compare successive force frames before considering a restart"
    elif oszicar and oszicar.get("pending_electronic_steps") and not (outcar or {}).get("completed"):
        action = "verify job activity and wait for the ionic footer; electronic iterations alone cannot diagnose a stall"
    elif not oszicar and not outcar:
        failure_class = "missing_outputs"
        action = "verify run directory and scheduler stdout/stderr"
    health = (outcar or {}).pop("trajectory_health", None)
    if (
        failure_class == "unknown" and not oszicar and health and not outcar["completed"]
        and outcar.get("source_unchanged") and not outcar.get("truncated")
        and (health["current_segment_has_frames"] or health["outcar_iteration_without_force_frame"])
        and health["trajectory_advice"]["action"] != "not_applicable" and not frequency_task
    ):
        if health["current_segment_has_frames"]:
            failure_class = "partial_progress"
        action = _outcar_progress_action(health)
    if health and health["kpoints"]["status"] == "mismatch" and failure_class != "disk_full":
        failure_class = "outcar_kpoints_mismatch"
        action = "compare INCAR KSPACING, KPOINTS presence and submitted hashes with the OUTCAR grid before accepting"
    elif (
        health
        and any(s["nonconverged_steps"] for s in health["segments"])
        and failure_class in {"electronic_nonconvergence", "converged"}
    ):
        if (
            health["latest_frame_confirmed"]
            and health["last_scf_converged_step"] == health["complete_steps"]
        ):
            failure_class = "earlier_electronic_nonconvergence"
            action = (
                "review earlier SCF failures separately from the last converged electronic cycle"
            )
    return {
        "status": "ok",
        "failure_class": failure_class,
        "method_check": check,
        "trajectory_health": health,
        "convergence": convergence,
        "suggested_next_action": action,
        "oszicar_summary": oszicar,
        "outcar_summary": outcar,
        "stderr_summary": stderr_summary,
        "contcar_summary": contcar_summary,
        "structure_issues": structure_issues,
        "terminal_geometry_review": geometry_review,
        "runbook_summary": runbook_summary,
        "frequency_review": frequency_review,
        "output_trends": summarize_output_trends(outcar, oszicar),
        "iteration_limits": vasp_iteration_limits(
            incar, oszicar, health, outcar_limit=log.parameters.get("NELM"),
        ),
    }


def vasp_iteration_limits(
    incar: dict[str, str], oszicar: JsonDict | None, health: JsonDict | None = None,
    *, outcar_limit: str | None = None,
) -> JsonDict:
    health = health or {}
    segment = health["segments"][-1] if health.get("current_segment_has_frames") else {}
    frames = segment["frames"][-segment["progress"]["observed_steps"]:] if segment else []
    iterations = [row["scf_iterations"] for row in frames]
    observed = int_or_none((segment.get("parameters") or {}).get("NELM") if segment else outcar_limit)
    oszicar = oszicar or {}
    history = oszicar.get("electronic_history") or {}
    cycles = history.get("cycles") or []
    last_iterations = history.get("_cycle_ends")
    if last_iterations is None:
        last_iterations = [cycle["steps"][-1]["N"] for cycle in cycles if cycle["steps"]]
    last_ionic = (oszicar.get("ionic_steps") or [])[-1:]
    nelm = int_or_none(incar.get("NELM", ""))
    limit = observed if observed is not None else nelm
    pending = oszicar.get("pending_electronic_steps", 0) if oszicar else None
    pending_iteration = (oszicar.get("last_electronic_step") or {}).get("iteration") if pending else None
    review: JsonDict = {
        "scope": "latest_contiguous_complete_force_blocks",
        "limit": limit,
        "source": "OUTCAR" if observed is not None else "INCAR" if nelm is not None else None,
        "configured_limit_differs": observed != nelm if observed is not None and nelm is not None else None,
        "observed_frames": len(frames),
        "contact_fraction": None,
    }
    # The last printed electronic index is not itself a convergence flag. Preserve
    # the SCF evidence for contacts even when a run has many early failures.
    if limit and limit > 0 and frames and all(n is not None and 0 < n <= limit for n in iterations):
        contacts = [row for row in frames if row["scf_iterations"] == limit]
        review.update(
            contact_fraction=len(contacts) / len(frames),
            contacts_scf_converged=sum(row["scf_converged"] is True for row in contacts),
            contacts_scf_failed=sum(row["scf_converged"] is False for row in contacts),
            contacts_scf_unknown=sum(row["scf_converged"] is None for row in contacts),
            recent_contact_iterations=[row["ionic_iteration"] for row in contacts[-5:]],
        )
    elif limit and limit > 0 and any(n is not None and n > limit for n in iterations):
        review["reason"] = "printed_iteration_exceeds_limit"
    return {
        "nelm_contact_review": review,
        "nelm_limit_contacts_scope": "all_parsed_oszicar_cycles_including_unfinished",
        "pending_electronic_steps": pending,
        "pending_at_configured_nelm": pending_iteration == nelm
        if pending_iteration is not None and nelm is not None else None,
        "outcar_contiguous_force_frames": len(frames),
        "outcar_observed_nelm": observed,
        "force_frame_nelm_contacts": sum(n == limit for n in iterations)
        if limit and limit > 0 and iterations and all(n is not None for n in iterations) else None,
        "force_frame_explicit_scf_failures": sum(row["scf_converged"] is False for row in frames),
        "force_frame_unknown_scf": sum(row["scf_converged"] is None for row in frames),
        "configured_nelm": nelm,
        "configured_nsw": int_or_none(incar.get("NSW", "")),
        "last_electronic_iteration": (
            last_iterations[-1]
            if last_iterations
            else (oszicar.get("last_electronic_step") or {}).get("iteration")
        ),
        "last_ionic_step": last_ionic[0]["step"] if last_ionic else None,
        "nelm_limit_contacts": (
            sum(iteration == nelm for iteration in last_iterations if iteration is not None)
            if nelm is not None and any(iteration is not None for iteration in last_iterations)
            else None
        ),
    }


def frequency_science_review(
    arguments: JsonDict,
    outcar_summary: JsonDict,
    *,
    is_frequency: bool,
) -> JsonDict | None:
    from servers.vasp_incar_profiles import float_or_none

    if not is_frequency:
        return None
    expected = int_or_none(
        str(arguments["expected_frequency_modes"])
        if arguments.get("expected_frequency_modes") is not None
        else None
    )
    allowed_imaginary = int_or_none(
        str(arguments["allowed_imaginary_mode_count"])
        if arguments.get("allowed_imaginary_mode_count") is not None
        else None
    )
    tolerance = float_or_none(
        str(arguments["imaginary_mode_tolerance_cm1"])
        if arguments.get("imaginary_mode_tolerance_cm1") is not None
        else None
    )
    if tolerance is None:
        tolerance = 1.0
    observed = int(outcar_summary.get("frequency_mode_count") or 0)
    imaginary_modes = [
        float(value)
        for value in outcar_summary.get("frequency_imaginary_modes_cm1") or []
        if isinstance(value, (int, float))
    ]
    significant_imaginary = [value for value in imaginary_modes if value < -tolerance]
    mode_count_complete = None if expected is None else observed == expected
    imaginary_within_policy = (
        None if allowed_imaginary is None else len(significant_imaginary) <= allowed_imaginary
    )
    blockers: list[str] = list(outcar_summary.get("frequency_mode_blockers", []))
    if outcar_summary.get("frequency_zero_mode_count") and "zero_frequency_requires_explicit_method" not in blockers:
        blockers.append("zero_frequency_requires_explicit_method")
    if expected is not None and mode_count_complete is False:
        blockers.append("frequency_mode_count_mismatch")
    if allowed_imaginary is not None and imaginary_within_policy is False:
        blockers.append("frequency_imaginary_mode_limit_exceeded")
    # A frequency result is scientifically qualified only when both policy
    # dimensions are explicit: expected mode count and tolerated imaginary
    # modes. Supplying one leaves the physical acceptance decision incomplete.
    configured = expected is not None and allowed_imaginary is not None
    if not configured:
        blockers.append("frequency_acceptance_policy_missing")
    return {
        "status": "pass" if configured and not blockers else "needs_review",
        "policy_configured": configured,
        "expected_mode_count": expected,
        "observed_mode_count": observed,
        "zero_mode_count": outcar_summary.get("frequency_zero_mode_count", 0),
        "mode_count_complete": mode_count_complete,
        "allowed_imaginary_mode_count": allowed_imaginary,
        "imaginary_mode_tolerance_cm1": tolerance,
        "imaginary_mode_count": len(significant_imaginary),
        "imaginary_modes_cm1": significant_imaginary[:20],
        "imaginary_modes_within_policy": imaginary_within_policy,
        "blockers": blockers,
    }


def _exhausted_relaxation(outcar, nsw, ibrion, ediffg):
    """Only diagnose a missed threshold, never infer success from spending NSW."""
    import math

    health = outcar.get("trajectory_health") or {}
    segments = health.get("segments") or []
    stop = outcar.get("ionic_stop") or {}
    if (
        not nsw or nsw < 1 or not ediffg or not math.isfinite(ediffg)
        or not outcar.get("source_unchanged") or outcar.get("error_markers")
        or len(segments) != 1 or segments[0].get("discontinuities")
        or not health.get("latest_frame_confirmed") or not health.get("current_segment_has_frames")
        or health.get("endpoint_scf_converged") is not True
        or not (outcar.get("electronic_cycles") or {}).get("last_cycle_converged")
        or stop.get("step") != nsw or not stop.get("final_force_seen")
        or not outcar.get("latest_force_block_complete")
    ):
        return None
    params = segments[0]["parameters"]
    rows = segments[0]["frames"]
    if (params.get("IBRION") != ibrion or int_or_none(params.get("NSW")) != nsw
            or not rows or rows[-1]["ionic_iteration"] != nsw or rows[-1]["scf_converged"] is not True):
        return None
    check = ionic_stop_check(ediffg, stop, outcar)
    if ediffg < 0:
        if not outcar.get("active_force_available") or not outcar.get("active_degrees_of_freedom"):
            return None
        metric = check["active_max_force_ev_per_ang"]
        if metric != rows[-1]["active_max_force_ev_per_ang"]:
            return None
    else:
        if len(rows) < 2 or rows[-2]["ionic_iteration"] != nsw - 1 or rows[-2]["scf_converged"] is not True:
            return None
        metric = check["absolute_energy_change_ev"]
    if metric is None or not math.isfinite(metric) or metric <= abs(ediffg):
        return None
    return dict(check, step_budget_reached=True, requested_nsw=int(nsw), endpoint_scf_converged=True)


def classify_vasp_convergence(
    *,
    task_type: str | None,
    incar: dict[str, str],
    oszicar_summary: JsonDict,
    outcar_summary: JsonDict,
    observed_settings: OutcarSettings | None = None,
) -> JsonDict:
    """Classify electronic and ionic convergence using task-appropriate evidence."""
    from servers.vasp_incar_profiles import float_or_none, normalize_incar_value, normalize_profile

    normalized_task = normalize_profile(task_type) if task_type else ""
    nsw = float_or_none(incar.get("NSW"))
    is_static = normalized_task in {"static", "single_point", "singlepoint"} or nsw == 0
    ibrion = normalize_incar_value(incar["IBRION"]) if "IBRION" in incar else None
    # Use the same streamed parameter block for a collected relaxation without
    # INCAR. This is not a reconstruction of the submitted input.
    observed = observed_settings or OutcarSettings()
    printed = observed.parameters
    if (ibrion is None and not is_static and not {"IBRION", "NSW"} & observed.prior_parameters.keys()
            and printed.get("IBRION") in {"1", "2", "3"}
            and (int_or_none(printed.get("NSW")) or 0) > 0):
        ibrion = printed["IBRION"]
    is_frequency = normalized_task in {"phonon", "frequency", "freq"} or ibrion in {
        "5",
        "6",
        "7",
        "8",
    }
    ediff = float_or_none(incar.get("EDIFF", "").upper().replace("D", "E"))
    ionic_marker = bool(outcar_summary.get("reached_required_accuracy"))
    completed = bool(outcar_summary.get("completed"))
    if outcar_summary.get("truncated"):
        return {
            "status": "unknown",
            "mode": "incomplete_log",
            "reason": "OUTCAR was sampled; full evidence is required for qualification.",
        }
    issues = outcar_footer_conflicts(outcar_summary) if completed else []
    if outcar_summary.get("run_header_count", 0) > 1:
        issues.append("outcar_multiple_run_headers")
    if completed and is_static and not is_frequency:
        from chem_compute_vasp.calculation_analysis import static_output_alignment

        issues.extend(static_output_alignment(outcar_summary, oszicar_summary))
    elif completed and (rows := oszicar_summary.get("ionic_steps")):
        if not is_frequency and ibrion in {"1", "2", "3"}:
            issues.extend(relaxation_cycle_conflicts(outcar_summary, oszicar_summary))
        if oszicar_summary.get("pending_electronic_steps"):
            issues.append("oszicar_newer_electronic_cycle_pending")
        if (step := outcar_summary.get("last_ionic_iteration")) and rows[-1]["step"] != step:
            issues.append("oszicar_outcar_step_mismatch")
        else:
            issues.extend(oszicar_conflicts(outcar_summary, rows[-1]))
    elif completed and oszicar_summary.get("pending_electronic_steps"):
        issues.append("oszicar_newer_electronic_cycle_pending")
    if issues:
        return {
            "status": "unknown",
            "mode": "output_alignment",
            "evidence": {"blockers": list(dict.fromkeys(issues)), "outcar_completed": completed},
            "reason": ", ".join(issues),
        }
    health = outcar_summary.get("trajectory_health") or {}
    if (
        completed and not is_static and not is_frequency and health.get("current_segment_has_frames")
        and health.get("latest_frame_confirmed") and health.get("endpoint_scf_converged") is False
        and not outcar_summary.get("nelm_reached")
    ):
        return {
            "status": "not_converged", "mode": "failed_final_scf",
            "evidence": {"endpoint_scf_converged": False, "step": outcar_summary.get("last_ionic_iteration")},
            "reason": "OUTCAR explicitly reports a failed electronic cycle for the final force frame.",
        }
    ediffg = float_or_none(incar.get("EDIFFG", "").upper().replace("D", "E"))
    submitted_ediffg = ediffg
    printed_threshold = printed.get("EDIFFG")
    threshold_source = None
    if (ediffg is None and "EDIFFG" not in incar and not is_frequency and not is_static
            and ibrion in {"1", "2", "3"} and printed_threshold
            and "EDIFFG" not in observed.prior_parameters):
        echo = observed.echo.get("EDIFFG")
        use_echo = (echo is not None and "EDIFFG" not in observed.prior_echo and
                    within_print_resolution("EDIFFG", echo, printed_threshold, "outcar.parameters"))
        threshold_source = "outcar.incar" if use_echo else "outcar.parameters"
        value = echo if use_echo and echo is not None else printed_threshold
        ediffg = float_or_none(value.upper().replace("D", "E"))
    recovered = not is_frequency and recovered_force_endpoint(outcar_summary, ediffg)
    if ionic_marker and not is_static and completed and (not outcar_summary.get("nelm_reached") or recovered):
        if not is_frequency and ediffg is not None:
            check = ionic_stop_check(ediffg, outcar_summary.get("ionic_stop", {}), outcar_summary)
            cycles = outcar_summary.get("electronic_cycles") or {}
            frames = outcar_summary.get("complete_force_blocks", 0)
            status = "not_converged" if check["blockers"] else "converged"
            if not cycles.get("last_cycle_converged") or frames > cycles.get("cycles", 0):
                # Several singleton MPI writers can leave a valid stop marker
                # after interleaved force tables and missing SCF cycles.
                check["blockers"].append("final_force_electronic_cycle_unverified")
                status = "unknown"
            if ediffg < 0 and outcar_summary.get("active_degrees_of_freedom") == 0:
                check["blockers"].append("no_active_degrees_of_freedom")
                status = "unknown"
            elif ediffg < 0 and check["active_max_force_ev_per_ang"] is None:
                status = "unknown"
                check["blockers"] = [
                    "active_force_unavailable" if reason == "active_force_not_converged" else reason
                    for reason in check["blockers"]
                ]
            if threshold_source:
                check.update(observed_ediffg=ediffg, ediffg_source=threshold_source)
                metric = check.get("active_max_force_ev_per_ang" if ediffg < 0 else "absolute_energy_change_ev")
                if (metric is not None and printed_threshold and threshold_source == "outcar.parameters"
                        and within_print_resolution("EDIFFG", str(-metric if ediffg < 0 else metric),
                                                    printed_threshold, threshold_source)):
                    status = "unknown"
                    check["blockers"] = [b for b in check["blockers"] if b not in {
                        "active_force_not_converged", "adjacent_ionic_energy_change_missing_or_above_threshold",
                    }] + ["rounded_ediffg_requires_original_incar"]
            return {
                "status": status,
                "mode": "ionic_and_electronic",
                "criterion": "EDIFFG",
                "thresholds": {"EDIFF": ediff, "EDIFFG": submitted_ediffg},
                "evidence": check,
                "reason": ", ".join(check["blockers"]) or "Final ionic criterion satisfied.",
            }
        return {
            "status": "converged",
            "mode": "ionic_and_electronic",
            "criterion": "OUTCAR reached required accuracy marker",
            "thresholds": {"EDIFF": ediff, "EDIFFG": ediffg},
            "evidence": {"outcar_completed": True, "reached_required_accuracy": True},
            "reason": "VASP emitted its required-accuracy completion marker.",
        }
    if bool(outcar_summary.get("nelm_reached")):
        return {
            "status": "not_converged",
            "mode": "electronic",
            "criterion": "electronic iteration limit or eigensolver failure",
            "thresholds": {"EDIFF": ediff},
            "evidence": {"nelm_reached": True},
            "reason": "OUTCAR reports that electronic convergence did not finish normally.",
        }
    if is_frequency:
        if completed:
            return {
                "status": "converged",
                "mode": "frequency_output",
                "criterion": "OUTCAR completed without electronic nonconvergence",
                "thresholds": {"EDIFF": ediff, "IBRION": ibrion, "NFREE": incar.get("NFREE")},
                "evidence": {
                    "outcar_completed": True,
                    "reached_required_accuracy": ionic_marker,
                    "nelm_reached": False,
                },
                "reason": "Frequency/phonon tasks do not emit the ionic relaxation accuracy marker; completion is assessed from the raw OUTCAR and electronic error markers.",
            }
        return {
            "status": "unknown",
            "mode": "frequency_output",
            "criterion": "OUTCAR completion marker is required for frequency qualification",
            "thresholds": {"EDIFF": ediff, "IBRION": ibrion, "NFREE": incar.get("NFREE")},
            "evidence": {"outcar_completed": completed, "nelm_reached": False},
            "reason": "Frequency output is incomplete or lacks the raw OUTCAR completion marker.",
        }
    if (completed and not is_static and not ionic_marker and ibrion in {"1", "2", "3"}
            and normalized_task not in {"aimd", "md", "neb"} and "IMAGES" not in incar
            and printed_threshold and not {"NSW", "IBRION", "EDIFFG"} & observed.prior_parameters.keys()):
        limit = _exhausted_relaxation(outcar_summary, nsw, ibrion, ediffg)
        if limit:
            return {
                "status": "not_converged", "mode": "ionic_and_electronic", "criterion": "EDIFFG",
                "thresholds": {"EDIFF": ediff, "EDIFFG": ediffg}, "evidence": limit,
                "reason": "The final SCF converged at NSW, but the evaluated ionic criterion exceeds EDIFFG.",
            }
    if is_static and ediff is not None and ediff > 0:
        last_step = oszicar_summary.get("last_electronic_step")
        if isinstance(last_step, dict):
            delta_energy = float_or_none(str(last_step.get("delta_energy_ev")))
            delta_eigenvalue = float_or_none(str(last_step.get("delta_eigenvalue_ev")))
            evidence = {
                "outcar_completed": completed,
                "nelm_reached": False,
                "electronic_step_count": oszicar_summary.get("electronic_step_count"),
                "last_delta_energy_ev": delta_energy,
                "last_delta_eigenvalue_ev": delta_eigenvalue,
            }
            if (
                completed
                and delta_energy is not None
                and delta_eigenvalue is not None
                and abs(delta_energy) < ediff
                and abs(delta_eigenvalue) < ediff
            ):
                return {
                    "status": "converged",
                    "mode": "electronic_only",
                    "criterion": "both final OSZICAR electronic energy changes are below EDIFF",
                    "thresholds": {"EDIFF": ediff},
                    "evidence": evidence,
                    "reason": "Static task has no ionic relaxation; both final electronic changes satisfy EDIFF.",
                }
            return {
                "status": "unknown",
                "mode": "electronic_only",
                "criterion": "both final OSZICAR electronic energy changes must be below EDIFF",
                "thresholds": {"EDIFF": ediff},
                "evidence": evidence,
                "reason": "Available output does not prove the static electronic stopping criterion.",
            }
    return {
        "status": "unknown",
        "mode": "ionic" if not is_static else "electronic_only",
        "criterion": "task-specific convergence evidence",
        "thresholds": {"EDIFF": ediff, "EDIFFG": float_or_none(incar.get("EDIFFG"))},
        "evidence": {
            "outcar_completed": completed,
            "reached_required_accuracy": ionic_marker,
            "nelm_reached": bool(outcar_summary.get("nelm_reached")),
        },
        "reason": "Required task-specific convergence evidence is incomplete.",
    }
