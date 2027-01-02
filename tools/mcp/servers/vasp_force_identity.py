"""Join reviewed force peaks to initial POSCAR rows, not nearest final sites."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from chem_mcp_shared import JsonDict, object_schema

from servers.authorization import assert_no_reparse_path


def candidate_rows(
    manifest: Path, content: bytes, *, site: JsonDict | None = None,
) -> tuple[str, list[JsonDict], JsonDict | None]:
    from servers.structure_adsorption_endpoints import bind_candidate
    from servers.structure_poscar import _parse_poscar_bytes
    from servers.structure_source_artifacts import stable_json_hash

    assert_no_reparse_path(Path(manifest.anchor), manifest)
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError("candidate_manifest_requires_regular_file")
    if site is not None:
        from chem_compute_vasp.electronic_descriptors import file_stamp

        before = file_stamp(manifest)
    identity = bind_candidate({"candidate_manifest_path": str(manifest)}, _parse_poscar_bytes(content), None)
    checksum = identity["_candidate_map_sha256"]
    # The existing builder verifier returns a digest and groups. Bind the
    # detailed rows back to that digest even if the manifest was replaced.
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    raw = manifest.read_bytes()
    candidate, = [
        candidate for candidate in json.loads(raw)["candidates"]
        if candidate["atom_identity_map_sha256"] == checksum
    ]
    rows = candidate["atom_identity_map"]
    if stable_json_hash({"poscar_sha256": digest, "atom_identity_map": rows}) != checksum:
        raise ValueError("candidate_atom_map_unverified")
    if site is not None:
        receipt = candidate["builder_receipt"]
        params = receipt["operation_parameters"]
        kind = candidate["site_type"]
        if (file_stamp(manifest) != before
                or kind not in {"top", "bridge", "hollow"} or kind != params["site_type"]
                or params != candidate["lineage"]["operation_parameters"]
                or receipt["output_hash"] != digest
                or (identity["_directed_site"] and kind != identity["_directed_site"]["site_type"])):
            raise ValueError("candidate_site_receipt_mismatch")
        site.update(
            type=kind, source_sha256=receipt["parent_refs"][0],
            candidate_manifest_sha256=hashlib.sha256(raw).hexdigest(),
            basis="directed_placement" if identity["_directed_site"] else "builder_declaration",
        )
    return checksum, rows, identity["_directed_site"]


def map_review_atoms(
    workdir: Path, outcar: JsonDict, frames: list[JsonDict], manifest: str | None,
) -> JsonDict:
    """Identity is diagnostic only. Missing evidence never changes SCF or restart status."""
    from chem_compute_vasp.calculation_analysis import frequency_reference_blockers

    from servers.structure_poscar import _parse_poscar_bytes

    binding = outcar.pop("_force_binding", {}) or {}
    indices = sorted({
        index for frame in frames
        for field in ("max_force_atom_1based", "active_max_force_atom_1based", "max_displacement_atom_1based")
        if (index := frame.get(field)) is not None
    } | {
        pair[field] for frame in frames
        for pair in frame.get("adsorbate_nearest_other", {}).get("pairs", [])
        for field in ("adsorbate_1based", "other_1based")
    })
    if not indices:
        return {"status": "no_selected_atoms"}
    digest = binding.get("poscar_sha256")
    if not digest or outcar.get("force_mask_warning"):
        return {"status": "unavailable", "reason": "original_poscar_or_force_mask_unavailable"}
    result: JsonDict = {"status": "unavailable", "poscar_sha256": digest}
    try:
        content = (workdir / "POSCAR").read_bytes()
        if hashlib.sha256(content).hexdigest() != digest or not outcar.get("source_unchanged"):
            return dict(result, reason="source_changed_during_review")
        parsed = _parse_poscar_bytes(content, allow_velocity_block=True)
        symbols = parsed["atom_symbols"]
        if not binding["elements"] or not binding["counts"] or not binding["positions_direct"] or not binding["cell_ang"]:
            return dict(result, reason="outcar_initial_geometry_or_species_missing")
        if (binding["elements"] != parsed["symbols"] or binding["counts"] != parsed["counts"]
                or indices[-1] > len(symbols) or min(indices) < 1):
            return dict(result, reason="outcar_poscar_species_or_row_count_mismatch")
        if frequency_reference_blockers(binding, content.decode("utf-8")):
            return dict(result, reason="outcar_poscar_initial_geometry_mismatch")
    except (OSError, KeyError, ValueError, IndexError, TypeError, RuntimeError, ArithmeticError):
        return dict(result, reason="original_poscar_unreadable")
    flags = parsed["selective_flags"] or [[True] * 3] * len(symbols)
    rows = [
        {"poscar_row_1based": i, "element": symbols[i-1], "mobile_direct": flags[i-1]} for i in indices
    ]
    result.update(status="initial_rows_matched", atoms=rows)
    if not manifest:
        return result
    try:
        checksum, mapping, _ = candidate_rows(workdir / manifest, content)
        enriched = []
        for row in rows:
            atom = mapping[row["poscar_row_1based"] - 1]
            enriched.append({
                **row, "role": atom["role"], "source_name": atom["source_name"],
                "source_atom_1based": atom["source_atom_index"] + 1, "source_sha256": atom["source_sha256"],
            })
    except (OSError, ValueError, ArithmeticError, KeyError, IndexError, TypeError, AttributeError):
        return dict(result, candidate_mapping="unverified")
    return dict(result, candidate_mapping="matched", atom_identity_map_sha256=checksum, atoms=enriched)


def continuation_review(
    previous: JsonDict, current: JsonDict, outcar: JsonDict, handoff: JsonDict,
) -> JsonDict:
    """Compare declared structures, not electronic settings, scheduler state or force windows."""
    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    terminal = previous.get("diagnosis", {}).get("terminal_geometry_review") or {}
    review: JsonDict = {
        "status": "unverified", "scope": "previous_CONTCAR_to_current_POSCAR_only",
        "previous_terminal_force_geometry": terminal.get("status", "unverified"),
        "order_source": "user", "force_windows_merged": False,
    }
    settings = outcar.get("ionic_settings") or {}
    frame = dict(handoff.get("frame") or {})
    incar = handoff.get("incar") or {}
    static = (settings.get("NSW") == 0 or settings.get("IBRION") == -1 or settings.get("requested_nsw") == 0
              or incar.get("NSW") == "0" or incar.get("IBRION") == "-1")
    if static:
        review.update(
            scope="previous_CONTCAR_to_static_POSCAR_and_OUTCAR_geometry_only",
            current_terminal_force_geometry="unverified", current_outcar_sha256=outcar.get("source_sha256"),
        )
    issues = []
    for name, report in (("previous", previous), ("current", current)):
        mapping = report.get("step_review", {}).get("atom_mapping", {})
        if mapping.get("status") != "initial_rows_matched":
            issues.append(f"{name}_initial_rows_unverified")
        review[name + "_poscar_sha256"] = mapping.get("poscar_sha256")
    if not previous.get("recovery_evidence", {}).get("contcar_structure_and_constraints_valid"):
        issues.append("previous_contcar_unverified")
    if terminal.get("blockers"):
        issues.append("previous_terminal_frame_mismatch")
    if issues:
        return dict(review, blockers=issues)
    try:
        folder = Path(previous["workdir"])
        start = (folder / "POSCAR").read_bytes()
        end = (folder / "CONTCAR").read_bytes()
        incoming = (Path(current["workdir"]) / "POSCAR").read_bytes()
        review["previous_contcar_sha256"] = hashlib.sha256(end).hexdigest()
        if (
            review["previous_poscar_sha256"] != hashlib.sha256(start).hexdigest()
            or review["current_poscar_sha256"] != hashlib.sha256(incoming).hexdigest()
            or (terminal and terminal.get("contcar_sha256") != review["previous_contcar_sha256"])
        ):
            return dict(review, blockers=["structure_changed_during_review"])
        issues.extend(compare_geometry_text(start.decode(), end.decode(), {}, allow_cell_change=True)["blockers"])
        issues.extend(compare_geometry_text(end.decode(), incoming.decode(), {}, fixed_geometry=True)["blockers"])
        if static:
            from chem_compute_vasp.calculation_analysis import (
                _check_static_execution,
                static_mode_blockers,
            )

            review["static_input_matches_previous_contcar"] = not issues
            checks = static_mode_blockers(settings, "outcar")
            if (not outcar.get("completed") or not outcar.get("source_unchanged") or outcar.get("truncated")
                    or outcar.get("run_header_count", 0) > 1 or not frame or not frame.get("input_positions_direct")):
                checks.append("static_final_force_geometry_unavailable")
            else:
                checks.extend(_check_static_execution(
                    incoming.decode(), review, dict(ionic_settings=settings, final_ionic_step=frame), None,
                ))
                review["current_force_table_line"] = frame.get("force_table_line")
                review["current_max_position_delta_atom_1based"] = frame.get("max_position_delta_atom_1based")
            if not checks:
                review["current_terminal_force_geometry"] = "matched"
            elif any(b.endswith("_mismatch") for b in checks):
                review["current_terminal_force_geometry"] = "mismatch"
            issues.extend(checks)
            if terminal.get("status") != "matched":
                issues.append("previous_terminal_frame_unverified")
    except (ValueError, IndexError, KeyError, OSError, RuntimeError, StopIteration, TypeError, ArithmeticError):
        issues.append("continuation_geometry_unavailable")
    return dict(review, status="unverified" if issues else "structure_matched", blockers=issues)


def recovery_frame_schema() -> JsonDict:
    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    fields = {
        "poscar_sha256": digest, "outcar_sha256": digest, "review_sha256": digest,
        "ionic_iteration": {"type": "integer", "minimum": 1},
        "force_table_line": {"type": "integer", "minimum": 1},
        "parent_convergence": {"enum": ["converged", "not_converged", "unknown"]},
    }
    return {
        **object_schema(fields, required=list(fields)),
        "description": "原样沿用 vasp_recovery_advice 的候选来源记录。Keep the reviewed inline geometry "
                       "and source hashes together in runbook.md, not as convergence or restart approval.",
    }


def frame_digest(metadata: JsonDict, structure_sha256: str) -> str:
    """Detect mixed preview records, not authenticate the source calculation."""
    record = {"recovery_frame": metadata, "structure_sha256": structure_sha256}
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def matches_recovery_frame(arguments: JsonDict, source_sha256: str | None) -> bool:
    """Check one inline snapshot, not the state of the original working directory."""
    if not source_sha256 or arguments.get("poscar_content") is None:
        return False
    frame = arguments.get("recovery_frame")
    metadata = dict(frame) if isinstance(frame, dict) else {}
    review_hash = metadata.pop("review_sha256", None)
    return (
        arguments.get("expected_structure_sha256") == source_sha256
        and set(metadata) == {"poscar_sha256", "outcar_sha256", "ionic_iteration", "force_table_line", "parent_convergence"}
        and all(re.fullmatch("[0-9a-f]{64}", str(metadata[k])) for k in ("poscar_sha256", "outcar_sha256"))
        and all(type(metadata[k]) is int and metadata[k] > 0 for k in ("ionic_iteration", "force_table_line"))
        and metadata["parent_convergence"] in ("converged", "not_converged", "unknown")
        and review_hash == frame_digest(metadata, source_sha256)
    )


def selected_candidate(workdir: Path, diagnosis: JsonDict, review: JsonDict, iteration: int) -> JsonDict:
    """Expose one reviewed ionic geometry as a new inline input, not a continuation."""
    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    from servers.structure_poscar import _parse_poscar_bytes

    source = diagnosis.get("outcar_summary") or {}
    data = source.pop("_selected_geometry", {}) or {}
    mapping = review["atom_mapping"]
    result: JsonDict = {
        "status": "unavailable", "scope": "geometry_only", "ionic_iteration": iteration,
        "poscar_sha256": mapping.get("poscar_sha256"), "outcar_sha256": source.get("source_sha256"),
    }
    frame = next((r for r in review["frames"] if r["ionic_iteration"] == iteration), None)
    if not frame:
        return dict(result, reason="outside_window_or_missing")
    result.update(force_table_line=frame["force_table_line"], scf_converged=frame["scf_converged"])
    if frame["scf_converged"] is not True:
        return dict(result, reason="selected_scf_not_confirmed")
    if mapping["status"] != "initial_rows_matched":
        return dict(result, reason="original_atom_mapping_unverified")
    segment = diagnosis["trajectory_health"]["segments"][-1]
    params = segment["parameters"]
    if params.get("IBRION") not in {"1", "2", "3"} or params.get("NSW") == "0":
        return dict(result, reason="ordinary_relaxation_not_confirmed")
    rows = segment["frames"]
    if not data or not any(
        row["step"] == data["step"] and row["force_table_line"] == frame["force_table_line"] for row in rows
    ):
        return dict(result, reason="force_frame_unverified")
    step = data["force_step"]
    # Only an ion-electron footer bound to this same table can supply
    # TOTEN. A missing footer need not invalidate a geometry-only preview.
    result.update(
        force_step=data["step"], active_max_force_ev_per_ang=frame["active_max_force_ev_per_ang"],
        free_energy_ev=step["energies_ev"].get("free_energy_ev") if step["energy_footer_count"] == 1 else None,
    )
    if review.get("active_force_limitation"):
        result["active_force_limitation"] = review["active_force_limitation"]
        result["poscar_projected_max_force_ev_per_ang"] = result["active_max_force_ev_per_ang"]
        result["active_max_force_ev_per_ang"] = None
    fixed = params.get("ISIF") in {"0", "1", "2"}
    if not data.get("cell_ang") or (not fixed and not data["cell_from_force_iteration"]):
        return dict(result, reason="force_frame_cell_unverified")
    try:
        content = (workdir / "POSCAR").read_bytes()
        if hashlib.sha256(content).hexdigest() != result["poscar_sha256"]:
            return dict(result, reason="source_changed_during_review")
        parsed = _parse_poscar_bytes(content, allow_velocity_block=True)
        if fixed:
            import numpy as np

            if not np.allclose(parsed["lattice"], data["cell_ang"], atol=2e-5, rtol=0):
                return dict(result, reason="fixed_lattice_mismatch")
        lattice = parsed["lattice"] if fixed else data["cell_ang"]
        flags = parsed["selective_flags"]
        positions = data["positions_ang"]
        if len(positions) != len(parsed["atom_symbols"]):
            return dict(result, reason="force_frame_count_mismatch")
        lines = [f"OUTCAR ionic iteration {iteration} (trial geometry)", "1.0"]
        lines.extend(" ".join(map(str, row)) for row in lattice)
        lines.extend([" ".join(parsed["symbols"]), " ".join(map(str, parsed["counts"]))])
        if flags:
            lines.append("Selective dynamics")
        lines.append("Cartesian")
        for i, xyz in enumerate(positions):
            fields = list(map(str, xyz))
            if flags:
                fields.extend("T" if active else "F" for active in flags[i])
            lines.append(" ".join(fields))
        text = "\n".join(lines) + "\n"
        if len(text.encode()) > 8_000_000:
            return dict(result, reason="inline_poscar_too_large")
        checks = compare_geometry_text(
            content.decode(), text, {"frozen_tolerance_ang": 2e-5}, allow_cell_change=not fixed,
        )
        if checks["blockers"]:
            return dict(result, reason="frame_structure_mismatch", blockers=checks["blockers"])
    except (ValueError, IndexError, KeyError, OSError, RuntimeError, StopIteration, TypeError, ArithmeticError):
        return dict(result, reason="frame_structure_unreadable")
    digest = hashlib.sha256(text.encode()).hexdigest()
    metadata = {key: result[key] for key in ("poscar_sha256", "outcar_sha256", "ionic_iteration", "force_table_line")}
    metadata["parent_convergence"] = (diagnosis.get("convergence") or {}).get("status", "unknown")
    return dict(
        result, status="candidate", lattice_source="fixed_POSCAR" if fixed else "force_iteration",
        force_peaks={
            "source": "OUTCAR TOTAL-FORCE", "unit": "eV/angstrom",
            "basis": "cartesian", "gradient_convention": "negative_reported_force",
            "scope": "unprojected_vectors_not_displacements",
            "atoms": [
                {
                    "poscar_row_1based": i, "element": parsed["atom_symbols"][i - 1],
                    "mobile_direct": flags[i - 1] if flags else [True] * 3,
                    "position_ang": list(positions[i - 1]),
                    "max_raw": i == frame["max_force_atom_1based"],
                    "max_active": i == frame["active_max_force_atom_1based"],
                    "force": list(force), "gradient": [-v for v in force],
                    "active_force_norm": active,
                }
                for i, force, active in data["peak_forces"]
            ],
        },
        preview={
            "server": "vasp", "tool": "vasp_input_bundle_compile",
            "arguments": {
                "task_family": "relax", "write": False, "defer_potcar": True,
                "expected_structure_sha256": digest,
                "recovery_frame": {**metadata, "review_sha256": frame_digest(metadata, digest)},
                "poscar_content": text,
            },
            "supply": ["workdir", "periodic_boundary_flags", "kpoints"],
        },
    )
