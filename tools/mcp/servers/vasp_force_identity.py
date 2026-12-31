"""Join reviewed force peaks to initial POSCAR rows, not nearest final sites."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from chem_mcp_shared import JsonDict

from servers.authorization import assert_no_reparse_path


def _candidate_rows(manifest: Path, content: bytes) -> tuple[str, list[JsonDict]]:
    from servers.structure_source_artifacts import stable_json_hash
    from servers.vasp_recommendations import _native_adsorption_candidate

    assert_no_reparse_path(Path(manifest.anchor), manifest)
    identity, _ = _native_adsorption_candidate(manifest, content)
    checksum = identity["atom_identity_map_sha256"]
    # The existing builder verifier returns a digest and groups. Bind the
    # detailed rows back to that digest even if the manifest was replaced.
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    rows, = [
        candidate["atom_identity_map"] for candidate in json.loads(manifest.read_bytes())["candidates"]
        if candidate["atom_identity_map_sha256"] == checksum
    ]
    if stable_json_hash({"poscar_sha256": digest, "atom_identity_map": rows}) != checksum:
        raise ValueError("candidate_atom_map_unverified")
    return checksum, rows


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
        parsed = _parse_poscar_bytes(content)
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
        checksum, mapping = _candidate_rows(workdir / manifest, content)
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


def continuation_review(previous: JsonDict, current: JsonDict) -> JsonDict:
    """Compare declared structures, not electronic settings, scheduler state or force windows."""
    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    terminal = previous.get("diagnosis", {}).get("terminal_geometry_review") or {}
    review: JsonDict = {
        "status": "unverified", "scope": "previous_CONTCAR_to_current_POSCAR_only",
        "previous_terminal_force_geometry": terminal.get("status", "unverified"),
        "order_source": "user", "force_windows_merged": False,
    }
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
    except (ValueError, IndexError, KeyError, OSError, RuntimeError, StopIteration, TypeError, ArithmeticError):
        issues.append("continuation_geometry_unavailable")
    return dict(review, status="unverified" if issues else "structure_matched", blockers=issues)
