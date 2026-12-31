"""One local, pinned structure for static convergence-series input previews."""

from __future__ import annotations

import math
from pathlib import Path

from chem_compute_vasp.periodic_sampling import grid_problems, periodic_flags
from chem_mcp_shared import JsonDict

from servers.authorization import AuthorizationTicketRootPolicyError, assert_no_reparse_path
from servers.structure_poscar import _parse_poscar_bytes


def _fixed_settings(axis: str, settings: JsonDict, flags: list[bool]) -> JsonDict:
    """Translate only the fixed settings supported by the series readback."""
    settings = settings.copy()
    scheme = settings.pop("scheme", "Gamma")
    shift = settings.pop("shift", [0, 0, 0])
    if scheme not in ("Gamma", "Monkhorst") or (
        not isinstance(shift, list) or len(shift) != 3
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in shift)
    ):
        raise ValueError("convergence_invalid_scheme_or_shift")
    if problems := grid_problems(flags, [1, 1, 1], shift):
        raise ValueError(problems[0])
    fixed: JsonDict = {"kpoints_strategy": scheme.lower(), "shift": shift}
    if axis == "encut":
        mesh = settings.pop("mesh", None)
        if not isinstance(mesh, list) or len(mesh) != 3 or any(type(n) is not int or n <= 0 for n in mesh):
            raise ValueError("convergence_encut_requires_expected_settings_mesh")
        fixed["kpoints"] = mesh
    if axis == "kpoints":
        cutoff = settings.get("ENCUT")
        if type(cutoff) not in (float, int) or not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("convergence_kpoints_requires_expected_settings_ENCUT")
    for name, value in settings.items():
        if name == "LSOL" and type(value) is bool:
            continue
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("convergence_invalid_fixed_tag:" + name)
    fixed["incar_overrides"] = {**settings, "NSW": 0, "IBRION": -1}
    return fixed


def inspect_local_scan(arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.modeling.specialized import inspect_periodic_workflow
    from chem_compute_vasp.modeling.structures import LocalStructureSnapshot

    request = arguments["modeling_request"].copy()
    params = arguments["analysis_parameters"]
    preflight = arguments.get("mode") in ("preflight", "prepare")
    root = Path(arguments["workdir"]).absolute()
    try:
        axis = request["axis"]
        if (axis not in ("kpoints", "encut", "encut_kpoints") or params.get("observable")
                or arguments.get("axis_checks") or arguments.get("free_energy")
                or "selective_dynamics_flags" in request or "source_structure" in request):
            raise ValueError("structure_path_requires_single_fixed_geometry_scan")
        flags = periodic_flags(request.pop("periodic_boundary_flags", None))
        if flags is None:
            raise ValueError("structure_path_requires_periodic_boundary_flags")
        path = root / request.pop("structure_path")
        if ".." in path.parts:
            raise ValueError("convergence_invalid_structure_path")
        assert_no_reparse_path(Path(path.anchor), path)
        if not path.is_file() or path.stat().st_size > 8_000_000:
            raise ValueError("convergence_structure_missing_or_oversized")
        parsed = _parse_poscar_bytes(path.read_bytes(), allow_velocity_block=path.name.upper() == "CONTCAR")
        if len(parsed["atom_symbols"]) > 10_000:
            raise ValueError("convergence_structure_too_large")
        digest = parsed["source_poscar_sha256"]
        if request.pop("expected_structure_sha256", digest) != digest:
            raise ValueError("structure_identity_changed")
        masks = parsed["selective_flags"]
        fixed = [i for i, row in enumerate(masks) if not any(row)]
        source = LocalStructureSnapshot.from_payload(
            structure_id="poscar." + digest, lattice_angstrom=parsed["lattice"],
            species=parsed["atom_symbols"], fractional_coordinates=parsed["fractional"],
            pbc=(flags[0], flags[1], flags[2]), constraints=[fixed] if fixed else [],
        )
        request["source_structure"] = source.model_dump(mode="json")
        if masks:
            request["selective_dynamics_flags"] = masks
        result = inspect_periodic_workflow(
            root, request, params, preflight, {}, None,
            workers=arguments.get("workers", 1), reuse=arguments.get("reuse_observations", False),
            input_sha256_by_point=arguments.get("input_sha256_by_point"),
        )
        result["structure_source"] = {
            "structure_path": str(path), "expected_structure_sha256": digest,
            "periodic_boundary_flags": flags, "symbols": parsed["symbols"], "counts": parsed["counts"],
            "fixed_atoms": len(fixed), "partial_atoms": sum(any(row) and not all(row) for row in masks),
        }
        for point in result["points"]:
            point.pop("selective_dynamics_flags", None)
            scan = point.pop("input_bundle_arguments", None)
            if scan is None:
                continue
            # A collected scan can be inspected without choosing a new input
            # policy. Keep its diagnostics even when retries lack fixed tags.
            try:
                common = _fixed_settings(axis, params.get("expected_settings", {}), flags)
            except ValueError as exc:
                if preflight:
                    raise
                point["preview_unavailable"] = str(exc)
                continue
            scan.pop("poscar_content")
            point["input_bundle_arguments"] = {
                **common, **scan,
                "incar_overrides": {**common["incar_overrides"], **scan.get("incar_overrides", {})},
                "workdir": str(root / point["key"]), "task_family": "static",
                "poscar_path": str(path), "expected_structure_sha256": digest,
                "periodic_boundary_flags": flags, "defer_potcar": True, "write": False,
            }
        return result
    except (AuthorizationTicketRootPolicyError, OSError, KeyError, TypeError, ValueError) as exc:
        return {
            "status": "needs_attention", "task_family": "convergence", "points": [],
            "blockers": [str(exc) if isinstance(exc, ValueError) else "invalid_convergence_source"],
            "can_promote_to_success": False,
        }
