"""Existing NEB consistency and continuation preparation."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from chem_mcp_shared import JsonDict


def _endpoint(path: Path) -> JsonDict:
    from servers.vasp_compute_audit import load_vasp_audit_utils_module

    try:
        raw = path.read_bytes()
    except OSError:
        return {"parseable": False, "path": str(path)}
    parsed: JsonDict = load_vasp_audit_utils_module().parse_poscar(path, text=raw.decode("utf-8", "replace"))
    if parsed.get("parseable"):
        parsed["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return parsed


def _endpoint_review(
    first: JsonDict, last: JsonDict, settings: JsonDict | None, count: int | None,
) -> JsonDict:
    """Keep the initial order. Never infer a permutation from proximity."""
    size = first["atom_count"]
    order = list(range(size))
    pbc = [True, True, True]
    if settings is not None:
        order = settings["final_indices_for_initial_zero_based"]
        pbc = settings["periodic_boundary_flags"]
        if not count:
            raise ValueError("neb_interpolation_image_count_required")
        if (not isinstance(order, list) or len(order) != size or any(type(i) is not int for i in order)
                or sorted(order) != list(range(size))):
            raise ValueError("neb_endpoint_mapping_must_be_permutation")
        if not isinstance(pbc, list) or len(pbc) != 3 or any(type(flag) is not bool for flag in pbc):
            raise ValueError("neb_interpolation_periodic_boundary_flags_required")
        if first["atom_symbols"] != [last["atom_symbols"][i] for i in order]:
            raise ValueError("neb_endpoint_mapping_species_mismatch")
    cell = first["lattice"]
    if any(math.dist(a, b) > 1e-8 for a, b in zip(cell, last["lattice"], strict=True)):
        raise ValueError("neb_endpoint_cell_mismatch")
    flags = first["selective_flags"] or [[True] * 3] * size
    terminal_flags = last["selective_flags"] or [[True] * 3] * size
    if flags != [terminal_flags[i] for i in order]:
        raise ValueError("neb_endpoint_constraint_mismatch")
    final = [list(last["fractional"][i]) for i in order]
    fixed = []
    for i, row in enumerate(flags):
        if not any(row):
            fixed.append(i)
        for axis, mobile in enumerate(row):
            if mobile:
                continue
            initial = first["fractional"][i][axis]
            delta = final[i][axis] - initial
            offset = round(delta) if pbc[axis] else 0
            if abs(delta - offset) * math.hypot(*cell[axis]) > 1e-7:
                raise ValueError("neb_endpoint_fixed_coordinate_moved")
            final[i][axis] = initial
    if settings is None:
        return {"atom_mapping_basis": "raw_file_order_only"}
    if any(0 < sum(row) < 3 for row in flags):
        raise ValueError("neb_interpolation_partial_axis_constraints_unsupported")
    if len(fixed) == size:
        raise ValueError("neb_interpolation_no_mobile_atoms")
    from chem_compute_vasp.modeling import LocalStructureSnapshot

    def snapshot(label: str, source: JsonDict, coordinates: list[list[float]]) -> JsonDict:
        return LocalStructureSnapshot.from_payload(
            structure_id=label + "-" + source["source_sha256"],
            species=first["atom_symbols"], lattice_angstrom=cell,
            fractional_coordinates=coordinates, pbc=(pbc[0], pbc[1], pbc[2]), constraints=[fixed] if fixed else [],
        ).model_dump(mode="json")

    return {
        "atom_mapping_basis": "explicit_for_interpolation_only",
        "final_indices_for_initial_zero_based": order,
        "interpolation_call": {
            "server": "vasp", "tool": "vasp_modeling_neb_interpolate",
            "arguments": {
                "request_id": settings["request_id"],
                "initial_structure": snapshot("initial", first, first["fractional"]),
                "final_structure": snapshot("final", last, final),
                "intermediate_image_count": count,
                "shortest_cartesian": settings["shortest_cartesian"],
            },
        },
    }


def vasp_neb_input_consistency_gate(arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.neb_band_reader import image_count

    from servers.vasp_input_contracts import normalize_incar_mapping

    initial = _endpoint(Path(str(arguments["initial_poscar"])).resolve())
    final = _endpoint(Path(str(arguments["final_poscar"])).resolve())
    raw = arguments.get("incar") or {}
    incar = normalize_incar_mapping(raw)
    blockers = []
    warnings = []
    recovery = {}
    declared = requested = None
    try:
        if sum(str(key).strip().upper() == "IMAGES" for key in raw) > 1:
            raise ValueError("neb_images_invalid")
        declared = image_count(incar["IMAGES"]) if "IMAGES" in incar else None
        requested = image_count(arguments["neb_images"]) if "neb_images" in arguments else None
        if declared is not None and requested is not None and declared != requested:
            blockers.append("neb_images_incar_mismatch")
    except ValueError:
        blockers.append("neb_images_invalid")
    if arguments.get("recovery_source_dir") and not blockers:
        from chem_compute_vasp.neb_image_review import compare_recovery_inputs

        try:
            recovery = compare_recovery_inputs(
                Path(arguments["recovery_source_dir"]), Path(arguments["initial_poscar"]),
                Path(arguments["final_poscar"]), incar, arguments.get("neb_images"),
            )
            blockers.extend(recovery["blockers"])
        except (OSError, ValueError, UnicodeError):
            blockers.append("neb_recovery_inputs_unverified")
    if not initial.get("parseable"):
        blockers.append("neb_initial_endpoint_unparseable")
    if not final.get("parseable"):
        blockers.append("neb_final_endpoint_unparseable")
    if initial.get("atom_count") != final.get("atom_count"):
        blockers.append("neb_endpoint_atom_count_mismatch")
    # Only a new, explicitly mapped interpolation can canonicalize the
    # terminal rows. Never reinterpret a recovery or a raw input check.
    reordered = initial.get("symbols") != final.get("symbols")
    if reordered and not blockers and "interpolation" in arguments and not arguments.get("recovery_source_dir"):
        first, last = initial["symbols"], final["symbols"]
        can_align = (
            len(first) == len(set(first)) == len(last) == len(set(last))
            and all(count > 0 for count in initial["counts"])
            and dict(zip(first, initial["counts"], strict=True)) == dict(zip(last, final["counts"], strict=True))
        )
    else:
        can_align = False
    if not can_align:
        if reordered:
            blockers.append("neb_endpoint_species_order_mismatch")
        if initial.get("counts") != final.get("counts"):
            blockers.append("neb_endpoint_species_count_mismatch")
    handoff = {}
    if arguments.get("recovery_source_dir") and "interpolation" in arguments:
        blockers.append("neb_interpolation_not_recovery")
    if not blockers:
        try:
            handoff = _endpoint_review(initial, final, arguments.get("interpolation"), requested or declared)
            if can_align:
                warnings.append("neb_final_species_blocks_remapped_for_interpolation_only")
                handoff["raw_endpoint_species_order_compatible"] = False
                handoff["interpolation_species_order"] = initial["symbols"]
        except (ValueError, TypeError, KeyError, ImportError) as exc:
            blockers.append(str(exc) if str(exc).startswith("neb_") else "neb_endpoint_review_unavailable")
    if incar.get("ISIF") and str(incar["ISIF"]) != "2":
        warnings.append("neb_usually_requires_fixed_cell_isif_2")
    if "LCLIMB" not in incar:
        warnings.append("neb_missing_lclimb")
    if str(incar.get("IBRION")) == "3" and "IOPT" not in incar:
        warnings.append("neb_ibrion_3_without_vtst_iopt")
    return {
        "schema_version": "chem_compute_vasp_neb_input_consistency_gate.v1",
        "gate_status": "PASS" if not blockers else "BLOCK",
        **handoff,
        **({"recovery_comparison": recovery} if recovery else {}),
        "blockers": sorted(set(blockers)),
        "warnings": sorted(set(warnings)),
        "initial_endpoint": {
            "path": initial.get("path"),
            "source_sha256": initial.get("source_sha256"),
            "parseable": initial.get("parseable"),
            "symbols": initial.get("symbols"),
            "counts": initial.get("counts"),
            "atom_count": initial.get("atom_count"),
        },
        "final_endpoint": {
            "path": final.get("path"),
            "source_sha256": final.get("source_sha256"),
            "parseable": final.get("parseable"),
            "symbols": final.get("symbols"),
            "counts": final.get("counts"),
            "atom_count": final.get("atom_count"),
        },
        "publication_ready": False,
        "can_promote_to_success": False,
    }


def stage_vasp_neb_continuation(arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.neb_continuation_staging import (
        VaspNebContinuationStagingError,
        VaspNebContinuationStagingRequest,
        VaspNebContinuationStagingService,
    )

    from servers.vasp_submit_authorization import validate_vasp_continuation_staging_authorization

    request = VaspNebContinuationStagingRequest(
        source_root=Path(str(arguments["source_root"])),
        staging_root=Path(str(arguments["staging_root"])),
        task_id=str(arguments["task_id"]),
        neb_images=int(arguments["neb_images"]),
        submit_script_name=str(arguments["submit_script_name"]),
    )
    service = VaspNebContinuationStagingService()
    try:
        plan = service.plan(request)
    except (OSError, ValueError, VaspNebContinuationStagingError) as exc:
        return {
            "status": "BLOCK",
            "blockers": [str(exc)],
            **({"geometry_review": exc.geometry_review} if getattr(exc, "geometry_review", None) else {}),
            "submission_performed": False,
            "can_submit": False,
            "side_effect_level": "P0_readonly",
            "publication_ready": False,
        }

    dry_run = bool(arguments.get("dry_run", not arguments.get("write")))
    write = bool(arguments.get("write")) and not dry_run
    authorization_arguments = dict(arguments)
    authorization_arguments["workdir"] = str(plan.staged_locator)
    authorization = (
        validate_vasp_continuation_staging_authorization(
            authorization_arguments,
            action="stage_vasp_neb_continuation",
            expected_artifacts=["NEB_IMAGES.manifest.json"],
        )
        if write
        else {"status": "not_required"}
    )
    if write and authorization.get("status") != "authorized":
        return {
            "status": "BLOCK",
            "blockers": ["authorization_ticket_required"],
            "staging_locator": str(plan.staged_locator),
            "input_manifest": plan.input_manifest.model_dump(mode="json"),
            "authorization": authorization,
            "submission_performed": False,
            "can_submit": False,
            "side_effect_level": "P0_readonly",
            "publication_ready": False,
        }

    try:
        receipt = service.materialize(plan) if write else None
    except (OSError, ValueError, VaspNebContinuationStagingError) as exc:
        return {
            "status": "BLOCK",
            "blockers": [str(exc)],
            "staging_locator": str(plan.staged_locator),
            "input_manifest": plan.input_manifest.model_dump(mode="json"),
            "authorization": authorization,
            "submission_performed": False,
            "can_submit": False,
            "side_effect_level": "P2_local_file_write" if write else "P0_readonly",
            "publication_ready": False,
        }
    return {
        "status": "staged" if receipt is not None else "ready",
        "dry_run": dry_run,
        "write": write,
        "staging_locator": str(plan.staged_locator),
        "input_manifest": plan.input_manifest.model_dump(mode="json"),
        "image_lineage": [
            {
                "image_id": item.image_id,
                "source_relative_path": item.source_relative_path,
                "target_relative_path": item.target_relative_path,
                "sha256": item.sha256,
            }
            for item in plan.image_lineage
        ],
        "lineage_manifest_sha256": (
            receipt.lineage_manifest_sha256 if receipt is not None else None
        ),
        "already_materialized": receipt.already_materialized if receipt is not None else False,
        "authorization": authorization,
        "next_gate": "signed_submission_authority_required",
        "submission_performed": False,
        "can_submit": False,
        "side_effect_level": "P2_local_file_write" if write else "P0_readonly",
        "publication_ready": False,
        "can_promote_to_success": False,
    }


def issue_vasp_neb_continuation_submission(arguments: JsonDict) -> JsonDict:
    from chem_compute_core import DomainRef

    try:
        preparation_ref = DomainRef.model_validate(arguments["preparation_ref"])
        if preparation_ref.ref_type != "vasp_neb_continuation_submission_preparation":
            raise ValueError("preparation_ref_type_invalid")
        try:
            from tools.mcp import vasp_submission_factory
        except ImportError:
            import vasp_submission_factory  # type: ignore[no-redef]

        receipt = vasp_submission_factory.issue_vasp_neb_continuation_submission(
            submission_locator=str(arguments["submission_locator"]),
            preparation_ref=preparation_ref,
        )
    except Exception as exc:
        return {
            "status": "BLOCK",
            "blockers": [getattr(exc, "blocker", str(exc))],
            "submission_performed": False,
            "can_submit": False,
            "side_effect_level": "P0_readonly",
            "publication_ready": False,
            "can_promote_to_success": False,
        }
    return {
        "status": "authority_issued",
        "submission_locator": receipt.submission_locator,
        "submission_ref": receipt.submission_ref.model_dump(mode="json"),
        "resolved_submission_ref": receipt.resolved_submission_ref.model_dump(mode="json"),
        "next_gate": "canonical_submission_preflight_required",
        "submission_performed": False,
        "can_submit": False,
        "side_effect_level": "P3_project_authority_write",
        "publication_ready": False,
        "can_promote_to_success": False,
    }


def prepare_vasp_neb_continuation_submission(arguments: JsonDict) -> JsonDict:
    from chem_compute_core import DomainRef

    try:
        approval_ref = DomainRef.model_validate(arguments["approval_ref"])
        if approval_ref.ref_type != "vasp_neb_execution_input_approval":
            raise ValueError("approval_ref_type_invalid")
        try:
            from tools.mcp import vasp_submission_factory
        except ImportError:
            import vasp_submission_factory  # type: ignore[no-redef]

        receipt = vasp_submission_factory.prepare_vasp_neb_continuation_submission(
            submission_locator=str(arguments["submission_locator"]),
            approval_ref=approval_ref,
            authorization_ticket_path=str(arguments["authorization_ticket_path"]),
            ticket_root=(str(arguments["ticket_root"]) if arguments.get("ticket_root") else None),
        )
    except Exception as exc:
        return {
            "status": "BLOCK",
            "blockers": [getattr(exc, "blocker", str(exc))],
            "submission_performed": False,
            "can_submit": False,
            "side_effect_level": "P0_readonly",
            "publication_ready": False,
            "can_promote_to_success": False,
        }
    return {
        "status": "prepared",
        "preparation_ref": receipt.preparation_ref.model_dump(mode="json"),
        "submission_locator": receipt.submission_locator,
        "source_input_ref": receipt.submission_ref.model_dump(mode="json"),
        "next_gate": "canonical_submission_reference_issuance_required",
        "submission_performed": False,
        "can_submit": False,
        "side_effect_level": "P3_project_authority_write",
        "publication_ready": False,
        "can_promote_to_success": False,
    }
