"""Explicit VASP task recommendations and scientific setting defaults."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from chem_compute_vasp.force_metrics import displacement_review
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.magnetic_seeds import (
    element_table_magmom,
    inherit_collinear_moments,
    magnetic_candidate,
    propagate_bulk_afm_candidate,
    read_collinear_site_moments,
    site_group_candidates,
    wyckoff_magnetic_candidates,
)
from chem_compute_vasp.modeling.adsorbate_vibration import adsorbate_vibration_policy
from chem_compute_vasp.periodic_sampling import boundary_geometry, periodic_flags, sampling_mesh
from chem_mcp_shared import JsonDict, normalize_remote_target, optional_string

from servers.vasp_incar_profiles import (
    INCAR_PROFILE_DEFAULTS,
    METHOD_DEFAULT_VERSIONS,
    VASP_TASK_FAMILY_MATRIX,
)

if TYPE_CHECKING:
    from chem_compute_vasp.modeling.common import LocalModelCandidate


_DEFECT_OPERATIONS = {"vacancy_enumeration", "substitution_enumeration"}


def _neutral_defect_identity(candidate: LocalModelCandidate) -> JsonDict:
    """Retain the declared host site; only the output snapshot is digest-bound."""
    snapshot, meta = candidate.structure, candidate.metadata
    kind = candidate.operation.removesuffix("_enumeration")
    charge = meta.get("charge_state")
    # The generator binds .q±n to the structure ID for charged geometries.
    # Metadata alone cannot convert one into a neutral calculation.
    if (type(charge) is not int or charge != 0 or meta.get("charge_state_policy") != "explicit_enumeration_only"
            or not re.search(rf"\.{kind}-[0-9]+$", snapshot.structure_id)
            or candidate.candidate_id != snapshot.structure_id + ".candidate"):
        raise ValueError("defect_preview_requires_unmodified_neutral_candidate")
    site, parent_id = meta.get("site_index"), meta.get("source_index")
    target = meta.get("target_species")
    vacancy = kind == "vacancy"
    if (type(site) is not int or type(parent_id) is not int or parent_id < 0
            or not isinstance(target, str) or not target
            or not 0 <= site < len(snapshot.species) + int(vacancy)
            or (vacancy and any(atom.source_index == parent_id for atom in snapshot.atom_identity))
            or (not vacancy and (snapshot.atom_identity[site].source_index != parent_id
                                 or snapshot.species[site] == target))):
        raise ValueError("defect_candidate_host_site_inconsistent")
    return {
        "kind": kind, "charge_state": charge, "site_index": site, "source_index": parent_id,
        "target_species": target, "substitute_species": None if vacancy else snapshot.species[site],
        "host_site_basis": "declared_zero_based_host_row_not_independently_verified",
    }


def vasp_task_family_matrix(arguments: JsonDict) -> JsonDict:
    requested = optional_string(arguments.get("task_family"))
    if requested:
        family = normalize_task_family(requested)
        if family not in VASP_TASK_FAMILY_MATRIX:
            raise ValueError(f"unsupported VASP task family: {family}")
        families = {family: VASP_TASK_FAMILY_MATRIX[family]}
    else:
        families = VASP_TASK_FAMILY_MATRIX
    return {
        "status": "ok",
        "family_count": len(families),
        "families": families,
    }


def _zero_coverage_control(candidate: LocalModelCandidate) -> bool:
    """A bare member of a coverage series needs both a declaration and matching atom roles."""
    if candidate.operation != "adsorbate_coverage_enumeration":
        return False
    meta = candidate.metadata
    count = meta.get("coverage_site_count")
    fraction = meta.get("coverage_fraction")
    density = meta.get("adsorbates_per_nm2")
    sites = meta.get("site_ids")
    bare = all(atom.role == "substrate" for atom in candidate.structure.atom_identity)
    if not bare and 0 not in (count, fraction, density) and sites != []:
        return False
    if not (
        bare and type(count) is int and count == 0 and sites == []
        and type(fraction) in (int, float) and fraction == 0
        and type(density) in (int, float) and density == 0
    ):
        raise ValueError("modeling_candidate_zero_coverage_metadata_or_roles_mismatch")
    return True


def _modeling_candidate(
    arguments: JsonDict, *, direct_masks: list[list[bool]] | None = None,
) -> tuple[bytes, JsonDict, JsonDict]:
    """Bridge a modeled structure without regrouping atoms or reinterpreting its PBC."""
    from io import StringIO

    from ase.io.vasp import write_vasp
    from chem_compute_vasp.modeling.adapters import snapshot_to_ase
    from chem_compute_vasp.modeling.common import LocalModelCandidate

    if any(key in arguments for key in (
        "structure_path", "magnetic_order", "bare_slab_workdir",
        "adsorbate_indices", "slab_indices", "atom_indices_index_base",
    )):
        raise ValueError("modeling_candidate_source_or_atom_groups_conflict")
    try:
        candidate = LocalModelCandidate.model_validate(arguments["modeling_candidate"])
    except (ValueError, TypeError):
        raise ValueError("modeling_candidate_invalid_structure_or_digest") from None
    snapshot = candidate.structure
    if snapshot.content_sha256 != candidate.output_sha256:
        raise ValueError("modeling_candidate_output_sha256_mismatch")
    family = normalize_task_family(str(arguments.get("task_family") or "relax"))
    defect = candidate.operation in _DEFECT_OPERATIONS
    if candidate.operation == "supercell_transform" or defect:
        if defect and (family not in {"relax", "static"} or "fixed_layer_count" in arguments):
            raise ValueError("defect_requires_relax_or_static_without_layer_override")
        if family not in {"relax", "static", "phonon"} or "fixed_layer_count" in arguments:
            raise ValueError("supercell_requires_relax_static_or_phonon_without_layer_override")
        physical = list(snapshot.pbc)
        if periodic_flags(arguments.get("periodic_boundary_flags")) not in (None, physical):
            raise ValueError("defect_periodic_boundary_flags_conflict" if defect else "supercell_periodic_boundary_flags_conflict")
        fixed = {i for group in snapshot.constraints for i in group}
        if family != "static" and len(fixed) == len(snapshot.species):
            raise ValueError("modeling_relaxation_requires_mobile_atoms")
        # A parent may have many images. Keep its original ID separate from
        # the unique snapshot ID at each POSCAR row. Both are zero-based.
        details: JsonDict = {
            "source_structure_ref": candidate.source_structure_ref, "input_sha256": candidate.input_sha256,
            "source_indices": [atom.source_index for atom in snapshot.atom_identity],
            "parent_source_indices": [atom.parent_source_index for atom in snapshot.atom_identity],
        }
        if defect:
            details["defect"] = _neutral_defect_identity(candidate)
            details["candidate_warnings"] = list(candidate.warnings)
        settings: JsonDict = {"periodic_boundary_flags": physical}
    else:
        zero_coverage = _zero_coverage_control(candidate)
        if zero_coverage:
            if family != "slab" or optional_string(arguments.get("system_type")) not in (None, "slab"):
                raise ValueError("zero_coverage_control_requires_slab")
        elif (candidate.operation, family) not in {
            ("slab_generation", "slab"), ("adsorbate_coverage_enumeration", "adsorption"),
        }:
            raise ValueError("modeling_candidate_requires_matching_slab_or_adsorption_task")
        # SlabGenerator may keep the 3-D simulation cell periodic. That is not
        # evidence for sampling a reciprocal vector across the vacuum.
        physical = [True, True, False]
        flags = arguments.get("periodic_boundary_flags", list(snapshot.pbc))
        if flags != physical or snapshot.pbc[:2] != (True, True):
            raise ValueError("confirm_slab_periodic_boundary_flags_true_true_false")
        if len({i for group in snapshot.constraints for i in group}) == len(snapshot.species):
            raise ValueError("modeling_relaxation_requires_mobile_atoms")
        substrate, adsorbate = [], []
        for i, atom in enumerate(snapshot.atom_identity, 1):
            if atom.role == "substrate" or (family == "slab" and atom.role == "unspecified"):
                substrate.append(i)
            elif family == "adsorption" and atom.role == "adsorbate":
                adsorbate.append(i)
            else:
                raise ValueError("modeling_candidate_review_custom_atom_roles")
        if not substrate or (family == "adsorption" and not adsorbate):
            raise ValueError("modeling_candidate_requires_identified_surface_groups")
        details = {"adsorbate_indices_1based": adsorbate, "slab_indices_1based": substrate}
        if zero_coverage:
            details.update(zero_coverage_control=True, source_structure_ref=candidate.source_structure_ref)
        settings = {"periodic_boundary_flags": physical, "adsorbate_indices": adsorbate, "slab_indices": substrate}
    try:
        buf = StringIO()
        atoms = snapshot_to_ase(snapshot)
        if direct_masks is not None:
            from collections.abc import Callable

            from ase.constraints import FixScaled

            scaled: Callable[[int, tuple[bool, bool, bool]], FixScaled] = FixScaled
            extra = [scaled(i, (not a, not b, not c))
                     for i, (a, b, c) in enumerate(direct_masks) if 0 < a + b + c < 3]
            atoms.set_constraint([*atoms.constraints, *extra])
            details["partial_constraint_atoms"] = len(extra)
        write_vasp(buf, atoms, direct=True, sort=False)
        content = buf.getvalue().encode()
    except (ValueError, KeyError, RuntimeError, ArithmeticError):
        raise ValueError("modeling_candidate_poscar_conversion_failed") from None
    if len(content) > 8_000_000:
        raise ValueError("modeling_candidate_poscar_size_limit")
    if direct_masks is not None:
        from servers.structure_poscar import _parse_poscar_bytes

        if _parse_poscar_bytes(content)["selective_flags"] != direct_masks:
            raise ValueError("supercell_constraint_readback_mismatch")
    identity = {
        "candidate_id": candidate.candidate_id, "operation": candidate.operation,
        "output_sha256": candidate.output_sha256, "snapshot_pbc": list(snapshot.pbc),
        **details, "atom_order": "unchanged", "source_run_verified": False,
    }
    return content, identity, settings


def _native_adsorption_candidate(
    manifest: Path, content: bytes,
) -> tuple[JsonDict, JsonDict]:
    """Bind the builder's zero-based rows to the exact POSCAR used for sampling."""
    from servers.structure_adsorption_endpoints import bind_candidate
    from servers.structure_poscar import _parse_poscar_bytes

    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError("candidate_manifest_requires_regular_file")
    try:
        mapped = bind_candidate(
            {"candidate_manifest_path": str(manifest)}, _parse_poscar_bytes(content), None,
        )
    except (OSError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError, ValueError) as exc:
        reason = str(exc)
        if not reason.startswith("candidate_") or not reason.isidentifier():
            reason = "candidate_manifest_or_structure_invalid"
        raise ValueError(reason) from None
    adsorbate = [i + 1 for i in mapped["adsorbate_indices"]]
    slab = [i + 1 for i in mapped["slab_indices"]]
    if not adsorbate or not slab:
        raise ValueError("modeling_candidate_requires_identified_surface_groups")
    identity = {
        "operation": "build_adsorption_candidate", "candidate_manifest_path": str(manifest),
        "atom_identity_map_sha256": mapped["_candidate_map_sha256"],
        "adsorbate_indices_1based": adsorbate, "slab_indices_1based": slab,
        "atom_order": "unchanged_from_builder_poscar", "source_run_verified": False,
    }
    directed = mapped.get("_directed_site")
    if directed and "vacancy" in directed:
        identity["directed_site"] = directed
    return identity, {"adsorbate_indices": adsorbate, "slab_indices": slab}


def vasp_recommend_task_settings(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_compute_audit import load_vasp_audit_utils_module
    from servers.vasp_incar_profiles import normalize_profile
    from servers.vasp_values import is_remote_backend, resolve_vasp_backend

    backend = resolve_vasp_backend(arguments)
    source_workdir = str(arguments["workdir"])
    candidate_content = None
    if "recovery_frame" in arguments or "poscar_content" in arguments:
        invalid = {**_invalid_structure(backend, source_workdir, ""), "structure_path": None}
        if (is_remote_backend(backend)
                or normalize_task_family(str(arguments.get("task_family") or "relax")) not in {"relax", "static"}):
            return {**invalid, "blockers": ["recovery_frame_requires_local_relax_or_static"]}
        if any(key in arguments for key in (
            "structure_path", "defect_source", "supercell_matrix", "candidate_manifest_path", "candidate_batch",
            "modeling_candidate", "fixed_layer_count", "magnetic_order", "bare_slab_workdir",
            "adsorbate_indices", "slab_indices", "atom_indices_index_base",
        )):
            return {**invalid, "blockers": ["recovery_frame_source_or_atom_groups_conflict"]}
        text = arguments.get("poscar_content")
        candidate_content = text.encode() if isinstance(text, str) else None
        if not candidate_content or len(candidate_content) > 8_000_000:
            return {**invalid, "blockers": ["recovery_frame_mismatch"]}
    if "defect_source" in arguments:
        from servers.authorization import AuthorizationTicketRootPolicyError
        from servers.vasp_defect_source import bind, select

        try:
            if (is_remote_backend(backend)
                    or normalize_task_family(str(arguments.get("task_family") or "relax")) not in {"relax", "static"}):
                raise ValueError("defect_source_requires_local_relax_or_static")
            arguments = select(arguments)
        except (AuthorizationTicketRootPolicyError, OSError, TypeError, KeyError, ValueError, AttributeError) as exc:
            reason = str(exc) if str(exc).startswith("defect_") else "invalid_defect_source"
            return {**_invalid_structure(backend, source_workdir, ""), "blockers": [reason]}
    supercell_source = None
    supercell_masks = None
    if "supercell_matrix" in arguments:
        from servers.vasp_supercell import recommendation_source

        try:
            if is_remote_backend(backend):
                raise ValueError("supercell_preview_local_only")
            arguments, supercell_source, supercell_masks = recommendation_source(arguments)
        except (ValueError, OSError, ImportError, RuntimeError, ArithmeticError) as exc:
            return {**_invalid_structure(backend, source_workdir, ""), "blockers": [str(exc)]}
    candidate_identity: JsonDict | None = None
    if "candidate_batch" in arguments:
        from servers.vasp_adsorption_previews import adsorption_previews

        invalid = _invalid_structure(backend, source_workdir, "")
        if (
            is_remote_backend(backend) or "candidate_manifest_path" not in arguments
            or normalize_task_family(str(arguments.get("task_family"))) != "adsorption"
            or arguments.get("periodic_boundary_flags") != [True, True, False]
        ):
            return {**invalid, "blockers": ["candidate_batch_requires_local_ab_adsorption_manifest"]}
        if any(key in arguments for key in (
            "structure_path", "expected_structure_sha256", "modeling_candidate", "adsorbate_indices",
            "slab_indices", "atom_indices_index_base", "fixed_layer_count", "magnetic_order",
        )):
            return {**invalid, "blockers": ["candidate_batch_per_structure_settings_conflict"]}
        try:
            return adsorption_previews(arguments, vasp_recommend_task_settings)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            reason = str(exc)
            if not reason.startswith("candidate_batch_") or not reason.isidentifier():
                reason = "candidate_batch_manifest_invalid"
            return {**invalid, "blockers": [reason]}
    if "candidate_manifest_path" in arguments:
        error = None
        if is_remote_backend(backend):
            error = "candidate_manifest_local_only"
        elif normalize_task_family(str(arguments.get("task_family"))) != "adsorption":
            error = "candidate_manifest_requires_adsorption_task"
        elif "structure_path" not in arguments or any(key in arguments for key in (
            "modeling_candidate", "adsorbate_indices", "slab_indices", "atom_indices_index_base",
        )):
            error = "candidate_manifest_requires_only_selected_structure_path"
        elif "fixed_layer_count" in arguments:
            error = "candidate_manifest_set_freeze_policy_at_build_time"
        elif arguments.get("periodic_boundary_flags") != [True, True, False]:
            error = "confirm_slab_periodic_boundary_flags_true_true_false"
        if error:
            return {**_invalid_structure(backend, source_workdir, ""), "blockers": [error]}
    if "modeling_candidate" in arguments:
        try:
            if is_remote_backend(backend):
                raise ValueError("modeling_candidate_local_only")
            candidate_content, candidate_identity, groups = _modeling_candidate(arguments, direct_masks=supercell_masks)
            arguments = {**arguments, **groups}
        except ValueError as exc:
            return {**_invalid_structure(backend, source_workdir, ""), "structure_path": None,
                    "blockers": [str(exc)]}
    selected = str(arguments.get("structure_path", "POSCAR"))
    if not selected.strip() or ".." in PurePosixPath(selected).parts:
        return _invalid_structure(backend, source_workdir, selected)
    if is_remote_backend(backend):
        if (arguments.get("magnetic_order") or {}).get("mode") == "relaxed_sites":
            return {**_invalid_structure(backend, source_workdir, selected),
                    "blockers": ["relaxed_site_moments_require_local_collection"]}
        from chem_mcp_shared import (
            is_remote_sensitive_content_name,
            is_safe_remote_snapshot_basename,
        )

        base = PurePosixPath(source_workdir)
        path = base / selected
        if (path.parent != base or not is_safe_remote_snapshot_basename(path.name)
                or is_remote_sensitive_content_name(path.name)
                or (path.name not in {"POSCAR", "CONTCAR"} and path.suffix.lower() not in {".vasp", ".poscar"})):
            return _invalid_structure(backend, source_workdir, selected)
        target = normalize_remote_target(optional_string(arguments.get("target")))
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=source_workdir,
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
            prefix="chem_compute_vasp_recommend_",
            remote_root=optional_string(arguments.get("remote_root")),
            structure_name=path.name,
        )
        if snapshot.get("status") != "ok" or not snapshot.get("local_workdir") or not (
            Path(snapshot["local_workdir"]) / path.name
        ).is_file():
            return {
                "status": "BLOCK",
                "tool": "vasp_recommend_task_settings",
                "backend": "remote",
                "target": target,
                "workdir": source_workdir,
                "source_workdir": source_workdir,
                "blockers": ["remote_snapshot_failed"],
                "warnings": [],
                "side_effect_level": "P0_readonly",
                "can_apply_automatically": False,
                "can_promote_to_success": False,
                "remote": {
                    "status": snapshot.get("status"),
                    "files": snapshot.get("files", []),
                    "execution": snapshot.get("execution", {}),
                },
            }
        local_arguments = dict(arguments)
        local_arguments["backend"] = "local"
        local_arguments["workdir"] = str(snapshot["local_workdir"])
        local_arguments["structure_path"] = path.name
        bare_snapshot = None
        if normalize_task_family(str(arguments.get("task_family") or "relax")) == "phonon" and (
            bare_workdir := optional_string(arguments.get("bare_slab_workdir"))
        ):
            bare_snapshot = snapshot_remote_single_vasp_workdir(
                source_workdir=bare_workdir,
                target=target,
                fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
                max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
                prefix="chem_compute_vasp_bare_slab_",
                remote_root=optional_string(arguments.get("remote_root")),
                structure_name="POSCAR",
            )
            local_arguments["bare_slab_workdir"] = (
                bare_snapshot["local_workdir"]
                if bare_snapshot.get("status") == "ok" and bare_snapshot.get("local_workdir")
                and (Path(bare_snapshot["local_workdir"]) / "POSCAR").is_file() else None
            )
        result = vasp_recommend_task_settings(local_arguments)
        if bare_snapshot is not None and not local_arguments["bare_slab_workdir"]:
            result.setdefault("recommendation", {})["adsorbate_vibration"] = {
                "status": "unavailable",
                "reason": "remote_bare_slab_snapshot_failed",
            }
        result["backend"] = "remote"
        result["target"] = target
        result["workdir"] = source_workdir
        result["source_workdir"] = source_workdir
        result["snapshot_workdir"] = str(snapshot["local_workdir"])
        result["structure_path"] = str(path)
        # A read-only remote snapshot is not a collected input for the local compiler.
        (result.get("application_plan") or {}).pop("electronic_next", None)
        ((result.get("recommendation") or {}).get("adsorbate_vibration") or {}).pop(
            "preview_parameters", None,
        )
        remote_preview = (result.get("application_plan") or {}).get("preview_parameters")
        if isinstance(remote_preview, dict):
            remote_preview.pop("poscar_path", None)
        result["remote"] = {
            "status": snapshot.get("status"),
            "files": snapshot.get("files", []),
            "execution": snapshot.get("execution", {}),
        }
        return result

    workdir = Path(source_workdir).resolve()
    requested_family = str(arguments.get("task_family") or "relax")
    family = normalize_task_family(requested_family)
    if family not in VASP_TASK_FAMILY_MATRIX:
        return {
            "status": "BLOCK",
            "tool": "vasp_recommend_task_settings",
            "backend": "local",
            "workdir": str(workdir),
            "blockers": [f"unsupported_task_family:{family}"],
            "warnings": [],
            "side_effect_level": "P0_readonly",
            "can_apply_automatically": False,
            "can_promote_to_success": False,
        }
    structure_path = Path("POSCAR") if candidate_content is not None else (workdir / selected).resolve()
    try:
        content = candidate_content if candidate_content is not None else structure_path.read_bytes()
    except OSError:
        content = None
    digest = hashlib.sha256(content).hexdigest() if content is not None else None
    if "expected_structure_sha256" in arguments and arguments["expected_structure_sha256"] != digest:
        return {
            **_invalid_structure(backend, source_workdir, selected),
            "structure_path": None if candidate_content is not None else str(structure_path),
            "blockers": ["structure_source_missing" if content is None else "structure_identity_changed"],
            "structure_sha256": digest,
        }
    if "poscar_content" in arguments:
        from servers.vasp_force_identity import matches_recovery_frame

        if not matches_recovery_frame(arguments, digest):
            return {**_invalid_structure(backend, source_workdir, ""), "structure_path": None,
                    "blockers": ["recovery_frame_mismatch"]}
    if "defect_source" in arguments and content is not None:
        try:
            candidate_identity = bind(workdir, arguments["defect_source"], content)
        except (AuthorizationTicketRootPolicyError, OSError, TypeError, KeyError, ValueError, AttributeError) as exc:
            reason = str(exc) if str(exc).startswith("defect_") else "invalid_defect_source"
            return {**_invalid_structure(backend, source_workdir, selected), "blockers": [reason]}
    if "candidate_manifest_path" in arguments:
        try:
            if content is None:
                raise ValueError("structure_source_missing")
            candidate_identity, groups = _native_adsorption_candidate(
                workdir / arguments["candidate_manifest_path"], content,
            )
            arguments = {**arguments, **groups}
        except ValueError as exc:
            return {**_invalid_structure(backend, source_workdir, selected), "blockers": [str(exc)]}
    poscar: JsonDict = {"parseable": False}
    if content is not None:
        poscar = load_vasp_audit_utils_module().parse_poscar(
            structure_path, text=content.decode("utf-8", errors="replace"), inline=candidate_content is not None,
        )
    blockers: list[str] = []
    warnings: list[str] = []
    assumptions = ["recommendation_is_review_only_not_input_generation"]
    if not poscar.get("parseable"):
        blockers.append("structure_not_parseable")
    surface_axis = (optional_string(arguments.get("surface_axis")) or "z").lower()
    axis_valid = surface_axis in {"x", "y", "z"}
    if not axis_valid:
        warnings.append(f"unsupported_surface_axis:{surface_axis}")
        surface_axis = "z"
    system_type = optional_string(arguments.get("system_type")) or infer_vasp_recommend_system_type(
        family
    )
    intent = family
    if family == "dos_band":
        intent = "dos" if requested_family.strip().lower() == "dos" else "band"
    method_profile = optional_string(arguments.get("method_profile")) or normalize_profile(intent)
    structure_summary = vasp_recommend_structure_summary(poscar, surface_axis)
    boundary: JsonDict = {}
    flags = periodic_flags(arguments.get("periodic_boundary_flags"))
    if poscar.get("parseable"):
        try:
            boundary = boundary_geometry(poscar["lattice"], poscar["fractional"], flags)
        except ValueError as exc:
            blockers.append(str(exc))
    if flags is None:
        assumptions.append("structure_axis_inferred_from_poscar")
        warnings.append("poscar_does_not_declare_physical_periodicity")
    legacy_axis = flags is None and bool(arguments.get("surface_axis")) and (
        family in {"slab", "adsorption"} or system_type.startswith("slab")
    )
    if legacy_axis and axis_valid and boundary:
        flags = _cartesian_slab_flags(poscar["lattice"], surface_axis)
    if boundary and not legacy_axis:
        candidate_flags: list[bool] = boundary["candidate_flags"]
        if flags is not None and flags != candidate_flags:
            warnings.append("declared_periodicity_differs_from_gap_hint_check_vacuum_and_model")
        if flags is None:
            kind = system_type.lower()
            if kind in {"bulk", "crystal", "3d"}:
                candidate_flags = [True] * 3
            elif kind in {"isolated", "molecule", "0d"}:
                candidate_flags = [False] * 3
            flags = candidate_flags
            assumptions.append("provisional_sampling_only_confirm_lattice_periodicity")
        if not arguments.get("system_type") and boundary["source"] == "explicit":
            # Two periodic directions establish the mesh, not a substrate or net dipole.
            planar = {"slab": "slab", "adsorption": "slab_adsorbate"}.get(family, "2d")
            system_type = ("molecule", "wire-1d", planar, "bulk")[sum(flags)]
        elif not arguments.get("system_type"):
            system_type = "unconfirmed"
        if arguments.get("surface_axis") and boundary["source"] == "explicit":
            warnings.append("periodic_boundary_flags_take_precedence_over_cartesian_surface_axis")
        # Legacy extrema refer to a Cartesian projection, not to a lattice direction.
        structure_summary["cartesian_projection_axis"] = surface_axis
        structure_summary["surface_axis"] = None
    structure_summary["boundary"] = boundary
    atom_indices_index_base = arguments.get("atom_indices_index_base")
    selective_options: JsonDict = dict(
        family=family,
        system_type=system_type,
        surface_axis=surface_axis,
        adsorbate_indices=[int(value) for value in arguments.get("adsorbate_indices") or []],
        slab_indices=[int(value) for value in arguments.get("slab_indices") or []],
        atom_indices_index_base=(
            1 if atom_indices_index_base is None else int(atom_indices_index_base)
        ),
        fixed_layer_count=int(arguments.get("fixed_layer_count") or 1),
        preserve_unconstrained=(
            "candidate_manifest_path" in arguments or "defect_source" in arguments or "recovery_frame" in arguments
            or (candidate_identity or {}).get("operation") in {"supercell_transform", *_DEFECT_OPERATIONS}
        ),
        boundary=boundary,
        legacy_flags=flags if legacy_axis else None,
    )
    selective = vasp_recommend_selective_dynamics(poscar, **selective_options)
    if family == "adsorption" and "modeling_candidate" in arguments and "fixed_layer_count" in arguments:
        # Snapshot masks are personal choices. Check the requested support
        # layers independently, never silently replace or ignore either.
        current = selective["recommendation"]
        requested = current
        if current["strategy"] == "preserve_existing":
            requested = vasp_recommend_selective_dynamics(
                {**poscar, "selective_dynamics": False}, **selective_options,
            )["recommendation"]
            current["requested_layer_review"] = requested
        if requested["strategy"] != "fix_bottom_slab_layers":
            blockers.append("modeling_candidate_requested_fixed_layers_unresolved")
        elif (current.get("partial_atom_indices")
              or set(current["fixed_atom_indices"]) != set(requested["fixed_atom_indices"])):
            blockers.append("modeling_candidate_fixed_layers_conflict_with_existing_mask")
    warnings.extend(selective["warnings"])
    assumptions.extend(selective["assumptions"])
    recommendation = {
        "selective_dynamics": selective["recommendation"],
        "incar": vasp_recommend_incar_settings(intent, method_profile, system_type),
        "kpoints": vasp_recommend_kpoints_settings(
            family, system_type, dos_mesh=requested_family.strip().lower() == "dos",
        ),
    }
    if family == "phonon" and content is not None:
        review = displacement_review(content.decode("utf-8", "replace"), "5")
        recommendation["displacement_review"] = review
        warnings.extend(review["blockers"])
    if legacy_axis and flags is None:
        warnings.append("surface_normal_requires_lattice_review")
        structure_summary["vacuum_thickness"] = None
        recommendation["kpoints"].update(
            mesh=None, reason="Identify the two surface lattice vectors before choosing the mesh.",
        )
        recommendation["incar"].pop("IDIPOL", None)
        recommendation["incar"].pop("LDIPOL", None)
    if boundary and flags is not None:
        try:
            _apply_sampling(
                structure_summary, recommendation, flags, warnings,
                arguments.get("maximum_reciprocal_spacing_inv_angstrom"),
            )
        except ValueError as exc:
            blockers.append(str(exc))
    band_content = None
    if "line_path" in arguments or "points_per_segment" in arguments:
        if intent != "band" or "line_path" not in arguments:
            blockers.append("line_sampling_requires_band_task_and_explicit_path")
        else:
            from servers.vasp_input_checks import vasp_kpoints_plan

            line: JsonDict = {
                "strategy": "line", "line_path": arguments["line_path"],
                "points_per_segment": arguments.get("points_per_segment", 20),
                "periodic_boundary_flags": arguments.get("periodic_boundary_flags"),
            }
            line_plan = vasp_kpoints_plan(line)
            if line_plan["status"] != "ok":
                blockers.extend(line_plan["problems"])
            elif line["periodic_boundary_flags"] is not None:
                band_content = line_plan["content"]
                recommendation["kpoints"].update(
                    mesh=None, plan_arguments=line,
                    reason="User-supplied reciprocal pairs. Review labels and symmetry for this cell.",
                )
                warnings.append("fixed_density_band_requires_matching_static_scf_chgcar")
                if "maximum_reciprocal_spacing_inv_angstrom" in arguments:
                    warnings.append("mesh_spacing_not_applied_to_line_path")
            else:
                warnings.append("confirm_periodic_boundary_flags_for_band_preview")
    if arguments.get("include_element_magmom") is True and poscar.get("parseable"):
        seed = element_table_magmom(structure_summary["symbols"], structure_summary["counts"])
        if seed["status"] == "candidate" and family != "soc_magnetism":
            recommendation["incar"]["MAGMOM"] = seed
        else:
            if family == "soc_magnetism" and seed["status"] == "candidate":
                seed = {**seed, "status": "collinear_candidate_only"}
            recommendation["element_magmom"] = seed
    if isinstance(magnetic_order := arguments.get("magnetic_order"), dict):
        if magnetic_order.get("mode") == "relaxed_sites":
            order = _relaxed_site_order(workdir, selected, intent, arguments, magnetic_order)
        else:
            order = _recommend_magnetic_order(structure_path, magnetic_order, poscar)
        if order.get("status") != "unavailable":
            for source in ("structure", "outcar"):
                key = f"source_{source}_sha256"
                if f"expected_{key}" in magnetic_order and magnetic_order[f"expected_{key}"] != order.get(key):
                    order = {"status": "unavailable", "reason": f"magnetic_source_{source}_changed"}
                    break
        if order.get("status") == "unavailable":
            warnings.append("magnetic_order_unavailable_review_site_mapping")
        if family == "soc_magnetism" and order.get("candidates"):
            for candidate in order["candidates"]:
                candidate.pop("incar_overrides", None)
            order["status"] = "collinear_candidate_only"
            warnings.append("soc_requires_explicit_vector_moments_in_spinor_basis")
        if order.get("method") == "relaxed_sites.v1" and intent == "dos":
            warnings.append("fixed_density_dos_requires_matching_spin_polarized_chgcar")
        if intent == "static":
            for candidate in order.get("candidates", []):
                candidate["fresh_start_overrides"] = {
                    **candidate["incar_overrides"], "ISTART": 0, "ICHARG": 2,
                }
        recommendation["magnetic_order"] = order
    if schedule := arguments.get("aimd_temperature_schedule"):
        if family != "aimd":
            raise ValueError("aimd_temperature_schedule_requires_aimd_task_family")
        recommendation["aimd_temperature_schedule"] = recommend_aimd_temperature_schedule(schedule)
    if family == "phonon" and (bare_workdir := optional_string(arguments.get("bare_slab_workdir"))):
        recommendation["adsorbate_vibration"] = _recommend_adsorbate_vibration(
            structure_path,
            Path(bare_workdir).resolve() / "POSCAR",
            max_distance=float(arguments.get("slab_match_distance_angstrom") or 0.5),
            periodic_boundary_flags=arguments.get("periodic_boundary_flags"),
            structure_content=content,
            adsorbate_indices=arguments.get("adsorbate_indices"),
            slab_indices=arguments.get("slab_indices"),
            atom_indices_index_base=1 if atom_indices_index_base is None else int(atom_indices_index_base),
        )
    status = "BLOCK" if blockers else "REVIEW"
    preview = None
    if not blockers and boundary.get("periodic_boundary_flags") is not None:
        preview = _sampling_preview(recommendation, intent, digest)
        if preview is not None:
            # Carry the selection across output directories, keeping the compiler's path checks.
            if supercell_source:
                preview["supercell_source"] = supercell_source
            elif candidate_content is not None:
                preview["poscar_content"] = candidate_content.decode()
                if "recovery_frame" in arguments:
                    preview["recovery_frame"] = arguments["recovery_frame"]
            else:
                preview["poscar_path"] = str(workdir / selected)
    local_modes = recommendation.get("adsorbate_vibration")
    if (preview and isinstance(local_modes, dict) and local_modes.get("status") == "candidate"
            and not (workdir / ".chem_remote_snapshot_manifest.json").exists()):
        local_modes["preview_parameters"] = {
            **preview, "selective_dynamics_policy": local_modes["selective_dynamics_policy"],
        }
    electronic_next = None
    if (preview and candidate_content is None and (intent in {"static", "dos"} or band_content)
            and arguments.get("periodic_boundary_flags") is not None
            and not preview.get("incar_overrides") and not preview.get("selective_dynamics_policy")
            and "magnetic_order" not in recommendation and "MAGMOM" not in recommendation["incar"]
            and not (workdir / ".chem_remote_snapshot_manifest.json").exists()
            and selected in {"POSCAR", "CONTCAR"} and not (workdir / selected).is_symlink()
            and content is not None and len(content) <= 8_000_000):
        electronic_next = {
            **({"target": "bands", "kpath": band_content} if band_content else {
                "target": "scf" if intent == "static" else "dos", "mesh": preview["kpoints"],
            }),
            "periodic_boundary_flags": preview["periodic_boundary_flags"],
            "structure": {"id": selected, "path": str(structure_path), "source_sha256": digest},
        }
        if intent == "dos":
            electronic_next["nedos"] = int(recommendation["incar"]["NEDOS"]["recommended"])
    return {
        "status": status,
        "tool": "vasp_recommend_task_settings",
        "backend": "local",
        "workdir": str(workdir),
        "task_family": family,
        "system_type": system_type,
        "method_profile": method_profile,
        "structure_path": None if candidate_content is not None else str(structure_path),
        **({"modeling_source": candidate_identity} if candidate_identity else {}),
        **({"recovery_frame": arguments["recovery_frame"], "source_files_rechecked": False}
           if "recovery_frame" in arguments else {}),
        **({"supercell_source": supercell_source} if supercell_source else {}),
        "structure_sha256": digest,
        "structure_summary": structure_summary,
        "recommendation": recommendation,
        "evidence_mode": optional_string(arguments.get("evidence_mode"))
        or "official_docs_and_internal_profiles",
        "evidence_refs": vasp_recommendation_evidence_refs(family, system_type),
        "assumptions": sorted(set(assumptions)),
        "warnings": sorted(set(warnings)),
        "blockers": blockers,
        "application_plan": {
            "writes_files": False,
            "preview_tool": "vasp_input_bundle_compile" if not blockers else None,
            "preview_parameters": preview,
            **({"electronic_next": electronic_next} if electronic_next else {}),
            "requires_explicit_user_confirmation": True,
            "provenance_required": True,
        },
        "side_effect_level": "P0_readonly",
        "requires_user_review": True,
        "can_apply_automatically": False,
        "can_promote_to_success": False,
    }


def _invalid_structure(backend: str, workdir: str, selection: str) -> JsonDict:
    return {
        "status": "BLOCK", "tool": "vasp_recommend_task_settings", "backend": backend,
        "workdir": workdir, "structure_path": selection, "blockers": ["invalid_structure_path"],
        "warnings": [], "side_effect_level": "P0_readonly", "can_apply_automatically": False,
        "can_promote_to_success": False,
    }


def recommend_aimd_temperature_schedule(settings: JsonDict) -> JsonDict:
    """Translate the pure-DFT branches of the site's AIMD-calculation menu."""
    mode = settings["mode"]
    first = settings["initial_k"]
    last = settings.get("final_k", first if mode == "equilibrium" else None)
    if last is None or (mode == "equilibrium" and last != first):
        raise ValueError(
            "annealing_needs_final_temperature_and_equilibrium_needs_equal_temperatures"
        )
    values = (first, last, settings["time_step_fs"])
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("positive_finite_aimd_temperatures_and_step_required")
    overrides = {
        "IBRION": 0,
        "ISYM": 0,
        "NSW": settings["steps"],
        "POTIM": settings["time_step_fs"],
        "NBLOCK": settings["output_interval"],
        "TEBEG": first,
        "TEEND": last,
        "ML_LMLFF": ".FALSE.",
        "SMASS": -1 if mode == "annealing" else 0,
        "MDALGO": 0 if mode == "annealing" else 2,
    }
    return {
        "status": "candidate",
        "method": f"AIMD-calculation.pure_dft.{mode}.v1",
        "incar_overrides": overrides,
        "requires_review": True,
    }


def _relaxed_site_order(
    workdir: Path, selected: str, intent: str, arguments: JsonDict, settings: JsonDict,
) -> JsonDict:
    """Use the final projected table as a reviewed initial guess, not a spin constraint."""
    if (selected != "CONTCAR" or intent not in {"static", "dos"}
            or not arguments.get("expected_structure_sha256")
            or not settings.get("expected_source_outcar_sha256")):
        return {"status": "unavailable", "reason": "reviewed_contcar_and_outcar_required"}
    if (set(settings) - {"mode", "expected_source_outcar_sha256", "expected_source_structure_sha256"}
            or arguments.get("include_element_magmom")):
        return {"status": "unavailable", "reason": "conflicting_relaxed_site_seed_settings"}
    for name in ("CONTCAR", "OUTCAR", "INCAR", "POSCAR"):
        source = workdir / name
        if source.is_symlink() or not source.is_file():
            return {"status": "unavailable", "reason": "regular_relaxation_files_required"}
    try:
        state = read_collinear_site_moments(workdir)
    except (ImportError, OSError, TypeError, ValueError, KeyError, IndexError) as exc:
        return {"status": "unavailable", "reason": str(exc)}
    if (state["structure_sha256"] != arguments["expected_structure_sha256"]
            or state["geometry_check"] != "matched" or state["species_check"] != "matched"):
        return {"status": "unavailable", "reason": "magnetic_source_identity_unverified"}
    return {
        "status": "candidate", "method": "relaxed_sites.v1",
        "source_structure": state["structure"], "source_structure_sha256": state["structure_sha256"],
        "source_outcar": state["outcar"], "source_outcar_sha256": state["outcar_sha256"],
        "geometry_check": state["geometry_check"], "species_check": state["species_check"],
        "candidates": [magnetic_candidate("final_collinear_projection", state["moments_mu_b"])],
    }


def _recommend_magnetic_order(structure_path: Path, settings: JsonDict, poscar: JsonDict) -> JsonDict:
    try:
        if settings["mode"] == "site_groups":
            return site_group_candidates(poscar.get("atom_symbols", []), settings.get("site_groups", []))
        if settings["mode"] == "wyckoff":
            return wyckoff_magnetic_candidates(
                structure_path,
                settings.get("group_moments", {}),
                symprec=settings.get("symprec_angstrom", 0.01),
            )
        if settings["mode"] == "inherit_bulk":
            return inherit_collinear_moments(
                structure_path,
                Path(settings["bulk_workdir"]).resolve(),
                settings["bulk_site_map"],
                scale=settings.get("scale", 1.2),
                unmapped_moments=settings.get("unmapped_moments"),
            )
        if settings["mode"] == "distance_afm":
            return propagate_bulk_afm_candidate(
                structure_path,
                Path(settings["bulk_workdir"]).resolve(),
                settings["anchors"],
                tolerance=settings.get("pair_tolerance_angstrom", 0.25),
                scale=settings.get("scale", 1.2),
                excluded_indices=settings.get("excluded_indices", ()),
            )
        raise ValueError("unsupported_magnetic_order_mode")
    except (ImportError, OSError, TypeError, ValueError, KeyError, IndexError) as exc:
        return {"status": "unavailable", "reason": str(exc)}


def _recommend_adsorbate_vibration(
    structure_path: Path, bare_path: Path, *, max_distance: float,
    periodic_boundary_flags: list[bool] | None = None, structure_content: bytes | None = None,
    adsorbate_indices: list[int] | None = None, slab_indices: list[int] | None = None,
    atom_indices_index_base: int = 1,
) -> JsonDict:
    from servers.structure_poscar import _parse_poscar_bytes

    try:
        bare = bare_path.read_bytes()
        system = structure_path.read_bytes() if structure_content is None else structure_content
        policy = adsorbate_vibration_policy(
            _parse_poscar_bytes(bare),
            _parse_poscar_bytes(system, allow_velocity_block=structure_path.name.upper() == "CONTCAR"),
            max_match_distance_angstrom=max_distance,
            periodic_boundary_flags=periodic_boundary_flags,
            adsorbate_indices=adsorbate_indices, slab_indices=slab_indices,
            atom_indices_index_base=atom_indices_index_base,
        )
        return {
            **policy, "bare_sha256": hashlib.sha256(bare).hexdigest(),
            "system_sha256": hashlib.sha256(system).hexdigest(),
        }
    except ImportError:
        return {"status": "unavailable", "reason": "ase_distance_backend_unavailable"}
    except (OSError, ValueError, IndexError) as exc:
        return {"status": "unavailable", "reason": str(exc)}


def infer_vasp_recommend_system_type(family: str) -> str:
    if family in {"slab", "adsorption"}:
        return "slab_adsorbate" if family == "adsorption" else "slab"
    return "bulk_or_molecule"


def vasp_recommend_structure_summary(poscar: JsonDict, surface_axis: str) -> JsonDict:
    coordinates = poscar.get("cartesian") if isinstance(poscar.get("cartesian"), list) else []
    axis_index = {"x": 0, "y": 1, "z": 2}[surface_axis]
    axis_values = [
        float(coord[axis_index])
        for coord in coordinates
        if isinstance(coord, list) and len(coord) >= 3
    ]
    return {
        "parseable": bool(poscar.get("parseable")),
        "atom_count": poscar.get("atom_count"),
        "symbols": poscar.get("symbols") or [],
        "counts": poscar.get("counts") or [],
        "coordinate_mode": poscar.get("coordinate_mode"),
        "selective_dynamics_present": bool(poscar.get("selective_dynamics")),
        "surface_axis": surface_axis,
        "axis_min": min(axis_values) if axis_values else None,
        "axis_max": max(axis_values) if axis_values else None,
        "axis_span": (max(axis_values) - min(axis_values)) if axis_values else None,
        "vacuum_thickness": poscar.get("vacuum_thickness"),
    }


def _apply_sampling(
    summary: JsonDict, recommendation: JsonDict, flags: list[bool],
    warnings: list[str], spacing: float | list[float | None] | None,
) -> None:
    boundary = summary["boundary"]
    incar, grid = recommendation["incar"], recommendation["kpoints"]
    dimension = sum(flags)
    declared = boundary["periodic_boundary_flags"] is not None
    summary["vacuum_thickness"] = None
    boundary["sampling_flags"] = flags
    suggest_dipole = False
    if dimension == 2:
        normal = flags.index(False)
        if declared or summary["surface_axis"] is not None:
            summary["surface_lattice_index_1based"] = normal + 1
            summary["vacuum_thickness"] = boundary["largest_gap_angstrom"][normal]
        if not boundary["unique_largest_gap"][normal]:
            warnings.append("ambiguous_periodic_gap_review_layer_origin")
        elif not boundary["normal_aligned"][normal]:
            warnings.append("tilted_vacuum_vector_requires_dipole_review")
        elif "IDIPOL" in incar and summary["vacuum_thickness"] is not None:
            incar["IDIPOL"].update(recommended=str(normal + 1), source="surface_lattice_direction")
            suggest_dipole = True
    if not suggest_dipole:
        incar.pop("LDIPOL", None)
        incar.pop("IDIPOL", None)
    if grid["strategy"] in {"line", "line-mode", "band"}:
        if dimension < 3:
            warnings.append("low_dimensional_line_path_requires_periodic_axis_review")
            grid.update(mesh=None, reason="Specify a band path in the periodic subspace, not a DOS mesh.")
        return
    lengths = boundary["reciprocal_lengths_inv_angstrom"]
    mesh, limits = sampling_mesh(flags, grid["mesh"], lengths, spacing)
    if dimension < 3:
        grid["strategy"] = ("gamma-only", "wire-1d", "slab-2d")[dimension]
    elif grid["strategy"] == "slab-2d":
        grid["strategy"] = "gamma"
        warnings.append("three_periodic_axes_review_slab_profile")
    grid.update(
        mesh=mesh,
        provisional=not declared,
        maximum_reciprocal_spacing_inv_angstrom=limits,
        periodic_spacing_inv_angstrom=[
            lengths[i] / mesh[i] if active else None for i, active in enumerate(flags)
        ],
        reason=("Ceil reciprocal length (including 2*pi) / requested spacing where specified."
                if limits else "Profile starting counts. Test periodic mesh convergence.")
        + " One unshifted point per vacuum axis.",
    )
    if dimension == 1:
        axis = flags.index(True)
        grid["convergence_meshes"] = [
            [n + step if i == axis else 1 for i, n in enumerate(mesh)] for step in (0, 2, 4)
        ]
    if declared:
        grid["plan_arguments"] = {
            "strategy": grid["strategy"], "mesh": mesh, "shift": [0, 0, 0],
            "periodic_boundary_flags": flags,
        }


def _sampling_preview(recommendation: JsonDict, family: str, digest: str | None) -> JsonDict | None:
    if (recommendation.get("displacement_review") or {}).get("blockers"):
        return None
    order = recommendation.get("magnetic_order")
    if order and order.get("status") in {"unavailable", "collinear_candidate_only"}:
        return None
    plan = recommendation["kpoints"].get("plan_arguments")
    if not plan or not digest:
        return None
    preview: JsonDict = {
        "task_family": family, "expected_structure_sha256": digest,
        "kpoints_strategy": plan["strategy"],
        "periodic_boundary_flags": plan["periodic_boundary_flags"],
        "prefer_vaspkit": False, "defer_potcar": True, "write": False,
        "incar_overrides": {
            key: entry["recommended"] for key, entry in recommendation["incar"].items()
            if key in {"LDIPOL", "IDIPOL"}
        },
    }
    if plan["strategy"] == "line":
        preview.update(line_path=plan["line_path"], points_per_segment=plan["points_per_segment"])
    else:
        preview.update(
            kpoints=plan["mesh"], shift=plan["shift"],
            expected_kpoints={"mesh": plan["mesh"], "shift": plan["shift"], "centering": "Gamma"},
        )
    # The compiler starts from task_family, not the reviewed method profile.
    # Carry only a different ionic limit; a later explicit override still wins.
    if family in {"slab", "adsorption"}:
        nsw = recommendation["incar"].get("NSW", {}).get("recommended")
        if nsw is not None and nsw != INCAR_PROFILE_DEFAULTS[family].get("NSW"):
            preview["incar_overrides"]["NSW"] = nsw
    if order and order.get("method") == "relaxed_sites.v1":
        candidate = order["candidates"][0]
        preview["incar_overrides"].update(candidate["incar_overrides"])
        preview["expected_collinear_moments_mu_b"] = candidate["moments_mu_b"]
    selective = recommendation["selective_dynamics"]
    if selective["strategy"] == "fix_bottom_slab_layers" and selective["fixed_atom_indices"]:
        mobile = set(selective["mobile_atom_indices"])
        adsorbate = set(selective["adsorbate_indices"])
        surface = mobile.intersection(selective["slab_indices_considered"])
        preview["selective_dynamics_policy"] = {"groups": [
            {"name": name, "role": role, "constraint": constraint,
             "indices": sorted(i - 1 for i in indices)}
            for name, role, constraint, indices in (
                ("base", "support", "fixed", selective["fixed_atom_indices"]),
                ("surface", "support", "mobile", surface),
                ("adsorbate", "adsorbate", "mobile", adsorbate),
                ("mobile", "other", "mobile", mobile - surface - adsorbate),
            ) if indices
        ]}
    return preview


def _cartesian_slab_flags(lattice: list[list[float]], surface_axis: str) -> list[bool] | None:
    """surface_axis is Cartesian. VASP indexes the lattice, including permuted cells."""
    axis = "xyz".index(surface_axis)
    # Two in-plane vectors have vanishing projection on the indicated normal.
    normal = [i for i, row in enumerate(lattice) if abs(row[axis]) > 1e-10 * math.hypot(*row)]
    return [i != normal[0] for i in range(3)] if len(normal) == 1 else None


def vasp_recommend_selective_dynamics(
    poscar: JsonDict,
    *,
    family: str,
    system_type: str,
    surface_axis: str,
    adsorbate_indices: list[int],
    slab_indices: list[int],
    atom_indices_index_base: int,
    fixed_layer_count: int,
    preserve_unconstrained: bool = False,
    boundary: JsonDict | None = None,
    legacy_flags: list[bool] | None = None,
) -> JsonDict:
    warnings: list[str] = []
    assumptions: list[str] = []
    atom_count = int(poscar.get("atom_count") or 0)
    all_indices = list(range(1, atom_count + 1))
    coordinates = poscar.get("cartesian") if isinstance(poscar.get("cartesian"), list) else []
    # The native builder also verifies the absence of constraints. In that
    # case all sites are mobile; do not silently introduce a bottom layer.
    if (poscar.get("selective_dynamics") and poscar.get("selective_flags_ok")) or preserve_unconstrained:
        existing = poscar.get("selective_flags") or [[True] * 3 for _ in all_indices]
        return {
            "recommendation": {
                "strategy": "preserve_existing",
                "fixed_atom_indices": [i for i, row in enumerate(existing, 1) if not any(row)],
                "mobile_atom_indices": [i for i, row in enumerate(existing, 1) if all(row)],
                "partial_atom_indices": [i for i, row in enumerate(existing, 1) if 0 < sum(row) < 3],
                "selective_flags_preview": {
                    str(i): " ".join("T" if v else "F" for v in row)
                    for i, row in enumerate(existing, 1)
                },
                "reason": (
                    "Check Cartesian Hessian components against the allowed lattice directions."
                    if family == "phonon" else "Keep input selective flags in lattice coordinates."
                ),
                "requires_user_review": True,
            },
            "warnings": [] if any(map(any, existing)) else ["existing_structure_fully_fixed"],
            "assumptions": [],
        }
    if family not in {"relax", "slab", "adsorption"}:
        return {
            "recommendation": {
                "strategy": "not_applicable",
                "fixed_atom_indices": [],
                "mobile_atom_indices": all_indices,
                "requires_user_review": family != "static",
                "confidence": "high" if family == "static" else "low",
                "reason": "A static calculation does not move ions." if family == "static"
                else f"Selective dynamics generation is not recommended for {family}.",
            },
            "warnings": [] if family == "static" else [f"selective_dynamics_not_recommended_for:{family}"],
            "assumptions": [],
        }
    if not atom_count or not coordinates:
        return {
            "recommendation": {
                "strategy": "review_required",
                "fixed_atom_indices": [],
                "mobile_atom_indices": [],
                "requires_user_review": True,
                "confidence": "low",
                "reason": "POSCAR coordinates are not parseable.",
            },
            "warnings": ["cannot_recommend_selective_dynamics_without_parseable_structure"],
            "assumptions": [],
        }
    if atom_indices_index_base not in {0, 1}:
        return {
            "recommendation": {
                "strategy": "review_required",
                "fixed_atom_indices": [],
                "mobile_atom_indices": all_indices,
                "requires_user_review": True,
                "confidence": "low",
                "reason": "Atom index base must be explicitly 0 or 1.",
            },
            "warnings": ["atom_indices_index_base_invalid"],
            "assumptions": [],
        }

    def normalize_indices(values: list[int]) -> list[int]:
        return [value + 1 for value in values] if atom_indices_index_base == 0 else list(values)

    normalized_adsorbate_indices = normalize_indices(adsorbate_indices)
    normalized_slab_indices = normalize_indices(slab_indices)
    model_flags = legacy_flags or (boundary or {}).get("periodic_boundary_flags")
    planar = boundary and model_flags is not None and sum(model_flags) == 2
    support = family in {"slab", "adsorption"} or system_type.startswith("slab") or slab_indices
    if not boundary or model_flags is None or not planar or not support:
        return {
            "recommendation": {
                "strategy": "no_automatic_layer_constraints",
                "fixed_atom_indices": [], "mobile_atom_indices": all_indices,
                "requires_user_review": True,
                "reason": "Bottom layers require an identified slab normal and support.",
            },
            "warnings": ["layer_constraints_require_confirmed_slab"] if slab_indices or planar else [],
            "assumptions": [],
        }
    valid_adsorbate = sorted(
        {idx for idx in normalized_adsorbate_indices if 1 <= idx <= atom_count}
    )
    if normalized_adsorbate_indices and len(valid_adsorbate) != len(
        set(normalized_adsorbate_indices)
    ):
        warnings.append("adsorbate_indices_out_of_range_ignored")
    if not valid_adsorbate and system_type == "slab_adsorbate":
        warnings.append("adsorbate_indices_missing_selective_dynamics_requires_review")
        assumptions.append("adsorbate_identity_not_inferred")
    excluded = set(valid_adsorbate)
    slab_candidates = sorted(
        {
            idx
            for idx in (normalized_slab_indices or all_indices)
            if 1 <= idx <= atom_count and idx not in excluded
        }
    )
    axis_index = model_flags.index(False)
    start = boundary["start_after_gap_fractional"][axis_index]
    height = boundary["height_angstrom"][axis_index]
    if legacy_flags is not None:
        # Unwrap across the cell edge but keep the requested Cartesian orientation.
        if poscar["lattice"][axis_index]["xyz".index(surface_axis)] < 0:
            height = -height
        assumptions.append("bottom_slab_layer_selected_by_lowest_unwrapped_surface_axis_coordinate")
    else:
        surface_axis = "abc"[axis_index]
        assumptions.append("project_from_largest_periodic_gap_along_positive_reciprocal_normal")
    axis_rows = []
    for idx in slab_candidates:
        value = poscar["fractional"][idx - 1][axis_index]
        axis_rows.append((idx, ((value % 1.0 - start) % 1.0) * height))
    axis_rows.sort(key=lambda item: item[1])
    unique_levels: list[float] = []
    fixed = []
    for idx, value in axis_rows:
        if not unique_levels or abs(value - unique_levels[-1]) > 0.35:
            unique_levels.append(value)
        if len(unique_levels) <= fixed_layer_count:
            fixed.append(idx)
    if not boundary["unique_largest_gap"][axis_index]:
        warnings.append("ambiguous_periodic_gap_review_layer_origin")
        fixed = []
    if (family == "adsorption" or system_type == "slab_adsorbate") and not (
        valid_adsorbate or slab_indices
    ):
        warnings.append("identify_support_before_fixing_adsorption_layers")
        fixed = []
    if len(fixed) == len(slab_candidates):
        warnings.append("no_mobile_support_layer_review_constraints")
        fixed = []
    if ("adsorbate_indices_out_of_range_ignored" in warnings
            or any(i in excluded or not 1 <= i <= atom_count for i in normalized_slab_indices)):
        warnings.append("invalid_site_groups_review_constraints")
        fixed = []
    fixed_set = set(fixed)
    mobile = [idx for idx in all_indices if idx not in fixed_set]
    assumptions.extend(
        [
            (
                "input_atom_indices_are_zero_based_and_converted_to_one_based"
                if atom_indices_index_base == 0
                else "input_atom_indices_are_one_based"
            ),
        ]
    )
    confidence = "medium" if fixed and valid_adsorbate else "low"
    return {
        "recommendation": {
            "strategy": "fix_bottom_slab_layers" if fixed else "no_automatic_layer_constraints",
            "surface_axis": surface_axis,
            "layer_tolerance_angstrom": 0.35,
            "layer_count": len(unique_levels),
            "fixed_layer_count": fixed_layer_count if fixed else 0,
            "fixed_atom_indices": fixed,
            "mobile_atom_indices": mobile,
            "adsorbate_indices": valid_adsorbate,
            "input_atom_indices_index_base": atom_indices_index_base,
            "slab_indices_considered": slab_candidates,
            "selective_flags_preview": {
                str(idx): ("F F F" if idx in fixed_set else "T T T") for idx in all_indices
            },
            "requires_user_review": True,
            "confidence": confidence,
            "reason": ("Review the bottom support layers and mobile surface before applying."
                       if fixed else "No safe automatic bottom-layer selection."),
        },
        "warnings": warnings,
        "assumptions": assumptions,
    }


def vasp_recommend_incar_settings(family: str, method_profile: str, system_type: str) -> JsonDict:
    from servers.vasp_incar_profiles import normalize_profile

    profile = normalize_profile(family)
    if "relax" in method_profile.lower() and family in {"relax", "slab", "adsorption"}:
        profile = "relax"
    defaults = dict(INCAR_PROFILE_DEFAULTS.get(profile, INCAR_PROFILE_DEFAULTS["relax"]))
    if family in {"slab", "adsorption"} or system_type.startswith("slab"):
        defaults.setdefault("LDIPOL", ".TRUE.")
        defaults.setdefault("IDIPOL", "3")
        defaults.setdefault("ISIF", "2")
    ordered_keys = [
        "ENCUT",
        "EDIFF",
        "EDIFFG",
        "IBRION",
        "NSW",
        "ISIF",
        "ISMEAR",
        "SIGMA",
        "LDIPOL",
        "IDIPOL",
    ]
    if profile == "phonon":
        ordered_keys.extend(("NFREE", "POTIM"))
    elif profile in {"dos", "band"}:
        ordered_keys.extend(("NEDOS", "ICHARG", "LORBIT", "LCHARG"))
    return {
        key: {
            "recommended": defaults[key],
            "source": METHOD_DEFAULT_VERSIONS.get(profile, "method_profile_defaults"),
            "requires_review": True,
        }
        for key in ordered_keys
        if key in defaults
    }


def vasp_recommend_kpoints_settings(
    family: str, system_type: str, *, dos_mesh: bool = False,
) -> JsonDict:
    matrix = VASP_TASK_FAMILY_MATRIX.get(family, {})
    mesh = list(matrix.get("default_kpoints") or [1, 1, 1])
    strategy = "gamma" if dos_mesh else str(matrix.get("kpoints_strategy") or "gamma")
    reason = "Starting mesh from the task profile. Check convergence for this cell."
    if strategy == "line":
        reason = "Select the band path separately from a regular DOS mesh."
    elif family in {"slab", "adsorption"} or system_type.startswith("slab"):
        strategy = "slab-2d"
        reason = "Use one k-point along the slab/vacuum direction for 2D slab models."
        if len(mesh) >= 3:
            mesh[2] = 1
    return {
        "strategy": strategy,
        "mesh": mesh,
        "reason": reason,
        "requires_review": True,
    }


def vasp_recommendation_evidence_refs(family: str, system_type: str) -> list[JsonDict]:
    refs: list[JsonDict] = [
        {
            "id": "vasp-wiki-poscar-selective-dynamics",
            "source_type": "official_documentation",
            "title": "VASP Wiki POSCAR",
            "url": "https://www.vasp.at/wiki/index.php/POSCAR",
            "supports": ["selective_dynamics_flags", "coordinate_interpretation"],
        },
        {
            "id": "vasp-wiki-structure-optimization",
            "source_type": "official_documentation",
            "title": "VASP Wiki structure optimization / INCAR relaxation tags",
            "url": "https://www.vasp.at/wiki/index.php/Structure_optimization",
            "supports": ["NSW", "IBRION", "EDIFFG", "ISIF"],
        },
        {
            "id": "vasp-wiki-kpoints",
            "source_type": "official_documentation",
            "title": "VASP Wiki KPOINTS",
            "url": "https://www.vasp.at/wiki/index.php/KPOINTS",
            "supports": ["kpoint_mesh_strategy"],
        },
        {
            "id": "chem-compute-internal-vasp-task-family-matrix",
            "source_type": "internal_method_profile",
            "title": "Chem Compute VASP task-family matrix and INCAR defaults",
            "url": "repo://tools/mcp/servers/vasp.py",
            "supports": [family, system_type],
        },
    ]
    if family == "phonon":
        refs.append({
            "id": "vasp-wiki-finite-differences",
            "source_type": "official_documentation",
            "title": "VASP Wiki Phonons from finite differences",
            "url": "https://www.vasp.at/wiki/index.php/Phonons_from_finite_differences",
            "supports": ["IBRION", "POTIM", "NFREE", "selective_dynamics"],
        })
    if system_type.startswith("slab"):
        refs.append(
            {
                "id": "vasp-wiki-low-dimensional-systems",
                "source_type": "official_documentation",
                "title": "VASP Wiki low-dimensional systems and slab/vacuum modeling",
                "url": "https://www.vasp.at/wiki/index.php/Category:Low-dimensional_systems",
                "supports": ["slab_vacuum_axis", "two_dimensional_kpoints"],
            }
        )
    return refs
