"""Read-only preparation of one native adsorption builder manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from chem_mcp_shared import JsonDict


def _preflight_settings(options: JsonDict, candidate: JsonDict) -> JsonDict:
    settings = dict(options)
    if "adsorption" in settings:
        policy = settings["adsorption"]
        if (
            not isinstance(policy, dict) or set(policy) - {"ranges", "symprec_A"}
            or not isinstance(policy.get("ranges"), dict) or not policy["ranges"]
        ):
            raise ValueError("candidate_batch_requires_element_pair_ranges")
    pairs = settings.pop("adsorbate_source_bond_pairs", None)
    if pairs is not None:
        indices = {
            atom["source_atom_index"]: atom["poscar_index"]
            for atom in candidate["atom_identity_map"] if atom["role"] == "adsorbate"
        }
        if (not pairs and len(indices) != 1) or any(
            a == b or a not in indices or b not in indices for a, b in pairs
        ):
            raise ValueError("candidate_batch_invalid_source_bond_pairs")
        settings["adsorbate_bond_pairs"] = [[indices[a], indices[b]] for a, b in pairs]
    return settings


def _screen(
    candidate: JsonDict, manifest: Path, arguments: JsonDict,
    recommend: Callable[[JsonDict], JsonDict],
) -> JsonDict:
    from servers.structure_adsorption_checks import structure_adsorption_preflight

    # A builder manifest is portable as a folder. Never follow arbitrary
    # absolute output paths from a JSON file, even when the old files exist.
    site = candidate["site_type"]
    receipt = candidate["builder_receipt"]
    name = Path(candidate["path"]).name
    if (
        site not in ("top", "bridge", "hollow", "vacancy")
        or site != receipt["operation_parameters"]["site_type"]
        or receipt["output_path"] != candidate["path"]
        or not name.startswith("POSCAR.ads_")
        or not name.endswith("_" + site)
        or not name.removeprefix("POSCAR.ads_").removesuffix("_" + site).isdecimal()
    ):
        raise ValueError("candidate_batch_invalid_builder_output")
    path = manifest.parent / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("candidate_batch_requires_adjacent_regular_poscar")
    opts = _preflight_settings(arguments["candidate_batch"], candidate)
    check = structure_adsorption_preflight({
        **opts, "structure_path": str(path), "candidate_manifest_path": str(manifest),
    })
    row: JsonDict = {
        "site_type": site, "structure_path": str(path), "preflight_status": check["status"],
        "problems": check["problems"], "review_reasons": check.get("review_reasons", []),
        "warnings": check.get("warnings", []), "structure_sha256": check["source_poscar_sha256"],
        "nearest_adsorbate_slab_distance": check.get("nearest_adsorbate_slab_distance"),
        "min_lateral_image_distance": check.get("min_lateral_image_distance"),
        "vacuum_thickness": check.get("vacuum_thickness"),
        "key_bond_lengths": check.get("key_bond_lengths"),
        "thresholds_angstrom": check.get("thresholds_angstrom"),
    }
    if check["status"] == "invalid":
        return {**row, "status": "invalid"}
    # An exchanged file may be another valid candidate in this very manifest.
    if (
        candidate["constraint_verification"]["poscar_sha256"] != "sha256:" + row["structure_sha256"]
        or candidate["atom_identity_map_sha256"] != check["atom_identity_map_sha256"]
    ):
        raise ValueError("candidate_batch_manifest_row_mismatch")
    row["parent_refs"] = receipt["parent_refs"]
    row["adsorbate_record_sha256"] = receipt["operation_parameters"].get("adsorbate_record_sha256")
    if "adsorption" in opts and opts.get("adsorbate_bond_pairs"):
        observed = {tuple(sorted(pair)) for pair in check["adsorption"]["bonds"]}
        missing = [pair for pair in opts["adsorbate_bond_pairs"] if tuple(sorted(pair)) not in observed]
        if missing:
            row["unconfirmed_bond_pairs"] = missing
            return {**row, "status": "review", "review_reasons": [
                *row["review_reasons"], "candidate_batch_source_bonds_unconfirmed",
            ]}
    if check["status"] != "ok":
        return {**row, "status": "review"}
    request = {k: v for k, v in arguments.items() if k != "candidate_batch"}
    plan = recommend({
        **request, "structure_path": str(path), "expected_structure_sha256": row["structure_sha256"],
    })
    row["warnings"] = [*row["warnings"], *plan["warnings"]]
    if plan["blockers"]:
        return {**row, "status": "invalid", "problems": plan["blockers"]}
    if plan["modeling_source"]["atom_identity_map_sha256"] != check["atom_identity_map_sha256"]:
        raise ValueError("candidate_batch_manifest_row_mismatch")
    if not plan["application_plan"]["preview_parameters"]:
        return {**row, "status": "review", "review_reasons": ["sampling_or_magnetic_order_review"]}
    return {
        **row, "status": "preview", "application_plan": plan["application_plan"],
        "modeling_source": plan["modeling_source"], "method_profile": plan["method_profile"],
        "recommendation": plan["recommendation"], "assumptions": plan["assumptions"],
    }


def adsorption_previews(
    arguments: JsonDict, recommend: Callable[[JsonDict], JsonDict],
) -> JsonDict:
    """Preflight each original geometry, retaining manifest order and skipped rows."""
    workdir = Path(arguments["workdir"]).resolve()
    manifest = workdir / arguments["candidate_manifest_path"]
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 16_000_000:
        raise ValueError("candidate_batch_requires_regular_manifest_under_16mb")
    raw = manifest.read_bytes()
    data = json.loads(raw)
    candidates = data["candidates"]
    if (
        data["identity_schema"] != "chem_compute.atom_identity_map.v1"
        or not isinstance(candidates, list) or not 1 <= len(candidates) <= 3
    ):
        raise ValueError("candidate_batch_requires_native_site_manifest")
    results = []
    for index, candidate in enumerate(candidates):
        try:
            row = _screen(candidate, manifest, arguments, recommend)
        except (OSError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError, ValueError) as exc:
            reason = str(exc)
            if not reason.startswith("candidate_batch_") or not reason.isidentifier():
                reason = "candidate_batch_invalid_entry"
            row = {"status": "invalid", "problems": [reason]}
        results.append({"manifest_index": index, **row})
    if manifest.read_bytes() != raw:
        raise ValueError("candidate_batch_manifest_changed")
    # A hand-merged manifest can contain valid individual models but not a
    # controlled site comparison (different slab, adsorbate or input frame).
    passing = [item for item in results if item["status"] == "preview"]
    if any(
        item[field] != passing[0][field]
        for item in passing for field in ("parent_refs", "adsorbate_record_sha256")
    ):
        for item in passing:
            item["status"] = "review"
            item["review_reasons"].append("candidate_batch_mixed_parents_or_frames")
            del item["application_plan"]
    counts = {
        status: sum(row["status"] == status for row in results)
        for status in ("preview", "invalid", "review")
    }
    manifest_sha = hashlib.sha256(raw).hexdigest()
    batch_preview = None
    if counts["preview"]:
        batch_preview = {
            "task_family": "adsorption", "write": False, "defer_potcar": True,
            "adsorption_batch": {
                "candidate_manifest_path": str(manifest),
                "candidate_manifest_sha256": manifest_sha,
                "manifest_indices": [item["manifest_index"] for item in passing],
                "settings": {key: arguments[key] for key in (
                    "candidate_batch", "periodic_boundary_flags", "maximum_reciprocal_spacing_inv_angstrom",
                    "method_profile", "system_type",
                ) if key in arguments},
            },
        }
    return {
        "tool": "vasp_recommend_task_settings", "backend": "local", "task_family": "adsorption",
        "workdir": str(workdir), "candidate_manifest_path": str(manifest),
        "candidate_manifest_sha256": manifest_sha, "batch_preview_parameters": batch_preview,
        "status": "REVIEW" if counts["preview"] else "BLOCK",
        "blockers": [] if counts["preview"] else ["no_candidate_ready_for_preview"],
        "summary": counts, "results": results, "side_effect_level": "P0_readonly",
        "can_apply_automatically": False, "can_promote_to_success": False,
        "requires_user_review": True, "warnings": ["geometry_only_not_energy_or_activity_ranking"],
    }
