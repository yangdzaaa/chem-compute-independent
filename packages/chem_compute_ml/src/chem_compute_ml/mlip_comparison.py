"""Compare relative energies and tie-aware ranks within explicitly declared candidate groups."""

from __future__ import annotations

import math
import re
from itertools import combinations

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.candidate_eligibility import (
    is_identifier,
    reference_exclusion,
    verified_identifier,
)
from chem_compute_ml.energy_ties import within_energy_limit
from chem_compute_ml.force_conventions import compatible_force_units, raw_prediction
from chem_compute_ml.grouped_regression import missing_group_label
from chem_compute_ml.mlip_model_selection import EVIDENCE_BOUNDARY


def _invalid_ranking_option(arguments: JsonDict) -> str | None:
    tie_tolerance = arguments.get("tie_tolerance_ev", 1e-6)
    top_k = arguments.get("top_k", 5)
    if (
        isinstance(tie_tolerance, bool)
        or not isinstance(tie_tolerance, int | float)
        or not math.isfinite(tie_tolerance)
        or not 0 <= tie_tolerance <= 1
    ):
        return "tie_tolerance_ev_must_be_between_0_and_1"
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 128:
        return "top_k_must_be_between_1_and_128"
    floor = arguments.get("force_floor_eV_A", 0)
    if (
        isinstance(floor, bool)
        or not isinstance(floor, int | float)
        or not math.isfinite(floor)
        or floor < 0
    ):
        return "invalid_force_floor_eV_A"
    return None


def _weight_identity(row):
    # Legacy model_ref includes the head. Keep both parts when a score
    # declares a separate checkpoint name, otherwise accept either spelling.
    model = row.get("model_ref") or row.get("weight_ref")
    return (
        model, row.get("weight_ref") or model, row.get("weights_sha256"),
        row.get("head"), row.get("model_modal"), row.get("config_sha256"),
    )


def _same_prediction(first, other):
    from chem_compute_ml.dft_validation import STATE_FIELDS

    # Absolute energies can be very large. A relative tolerance would hide
    # differences in eV that matter to a within-model ranking.
    if _weight_identity(first) != _weight_identity(other):
        return False
    if compatible_force_units(first) != compatible_force_units(other):
        return False
    if first.get("geometry", {}).get("species") != other.get("geometry", {}).get("species"):
        return False
    return math.isclose(first["energy_ev"], other["energy_ev"], rel_tol=0, abs_tol=1e-12) and all(
        first.get(field) == other.get(field)
        for field in (
            "geometry_sha256", "constraints_sha256", "force_basis", "forces_ev_per_angstrom",
            "active_mask", "mask_basis", "active_forces_ev_per_angstrom",
            *STATE_FIELDS,
            "geometry", "applicability", "state_capabilities",
        )
    )


def _screen_review(screen: JsonDict) -> JsonDict:
    """Prepare calls only; the compiler checks the selected files against frozen POSCAR bytes."""
    from chem_compute_ml.dft_validation import screening

    result = screening(screen)
    if "static_preview" not in screen:
        return result

    if not result["design_pinned"] or "missing_planned_validation_ids" not in result:
        raise ValueError("static_preview_requires_pinned_unpaged_draw")
    result["static_preview_calls"] = screen_static_preview_calls(
        screen, result["design_sha256"], result["missing_planned_validation_ids"],
    )
    result["static_preview_scope"] = (
        "Unexecuted calls. The compiler must verify each POSCAR digest. "
        "Missing validation is not a job status or permission to submit."
    )
    return result


def screen_static_preview_calls(screen: JsonDict, design_sha256: str, pending: list[str]) -> JsonDict:
    from pathlib import Path

    from chem_compute_ml.aligned_validation import digest
    from chem_compute_ml.mlp_relaxation_seed import SeedPreview

    options = screen["static_preview"]
    if not isinstance(options, dict) or set(options) != {
        "project_root", "poscar_paths", "periodic_boundary_flags", "kpoints",
    }:
        raise ValueError("invalid_screen_static_preview")
    root = Path(options["project_root"])
    paths = options["poscar_paths"]
    if not root.is_absolute() or ".." in root.parts or not isinstance(paths, dict):
        raise ValueError("invalid_screen_preview_paths")
    preview = SeedPreview.model_validate(dict(
        task_family="static", periodic_boundary_flags=options["periodic_boundary_flags"], kpoints=options["kpoints"],
    ))
    preview.check_axes()
    settings = dict(**preview.model_dump(mode="json"), write=False, defer_potcar=True, prefer_vaspkit=False)
    if digest(settings) != screen["dft_settings_hash"]:
        raise ValueError("screen_static_preview_settings_mismatch")
    if len(pending) > 32:
        raise ValueError("screen_static_preview_exceeds_32_structures")
    rows = {row["candidate_id"]: row for row in screen["candidates"]}
    calls = {}
    for key in pending:
        row = rows[key]
        sha = row.get("structure_sha256")
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError(f"screen_static_preview_missing_structure_sha256:{key}")
        name = paths.get(key)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"screen_static_preview_missing_poscar:{key}")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.name.upper().startswith("POTCAR"):
            raise ValueError(f"invalid_screen_poscar_path:{key}")
        stem = root / "selection-preview" / design_sha256 / sha
        calls[key] = dict(
            server="vasp", tool="vasp_input_bundle_compile",
            arguments=dict(**settings, project_root=str(root), workdir=str(stem),
                           poscar_path=str(root / relative), expected_structure_sha256=sha),
        )
    return calls


def mlip_compare_model_agreement(arguments: JsonDict) -> JsonDict:
    from chem_compute_ml.dft_validation import (
        STATE_FIELDS,
        prediction_element_issue,
        prediction_energy_issue,
        top_k_with_ties,
    )

    if issue := _invalid_ranking_option(arguments):
        return {"status": "blocked", "blockers": [issue], "comparison_groups": []}
    audits = {}
    try:
        if "atomic_delta_page" in arguments:
            from chem_compute_ml.atomic_results import compare_atomic_indices

            if arguments.get("result_rows") or set(arguments) - {"result_rows", "atomic_delta_page"}:
                raise ValueError("atomic_delta_page_requires_standalone_read")
            return compare_atomic_indices(arguments["atomic_delta_page"])
        if "atomic_detail_page" in arguments:
            from chem_compute_ml.atomic_results import read_atomic_results

            if arguments.get("result_rows") or set(arguments) - {"result_rows", "atomic_detail_page"}:
                raise ValueError("atomic_detail_page_requires_standalone_read")
            return read_atomic_results(arguments["atomic_detail_page"])
        if "initial_screen" in arguments:
            from chem_compute_ml.aligned_validation import review_initial_screen

            if arguments.get("result_rows") or set(arguments) - {
                "result_rows", "initial_screen", "top_k", "tie_tolerance_ev",
            }:
                raise ValueError("initial_screen_requires_standalone_review")
            audits["initial_screen"], mapped = review_initial_screen(arguments["initial_screen"])
            arguments = dict(arguments, result_rows=mapped)
        if "abc_plan" in arguments:
            from chem_compute_ml.aligned_validation import plan_branches

            audits["abc"] = plan_branches(arguments["abc_plan"])
        if "aligned_frames" in arguments:
            from chem_compute_ml.aligned_validation import align

            if arguments.get("result_rows") or "dft_rows" in arguments:
                raise ValueError("ambiguous_reference_paths")
            aligned, mapped, refs, normalized = align(
                arguments["aligned_frames"],
                allow_pending_references=arguments.get("pair_plan", {}).get(
                    "allow_pending_references"
                ) is True,
            )
            arguments = dict(arguments, aligned_frames=normalized, result_rows=mapped, dft_rows=refs)
            audits["aligned"] = aligned
        if "screens" in arguments:
            audits["screens"] = [_screen_review(s) for s in arguments["screens"]]
        if "calibration" in arguments:
            from chem_compute_ml.split_calibration import calibrate

            plan = arguments["calibration"]
            for item in plan["rows"]:
                for field in (
                    "parent_id", "rotation_group", "material_id", "sample_id", "settings_hash",
                    "model_ref", "element", "species", "facet", "domain_ref",
                ):
                    if item.get(field) is not None and missing_group_label(item[field]):
                        raise ValueError("calibration_placeholder:" + field)
            audits["calibration"] = calibrate(plan)
    except (KeyError, ValueError, TypeError, OverflowError, AttributeError) as exc:
        return {"status": "blocked", "blockers": [str(exc)[:500]], "can_promote_to_success": False}
    limited = (
        bool(audits.get("aligned", {}).get("excluded_groups"))
        or any(r.get("dft_relaxation_drop_issue") for r in audits.get("aligned", {}).get("frames", []))
        or any(s["status"] == "insufficient_evidence" or s.get("energy_conflict_count")
               for s in audits.get("screens", []))
        or any(m["status"] != "empirical" for m in audits.get("calibration", {}).get("models", []))
    )
    tie_tolerance = arguments.get("tie_tolerance_ev", 1e-6)
    top_k = arguments.get("top_k", 5)
    rows = [dict(row) for row in arguments.get("result_rows") or []]
    grouped: dict[str, dict[str, dict[str, JsonDict]]] = {}
    unassigned_rows: list[JsonDict] = []
    issues: list[JsonDict] = []
    conflicted_results: set[tuple[str, str, str]] = set()
    energy_conflicts: dict[str, str] = {}
    conventions: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    for index, row in enumerate(rows):
        group = row.get("comparison_group")
        # Older scores may omit candidate_id. Never replace an explicitly invalid key.
        candidate = row.get("candidate_id", row.get("structure") or row.get("input_structure_hash"))
        model = row.get("model")
        if not is_identifier(group):
            unassigned_rows.append(
                {
                    "row_index": index,
                    "candidate_id": candidate if is_identifier(candidate) else None,
                    "reason": "comparison_group_missing",
                }
            )
            continue
        if not is_identifier(candidate) or not is_identifier(model):
            issues.append(
                {
                    "row_index": index,
                    "comparison_group": group,
                    "reason": "candidate_id_or_model_missing",
                }
            )
            continue
        geometry = row.get("geometry", {})
        species = geometry.get("species") if isinstance(geometry, dict) else None
        if not isinstance(geometry, dict) or (
            "species" in geometry and (
                not isinstance(species, list) or not species
                or not all(isinstance(s, str) and s.strip() for s in species)
            )
        ):
            issues.append(dict(comparison_group=group, candidate_id=candidate,
                               model=model, reason="invalid_geometry"))
            continue
        if reason := prediction_element_issue(row):
            issues.append(dict(comparison_group=group, candidate_id=candidate, model=model, reason=reason))
            continue
        result_key = (group, candidate, model)
        if result_key in conflicted_results:
            continue
        energy = row.get("energy_ev")
        if (
            row.get("status") not in {"executed", "ok"}
            or isinstance(energy, bool)
            or not isinstance(energy, int | float)
            or not math.isfinite(energy)
        ):
            issues.append(
                {
                    "comparison_group": group,
                    "candidate_id": candidate,
                    "model": model,
                    "reason": "result_missing_valid_energy",
                }
            )
            continue
        if conflict_reason := prediction_energy_issue(conventions, group, model, row):
            energy_conflicts[group] = conflict_reason
        candidate_rows = grouped.setdefault(group, {}).setdefault(candidate, {})
        if model in candidate_rows:
            if "dft_rows" in arguments:
                issues.append(dict(comparison_group=group, reason="duplicate_prediction"))
            if not _same_prediction(candidate_rows[model]["source"], row):
                issues.append(
                    {
                        "comparison_group": group,
                        "candidate_id": candidate,
                        "model": model,
                        "reason": "conflicting_duplicate_model_result",
                    }
                )
                del candidate_rows[model]
                if not candidate_rows:
                    del grouped[group][candidate]
                conflicted_results.add(result_key)
            continue
        candidate_rows[model] = {
            "source": row,
            "energy_ev": float(energy),
            "weight_ref": row.get("model_ref") or row.get("weight_ref"),
        }

    comparisons: list[JsonDict] = []
    diagnostics = []
    for group, candidates in sorted(grouped.items()):
        models = sorted({model for result in candidates.values() for model in result})
        mixed = set()
        for model in models:
            versions = {
                tuple(map(str, _weight_identity(items[model]["source"])))
                for items in candidates.values() if model in items
            }
            if len(versions) > 1:
                mixed.add(model)
                issues.append(dict(
                    comparison_group=group, model=model, reason="mixed_weight_versions_for_one_model"
                ))
        if mixed:
            for key in list(candidates):
                for model in mixed:
                    candidates[key].pop(model, None)
                if not candidates[key]:
                    del candidates[key]
            models = [model for model in models if model not in mixed]
        if not candidates:
            continue
        # As for aligned frames, renaming one checkpoint cannot give it
        # another vote. Reject the group rather than arbitrarily choosing a copy.
        owners = {}
        for results in candidates.values():
            for model, item in results.items():
                digest = item["source"].get("weights_sha256")
                if isinstance(digest, str) and re.fullmatch("[0-9a-fA-F]{64}", digest):
                    owners.setdefault(digest.lower(), set()).add(model)
        if any(len(names) > 1 for names in owners.values()):
            issues.append(dict(comparison_group=group, reason="duplicate_weight_alias"))
            continue
        compositions = {
            tuple(sorted(item["source"]["geometry"]["species"]))
            for row in candidates.values()
            for item in row.values()
            if item["source"].get("geometry", {}).get("species")
        }
        if len(compositions) > 1:
            issues.append({"comparison_group": group, "reason": "mixed_composition"})
            continue
        # A consistent weight digest alone does not put a cation and its
        # neutral parent (or different applied fields) on one ranking scale.
        conditions = [
            item["source"] for candidate in candidates.values() for item in candidate.values()
        ]
        conflict = next((
            field for field in STATE_FIELDS
            if any(row.get(field) != conditions[0].get(field) for row in conditions[1:])
        ), None)
        if conflict:
            issues.append(dict(comparison_group=group, reason="mixed_electronic_conditions", field=conflict))
            continue
        disputed = set()
        for candidate, results in candidates.items():
            if len(results) > 1:
                try:
                    detail = _agreement([item["source"] for item in results.values()], arguments)
                except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                    issues.append(dict(
                        comparison_group=group, candidate_id=candidate,
                        reason="invalid_physical_comparison", detail=str(exc)[:200],
                    ))
                else:
                    if group in energy_conflicts:
                        detail["advice"] = "retain_alternatives_for_dft"
                    if detail["advice"] == "retain_alternatives_for_dft":
                        disputed.add(candidate)
                        # One initial ID may have multiple relaxed endpoints. Preserve
                        # branch identities, even when they cannot share force labels.
                        detail["review_branches"] = [
                            dict(model=model, weight_ref=item["weight_ref"],
                                 geometry_sha256=item["source"].get("geometry_sha256"),
                                 height_A=item["source"].get(
                                     "height_A", item["source"].get("adsorption", {}).get("com_height_A")
                                 ))
                            for model, item in sorted(results.items())
                        ]
                    diagnostics.append(dict(comparison_group=group, candidate_id=candidate, **detail))
        if group in energy_conflicts:
            issues.append(dict(comparison_group=group, reason=energy_conflicts[group]))
            continue
        if len(candidates) < 2 and "abc_structures_sha256" not in arguments.get("pair_plan", {}):
            issues.append({"comparison_group": group, "reason": "fewer_than_two_candidates"})
            continue
        model_results: dict[str, dict[str, JsonDict]] = {}
        top_k_union: dict[str, list[str]] = {}
        for model in models:
            available = {
                candidate: candidate_results[model]
                for candidate, candidate_results in candidates.items()
                if model in candidate_results
            }
            if not available:
                continue
            # Rank within this model before baseline subtraction rounds a boundary tie.
            energies = {candidate: item["energy_ev"] for candidate, item in available.items()}
            baseline = min(energies.values())
            relative = {candidate: energy - baseline for candidate, energy in energies.items()}
            if not all(map(math.isfinite, relative.values())):
                energy_conflicts[group] = "nonfinite_relative_energy"
                break
            ranks = _tie_aware_ranks(energies, float(tie_tolerance))
            count = len(available)
            model_results[model] = {}
            for candidate in available:
                rank = ranks[candidate]["rank"]
                normalized = (rank - 1.0) / (count - 1) if count > 1 else 0.0
                model_results[model][candidate] = {
                    "energy_ev": available[candidate]["energy_ev"],
                    "relative_energy_ev": relative[candidate],
                    "rank": rank,
                    "rank_min": ranks[candidate]["rank_min"],
                    "rank_max": ranks[candidate]["rank_max"],
                    "is_tied": ranks[candidate]["rank_min"] != ranks[candidate]["rank_max"],
                    "normalized_rank": normalized,
                    "weight_ref": available[candidate]["weight_ref"],
                }
            top_k_union[model] = sorted(
                top_k_with_ties(energies, top_k, float(tie_tolerance))
            )
        if group in energy_conflicts:
            issues.append(dict(comparison_group=group, reason=energy_conflicts[group]))
            continue
        candidate_ids = sorted(candidates)
        if any(len(values) != len(models) for values in candidates.values()):
            issues.append(dict(comparison_group=group, reason="incomplete_model_coverage"))
        consensus_values: dict[str, float] = {}
        candidate_summaries: list[JsonDict] = []
        for candidate in candidate_ids:
            rows_by_model = {
                model: model_results[model][candidate]
                for model in model_results
                if candidate in model_results[model]
            }
            normalized_ranks = [item["normalized_rank"] for item in rows_by_model.values()]
            consensus_values[candidate] = sum(normalized_ranks) / len(normalized_ranks)
            actual_ranks = [item["rank"] for item in rows_by_model.values()]
            candidate_summaries.append(
                {
                    "candidate_id": candidate,
                    "models": rows_by_model,
                    "model_count": len(rows_by_model),
                    "missing_models": sorted(set(models) - set(rows_by_model)),
                    "consensus_mean_normalized_rank": consensus_values[candidate],
                    "model_rank_span": max(actual_ranks) - min(actual_ranks)
                    if actual_ranks
                    else None,
                }
            )
        consensus_rank_data = _tie_aware_ranks(consensus_values, 1e-12)
        for row in candidate_summaries:
            rank_data = consensus_rank_data[row["candidate_id"]]
            row["consensus_rank"] = rank_data["rank"]
            row["consensus_rank_min"] = rank_data["rank_min"]
            row["consensus_rank_max"] = rank_data["rank_max"]
        consensus_top_k = sorted(
            candidate
            for candidate, values in consensus_rank_data.items()
            if values["rank_min"] <= top_k
        )
        comparisons.append(
            {
                "comparison_group": group,
                "candidate_count": len(candidate_ids),
                "pairwise_spearman": _spearman(model_results),
                "expected_models": models,
                "model_comparisons": {
                    model: {
                        "candidate_count": len(model_results[model]),
                        "missing_candidates": sorted(
                            set(candidate_ids) - set(model_results[model])
                        ),
                        "ranking": model_results[model],
                        "top_k_candidate_ids_including_boundary_ties": top_k_union[model],
                    }
                    for model in model_results
                },
                "consensus_top_k_candidate_ids_including_boundary_ties": consensus_top_k,
                "dft_review": dict(
                    candidate_ids=sorted(set(consensus_top_k) | disputed),
                    additional_disputed_ids=sorted(disputed.difference(consensus_top_k)),
                    scope="Consensus plus physical conflicts before DFT. Review all disputed branches; "
                          "not a rejection rule, a budget increase or an execution request.",
                ),
                "top_k": top_k,
                "candidates": candidate_summaries,
            }
        )
    if "dft_rows" in arguments:
        references = {}
        for ref in arguments["dft_rows"]:
            key = ref.get("comparison_group")
            if not is_identifier(key):
                issues.append(dict(comparison_group=None, reason="invalid_dft_group"))
                continue
            references.setdefault(key, []).append(ref)
        for key in references.keys() - grouped.keys():
            issues.append(dict(comparison_group=key, reason="unmatched_dft_group"))
        invalid_groups = {issue["comparison_group"] for issue in issues}
        unverified_groups = set()
        for comparison in comparisons:
            group = comparison["comparison_group"]
            try:
                if group in invalid_groups:
                    raise ValueError("invalid_model_rows")
                comparison["dft_check"] = _check_reference(
                    comparison, grouped[group], references.get(group, []), tie_tolerance
                )
            except (ValueError, TypeError, OverflowError) as exc:
                issues.append(dict(comparison_group=group, reason=str(exc)))
                comparison["dft_check"] = dict(status="not_evaluated", reason=str(exc))
                unverified_groups.add(group)
        for item in diagnostics:
            if item["comparison_group"] in unverified_groups:
                item["advice"] = "retain_alternatives_for_dft"
    if "pair_plan" in arguments:
        from chem_compute_ml.aligned_validation import paired_export

        try:
            if not arguments.get("aligned_frames"):
                raise ValueError("pair_plan_requires_aligned_frames")
            paired_export(arguments, comparisons, audits["aligned"], audits.get("abc"))
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(dict(reason="paired_export_failed", detail=str(exc)))
    if "aligned" in audits:
        from chem_compute_ml.aligned_validation import summarize

        summarize(audits["aligned"], arguments["aligned_frames"], arguments.get("compact", False))
    standalone = bool(audits) and not rows and "dft_rows" not in arguments
    return {
        **audits,
        "status": "ok"
        if (standalone or comparisons) and not unassigned_rows and not issues and not limited
        else "partial"
        if audits or comparisons or any(
            d["force_comparison"] == "raw" or d["height_span_A"] is not None for d in diagnostics
        )
        else "blocked",
        "comparison_group_count": len(comparisons),
        "comparisons": comparisons,
        "physical_agreement": diagnostics,
        "independent_validation": "chem_compute_campaign_evidence_matrix(validation=...)",
        "unassigned_rows": unassigned_rows,
        "issues": issues,
        "ranking_basis": "per-model relative energies within explicit comparison_group; absolute cross-model energy offsets are never compared",
        "tie_tolerance_ev": float(tie_tolerance),
        "top_k": top_k,
        "evidence_boundary": EVIDENCE_BOUNDARY,
        "can_promote_to_success": False,
    }


def _facet_screen(
    refs: dict[str, JsonDict], predicted: dict[str, float], reference: dict[str, float],
    k: int, tolerance: float, state_verified: bool,
) -> JsonDict:
    """Retrospective within-facet selection. Never infer endpoint survival from SCF."""
    from chem_compute_ml.dft_validation import _dft_convergence_issue, top_k_with_ties

    ranking = _spearman({
        "model": _tie_aware_ranks(predicted, tolerance),
        "dft": _tie_aware_ranks(reference, tolerance),
    })[0]
    selected = top_k_with_ties(predicted, k, tolerance)
    best = top_k_with_ties(reference, k, tolerance)
    rules = {
        refs[key]["survival_rule"] for key in predicted if is_identifier(refs[key].get("survival_rule"))
    }
    endpoint_issues = {
        key: issue for key in selected if (issue := _dft_convergence_issue(refs[key], endpoint=True))
    }
    known = [
        refs[key]["survived"] for key in selected
        if key not in endpoint_issues and refs[key].get("independent_label") is True
        and type(refs[key].get("survived")) is bool
        and is_identifier(refs[key].get("survival_rule"))
    ]
    reason = None
    if not state_verified:
        reason = "unverified_electronic_state"
    elif len(rules) > 1:
        reason = "incompatible_survival_rules"
    elif len(known) != len(selected):
        reason = "incomplete_independent_labels"
    return dict(
        spearman_rho=ranking["rho"], top_k=k, selected_including_ties=len(selected),
        dft_top_k_recall=len(best & selected) / len(best),
        survival_rule=next(iter(rules)) if len(rules) == 1 else None,
        labelled=len(known), unknown=len(selected) - len(known),
        survival_fraction=sum(known) / len(selected) if reason is None else None,
        survival_withheld_reason=reason,
        **({"survival_endpoint_issues": endpoint_issues} if endpoint_issues else {}),
    )


def _parent_strata(refs, errors, force_errors, predicted_ev, reference_ev, k, tolerance, verified):
    from statistics import mean

    groups = {}
    facet_groups = {}
    missing = []
    missing_facet = []
    for key, ref in refs.items():
        metal = ref.get("metal")
        species = ref.get("species_label") or ref.get("adsorbate")
        parent = ref.get("parent_id")
        if not all(
            isinstance(v, str) and not missing_group_label(v)
            for v in (metal, species, parent)
        ):
            missing.append(key)
            continue
        groups.setdefault((metal, species), {}).setdefault(parent, []).append(key)
        facet = ref.get("facet")
        if not isinstance(facet, str) or missing_group_label(facet):
            missing_facet.append(key)
        else:
            facet_groups.setdefault((metal, facet, species), {}).setdefault(parent, []).append(key)
    strata = []
    for (metal, species), parents in sorted(groups.items()):
        force = [
            mean(force_errors[key] for key in ids if key in force_errors)
            for ids in parents.values()
            if any(key in force_errors for key in ids)
        ]
        strata.append(
            dict(
                metal=metal,
                species=species,
                parents=len(parents),
                candidates=sum(map(len, parents.values())),
                force_parents=len(force),
                parent_mean_absolute_error_ev=mean(
                    mean(errors[k] for k in ids) for ids in parents.values()
                ),
                parent_mean_vector_rmse_ev_per_angstrom=mean(force) if force else None,
                status="descriptive" if len(parents) > 1 else "single_parent",
            )
        )
    by_facet = []
    for (metal, facet, species), parents in sorted(facet_groups.items()):
        keys = [key for siblings in parents.values() for key in siblings]
        predicted_anchor = min(predicted_ev[k] for k in keys)
        reference_anchor = min(reference_ev[k] for k in keys)
        force_parents = [
            mean(force_errors[k] for k in siblings if k in force_errors)
            for siblings in parents.values()
            if any(k in force_errors for k in siblings)
        ]
        by_facet.append(dict(
            metal=metal, facet=facet, species=species, parents=len(parents),
            retrospective_screen=_facet_screen(
                refs, {key: predicted_ev[key] for key in keys},
                {key: reference_ev[key] for key in keys}, k, tolerance, verified,
            ),
            candidates=len(keys), force_parents=len(force_parents),
            parent_mean_relative_mae_ev=mean(
                mean(abs((predicted_ev[k] - predicted_anchor) - (reference_ev[k] - reference_anchor))
                     for k in siblings)
                for siblings in parents.values()
            ) if len(keys) > 1 else None,
            parent_mean_vector_rmse_ev_per_angstrom=mean(force_parents) if force_parents else None,
            energy_scope="Relative to the minimum within each metal, facet and species.",
            status="descriptive" if len(parents) > 1 else "single_parent",
        ))
    return dict(
        strata=strata,
        facet_strata=by_facet,
        missing_facet_ids=sorted(missing_facet),
        missing_stratum_ids=sorted(missing),
        missing_force_ids=sorted(refs.keys() - force_errors.keys()),
    )


def _paired_parent_errors(refs, model_force_errors):
    from statistics import mean, stdev

    from scipy.stats import t

    reports = []
    for left, right in combinations(model_force_errors, 2):
        first, second = model_force_errors[left], model_force_errors[right]
        grouped = {}
        for key in sorted(first.keys() & second.keys()):
            ref = refs[key]
            fields = (ref.get("metal"), ref.get("facet"), ref.get("adsorbate") or ref.get("species_label"))
            parent = ref.get("parent_id")
            if not all(isinstance(v, str) and not missing_group_label(v) for v in (*fields, parent)):
                continue
            grouped.setdefault(fields, {}).setdefault(parent, []).append(second[key] - first[key])
        for (metal, facet, species), parents in sorted(grouped.items()):
            differences = [mean(candidates) for candidates in parents.values()]
            center = mean(differences)
            width = (
                float(t.ppf(0.975, len(differences) - 1)) * stdev(differences) / len(differences)**0.5
                if len(differences) > 1 else None
            )
            reports.append(dict(
                weights=[left, right], metal=metal, facet=facet, species=species,
                parents=len(parents), candidates=sum(map(len, parents.values())),
                mean_difference_ev_per_angstrom=center,
                parent_mean_t95=[center - width, center + width] if width is not None else None,
                reason=None if width is not None else "one_parent",
            ))
    return reports


def _check_reference(comparison, candidates, rows, tolerance):
    import numpy as np

    from chem_compute_ml.dft_validation import (
        check_panel_constraints,
        frame_state_issue,
        reference_energy_convention,
        top_k_with_ties,
    )

    refs = {verified_identifier(row.get("candidate_id")): row for row in rows}
    if len(refs) != len(rows) or refs.keys() != candidates.keys():
        raise ValueError("dft_candidate_coverage_mismatch")
    settings = rows[0].get("settings_hash")
    kind, reference = reference_energy_convention(rows)
    energies = {}
    for key, ref in refs.items():
        energy = ref.get("energy_ev")
        if (
            ref.get("converged") is not True
            or ref.get("status") not in ("ok", "executed")
            or reference_exclusion(ref)
            or not isinstance(settings, str)
            or missing_group_label(settings)
            or ref.get("settings_hash") != settings
            or type(energy) not in (float, int)
            or not math.isfinite(energy)
        ):
            raise ValueError("invalid_dft_energy_convergence_or_settings")
        energies[key] = energy
    minimum = min(energies.values())
    relative = {k: v - minimum for k, v in energies.items()}
    if not all(map(math.isfinite, relative.values())):
        raise ValueError("nonfinite_relative_energy")
    best = top_k_with_ties(energies, comparison["top_k"], tolerance)
    models = {}
    force_by_model = {}
    predictions = comparison["model_comparisons"]
    state_verified = all(
        all(field in ref for field in ("charge", "magnetic_state")) for ref in refs.values()
    )
    for model, data in predictions.items():
        if data["missing_candidates"]:
            raise ValueError("incomplete_model_coverage")
        errors = {}
        force_errors = {}
        squared = []
        covered = []
        for key, ref in refs.items():
            source = candidates[key][model]["source"]
            if source.get("dft_settings_hash", settings) != settings:
                raise ValueError("prediction_reference_settings_mismatch")
            if issue := frame_state_issue(source, ref, require_metadata=False):
                raise ValueError(issue)
            for field in ("metal", "facet", "species_label", "adsorbate", "parent_id"):
                if field in source and field in ref and source[field] != ref[field]:
                    raise ValueError("prediction_reference_mismatch:" + field)
            species = source.get("geometry", {}).get("species")
            if (
                not candidates[key][model]["weight_ref"]
                or not isinstance(species, list)
                or not species
            ):
                raise ValueError("missing_model_reference_or_species")
            reference_geometry = ref.get("geometry", {})
            if not isinstance(reference_geometry, dict) or (
                "species" in reference_geometry and reference_geometry["species"] != species
            ):
                raise ValueError("ordered_species_mismatch")
            _check_explicit_geometry([source, ref])
            for field in ("geometry_sha256", "constraints_sha256"):
                if (
                    not re.fullmatch("[0-9a-fA-F]{64}", ref.get(field, ""))
                    or source.get(field) != ref[field]
                ):
                    raise ValueError("unmatched_" + field)
            errors[key] = abs(data["ranking"][key]["relative_energy_ev"] - relative[key])
            if all(frame.get("forces_ev_per_angstrom") is not None for frame in (source, ref)):
                vectors = []
                for frame in (source, ref):
                    if frame.get("force_basis") != "raw" or not raw_prediction(frame, len(species)):
                        raise ValueError("invalid_raw_force_vectors")
                    vectors.append(np.asarray(frame["forces_ev_per_angstrom"], dtype=float))
                check_panel_constraints((source, ref), vectors)
                residuals = np.sum((vectors[0] - vectors[1]) ** 2, axis=1)
                squared.extend(residuals)
                force_errors[key] = math.sqrt(float(np.mean(residuals)))
                covered.append(key)
        kept = set(data["top_k_candidate_ids_including_boundary_ties"])
        force_by_model[model] = force_errors
        models[model] = dict(
            **_parent_strata(
                refs, errors, force_errors,
                {key: row["energy_ev"] for key, row in data["ranking"].items()}, energies,
                comparison["top_k"], tolerance, state_verified,
            ),
            relative_mae_ev=sum(errors.values()) / len(errors),
            top_k_recall=len(best & kept) / len(best),
            missed_dft_top_k=sorted(best - kept),
            force_candidate_ids=sorted(covered),
            force_vector_rmse_ev_per_angstrom=math.sqrt(sum(squared) / len(squared))
            if squared
            else None,
        )
    consensus = set(comparison["consensus_top_k_candidate_ids_including_boundary_ties"])
    missed_by_all = sorted(best.intersection(*(model["missed_dft_top_k"] for model in models.values())))
    return dict(
        status="compared",
        decision_state_verified=state_verified,
        consensus_top_k_recall=len(best & consensus) / len(best),
        missed_by_consensus=sorted(best - consensus),
        missed_by_all_models=missed_by_all,
        consensus_advice=(
            "shared_top_k_miss_retain_alternatives" if missed_by_all and len(models) > 1
            else "consensus_missed_dft_top_k" if best - consensus
            else "observed_recall_only_not_calibrated"
        ),
        decision_weight=None,
        settings_hash=settings,
        energy_kind=kind,
        energy_reference=reference,
        models=models,
        paired_parent_force_differences=_paired_parent_errors(refs, force_by_model),
        dft_relative_ev=relative,
        dft_top_k=sorted(best),
        independence_verified=False,
        relative_energy_span_ev={
            k: float(np.ptp([v["ranking"][k]["relative_energy_ev"] for v in predictions.values()]))
            for k in refs
        }
        if len(models) > 1
        else None,
    )


def _spearman(results: dict[str, dict[str, JsonDict]]) -> list[JsonDict]:
    import numpy as np
    from scipy.stats import spearmanr

    pairs = []
    for a, b in combinations(results, 2):
        ids = sorted(results[a].keys() & results[b].keys())
        x, y = ([results[model][i]["rank"] for i in ids] for model in [a, b])
        pairs.append(
            {
                "models": [a, b],
                "count": len(ids),
                "rho": float(spearmanr(x, y).statistic)
                if len(ids) > 1 and np.ptp(x) and np.ptp(y)
                else None,
            }
        )
    return pairs


def _check_explicit_geometry(rows: list[JsonDict]) -> None:
    """Same ordered hash cannot override contradictory supplied coordinates."""
    from chem_compute_ml.dft_validation import _array

    atom_count = len(rows[0].get("geometry", {}).get("species") or rows[0]["forces_ev_per_angstrom"])
    for field in ("positions_angstrom", "cell_angstrom", "pbc"):
        supplied = [row["geometry"][field] for row in rows if field in row.get("geometry", {})]
        for value in supplied:
            if field == "pbc":
                if not isinstance(value, list) or len(value) != 3 or any(type(v) is not bool for v in value):
                    raise ValueError("invalid_periodicity")
            else:
                _array(value, (atom_count if field == "positions_angstrom" else 3, 3))
        if any(value != supplied[0] for value in supplied[1:]):
            raise ValueError("ordered_geometry_mismatch:" + field)


def _agreement(rows, arguments):
    import numpy as np

    from chem_compute_ml.dft_validation import (
        check_frame_normal,
        check_panel_constraints,
        oriented_normal,
        same_normal,
    )

    heights = [r.get("height_A", r.get("adsorption", {}).get("com_height_A")) for r in rows]
    if any(h is not None and (type(h) not in (int, float) or not math.isfinite(h)) for h in heights):
        raise ValueError("invalid_height_A")
    span = float(np.ptp(heights)) if None not in heights else None

    def consistent(key):
        values = [r.get(key) for r in rows]
        return all(v == values[0] for v in values) if None not in values else None

    flags = {k: consistent(k) for k in ("endpoint", "dissociated", "bonds", "site")}
    threshold = arguments.get("height_tolerance_A")
    if threshold is not None and span is not None:
        flags["height"] = span <= threshold
    if False in flags.values():
        advice = "retain_alternatives_for_dft"
    elif all(flags.values()) and "height" in flags:
        advice = "prioritize_for_independent_dft_review"
    else:
        advice = "insufficient_evidence_keep_alternatives"
    data = {
        "models": [r["model"] for r in rows],
        "height_span_A": span,
        "agreement": flags,
        "advice": advice,
        "ood": "unknown",
        "calibrated_accuracy": "insufficient_evidence",
        "force_comparison": "requires_same_ordered_geometry_and_constraints",
    }
    if not (
        rows[0].get("geometry_sha256")
        and rows[0].get("constraints_sha256")
        and consistent("geometry_sha256")
        and consistent("constraints_sha256")
        and all(r.get("force_basis", "raw") == "raw" for r in rows)
        and all(r.get("forces_ev_per_angstrom") for r in rows)
    ):
        return data
    # Copied digests must not override an explicit contradiction in atom order.
    orders = {
        tuple(row["geometry"]["species"])
        for row in rows if row.get("geometry", {}).get("species")
    }
    if len(orders) > 1:
        raise ValueError("ordered_species_mismatch")
    _check_explicit_geometry(rows)
    if not all(map(raw_prediction, rows)):
        raise ValueError("invalid_raw_force_vectors")
    f = np.array([r["forces_ev_per_angstrom"] for r in rows], dtype=float)
    if (
        f.ndim != 3 or f.shape[2] != 3 or not np.isfinite(f).all()
        or any(len(order) != f.shape[1] for order in orders)
    ):
        raise ValueError("expected_aligned_finite_atomic_vectors")
    projections = check_panel_constraints(rows, f)
    std = f.std(axis=0, ddof=1)
    data.update(
        force_comparison="raw",
        max_force_std_eV_A=float(np.linalg.norm(std, axis=1).max()),
        std_definition="sample standard deviation by component; max over atom vector norms",
    )
    if not arguments.get("_omit_atom_force_spread"):
        data["force_std_eV_A"] = std.tolist()
    # Individual directions can agree while cancellation reverses the net force.
    surface = [r.get("adsorption") or {} for r in rows]
    normals = [s.get("normal") for s in surface]
    groups = [s.get("policy", {}).get("adsorbate_indices") for s in surface]
    indices = groups[0]
    floor = arguments.get("force_floor_eV_A", 0)
    data["force_floor_eV_A"] = floor
    for group in groups:
        if group is None:
            continue
        if (not isinstance(group, list) or not group
                or any(type(i) is not int or not 0 <= i < f.shape[1] for i in group)
                or len(set(group)) != len(group)):
            raise ValueError("invalid_adsorption_force_projection")
    if (indices and all(g == indices for g in groups)
            and None not in normals and same_normal(normals)):
        data["normal_comparison"] = "same_oriented_normal_and_group"
        normal = oriented_normal(normals[0])
        for row in rows:
            check_frame_normal(row, normal)
        projected = f[:, indices].sum(axis=1) @ normal
        signs = np.sign(projected[np.abs(projected) > floor])
        data.update(net_normal_eV_A=projected.tolist(), net_normal_excluded=len(rows) - len(signs))
        if len(set(signs)) > 1:
            flags["net_normal_sign"] = False
            data["advice"] = "retain_alternatives_for_dft"
        else:
            flags["net_normal_sign"] = True if len(signs) == len(rows) else None
            if len(signs) < len(rows):
                data["advice"] = "retain_alternatives_for_dft"
        metrics = [row.get("force_metrics") for row in rows]
        if all(part is not None for part in metrics):
            # A stored torque can refer to a different force basis. Rebuild it
            # from the same ordered vectors whenever the score supports this.
            available = [v for v in projections if v is not None]
            if len(available) == len(rows):
                from ase import Atoms

                from chem_compute_ml.adsorption import rigid_fragments, rigid_splitter

                metrics = []
                for row, raw, active in zip(rows, f, available, strict=True):
                    geo = row["geometry"]
                    atoms = Atoms(geo["species"], positions=geo["positions_angstrom"],
                                  cell=geo["cell_angstrom"], pbc=geo["pbc"])
                    split = rigid_splitter(atoms, indices, normal)
                    rebuilt: dict[str, object] = dict(raw=split(raw), active=split(active))
                    policy = row["adsorption"]["policy"]
                    if "fragments" in policy:
                        rebuilt["fragments"] = rigid_fragments(
                            atoms, indices, normal, policy["fragments"], raw, active
                        )
                    metrics.append(rebuilt)
                data["rigid_source"] = "recomputed_from_ordered_vectors"
            else:
                data["rigid_source"] = "reported_only_projection_unverified"

            def compare_rigid(parts):
                values = [part["normal"] for part in parts]
                return dict(
                    opposite_normal_signs=min(values) < -floor and max(values) > floor,
                    near_zero_models=[row["model"] for row, v in zip(rows, values, strict=True)
                                      if abs(v) <= floor],
                    values=[
                        dict(model=row["model"], normal_ev_per_angstrom=part["normal"],
                             torque_ev=part["torque_eV"], lateral_ev_per_angstrom=part["parallel"],
                             internal_max_ev_per_angstrom=part["internal_max"])
                        for row, part in zip(rows, parts, strict=True)
                    ],
                )

            rigid = {}
            for basis in ("raw", "active"):
                rigid[basis] = compare_rigid([metric[basis] for metric in metrics])
                if rigid[basis]["opposite_normal_signs"]:
                    data["advice"] = "retain_alternatives_for_dft"
            data["rigid"] = rigid
            partitions = [
                {tuple(fragment["indices"]): fragment for fragment in metric.get("fragments", [])}
                for metric in metrics
            ]
            if any(partitions):
                if any(parts.keys() != partitions[0].keys() for parts in partitions):
                    data["fragment_force_comparison"] = "fragment_partition_mismatch"
                    data["advice"] = "retain_alternatives_for_dft"
                else:
                    fragment_reports = [
                        dict(indices=list(ids), **{
                            basis: compare_rigid([parts[ids][basis] for parts in partitions])
                            for basis in ("raw", "active")
                        })
                        for ids in partitions[0]
                    ]
                    data["fragment_force_comparison"] = "compared"
                    data["rigid_fragments"] = fragment_reports
                    if any(report[basis]["opposite_normal_signs"]
                           for report in fragment_reports for basis in ("raw", "active")):
                        data["advice"] = "retain_alternatives_for_dft"
    elif any(value is not None for value in normals + groups):
        flags["net_normal_sign"] = None
        data["normal_comparison"] = "missing_or_incompatible_normal_or_group"
        data["advice"] = "retain_alternatives_for_dft"
    pairs = []
    for i, j in combinations(range(len(rows)), 2):
        norms = np.hypot.reduce(f[[i, j]], axis=2)
        valid = (norms > floor).all(axis=0)
        dots = np.sum(
            (f[i, valid] / norms[0, valid, None]) * (f[j, valid] / norms[1, valid, None]), axis=1
        )
        opposing = int((dots < 0).sum())
        if opposing or not valid.any():
            data["advice"] = "retain_alternatives_for_dft"
        pairs.append(
            {
                "models": [rows[i]["model"], rows[j]["model"]],
                "excluded": int((~valid).sum()),
                "comparable": int(valid.sum()),
                "opposing_atoms": opposing,
                "mean_cosine": float(np.mean(np.clip(dots, -1, 1)))
                if valid.any()
                else None,
            }
        )
    data["direction"] = pairs
    return data


def joint_score_agreement(models: list[JsonDict], arguments: JsonDict) -> JsonDict:
    """Compare only identical ordered geometries, preserving independent weight identities."""
    if arguments.get("compact"):
        arguments = dict(arguments, _omit_atom_force_spread=True)
    scores = [model for model in models if model["status"] == "ok"]
    ids = list(dict.fromkeys(r["candidate_id"] for m in scores for r in m["records"]))
    report: JsonDict = {
        "status": "not_evaluated" if arguments.get("dry_run", True) else "insufficient_evidence",
        "retain_candidate_ids": ids,
        "advice": "retain_all_pending_independent_validation",
        "physical_agreement": [],
        "comparisons": [],
        "force_floor_eV_A": arguments.get("force_floor_eV_A", 0),
        "calibrated_accuracy": "insufficient_evidence",
        "independent_validation": "chem_compute_campaign_evidence_matrix(validation=...)",
    }
    if not scores:
        return report
    if len(scores) == 1:
        if "height_scan" in arguments or "height_scan" in scores[0]:
            report["scan_review"] = _scan_review(models, set())
        return report
    fingerprints = [model.get("model_identity", {}).get("weights_sha256") for model in scores]
    known_weights = [value for value in fingerprints if value]
    if len(set(known_weights)) != len(known_weights):
        return {**report, "blockers": ["duplicate_joint_weight_fingerprint"]}
    if len({m["input_sha256"] for m in scores}) != 1:
        return {**report, "blockers": ["joint_input_changed_between_models"]}
    # A model-specific adaptive scan may visit different heights at the same frame index.
    # Do not combine ranks from differing grids or compare those frames' forces.
    def geometry_key(row):
        return row["geometry_sha256"], row["constraints_sha256"]

    from collections import defaultdict

    by_geometry = defaultdict(dict)
    indexed_frames = arguments.get("all_frames") or "frame_range" in arguments
    for model in scores:
        for row in model["records"]:
            identity = geometry_key(row)
            if indexed_frames:
                identity = (*identity, row["candidate_id"])
            matches = by_geometry[identity]
            matches.setdefault(model["weight_ref"], []).append(
                {
                    **row,
                    "model": model["weight_ref"],
                    "weight_ref": model["weight_ref"],
                    "comparison_group": row.get("comparison_group", model["input_sha256"]),
                }
            )
    common, unmatched, unmatched_refs = [], set(), []
    for matches in by_geometry.values():
        rows = [row for same_geometry in matches.values() for row in same_geometry]
        if len(matches) != len(scores) or len(rows) != len(scores):
            unmatched.update(row["candidate_id"] for row in rows)
            unmatched_refs.extend(
                dict(weight_ref=row["weight_ref"], candidate_id=row["candidate_id"],
                     geometry_sha256=row["geometry_sha256"])
                for row in rows
            )
            continue
        canonical_id = rows[0]["candidate_id"]
        common.append([dict(row, candidate_id=canonical_id) for row in rows])
    report["unmatched_candidate_refs"] = unmatched_refs
    if not common:
        report["unmatched_candidate_ids"] = sorted(unmatched)
    elif len(common) > 1 and not unmatched:
        report.update(
            mlip_compare_model_agreement(
                {
                    **arguments,
                    "result_rows": [row for candidate in common for row in candidate],
                }
            )
        )
        report["top_k_union"] = sorted(
            {
                candidate
                for comparison in report["comparisons"]
                for weight in comparison["model_comparisons"].values()
                for candidate in weight["top_k_candidate_ids_including_boundary_ties"]
            }
        )
    else:
        report.update(
            status="partial" if unmatched else "ok",
            unmatched_candidate_ids=sorted(unmatched),
            physical_agreement=[
                {"candidate_id": rows[0]["candidate_id"], **_agreement(rows, arguments)}
                for rows in common
            ],
        )
    if len(scores) != len(models):
        report["status"] = "partial"
    conflicts = {
        r["candidate_id"]
        for r in report["physical_agreement"]
        if r.get("agreement", {}).get("net_normal_sign") is False
        or r.get("rigid", {}).get("active", {}).get("opposite_normal_signs") is True
        or any(part[basis]["opposite_normal_signs"]
               for part in r.get("rigid_fragments", []) for basis in ("raw", "active"))
    }
    report["opposite_normal_ids"] = sorted(conflicts)
    conflicting_geometries = {
        geometry_key(rows[0]) for rows in common if rows[0]["candidate_id"] in conflicts
    }
    if "height_scan" in arguments or any("height_scan" in m for m in scores):
        report["scan_review"] = _scan_review(models, conflicting_geometries)
    return report


def _scan_review(models, conflicting_geometries):
    review, scans, minima_by_weight = {}, {}, {}
    for model in models:
        weight = model["weight_ref"]
        scan = model.get("height_scan")
        if model["status"] != "ok" or not scan or scan.get("status") != "evaluated":
            status = f"score_{model['status']}" if model["status"] != "ok" else "scan_unavailable"
            review[weight] = dict(minimum_geometries=[], minimum_status=status, plateau="unknown",
                                  retain_candidate_ids=[], limitation=status)
            continue
        by_id = {
            row["candidate_id"]: (row["geometry_sha256"], row["constraints_sha256"])
            for row in model["records"]
        }
        alternatives = set(scan["retain_alternatives"])
        for point in scan["points"] + scan["perturbations"]:
            if by_id[point["candidate_id"]] in conflicting_geometries:
                _retain_scan_point(point, alternatives, "opposite_model_normal_forces")
        minima = set()
        for minimum in scan["local_minima"]:
            candidate = scan["points"][minimum["index"]]["candidate_id"]
            if by_id[candidate] in conflicting_geometries:
                minimum.update(candidate_for_review=False, well_depth_eV=None,
                               reason="opposite_model_normal_forces")
            if minimum["candidate_for_review"]:
                minima.add(by_id[candidate])
        scans[weight] = scan, by_id, alternatives
        minima_by_weight[weight] = minima
        review[weight] = dict(
            minimum_geometries=sorted({geometry for geometry, _ in minima}),
            minimum_status=scan.get("minimum_status"),
            flat_minimum_intervals=scan.get("flat_minimum_intervals", []),
            plateau=scan["plateau"]["status"],
            routes=scan.get("route_counts"),
            derivative_conflicts=scan.get("derivative_conflicts", []),
        )
        if not minima:
            review[weight]["limitation"] = "no_reviewable_interior_minimum"
    minima = list(minima_by_weight.values())
    complete_minima = len(models) > 1 and len(minima) == len(models) and all(minima)
    agreement = all(ids == minima[0] for ids in minima) if complete_minima else None
    disputed = set.union(*minima) - set.intersection(*minima) if agreement is False else set()
    for weight, (scan, by_id, alternatives) in scans.items():
        for point in scan["points"]:
            if by_id[point["candidate_id"]] in disputed:
                _retain_scan_point(point, alternatives, "cross_model_minimum_disagreement")
        scan["retain_alternatives"] = sorted(alternatives)
        review[weight]["retain_candidate_ids"] = scan["retain_alternatives"]
    return dict(
        weights=review,
        common_reviewable_minima=sorted({geometry for geometry, _ in set.intersection(*minima)})
        if complete_minima else [],
        minimum_agreement=agreement,
        all_plateaus_supported=all(v["plateau"] == "supported" for v in review.values()),
    )


def _retain_scan_point(point, alternatives, reason):
    alternatives.add(point["candidate_id"])
    reasons = point.setdefault("retention_reasons", [])
    if reason not in reasons:
        reasons.append(reason)


def _tie_aware_ranks(values: dict[str, float], tolerance: float) -> dict[str, JsonDict]:
    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    result: dict[str, JsonDict] = {}
    index = 0
    while index < len(ordered):
        start = index
        anchor = ordered[index][1]
        while index + 1 < len(ordered) and within_energy_limit(ordered[index + 1][1], anchor, tolerance):
            index += 1
        end = index
        rank_min = float(start + 1)
        rank_max = float(end + 1)
        rank = (rank_min + rank_max) / 2
        for candidate, _ in ordered[start : end + 1]:
            result[candidate] = {"rank": rank, "rank_min": rank_min, "rank_max": rank_max}
        index += 1
    return result
