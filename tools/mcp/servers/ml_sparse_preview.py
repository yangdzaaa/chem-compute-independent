"""Read-only static seeds for a pinned sparse adsorption completion plan."""

from pathlib import Path
from typing import Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.acquisition_continuation import AcquisitionBalance
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.mlp_relaxation_seed import SeedPreview, _ordered_poscar, _preview
from chem_compute_ml.sparse_multiobjective import (
    SparseMultiobjective,
    SparseObservation,
    joined_completion_delta,
    preview_completion,
)
from pydantic import BaseModel, ConfigDict, Field

from servers.authorization import assert_no_reparse_path
from servers.ml_adsorption_table import AdsorptionTable, adsorption_table
from servers.ml_emt_feedback import ExpiredEmtReceipt, checked_emt_scores
from servers.ml_reopen import SavedRegression, _checked_bytes, _parse, _read_project_json


class SparsePreview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    slabs: list[JsonDict] = Field(max_length=128)
    adsorbates: list[JsonDict] = Field(max_length=64)
    existing: dict[str, Literal["in_flight", "receipt"]]
    emt_screen: list[SavedRegression] | None = Field(default=None, max_length=128)
    adsorption_return: SavedRegression | None = None
    current_budget: AcquisitionBalance | None = Field(
        default=None, description="Optional cumulative balance including newly completed or reserved work. "
        "Narrows the pinned slots without changing completion keys.",
    )
    distance_angstrom: float = Field(gt=0)
    kpoints: list[int] = Field(min_length=3, max_length=3)


def review_completion_sources(project: Path, raw: JsonDict, previous: JsonDict | None) -> JsonDict:
    """Replay the original budget and compare the actual selected structures against the full pool."""
    from hashlib import sha256

    from chem_compute_ml.mlp_fitting_data import completion_geometry_key

    from servers.ml_data import _check_dataset_paths

    if not previous:
        raise ValueError("completion_extxyz_requires_previous_panel")
    paths = raw["completion_extxyz"]
    panel, plan = preview_completion(
        {k: v for k, v in raw.items() if k not in ("previous_panel", "completion_extxyz")}, previous,
    )
    if set(paths) != {s.sample_id for s in panel.subjects}:
        raise ValueError("completion_extxyz_requires_all_subjects")
    sources: JsonDict = {}
    for s in panel.subjects:
        path = Path(paths[s.sample_id])
        _check_dataset_paths(project, {str(path)})
        with path.open("rb") as stream:
            content = stream.read(262145)
        if len(content) > 262144 or sha256(content).hexdigest() != s.source_sha256:
            raise ValueError("completion_extxyz_source_mismatch:" + s.sample_id)
        sources[s.sample_id] = dict(
            split=s.split, parent_id=s.parent_id, source_sha256=s.source_sha256,
            geometry_sha256=completion_geometry_key(content),
        )
    checked, conflicts = [], []
    for row in plan["selected"]:
        sid = row["sample_id"]
        key = sources[sid]["geometry_sha256"]
        matches = sorted(k for k, v in sources.items() if k != sid and v["geometry_sha256"] == key)
        if matches:
            conflicts.append(dict(sample_id=sid, matches=matches, reason=(
                "reserved_geometry" if any(sources[k]["split"] != "train" for k in matches)
                else "duplicate_geometry_review"
            )))
        else:
            checked.append(dict(row, geometry_sha256=key))
    return dict(
        previous_receipt_sha256=previous["receipt_sha256"], binding_sha256=plan["binding_sha256"],
        sources=sources, eligible_for_review=checked, conflicts=conflicts,
        scope="Pinned completion only. Equal ordered-cell metric, explicit PBC and species positions "
              "up to translation, permutation and periodic images (7 decimal rounding). Not a near-duplicate "
              "or generalization test. No cost reassignment, label transfer or authorization.",
    )


def sparse_preview(project: Path, raw: JsonDict, previous: JsonDict | None) -> JsonDict:
    from ase import __version__ as ase_version
    from ase.calculators.emt import parameters
    from chem_compute_vasp.modeling.adapters import snapshot_to_ase
    from chem_compute_vasp.modeling.adsorption import (
        AdsorbateCollisionError,
        AdsorbateModelingRequest,
        enumerate_adsorbate_candidates,
        enumerate_adsorption_sites,
    )
    from chem_compute_vasp.modeling.structures import LocalStructureSnapshot

    if not previous:
        raise ValueError("completion_preview_requires_previous_panel")
    options = SparsePreview.model_validate(raw["completion_preview"])
    panel, plan = preview_completion(
        {k: v for k, v in raw.items() if k not in ("previous_panel", "completion_preview")}, previous,
    )
    if panel.completion is None or plan["cost_unit"] != "single_points":
        raise ValueError("completion_preview_requires_single_points")
    mesh = SeedPreview.model_validate(dict(
        task_family="static", periodic_boundary_flags=(True, True, False), kpoints=tuple(options.kpoints),
    ))
    mesh.check_axes()
    slabs = {s.content_sha256: s for s in map(LocalStructureSnapshot.model_validate, options.slabs)}
    guests: dict[str, list[LocalStructureSnapshot]] = {}
    for guest in map(LocalStructureSnapshot.model_validate, options.adsorbates):
        poses = guests.setdefault(guest.structure_id, [])
        if poses and (options.emt_screen is None or guest in poses):
            raise ValueError("duplicate_adsorbate_id")
        poses.append(guest)
    results: dict[str, JsonDict] = {}
    total_bytes = 0
    for source in options.emt_screen or []:
        content, kind = _checked_bytes(project, source)
        total_bytes += len(content)
        if total_bytes > 32 * 1024 * 1024:
            raise ValueError("emt_results_exceed_32_mib")
        result = _parse(content, kind)
        if "result" in result:
            if result.get("result_status", "ok") != "ok" or not isinstance(result["result"], dict):
                raise ValueError("invalid_screening_envelope")
            result = result["result"]
        sha = result.get("manifest_sha256")
        if not isinstance(sha, str) or sha in results:
            raise ValueError("invalid_or_repeated_screening_manifest")
        results[sha] = dict(data=result, file_sha256=source.expected_file_sha256)
    keys = {token for row in plan["selected"] for token in row["completion_keys"].values()}
    if options.existing.keys() - keys:
        raise ValueError("unknown_completion_key")
    holds: dict[str, str] = dict(options.existing)
    balance = options.current_budget
    reconciliation: JsonDict = {}
    if balance is not None:
        original = panel.completion.budget
        if (balance.cost_unit != original.cost_unit or balance.total > original.total
                or balance.spent < original.spent):
            raise ValueError("current_budget_must_narrow_original_single_points")
        # Preserve the original bundle order and historical ceiling. Closed
        # slots are already accounted for in the caller's cumulative ledger.
        ceiling = min(plan["remaining_before_plan"], max(0, balance.total - balance.spent - balance.reserved))
        remaining = ceiling
        for bundle in plan["selected"]:
            pending = {token: panel.completion.layer_costs[key] for key, token in bundle["completion_keys"].items()
                       if token not in holds}
            cost = sum(pending.values())
            if cost > remaining:
                holds.update(dict.fromkeys(pending, "budget_deferred"))
            else:
                remaining -= cost
        reconciliation = dict(current_budget=balance.model_dump(), current_ceiling=ceiling,
                              pending_bundle_cost=ceiling - remaining)
    subjects = {s.sample_id: s for s in panel.subjects}
    layers = {layer.key: layer for layer in panel.layers}
    if options.emt_screen is not None and sum(
        len(guests.get(layers[key].target.name, [])) for row in plan["selected"] for key in row["completion_keys"]
    ) > 128:
        raise ValueError("emt_screen_exceeds_128_poses")
    items: list[JsonDict] = []
    for row in plan["selected"]:
        subject = subjects[row["sample_id"]]
        context = row.get("reaction_context", {})
        slab = slabs.get(subject.source_sha256)
        for key, token in row["completion_keys"].items():
            layer = layers[key]
            name = layer.target.name
            poses = guests.get(name, [])
            item = dict(
                sample_id=subject.sample_id, source_sha256=subject.source_sha256, reaction_context=context,
                layer=key, completion_key=token, layer_contract=layer.model_dump(exclude={"observations"}),
                planned_cost=panel.completion.layer_costs[key],
            )
            items.append(item)
            hold = holds.get(token)
            if hold and (balance is None or not slab or not poses):
                item.update(status=hold)
                continue
            if not slab:
                item.update(status="missing_substrate")
                continue
            if not poses:
                item.update(status="missing_adsorbate")
                continue
            variants = []
            for guest in sorted(poses, key=lambda g: g.content_sha256):
                variant = dict(adsorbate_sha256=guest.content_sha256)
                variants.append(variant)
                if (name != "Eads-" + "".join(guest.species)
                        or any(guest.pbc) or subject.element not in slab.species or not all(slab.pbc[:2])):
                    raise ValueError("completion_preview_species_mismatch")
                site = context.get("site")
                if (context.get("stoichiometric_basis") != "one adsorbate per cell"
                        or site not in ("atop", "ontop", "bridge", "hollow")):
                    variant.update(status="review_site_or_coverage")
                    continue
                # A completion key identifies one missing label, not a particular
                # starting pose. Alternative seeds must coexist in a screening manifest.
                seed_id = digest([token, guest.content_sha256, options.distance_angstrom])
                model = AdsorbateModelingRequest.model_validate(dict(
                    request_id=seed_id, slab=slab, adsorbate=guest, orientation_anchor_index=0,
                    site_kinds=["ontop" if site == "atop" else site],
                    distance_angstrom=options.distance_angstrom, max_configurations=1,
                ))
                # The builder's default full coverage would otherwise put a molecule
                # on *every* inequivalent site. Never choose between those implicitly.
                sites = enumerate_adsorption_sites(model).sites
                if len(sites) != 1:
                    variant.update(status="review_site_or_coverage", site_count=len(sites))
                    continue
                try:
                    candidates = enumerate_adsorbate_candidates(model)
                except AdsorbateCollisionError as exc:
                    variant.update(status="review_collision", reason=exc.kind)
                    continue
                if len(candidates) != 1 or len(candidates[0].structure.species) != len(slab.species) + len(guest.species):
                    variant.update(status="review_site_or_coverage")
                    continue
                candidate = candidates[0]
                elements = set(candidate.structure.species)
                # Element coverage in this environment only. The VASP geometry
                # preview remains usable even for species outside ASE EMT.
                variant["ase_emt_coverage"] = dict(
                    ase_version=ase_version, missing_parameters=sorted(elements - parameters.keys()),
                    nonstandard_elements=sorted(elements.intersection({"H", "C", "N", "O"})),
                    screening_executed=False,
                )
                fixed = sorted(i for group in candidate.structure.constraints for i in group)
                content, sha, mapping, frozen = _ordered_poscar(snapshot_to_ase(candidate.structure), fixed)
                args = _preview(mesh, content, sha)["preview_parameters"]
                stem = project / "selection-preview" / token / sha
                assert_no_reparse_path(project, stem)
                variant.update(
                    status="preview", candidate=candidate.model_dump(mode="json"),
                    modeling_request_id=seed_id, anchor_site=sites[0].model_dump(mode="json"),
                    anchor_species=guest.species[0], anchor_index_zero_based=0, distance_angstrom=model.distance_angstrom,
                    atom_mapping=mapping, fixed_indices_zero_based=frozen,
                    preview_call=dict(server="vasp", tool="vasp_input_bundle_compile", arguments=dict(args, workdir=str(stem))),
                )
            if options.emt_screen is None:
                item.update(variants[0])
            else:
                _screen_poses(item, variants, results, ase_version)
            if hold:
                # Keep geometry and any checked screening evidence, never a
                # repeat screening call or a static call for a held slot.
                item.pop("screening_call", None)
                item.pop("preview_call", None)
                item.update(status=hold, prior_review=item["status"])
    if results:
        raise ValueError("unmatched_emt_screening_manifest")
    if options.adsorption_return:
        try:
            feedback = _adsorption_return(project, options.adsorption_return, items, panel, previous)
            if feedback["request"] is not None:
                feedback["request"]["previous_panel"] = raw["previous_panel"]
        except (ValueError, OSError, KeyError) as exc:
            # An unrelated or unverified result cannot consume the slot. Retain
            # the original candidates for inspection, never dispatch a retry.
            feedback = dict(status="review_only", request=None, reason=str(exc)[:400])
        reconciliation["completion_return"] = feedback
        for item in items:
            if "preview_call" in item or "screening_call" in item:
                item.update(status="return_review", prior_review=item["status"])
            item.pop("preview_call", None)
            item.pop("screening_call", None)
    return dict(
        previous_receipt_sha256=previous["receipt_sha256"], completion=plan, items=items,
        declared_budget=panel.completion.budget.model_dump(), **reconciliation,
        static_preview_count=sum("preview_call" in item for item in items),
        static_preview_cost=sum(item["planned_cost"] for item in items if "preview_call" in item),
        scope="Static geometry previews only. Existing states, facets and layer contexts are declarations, "
              "not queue checks, validated labels or method settings. No charge, substitution or dispatch. "
              "Poses sharing a completion_key are alternatives, not extra slots or a stability ranking. "
              "Use vasp_modeling_adsorption_sites to review ambiguous sites; compare like coverage separately. "
              "Before vasp_modeling_structure_screen_preview check the chosen backend's element coverage. "
              "Missing ASE EMT parameters preclude EMT; nonstandard CHON parameters are for demonstrations only. "
              "Neither parameter coverage nor planned status is a score. A checked receipt establishes "
              "consistency, not authenticity. EMT total energies are not adsorption labels.",
    )


def _screen_poses(item: JsonDict, variants: list[JsonDict], results: dict[str, JsonDict], version: str) -> None:
    """One planned missing layer owns one slot; its alternative poses cannot consume other slots."""
    from chem_compute_vasp.modeling import CandidateManifestEntry, CandidateStructureManifest

    token = item["completion_key"]
    calls = {v["candidate"]["candidate_id"]: v.pop("preview_call") for v in variants if "preview_call" in v}
    for variant in variants:
        if variant["status"] == "preview":
            variant["status"] = "unscored"
    item.update(poses=variants, status="review_poses", receipt_checked=False)
    if len(calls) != len(variants):
        return
    if any(v["ase_emt_coverage"]["missing_parameters"] for v in variants):
        item.update(status="unsupported_emt")
        return
    source = "provider:sparse_completion:" + token
    entries = []
    for variant in variants:
        candidate = variant["candidate"]
        key = candidate["candidate_id"]
        snapshot = candidate["structure"]
        if not all(snapshot["pbc"]) or len(snapshot["species"]) > 256:
            item.update(status="review_emt_cell")
            return
        entries.append(CandidateManifestEntry(
            candidate_id=key, source_ref=source + "/candidate:" + key,
            structure_sha256=snapshot["content_sha256"], structure=snapshot,
        ))
    manifest = CandidateStructureManifest.issue(
        manifest_id=token, source_kind="structure_provider_record", source_ref=source, candidates=entries,
    )
    call = dict(server="vasp", tool="vasp_modeling_structure_screen_preview", arguments=dict(
        manifest=manifest.model_dump(mode="json"), mode="execute_local", backend="ase_emt",
        metric="potential_energy", unit="eV", top_k=1, tie_break="score_ascending_candidate_id",
        failure_policy="fail_all", receipt_ttl_seconds=3600,
    ))
    saved = results.pop(manifest.content_sha256, None)
    if saved is None:
        item.update(status="awaiting_emt", screening_call=call)
        return
    try:
        checked = checked_emt_scores(token, call, saved["data"], version)
    except ExpiredEmtReceipt:
        # Only the regenerated input geometries survive. Never use an expired
        # winner or schedule a refresh just because the prior score aged out.
        item.update(status="expired_emt", expired_file_sha256=saved["file_sha256"])
        return
    winner = checked["ranking"][0]["candidate_id"]
    for variant in variants:
        variant["ase_emt_coverage"]["screening_executed"] = True
        variant["status"] = "selected" if variant["candidate"]["candidate_id"] == winner else "alternative"
    item.update(
        status="preview", receipt_checked=True, selected_candidate_id=winner, preview_call=calls[winner],
        screening=dict(**checked, file_sha256=saved["file_sha256"], backend="ase_emt", version=version),
    )


def _adsorption_return(
    project: Path, source: SavedRegression, items: list[JsonDict], panel: SparseMultiobjective, previous: JsonDict,
) -> JsonDict:
    """Re-read the covered, bare and reference XML; do not trust a copied energy or completion key."""
    table = _read_project_json(project, source)
    spec = AdsorptionTable.model_validate(table)
    if spec.reference_mode != "frozen_slab":
        raise ValueError("selected_pose_requires_frozen_slab")
    selected = {r["selected_candidate_id"]: r for r in items if r.get("receipt_checked") and "preview_call" in r}
    subjects = {s.sample_id: s for s in panel.subjects}
    layers = {layer.key: layer for layer in panel.layers}
    expected = {}
    for sid, pair in spec.samples.items():
        key = pair.adsorbed.task_id
        item = selected.get(key)
        if not item or item["sample_id"] != sid:
            raise ValueError("static_return_requires_selected_candidate")
        pose, = (v for v in item["poses"] if v["status"] == "selected")
        mapping = pose["atom_mapping"]["source_to_output"]
        atoms = pose["candidate"]["structure"]["atom_identity"]
        indices = [mapping[i] + 1 for i, atom in enumerate(atoms) if atom["role"] == "adsorbate"]
        layer = layers[item["layer"]]
        context = item["reaction_context"]
        if (pair.clean.task_id != subjects[sid].task_id or pair.atoms_1based != indices
                or pair.facet != context["facet"] or pair.site_label != context["site"]
                or layer.target.name != "Eads-" + "".join(spec.species) or layer.target.unit != "eV/cell"
                or layer.target.source != "vasp.final_energy.v1"
                or layer.reference != "isolated:" + spec.isolated.source_sha256):
            raise ValueError("static_return_surface_or_reference_mismatch")
        expected[key] = item["preview_call"]["arguments"]["poscar_content"].encode()
    report = adsorption_table(project, table, selected_poscars=expected)
    links = []
    for row in report["rows"]:
        key = row["adsorbed_task"]
        item = selected[key]
        layer = layers[item["layer"]]
        subject = subjects[row["sample_id"]]
        args = item["preview_call"]["arguments"]
        if (row["material_id"] != subject.material_id or row["parent_id"] != subject.parent_id
                or row["rotation_group"] != subject.rotation_group or layer.settings_hash != row["settings_sha256"]
                or report["conditions"]["method"]["kpoints"] != ["Gamma", args["kpoints"], [0, 0, 0]]):
            raise ValueError("static_return_group_or_method_mismatch")
        layer.observations.append(SparseObservation.model_validate(dict(
            sample_id=subject.sample_id, reaction_context=item["reaction_context"], label=row["delta_e_ev"],
            observation_sha256=digest(row), label_evidence=dict(
                kind="dft", method=layer.target.source, unit=layer.target.unit,
                artifact_sha256=report["export"]["sha256"], observation_id=key,
            ),
        )))
        links.append(dict(candidate_id=key, completion_key=item["completion_key"],
                          poscar_sha256=args["expected_structure_sha256"], observation=row))
    delta = joined_completion_delta(panel.model_dump(exclude_none=True), previous)
    return dict(**delta, sources=links, table_request_sha256=source.expected_file_sha256,
                evidence_scope="File consistency and pose checked, not authenticated DFT execution. No charge or training.")
