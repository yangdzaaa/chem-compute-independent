"""Read-only static seeds for a pinned sparse adsorption completion plan."""

from pathlib import Path
from typing import Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.mlp_relaxation_seed import SeedPreview, _ordered_poscar, _preview
from chem_compute_ml.sparse_multiobjective import preview_completion
from pydantic import BaseModel, ConfigDict, Field

from servers.authorization import assert_no_reparse_path


class SparsePreview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    slabs: list[JsonDict] = Field(max_length=128)
    adsorbates: list[JsonDict] = Field(max_length=64)
    existing: dict[str, Literal["in_flight", "receipt"]]
    distance_angstrom: float = Field(gt=0)
    kpoints: list[int] = Field(min_length=3, max_length=3)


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
    if plan["cost_unit"] != "single_points":
        raise ValueError("completion_preview_requires_single_points")
    mesh = SeedPreview.model_validate(dict(
        task_family="static", periodic_boundary_flags=(True, True, False), kpoints=tuple(options.kpoints),
    ))
    mesh.check_axes()
    slabs = {s.content_sha256: s for s in map(LocalStructureSnapshot.model_validate, options.slabs)}
    guests = {g.structure_id: g for g in map(LocalStructureSnapshot.model_validate, options.adsorbates)}
    if len(guests) != len(options.adsorbates):
        raise ValueError("duplicate_adsorbate_id")
    keys = {token for row in plan["selected"] for token in row["completion_keys"].values()}
    if options.existing.keys() - keys:
        raise ValueError("unknown_completion_key")
    subjects = {s.sample_id: s for s in panel.subjects}
    layers = {layer.key: layer for layer in panel.layers}
    items: list[JsonDict] = []
    for row in plan["selected"]:
        subject = subjects[row["sample_id"]]
        context = row.get("reaction_context", {})
        slab = slabs.get(subject.source_sha256)
        for key, token in row["completion_keys"].items():
            layer = layers[key]
            name = layer.target.name
            guest = guests.get(name)
            item = dict(
                sample_id=subject.sample_id, source_sha256=subject.source_sha256, reaction_context=context,
                layer=key, completion_key=token, layer_contract=layer.model_dump(exclude={"observations"}),
            )
            items.append(item)
            if token in options.existing:
                item.update(status=options.existing[token])
                continue
            if not slab:
                item.update(status="missing_substrate")
                continue
            if not guest:
                item.update(status="missing_adsorbate")
                continue
            if (name != "Eads-" + "".join(guest.species)
                    or any(guest.pbc) or subject.element not in slab.species or not all(slab.pbc[:2])):
                raise ValueError("completion_preview_species_mismatch")
            site = context.get("site")
            if (context.get("stoichiometric_basis") != "one adsorbate per cell"
                    or site not in ("atop", "ontop", "bridge", "hollow")):
                item.update(status="review_site_or_coverage")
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
                item.update(status="review_site_or_coverage", site_count=len(sites))
                continue
            try:
                candidates = enumerate_adsorbate_candidates(model)
            except AdsorbateCollisionError as exc:
                item.update(status="review_collision", reason=exc.kind)
                continue
            if len(candidates) != 1 or len(candidates[0].structure.species) != len(slab.species) + len(guest.species):
                item.update(status="review_site_or_coverage")
                continue
            candidate = candidates[0]
            elements = set(candidate.structure.species)
            # Element coverage in this environment only. The VASP geometry
            # preview remains usable even for species outside ASE EMT.
            item["ase_emt_coverage"] = dict(
                ase_version=ase_version, missing_parameters=sorted(elements - parameters.keys()),
                nonstandard_elements=sorted(elements.intersection({"H", "C", "N", "O"})),
                screening_executed=False,
            )
            fixed = sorted(i for group in candidate.structure.constraints for i in group)
            content, sha, mapping, frozen = _ordered_poscar(snapshot_to_ase(candidate.structure), fixed)
            args = _preview(mesh, content, sha)["preview_parameters"]
            stem = project / "selection-preview" / token / sha
            assert_no_reparse_path(project, stem)
            item.update(
                status="preview", adsorbate_sha256=guest.content_sha256, candidate=candidate.model_dump(mode="json"),
                modeling_request_id=seed_id, anchor_site=sites[0].model_dump(mode="json"),
                anchor_species=guest.species[0], anchor_index_zero_based=0, distance_angstrom=model.distance_angstrom,
                atom_mapping=mapping, fixed_indices_zero_based=frozen,
                preview_call=dict(server="vasp", tool="vasp_input_bundle_compile", arguments=dict(args, workdir=str(stem))),
            )
    return dict(
        previous_receipt_sha256=previous["receipt_sha256"], completion=plan, items=items,
        scope="Static geometry previews only. Existing states, facets and layer contexts are declarations, "
              "not queue checks, validated labels or method settings. No charge, substitution or dispatch. "
              "Poses sharing a completion_key are alternatives, not extra slots or a stability ranking. "
              "Use vasp_modeling_adsorption_sites to review ambiguous sites; compare like coverage separately. "
              "Before vasp_modeling_structure_screen_preview check the chosen backend's element coverage. "
              "Missing ASE EMT parameters preclude EMT; nonstandard CHON parameters are for demonstrations only. "
              "Neither parameter coverage nor planned status is a score.",
    )
