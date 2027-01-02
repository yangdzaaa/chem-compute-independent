"""Prepare a reviewable sparse input from separate, pinned adsorption studies."""

from collections import Counter
from decimal import Decimal
from math import isclose, isfinite
from pathlib import Path
from typing import Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.candidate_eligibility import ExactIdentifier
from chem_compute_ml.grouped_regression import GroupedRegression
from chem_compute_ml.matrix_regression import convert, digest
from chem_compute_ml.sparse_multiobjective import (
    SparseCompletion,
    SparseMultiobjective,
    joined_completion_delta,
)
from pydantic import BaseModel, ConfigDict, Field

from servers.ml_reopen import (
    CONTRAST_H_CONTACT,
    SavedElectronic,
    SavedRegression,
    _checked_bytes,
    _one_electronic,
    _parse,
    previous_sparse_panel,
)


class CoveredCellContrast(BaseModel):
    """Signed difference of measured adsorbed-cell totals, not a contrast of model outputs."""

    model_config = ConfigDict(extra="forbid", strict=True)
    left: ExactIdentifier
    right: ExactIdentifier
    degeneracy_ev: float | None = Field(
        default=None, ge=0, allow_inf_nan=False,
        description="Mark |delta| <= this eV/cell tolerance unresolved without censoring training labels.",
    )


class AdsorptionPanel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation: Literal["adsorption_panel_v1"]
    studies: dict[ExactIdentifier, SavedElectronic] = Field(min_length=2, max_length=12)
    facets: dict[ExactIdentifier, ExactIdentifier] = Field(min_length=1, max_length=128)
    descriptors: list[ExactIdentifier]
    objectives: dict[ExactIdentifier, Literal["minimize", "maximize"]] = Field(min_length=1, max_length=8)
    evidence_kind: Literal["synthetic", "replay"]
    seed: int = Field(ge=0, le=4294967295)
    hydrogen_contact_max_angstrom: float | None = Field(
        default=None, gt=0, allow_inf_nan=False,
        description="For NOH (H on O) and NHO (H on N): require exactly that H contact by MIC. "
                    "Required to distinguish both in one panel; not a bond-order determination.",
    )
    covered_cell_contrast: CoveredCellContrast | None = None
    completion: SparseCompletion | None = None
    previous_panel: SavedRegression | None = None


_H_CONTACT = CONTRAST_H_CONTACT


def _hydrogen_contact(key: str, obs: JsonDict, ads: JsonDict, metadata: JsonDict, cutoff: float) -> JsonDict:
    """Use the declared adsorbate indices, not symbol order, task names or the gas reference."""
    from ase import Atoms

    error = f"adsorption_panel_hydrogen_contact_mismatch:{key}:{obs['sample_id']}"
    indices = obs["atoms"]
    if (indices != metadata["atoms"] or len(indices) != 3
            or any(type(i) is not int or not 1 <= i <= len(ads["symbols"]) for i in indices)):
        raise ValueError(error)
    atoms = {ads["symbols"][i - 1]: i for i in indices}
    if atoms.keys() != {"N", "O", "H"}:
        raise ValueError(error)
    geometry = Atoms("NOH", scaled_positions=[ads["fractional"][atoms[k] - 1] for k in "NOH"],
                     cell=ads["lattice_angstrom"], pbc=True)
    distances = {k: float(geometry.get_distance(2, i, mic=True)) for i, k in enumerate("NO")}
    if not all(d > 0 for d in distances.values()) or {k for k, d in distances.items() if d <= cutoff} != {_H_CONTACT[key]}:
        raise ValueError(error)
    return dict(atoms_1based=atoms, mic_angstrom=distances, max_angstrom=cutoff, contact=_H_CONTACT[key])


def _covered_cells(
    pair: CoveredCellContrast, records: JsonDict, studies: JsonDict, sources: dict[tuple[str, str], JsonDict],
) -> JsonDict:
    """The clean slab and method were checked on joining. Gas energies do not enter this subtraction."""
    import numpy as np
    from chem_compute_vasp.electronic_adsorption import same_periodic_geometry

    left, right = pair.left, pair.right
    references = {k: studies[k]["reference"] for k in (left, right)}
    rows, excluded = {}, {}
    for sid, entries in sorted(records.items()):
        missing = [k for k in (left, right) if k not in entries]
        if missing:
            excluded[sid] = ["missing:" + k for k in missing]
            continue
        a, b = (sources[k, sid] for k in (left, right))
        issues = []
        if Counter(a["symbols"]) != Counter(b["symbols"]):
            issues.append("covered_composition_mismatch")
        if not np.allclose(a["lattice_angstrom"], b["lattice_angstrom"], atol=1e-5, rtol=0):
            issues.append("cell_mismatch")
        if not isclose(a["electrons"], b["electrons"], abs_tol=1e-6, rel_tol=0):
            issues.append("electron_count_mismatch")
        if a["source_sha256"] == b["source_sha256"] or same_periodic_geometry(a, b):
            issues.append("same_source_or_periodic_geometry")
        if issues:
            excluded[sid] = issues
            continue
        delta = Decimal(str(a["total_ev"])) - Decimal(str(b["total_ev"]))
        unresolved = abs(delta) <= Decimal(str(pair.degeneracy_ev or 0))
        rows[sid] = dict(delta_ev=float(delta), lower=None if unresolved else left if delta < 0 else right,
                         total_ev={left: a["total_ev"], right: b["total_ev"]})
    return dict(
        **pair.model_dump(), operation="left_minus_right", unit="eV/cell", rows=rows, excluded=excluded,
        references=references, shared_isolated_reference=references[left] == references[right],
        scope="Vasprun.final_energy of the two covered cells only. Both studies require verified isolated "
              "references; different references preclude direct adsorption-label subtraction. No predictions, "
              "free energies, significance test, bond assignment or confirmation of relaxed minima.",
    )


def _covered_pair_pin(entries: JsonDict, totals: JsonDict, clean: str, left: str, right: str) -> str:
    """The same ordered covered calculations remain one target across gas-reference exports."""
    return digest(["covered_cell_delta_v1", clean, [
        (entries[k]["source_sha256"].lower(), totals[k]) for k in (left, right)
    ]])


def _contrast_regression(result: JsonDict) -> None:
    """Keep the raw observed contrast separate from both original adsorption layers."""
    comparison = result["covered_cell_contrast"]
    panel = result["sparse_request"]
    left, right = comparison["left"], comparison["right"]
    paired = comparison["rows"]
    rows = []
    kind = result["evidence_kind"]
    settings = digest([left, right, result["conditions"], kind])
    subjects = {s["sample_id"]: s for s in panel["subjects"]} if panel else {}
    for sid, data in paired.items():
        if sid not in subjects:
            continue
        subject = subjects[sid]
        evidence = _covered_pair_pin(result["observations"][sid], data["total_ev"],
                                     result["surfaces"][sid]["clean_sha256"], left, right)
        rows.append(dict(
            **{key: subject[key] for key in ("sample_id", "material_id", "element", "parent_id",
                                             "rotation_group", "task_id", "source_sha256", "values")},
            label=data["delta_ev"], reference=f"{kind}:covered_cell:{left}-{right}", settings_hash=settings,
            label_evidence=dict(kind="dft", method="vasp.final_energy.v1", unit="eV/cell",
                                artifact_sha256=evidence, observation_id=sid),
        ))
    request = None
    metals = sorted({row["element"] for row in rows})
    if len(metals) >= 3:
        request = dict(
            operation="grouped_regression_v1", features=panel["features"], rows=rows, seed=panel["seed"],
            target=dict(name=f"covered_cell_delta:{left}-{right}", source="vasp.final_energy.v1", unit="eV/cell"),
            leave_out_by="material_id", compare_baselines=True, compare_training_mean=True,
        )
        GroupedRegression.model_validate(request)
    comparison.update(
        regression_request=request, training_metals=metals, missing_descriptors=sorted(paired.keys() - subjects.keys()),
        unresolved=[sid for sid, data in paired.items() if data["lower"] is None],
        distinct_training_labels=len({row["label"] for row in rows}),
        regression_scope="Leave one material_id (= metal, including all facets) out. Requires three metals "
                         "with descriptors and paired totals. Unresolved signs retain numeric labels. "
                         "Retrospective cross-validation only, not a prospective blind test. "
                         "Label artifact pins bind ordered covered sources, totals and clean surface; "
                         "changing isolated references does not add independent targets.",
    )


def adsorption_panel(project: Path, raw: JsonDict) -> JsonDict:
    """Never use the metal alone, a filename, row order or equal energies as join keys."""
    from ase.formula import Formula

    spec = AdsorptionPanel.model_validate(raw)
    features = set(spec.descriptors)
    if (len(features) != len(spec.descriptors) or features & spec.objectives.keys()
            or features | spec.objectives.keys() != spec.studies.keys()):
        raise ValueError("adsorption_panel_requires_disjoint_descriptors_and_objectives")
    if spec.completion and spec.completion.layer_costs.keys() != spec.objectives.keys():
        raise ValueError("sparse_completion_requires_cost_per_objective")
    surfaces: JsonDict = {}
    records: dict[str, JsonDict] = {}
    studies: JsonDict = {}
    clean_owners: dict[str, str] = {}
    clean_values: dict[str, float] = {}
    titles: dict[str, str] = {}
    compositions: dict[str, str] = {}
    contrast = spec.covered_cell_contrast
    compared = {contrast.left, contrast.right} if contrast else set()
    covered: dict[tuple[str, str], JsonDict] = {}
    if not features and (not contrast or spec.completion or compared != spec.objectives.keys()):
        raise ValueError("empty_descriptors_only_for_covered_cell_contrast_without_completion")
    if contrast and (len(compared) != 2 or not compared <= spec.objectives.keys()):
        raise ValueError("covered_cell_contrast_requires_two_distinct_objectives")
    formulas = {key: key.partition(":")[0] if key in compared else key for key in spec.studies}
    counts = {key: Formula(formula, strict=True).count() for key, formula in formulas.items()}
    if contrast and counts[contrast.left] != counts[contrast.right]:
        raise ValueError("covered_cell_contrast_requires_same_stoichiometry")
    if _H_CONTACT.keys() <= set(formulas.values()) and spec.hydrogen_contact_max_angstrom is None:
        raise ValueError("adsorption_panel_NOH_NHO_requires_hydrogen_contact_max_angstrom")
    common = None
    remaining = 64 * 1024 * 1024
    for key, source in sorted(spec.studies.items()):
        composition = counts[key]
        prior = compositions.setdefault(digest(composition), key)
        if (not composition or not composition.keys() <= set("CHON")
                or (prior != key and {prior, key} not in (_H_CONTACT.keys(), compared))):
            raise ValueError("adsorption_panel_requires_distinct_CHON_formulas")
        content, kind = _checked_bytes(project, source)
        remaining -= len(content)
        if remaining < 0:
            raise ValueError("saved_electronic_batches_exceed_64_mib")
        data = _parse(content, kind)
        request, audit = _one_electronic(data, source, dict(operation="matrix_regression_v1", seed=spec.seed),
                                         "matrix_regression_v1")
        if not audit["labels_from_study"]:
            raise ValueError("adsorption_panel_requires_study:" + key)
        # Reuse the same CSV, matrix, reference, task and energy checks as a single study.
        study = request["adsorption_study"]
        if key in compared:
            for obs in study["observations"]:
                if not (obs.get("isolated") or {}).get("source_sha256"):
                    raise ValueError(
                        f"covered_cell_study_requires_isolated_reference:{key}:{obs['sample_id']}:{obs['substrate_id']}"
                    )
        try:
            batch, _ = convert(request)
        except ValueError as exc:
            # Sample IDs repeat across species. Keep the study key with a failed row.
            raise ValueError(f"{exc}:study={key}") from exc
        labels = {r["sample_id"]: r for r in batch["rows"]}
        original = data.get("result", data)["sources"]
        sources = {r["id"]: r for r in original}
        if len(original) != len(sources) or sources.keys() != labels.keys():
            raise ValueError("adsorption_panel_source_set_mismatch:" + key)
        methods = {r["id"]: r["method"] for r in request["feature_matrix"]["provenance"]}
        corrections = study["associations"][0]["stratum"]["corrections"]
        for obs in study["observations"]:
            sid, sample = obs["substrate_id"], obs["sample_id"]
            label, ads = labels[sample], sources[sample]
            metal = label.get("element")
            if (not metal or Counter(obs["species"]) != composition
                    or ads["source_sha256"] != obs["source_sha256"] or ads["task_id"] != obs["task_id"]
                    or ads["total_ev"] != obs["terms_ev"][0] or metal not in ads["symbols"]):
                raise ValueError(f"adsorption_panel_species_or_source_mismatch:{key}:{sample}")
            condition = dict(site=obs["site_label"], coverage_ml=obs["coverage_ml"],
                             method=ads["method"], corrections=ads["corrections"])
            if common is None:
                common = condition
            if (condition != common or ads["method"] != methods[sample] or ads["corrections"] != corrections
                    or any(titles.setdefault(el, title) != title for el, title in ads["potential_titles"].items())):
                raise ValueError(f"adsorption_panel_condition_mismatch:{key}:{sid}")
            clean = obs["clean"]["source_sha256"].lower()
            surface = dict(element=metal, facet=spec.facets.get(sid), parent_id=obs["parent_id"],
                           material_id=obs["material_id"],
                           clean_sha256=clean, clean_structure=obs["clean_structure_fingerprint"])
            if (sid not in spec.facets or surfaces.setdefault(sid, surface) != surface
                    or clean_owners.setdefault(clean, sid) != sid
                    or clean_values.setdefault(clean, obs["terms_ev"][1]) != obs["terms_ev"][1]):
                raise ValueError(f"adsorption_panel_surface_mismatch:{key}:{sid}")
            entries = records.setdefault(sid, {})
            if key in entries:
                raise ValueError(f"adsorption_panel_ambiguous_surface:{key}:{sid}")
            entries[key] = dict(sample_id=sample, task_id=obs["task_id"], source_sha256=obs["source_sha256"],
                                label=label["label"])
            if key in compared:
                from chem_compute_vasp.electronic_adsorption import structure_context

                if (not obs.get("structure_fingerprint") or structure_context(ads) != obs["structure_fingerprint"]
                        or not isfinite(ads["total_ev"]) or not isfinite(ads["electrons"])
                        or not ads["electronic_converged"] or not ads["ionic_converged"] or ads["method_issues"]
                        or not set(ads["symbols"]) <= ads["potential_titles"].keys()):
                    raise ValueError(f"covered_cell_source_mismatch:{key}:{sid}")
                covered[key, sid] = ads
            if formulas[key] in _H_CONTACT and spec.hydrogen_contact_max_angstrom is not None:
                entries[key]["hydrogen_contact"] = _hydrogen_contact(
                    formulas[key], obs, ads, request["dataset"]["sample_metadata"][sample], spec.hydrogen_contact_max_angstrom,
                )
            studies[key] = dict(**audit, reference=label["reference"], settings_hash=label["settings_hash"])
    if spec.facets.keys() != surfaces.keys() or not common:
        raise ValueError("adsorption_panel_surface_set_mismatch")

    missing, subjects = [], []
    layers: JsonDict = {k: [] for k in spec.objectives}
    for sid, entries in sorted(records.items()):
        surface = surfaces[sid]
        context = dict(facet=spec.facets[sid], site=common["site"],
                       conditions=digest([common, surface["clean_sha256"]]),
                       stoichiometric_basis="one adsorbate per cell")
        absent = sorted(features - entries.keys())
        targets = sorted(spec.objectives.keys() - entries.keys())
        if absent or targets:
            missing.append(dict(sample_id=sid, element=surface["element"], reaction_context=context,
                                missing_descriptors=absent, missing_layers=targets))
        if absent or not features:
            continue
        # Bind descriptor tasks, not target availability, into the stable subject pin.
        pin = digest([entries[k] for k in spec.descriptors])
        subjects.append(dict(sample_id=sid, element=surface["element"], material_id=surface["element"],
                             parent_id=surface["parent_id"], rotation_group=sid, task_id="joined:" + pin,
                             source_sha256=pin, reaction_context=context, split="train",
                             values=[entries[k]["label"] for k in spec.descriptors]))
        for k in spec.objectives.keys() & entries.keys():
            row = entries[k]
            layers[k].append(dict(
                sample_id=sid, label=row["label"], reaction_context=context,
                **({"observation_sha256": digest([k, row, surface])} if spec.completion else {}),
                label_evidence=dict(kind="dft", method="vasp.final_energy.v1", unit="eV/cell",
                                    artifact_sha256=studies[k]["study_sha256"], observation_id=row["sample_id"]),
            ))
    panel = None
    if subjects:
        panel = dict(
            operation="sparse_multiobjective_v1", subjects=subjects, seed=spec.seed,
            features=[dict(name="Eads-" + k, unit="eV/cell", source="vasp.final_energy.v1",
                           descriptor_recipe_sha256=studies[k]["settings_hash"]) for k in spec.descriptors],
            layers=[dict(key=k, target=dict(name="Eads-" + k, unit="eV/cell", source="vasp.final_energy.v1"),
                         fidelity=spec.evidence_kind, reference=studies[k]["reference"],
                         settings_hash=studies[k]["settings_hash"], observations=layers[k]) for k in sorted(layers)],
            objectives=spec.objectives,
        )
        if spec.completion:
            panel["completion"] = spec.completion.model_dump()
        SparseMultiobjective.model_validate(panel)
    result = dict(
        evidence_kind=spec.evidence_kind, studies=studies, surfaces=surfaces, conditions=common,
        observations=records, missing=missing, sparse_request=panel,
        scope="Declared species, variants and facets; hydrogen_contact when present checks distances only; "
              "compare reference hashes before interpreting differences. One row per substrate and species. "
              "Metal-grouped CV only; no independent test. "
              "Missing descriptors excluded. Review source tasks before calculation. No XML reread or training.",
    )
    if contrast:
        result["covered_cell_contrast"] = _covered_cells(contrast, records, studies, covered)
        if features:
            _contrast_regression(result)
    if spec.previous_panel:
        if not panel:
            raise ValueError("joined_completion_requires_panel")
        locator = spec.previous_panel.model_dump()
        delta = joined_completion_delta(panel, previous_sparse_panel(project, locator))
        request = delta.pop("request")
        result["sparse_request"] = dict(request, previous_panel=locator) if request else None
        result["completion_return"] = delta
        if not request and contrast:
            result["covered_cell_contrast"]["regression_request"] = None
    return result
