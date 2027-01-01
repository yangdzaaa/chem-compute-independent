"""Prepare a reviewable sparse input from separate, pinned adsorption studies."""

from collections import Counter
from pathlib import Path
from typing import Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.candidate_eligibility import ExactIdentifier
from chem_compute_ml.matrix_regression import convert, digest
from chem_compute_ml.sparse_multiobjective import SparseCompletion, SparseMultiobjective
from pydantic import BaseModel, ConfigDict, Field

from servers.ml_reopen import SavedElectronic, _checked_bytes, _one_electronic, _parse


class AdsorptionPanel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation: Literal["adsorption_panel_v1"]
    studies: dict[ExactIdentifier, SavedElectronic] = Field(min_length=2, max_length=12)
    facets: dict[ExactIdentifier, ExactIdentifier] = Field(min_length=1, max_length=128)
    descriptors: list[ExactIdentifier] = Field(min_length=1)
    objectives: dict[ExactIdentifier, Literal["minimize", "maximize"]] = Field(min_length=1, max_length=8)
    evidence_kind: Literal["synthetic", "replay"]
    seed: int = Field(ge=0, le=4294967295)
    hydrogen_contact_max_angstrom: float | None = Field(
        default=None, gt=0, allow_inf_nan=False,
        description="For NOH (H on O) and NHO (H on N): require exactly that H contact by MIC. "
                    "Required to distinguish both in one panel; not a bond-order determination.",
    )
    completion: SparseCompletion | None = None


_H_CONTACT = {"NOH": "O", "NHO": "N"}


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
    if _H_CONTACT.keys() <= spec.studies.keys() and spec.hydrogen_contact_max_angstrom is None:
        raise ValueError("adsorption_panel_NOH_NHO_requires_hydrogen_contact_max_angstrom")
    common = None
    remaining = 64 * 1024 * 1024
    for key, source in sorted(spec.studies.items()):
        composition = Formula(key, strict=True).count()
        prior = compositions.setdefault(digest(composition), key)
        if (not composition or not composition.keys() <= set("CHON")
                or (prior != key and {prior, key} != _H_CONTACT.keys())):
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
        batch, _ = convert(request)
        study = request["adsorption_study"]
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
            if key in _H_CONTACT and spec.hydrogen_contact_max_angstrom is not None:
                entries[key]["hydrogen_contact"] = _hydrogen_contact(
                    key, obs, ads, request["dataset"]["sample_metadata"][sample], spec.hydrogen_contact_max_angstrom,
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
        if absent:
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
    return dict(
        evidence_kind=spec.evidence_kind, studies=studies, surfaces=surfaces, conditions=common,
        observations=records, missing=missing, sparse_request=panel,
        scope="Declared species and facets; hydrogen_contact when present checks distances only; "
              "compare reference hashes before interpreting differences. One row per substrate and species. "
              "Metal-grouped CV only; no independent test. "
              "Missing descriptors excluded. Review source tasks before calculation. No XML reread or training.",
    )
