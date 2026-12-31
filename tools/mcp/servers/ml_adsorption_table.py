"""Bind an ordinary descriptor CSV to explicitly referenced static adsorption energies."""

import csv
import io
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.candidate_eligibility import ExactIdentifier, is_identifier
from chem_compute_ml.grouped_csv import MAX_TABLE_BYTES, CsvReference, _parse
from chem_compute_ml.grouped_regression import Column, GroupedRegression, Sample
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.split_calibration import components
from pydantic import BaseModel, ConfigDict, Field

from servers.ml_data import _check_dataset_paths
from servers.ml_reopen import read_table


class StaticEnergy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    task_id: ExactIdentifier
    path: str
    source_sha256: str = Field(pattern="^[0-9a-f]{64}$")


class AdsorptionPair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    adsorbed: StaticEnergy
    clean: StaticEnergy
    atoms_1based: list[Annotated[int, Field(ge=1)]] = Field(min_length=1, max_length=128)
    facet: ExactIdentifier
    site_label: ExactIdentifier
    coverage_ml: float = Field(gt=0)


class AdsorptionTable(CsvReference):
    operation: Literal["adsorption_table_v1"]
    reference_mode: Literal["frozen_slab"]
    isolated: StaticEnergy
    species: list[ExactIdentifier] = Field(min_length=1, max_length=128)
    samples: dict[ExactIdentifier, AdsorptionPair] = Field(min_length=1, max_length=64)
    features: list[Column] = Field(min_length=1, max_length=64)
    seed: int = Field(default=0, ge=0, le=4294967295)
    folds: int = Field(default=2, ge=2, le=10)


def _static(path: Path) -> JsonDict:
    from chem_compute_vasp.electronic_adsorption import energy_fields
    from chem_compute_vasp.electronic_bands import read_band_run
    from chem_compute_vasp.electronic_compatibility import method_evidence

    read: Callable[..., Any] = read_band_run
    energy: Callable[..., JsonDict] = energy_fields
    method: Callable[..., JsonDict] = method_evidence
    run = read(path, parse_eigen=False, fermi_only=True)
    if run.parameters.get("NSW") != 0 or len(run.ionic_steps) != 1:
        raise ValueError("single_static_step_required")
    if any(float(tags.get("PSTRESS", 0)) != 0 for tags in (run.parameters, run.incar)):
        raise ValueError("external_pressure_not_supported")
    # No spectral features here. Mark DOS as absent explicitly; retain all
    # non-spectral method and convergence checks from electronic_adsorption.
    run.tdos = None
    evidence = method(run)
    evidence["method_issues"] = [i for i in evidence["method_issues"] if i != "dos_fermi_missing"]
    return dict(
        **energy(run), **evidence, symbols=run.atomic_symbols, fractional=run.final_structure.frac_coords.tolist(),
        lattice_angstrom=run.final_structure.lattice.matrix.tolist(), electronic_converged=bool(run.converged_electronic),
        ionic_converged=bool(run.converged_ionic),
    )


def _write_table(rows: list[JsonDict], train: list[JsonDict], features: list[Column]) -> JsonDict:
    header = list(rows[0])
    names = [c.name for c in features] + [c.name + "_unit" for c in features]
    if len({k.casefold() for k in header + names}) != len(header) + len(names):
        raise ValueError("adsorption_table_column_collision")
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    if any(not k.isprintable() or k.startswith(("=", "@", "-", "+")) for k in names):
        raise ValueError("unsafe_adsorption_table_column")
    writer.writerow(header + names)
    for row, sample in zip(rows, train, strict=True):
        writer.writerow([
            *(("sha256:" if k.endswith("_sha256") else "id:") + v
              if isinstance(v, str) and not k.endswith("_unit") else v for k, v in row.items()),
            *sample["values"], *("unit:" + c.unit for c in features),
        ])
    content = data.getvalue()
    if len(content.encode()) > MAX_TABLE_BYTES:
        raise ValueError("adsorption_table_too_large")
    return dict(format="csv", media_type="text/csv", content=content, sha256=sha256(content.encode()).hexdigest())


def adsorption_table(project: Path, raw: JsonDict) -> JsonDict:
    import numpy as np
    from chem_compute_vasp.electronic_adsorption import (
        cross_group_geometry_conflicts,
        difference,
        same_periodic_geometry,
        structure_context,
    )
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file

    conflicts: Callable[..., list[str]] = cross_group_geometry_conflicts
    delta: Callable[..., float] = difference
    matches: Callable[..., bool] = same_periodic_geometry
    fingerprint: Callable[..., str | None] = structure_context
    spec = AdsorptionTable.model_validate(raw)
    if any(f.name.casefold() in ("target", "label", "delta_e_ev") for f in spec.features):
        raise ValueError("adsorption_target_as_descriptor")
    entries, audit = _parse(spec.features, spec, read_table(project, spec), [])
    if len(entries) != len(spec.samples) or {e["sample_id"] for e in entries} != spec.samples.keys():
        raise ValueError("adsorption_csv_sample_mismatch")
    seen: dict[str, tuple[str, str]] = {}
    cache: dict[StaticEnergy, JsonDict] = {}
    stamps: list[Any] = []

    def read(ref: StaticEnergy, role: str) -> JsonDict:
        if seen.setdefault(ref.task_id, (role, ref.source_sha256)) != (role, ref.source_sha256):
            raise ValueError("conflicting_task:" + ref.task_id)
        if ref not in cache:
            path = project / ref.path
            _check_dataset_paths(project, {str(path)})
            if path.suffix.lower() != ".xml":
                raise ValueError("static_xml_required")
            pin = verified_file(project, ref.model_dump(), 128_000_000)
            stamps.append(pin)
            if sum(stamp[1][2] for stamp in stamps) > 512_000_000:
                raise ValueError("static_xml_collection_too_large")
            try:
                cache[ref] = _static(pin[0])
            except ImportError:
                raise
            except Exception as exc:
                raise ValueError(f"static_xml_unusable:{role}:{ref.task_id}") from exc
        return cache[ref]

    gas = read(spec.isolated, "isolated")
    common: JsonDict = {}
    titles: dict[str, str] = {}
    observed: list[JsonDict] = []
    train: list[JsonDict] = []
    sources: set[str] = set()
    owners: dict[str, tuple[str, str]] = {}
    for index, entry in enumerate(entries, 2):
        key = entry["sample_id"]
        pair = spec.samples[key]
        ref = pair.adsorbed
        if (entry.get("task_id") != ref.task_id or entry.get("source_sha256", ref.source_sha256).lower() != ref.source_sha256
                or not all(is_identifier(entry.get(k)) for k in ("material_id", "parent_id"))
                or ("rotation_group" in entry and not is_identifier(entry["rotation_group"]))):
            raise ValueError("adsorption_descriptor_identity_mismatch:" + key)
        if ref.source_sha256 in sources or len({ref.source_sha256, pair.clean.source_sha256, spec.isolated.source_sha256}) != 3:
            raise ValueError("duplicate_adsorption_source:" + key)
        sources.add(ref.source_sha256)
        ads = read(ref, "adsorbed")
        clean = read(pair.clean, "clean")
        try:
            value = delta(ads, clean, gas, {"species": spec.species})
        except ValueError as exc:
            raise ValueError(f"{key}:{exc}") from exc
        indices = {i - 1 for i in pair.atoms_1based}
        if (len(indices) != len(spec.species) or max(indices) >= len(ads["symbols"])
                or [ads["symbols"][i-1] for i in pair.atoms_1based] != spec.species):
            raise ValueError("adsorbate_atom_mismatch:" + key)
        remaining = {k: [v for i, v in enumerate(ads[k]) if i not in indices] for k in ("symbols", "fractional")}
        if not matches(dict(remaining, lattice_angstrom=ads["lattice_angstrom"]), clean):
            raise ValueError("not_a_frozen_slab_pair:" + key)
        condition = dict(
            facet=pair.facet, site_label=pair.site_label, coverage_ml=pair.coverage_ml,
            method=ads["method"], corrections=ads["corrections"], species=spec.species,
        )
        if not common:
            common = dict(condition, lattice_angstrom=ads["lattice_angstrom"])
        if (any(common[k] != v for k, v in condition.items()) or not np.allclose(
            common["lattice_angstrom"], ads["lattice_angstrom"], atol=1e-5, rtol=0,
        )):
            raise ValueError("mixed_adsorption_conditions:" + key)
        for element, title in ads["potential_titles"].items():
            if titles.setdefault(element, title) != title:
                raise ValueError("mixed_adsorption_potential:" + key)
        parent = entry["material_id"], entry["parent_id"]
        if owners.setdefault(pair.clean.source_sha256, parent) != parent:
            raise ValueError("clean_source_group_conflict:" + key)
        observed.append(dict(
            sample_id=key, structure_fingerprint=fingerprint(ads), csv_record_number=index, material_id=parent[0], parent_id=parent[1],
            facet=pair.facet, site_label=pair.site_label, coverage_ml=pair.coverage_ml,
            species=" ".join(spec.species), atoms_1based=" ".join(map(str, pair.atoms_1based)),
            adsorbed_task=ref.task_id, clean_task=pair.clean.task_id, isolated_task=spec.isolated.task_id,
            adsorbed_sha256=ref.source_sha256, clean_sha256=pair.clean.source_sha256,
            isolated_sha256=spec.isolated.source_sha256, adsorbed_ev=ads["total_ev"], clean_ev=clean["total_ev"],
            isolated_ev=gas["total_ev"], delta_e_ev=value, delta_e_ev_unit="eV/cell",
        ))
        train.append(dict(entry, label=value, source_sha256=ref.source_sha256, structure_sha256=fingerprint(ads)))
    unchanged(stamps)
    for role in ("adsorbed", "clean"):
        structures = {k: cache[getattr(sample, role)] for k, sample in spec.samples.items()}
        evidence = [dict(row, source_sha256=row[role + "_sha256"]) for row in observed]
        if issues := conflicts(evidence, ["material_id", "parent_id"], structures):
            raise ValueError("cross_group_geometry:" + role + ":" + issues[0].split(":")[0])
    common.update(
        reference_mode=spec.reference_mode, isolated_sha256=spec.isolated.source_sha256, isolated_method=gas["method"],
        isolated_cell_angstrom=gas["lattice_angstrom"], potential_titles=titles,
    )
    settings = digest(common)
    for obs in observed:
        obs.update(settings_sha256=settings, descriptors_sha256=spec.expected_file_sha256)
    export = _write_table(observed, train, spec.features)
    target = dict(name="delta_e_ev", unit="eV/cell", source="vasp.final_energy.v1")
    for sample in train:
        sample.update(
            reference="isolated:" + spec.isolated.source_sha256, settings_hash=settings,
            label_evidence=dict(kind="dft", method=target["source"], unit=target["unit"],
                                artifact_sha256=export["sha256"], observation_id=sample["sample_id"]),
        )
    groups = components([Sample.model_validate(row) for row in train])
    request = None
    reason = None
    if len(set(groups)) < spec.folds:
        reason = "insufficient_independent_material_parent_groups"
    else:
        request = dict(operation="grouped_regression_v1", rows=train, target=target,
                       features=[c.model_dump() for c in spec.features], seed=spec.seed, folds=spec.folds)
        GroupedRegression.model_validate(request)
    return dict(
        rows=observed, export=export, descriptor_table=audit, dos_required=False, conditions=common, independent_groups=len(set(groups)),
        regression_request=request, unavailable_reason=reason,
        convention="Vasprun.final_energy: adsorbed - frozen clean slab - one isolated reference (eV/cell)",
        scope="Static electronic energy only. No DOS required. Facet, site, coverage and descriptors declared. "
              "Not a free energy, binding per atom, activity, model validation or selection.",
    )
