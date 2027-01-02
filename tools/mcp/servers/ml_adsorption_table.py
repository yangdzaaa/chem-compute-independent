"""Bind an ordinary descriptor CSV to explicitly referenced static adsorption energies."""

import csv
import io
import math
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.candidate_eligibility import ExactIdentifier, is_identifier
from chem_compute_ml.grouped_csv import MAX_TABLE_BYTES, CsvReference, _parse
from chem_compute_ml.grouped_regression import (
    Column,
    GroupedRegression,
    Sample,
    element_holdout_support,
)
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.split_calibration import components
from pydantic import BaseModel, ConfigDict, Field

from servers.ml_data import _check_dataset_paths
from servers.ml_reopen import SavedRegression, _read_project_json, read_table


class StaticEnergy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    task_id: ExactIdentifier
    path: str
    source_sha256: str = Field(pattern="^[0-9a-f]{64}$")


class RelaxationPair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    adsorbed: StaticEnergy
    clean: StaticEnergy
    clean_indices_in_slab_order_1based: list[Annotated[int, Field(ge=1)]] = Field(min_length=1)


class AdsorptionPair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    adsorbed: StaticEnergy
    clean: StaticEnergy
    atoms_1based: list[Annotated[int, Field(ge=1)]] = Field(min_length=1, max_length=128)
    facet: ExactIdentifier
    site_label: ExactIdentifier
    coverage_ml: float = Field(gt=0)
    relaxations: RelaxationPair | None = None


class ReferenceAmount(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    numerator: int = Field(ge=1, le=128)
    denominator: int = Field(ge=1, le=128)


class AdsorptionTable(CsvReference):
    operation: Literal["adsorption_table_v1"]
    reference_mode: Literal["frozen_slab", "paired_relaxations"]
    cell_comparison: Literal["fixed_cell", "per_material"] = "fixed_cell"
    in_plane_axes_1based: list[Annotated[int, Field(ge=1, le=3)]] | None = Field(default=None, min_length=2, max_length=2)
    unstrained_clean: dict[ExactIdentifier, StaticEnergy] | None = None
    isolated: StaticEnergy
    isolated_coefficient: ReferenceAmount = ReferenceAmount(numerator=1, denominator=1)
    species: list[ExactIdentifier] = Field(min_length=1, max_length=128)
    samples: dict[ExactIdentifier, AdsorptionPair] = Field(min_length=1, max_length=64)
    features: list[Column] = Field(min_length=1, max_length=64)
    seed: int = Field(default=0, ge=0, le=4294967295)
    folds: int = Field(default=2, ge=2, le=10)


class _RunIssue(ValueError):
    """Safe diagnostics from the adapter, not raw path or parser messages."""


def _same_step(a: Any, b: Any) -> None:
    """Strict row identity within one task; not a test for slab deformation."""
    import numpy as np
    from chem_compute_vasp.endpoint_identity import image_distances

    if (a is None or b is None or a.species != b.species
            or not np.allclose(a.lattice.matrix, b.lattice.matrix, atol=1e-5, rtol=0)
            or not np.all(image_distances(a.cart_coords - b.cart_coords, a.lattice.matrix) <= 2e-5)):
        raise _RunIssue("energy_step_geometry_mismatch")


def _relaxation(run: Any) -> JsonDict:
    import numpy as np
    from chem_compute_vasp.force_metrics import max_mobile_force

    initial = run.initial_structure
    cell = initial.lattice.matrix
    mask = np.asarray(initial.site_properties.get("selective_dynamics", [[True]*3]*len(initial)))
    limit = -float(run.parameters.get("EDIFFG", 0))
    if (run.parameters.get("IBRION") not in (1, 2) or run.parameters.get("ISIF") not in (0, 1, 2)
            or not math.isfinite(limit) or limit <= 0 or len(run.ionic_steps) >= run.parameters["NSW"]
            or not run.converged_ionic or not run.converged_electronic):
        raise _RunIssue("fixed_cell_force_relaxation_required")
    if mask.shape != (len(initial), 3) or mask.dtype.kind != "b" or not np.any(mask):
        raise _RunIssue("invalid_relaxation_constraints")
    for step in run.ionic_steps:
        structure = step["structure"]
        if not np.allclose(structure.lattice.matrix, cell, atol=1e-5, rtol=0):
            raise _RunIssue("relaxation_cell_changed")
        shift = structure.frac_coords - initial.frac_coords
        if not np.all(np.abs((shift - np.rint(shift))[~mask]) <= 1.e-6):
            raise _RunIssue("constrained_coordinate_changed")
    forces = np.asarray(run.ionic_steps[-1].get("forces"), dtype=float)
    if forces.shape != mask.shape or not np.isfinite(forces).all():
        raise _RunIssue("relaxation_forces_missing")
    peak = max_mobile_force(forces, mask, cell)
    if not math.isfinite(peak) or peak > limit:
        raise _RunIssue("relaxation_force_exceeds_ediffg")
    return dict(start=initial.frac_coords, mask=mask, peak=peak, limit=limit)


def _read_evidence(path: Path, *, relaxation: bool, expected_poscar: bytes | None = None) -> JsonDict:
    from chem_compute_vasp.electronic_adsorption import energy_fields
    from chem_compute_vasp.electronic_bands import read_band_run
    from chem_compute_vasp.electronic_compatibility import method_evidence

    read: Callable[..., Any] = read_band_run
    energy: Callable[..., JsonDict] = energy_fields
    method: Callable[..., JsonDict] = method_evidence
    run = read(path, parse_eigen=False, fermi_only=True)
    if not relaxation and (run.parameters.get("NSW") != 0 or len(run.ionic_steps) != 1):
        raise _RunIssue("single_static_step_required")
    if any(float(tags.get("PSTRESS", 0)) != 0 for tags in (run.parameters, run.incar)):
        raise _RunIssue("external_pressure_not_supported")
    if any(tags.get("ML_LMLFF") for tags in (run.incar, run.parameters)) or not all(
        step.get("electronic_steps") for step in run.ionic_steps
    ):
        raise _RunIssue("electronic_step_required")
    _same_step(run.initial_structure, run.ionic_steps[0].get("structure"))
    _same_step(run.final_structure, run.ionic_steps[-1].get("structure"))
    if expected_poscar is not None:
        from pymatgen.io.vasp.inputs import Poscar

        if run.incar.get("NSW", 0) != 0 or run.parameters.get("ICHARG", 0) >= 10:
            raise _RunIssue("self_consistent_static_step_required")
        expected = Poscar.from_str(expected_poscar.decode("utf-8")).structure
        _same_step(expected, run.initial_structure)
        _same_step(expected, run.final_structure)
    # No spectral features here. Mark DOS as absent explicitly; retain all
    # non-spectral method and convergence checks from electronic_adsorption.
    run.tdos = None
    evidence = method(run)
    if evidence["parameter_sources"].get("ENCUT") == "incar.ENCUT":
        raise _RunIssue("missing_executed_ENCUT")
    evidence["method_issues"] = [i for i in evidence["method_issues"] if i != "dos_fermi_missing"]
    return dict(
        **energy(run), **evidence, **(_relaxation(run) if relaxation else {}), symbols=run.atomic_symbols, fractional=run.final_structure.frac_coords.tolist(),
        lattice_angstrom=run.final_structure.lattice.matrix.tolist(), electronic_converged=bool(run.converged_electronic),
        ionic_converged=bool(run.converged_ionic),
    )


def _check_relaxations(
    pair: RelaxationPair, ads: JsonDict, clean: JsonDict, excluded: set[int],
    read: Callable[[StaticEnergy, str], JsonDict], key: str,
) -> JsonDict:
    """Require a common mapped starting slab and two independent, verified endpoints."""
    import numpy as np
    from chem_compute_vasp.endpoint_identity import image_distances

    result: JsonDict = {}
    left = read(pair.adsorbed, "adsorbed_relaxation")
    right = read(pair.clean, "clean_relaxation")
    for role, ref, trace, label in (
        ("adsorbed", pair.adsorbed, left, ads), ("clean", pair.clean, right, clean)
    ):
        cell = np.asarray(label["lattice_angstrom"])
        end = np.asarray(trace["fractional"])
        if (trace["method_issues"] or any(trace[k] != label[k] for k in (
            "method", "potential_titles", "corrections", "symbols", "electrons",
        )) or not np.allclose(cell, trace["lattice_angstrom"], atol=1e-5, rtol=0)
                or not np.all(image_distances((end - label["fractional"]) @ cell, cell) <= 2e-5)):
            raise ValueError("relaxation_static_mismatch:" + key + ":" + role)
        result.update({
            role + "_relaxation_task": ref.task_id,
            role + "_relaxation_sha256": ref.source_sha256,
            role + "_max_mobile_force_ev_per_angstrom": trace["peak"],
            role + "_force_limit_ev_per_angstrom": trace["limit"],
        })
    slab = [i for i in range(len(ads["symbols"])) if i not in excluded]
    mapping = [i - 1 for i in pair.clean_indices_in_slab_order_1based]
    if (sorted(mapping) != list(range(len(slab)))
            or [ads["symbols"][i] for i in slab] != [clean["symbols"][i] for i in mapping]
            or not np.array_equal(left["mask"][slab], right["mask"][mapping])):
        raise ValueError("relaxation_slab_mapping_mismatch:" + key)
    cell = np.asarray(clean["lattice_angstrom"])
    offset = left["start"][slab] - right["start"][mapping]
    if not np.all(image_distances((offset - offset[0]) @ cell, cell) <= 2e-5):
        raise ValueError("relaxation_start_slab_mismatch:" + key)
    result["clean_indices_in_slab_order_1based"] = " ".join(map(str, pair.clean_indices_in_slab_order_1based))
    return result


def _stoichiometric_term(spec: AdsorptionTable, gas: JsonDict) -> JsonDict:
    """Prove integer balance on real atoms before scaling only extensive quantities."""
    n, d = spec.isolated_coefficient.numerator, spec.isolated_coefficient.denominator
    if math.gcd(n, d) != 1:
        raise ValueError("reduced_isolated_coefficient_required")
    actual = {element: n * count for element, count in Counter(gas["symbols"]).items()}
    target = {element: d * count for element, count in Counter(spec.species).items()}
    if actual != target:
        raise ValueError("isolated_composition_mismatch")
    # The VASP difference checker expects one equivalent on the adsorbed side.
    # Keep the XML source intact; never scale methods, potentials or the box.
    term = dict(gas, symbols=spec.species)
    for field in ("total_ev", "electrons"):
        if term[field] is not None:
            term[field] *= n / d
    return term


def _surface_record(clean: JsonDict, axes: list[int], ref: JsonDict | None, coefficient: ReferenceAmount) -> JsonDict:
    import numpy as np

    idx = [i - 1 for i in axes]
    plane = np.asarray(clean["lattice_angstrom"])[idx]
    area = float(np.linalg.norm(np.cross(*plane)))
    if not math.isfinite(area) or area <= 0:
        raise ValueError("invalid_surface_plane")
    strain = None
    if ref is not None:
        if (not ref["ionic_converged"] or not ref["electronic_converged"] or ref["method_issues"]
                or ref["method"] != clean["method"] or ref["potential_titles"] != clean["potential_titles"]
                or ref["corrections"] != clean["corrections"] or ref["symbols"] != clean["symbols"]
                or ref["electrons"] != clean["electrons"]):
            raise ValueError("inconsistent_unstrained_clean_reference")
        base = np.asarray(ref["lattice_angstrom"])[idx]
        reference_area = float(np.linalg.norm(np.cross(*base)))
        if not math.isfinite(reference_area) or reference_area <= 0:
            raise ValueError("invalid_unstrained_reference_area")
        scale2 = area / reference_area
        if not np.allclose(plane @ plane.T, scale2 * (base @ base.T), atol=1e-6, rtol=1e-6):
            raise ValueError("not_equibiaxial_strain")
        strain = math.sqrt(scale2) - 1.
    return dict(
        projected_area_angstrom2=area, references_per_projected_angstrom2=coefficient.numerator / coefficient.denominator / area,
        equibiaxial_strain=strain,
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


def _slab_offsets(grid: list[Any]) -> list[float]:
    """Use the adsorption review's centering convention on the XML mesh."""
    from chem_compute_vasp.adsorption_method import energy_settings
    from chem_compute_vasp.execution_settings import XmlSettings

    center, mesh, shift = grid
    if len(mesh) != 3 or any(n <= 0 or int(n) != n for n in mesh):
        raise ValueError("invalid_slab_mesh")
    xml = dict(adsorption_grid=dict(centering=center, divisions=mesh, usershift=shift))
    return list(energy_settings("", XmlSettings(), xml)["offsets"])


def _cell_formula(symbols: list[str]) -> str:
    """Unreduced composition in first-occurrence order, not a bonding assignment."""
    return "".join(k + (str(n) if n != 1 else "") for k, n in Counter(symbols).items())


def adsorption_table(
    project: Path, raw: JsonDict, *, selected_poscars: dict[str, bytes] | None = None,
) -> JsonDict:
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
    axes = spec.in_plane_axes_1based
    if spec.cell_comparison == "per_material":
        if not axes or len(set(axes)) != 2:
            raise ValueError("two_distinct_in_plane_axes_required")
    elif axes or spec.unstrained_clean is not None:
        raise ValueError("surface_cell_options_require_per_material")
    entries, audit = _parse(spec.features, spec, read_table(project, spec), [])
    if spec.unstrained_clean is not None and set(spec.unstrained_clean) != {e.get("material_id") for e in entries}:
        raise ValueError("unstrained_material_set_mismatch")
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
                expected = selected_poscars[ref.task_id] if selected_poscars is not None and role == "adsorbed" else None
                cache[ref] = _read_evidence(pin[0], relaxation=role.endswith("_relaxation"), expected_poscar=expected)
            except _RunIssue as exc:
                raise ValueError(f"{role}:{ref.task_id}:{exc}") from exc
            except ImportError:
                raise
            except Exception as exc:
                raise ValueError(f"static_xml_unusable:{role}:{ref.task_id}") from exc
        return cache[ref]

    gas = read(spec.isolated, "isolated")
    term = _stoichiometric_term(spec, gas)
    amount = spec.isolated_coefficient
    common: JsonDict = {}
    titles: dict[str, str] = {}
    cells: dict[str, JsonDict] = {}
    strains: list[float] = []
    observed: list[JsonDict] = []
    substrate_rows: dict[str, JsonDict] = {}
    equivalent_grids: dict[str, JsonDict] = {}
    materials_by_element: dict[str, set[str]] = {}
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
            # Compare effective sampling, not just Gamma versus Monkhorst names.
            # Keep both original XML settings; only adapt the difference checker input.
            a, b = ads["method"]["kpoints"], clean["method"]["kpoints"]
            comparable = clean
            if a and b and a != b and a[1] == b[1]:
                x, y = _slab_offsets(a), _slab_offsets(b)
                if all(abs(math.remainder(i - j, 1)) <= 1e-8 for i, j in zip(x, y, strict=True)):
                    equivalent_grids[key] = dict(adsorbed=a, clean=b, adsorbed_offsets=x, clean_offsets=y)
                    comparable = dict(clean, method=dict(clean["method"], kpoints=a))
            value = delta(ads, comparable, term, {"species": spec.species})
        except ValueError as exc:
            raise ValueError(f"{key}:{exc}") from exc
        indices = {i - 1 for i in pair.atoms_1based}
        if (len(indices) != len(spec.species) or max(indices) >= len(ads["symbols"])
                or [ads["symbols"][i-1] for i in pair.atoms_1based] != spec.species):
            raise ValueError("adsorbate_atom_mismatch:" + key)
        if (pair.relaxations is not None) != (spec.reference_mode == "paired_relaxations"):
            raise ValueError("relaxation_evidence_mode_mismatch:" + key)
        provenance: JsonDict = {}
        if pair.relaxations:
            provenance = _check_relaxations(pair.relaxations, ads, clean, indices, read, key)
        else:
            remaining = {k: [v for i, v in enumerate(ads[k]) if i not in indices] for k in ("symbols", "fractional")}
            if not matches(dict(remaining, lattice_angstrom=ads["lattice_angstrom"]), clean):
                raise ValueError("not_a_frozen_slab_pair:" + key)
        condition = dict(
            facet=pair.facet, site_label=pair.site_label, coverage_ml=pair.coverage_ml,
            method=ads["method"], corrections=ads["corrections"], species=spec.species,
        )
        if not common:
            common = condition
        if common != condition:
            raise ValueError("mixed_adsorption_conditions:" + key)
        material = entry["material_id"]
        surface: JsonDict = {}
        if axes:
            pin0 = spec.unstrained_clean.get(material) if spec.unstrained_clean else None
            base = read(pin0, "clean") if pin0 else None
            surface = _surface_record(clean, axes, base, amount)
            if pin0:
                surface.update(unstrained_task=pin0.task_id, unstrained_sha256=pin0.source_sha256)
                strains.append(surface["equibiaxial_strain"])
            cell = cells.setdefault(material, dict(lattice_angstrom=clean["lattice_angstrom"], **surface))
            lattice = cell["lattice_angstrom"]
        else:
            lattice = cells.setdefault("fixed", {"lattice_angstrom": clean["lattice_angstrom"]})["lattice_angstrom"]
        if not np.allclose(lattice, clean["lattice_angstrom"], atol=1e-5, rtol=0):
            raise ValueError("mixed_adsorption_cells:" + key)
        for element, title in ads["potential_titles"].items():
            if titles.setdefault(element, title) != title:
                raise ValueError("mixed_adsorption_potential:" + key)
        parent = entry["material_id"], entry["parent_id"]
        if owners.setdefault(pair.clean.source_sha256, parent) != parent:
            raise ValueError("clean_source_group_conflict:" + key)
        geometry = fingerprint(ads)
        observed.append(dict(
            sample_id=key, structure_fingerprint=geometry, csv_record_number=index, material_id=parent[0], parent_id=parent[1],
            rotation_group=entry.get("rotation_group"), reference_mode=spec.reference_mode, **provenance,
            facet=pair.facet, site_label=pair.site_label, coverage_ml=pair.coverage_ml,
            species=" ".join(spec.species), atoms_1based=" ".join(map(str, pair.atoms_1based)),
            adsorbed_task=ref.task_id, clean_task=pair.clean.task_id, isolated_task=spec.isolated.task_id,
            adsorbed_sha256=ref.source_sha256, clean_sha256=pair.clean.source_sha256,
            isolated_sha256=spec.isolated.source_sha256, adsorbed_ev=ads["total_ev"], clean_ev=clean["total_ev"],
            isolated_species=" ".join(gas["symbols"]), isolated_numerator=amount.numerator, isolated_denominator=amount.denominator,
            scaled_isolated_ev=term["total_ev"], isolated_ev=gas["total_ev"], delta_e_ev=value, delta_e_ev_unit="eV/cell", **surface,
        ))
        # Keep the original export/observation pins stable. Never infer a substrate
        # from the material name or the composition including the adsorbate.
        elements = set(clean["symbols"])
        unary = next(iter(elements)) if len(elements) == 1 else None
        if unary:
            materials_by_element.setdefault(unary, set()).add(material)
        substrate_rows[key] = dict(
            material_id=material, element=unary, clean_formula=_cell_formula(clean["symbols"]),
            covered_formula=_cell_formula(ads["symbols"]), facet=pair.facet, site=pair.site_label,
        )
        train.append(dict(entry, label=value, source_sha256=ref.source_sha256, structure_sha256=geometry,
                          element=unary, species="".join(spec.species)))
    unchanged(stamps)
    structures_by_role = {
        role: {k: cache[getattr(sample, role)] for k, sample in spec.samples.items()}
        for role in ("adsorbed", "clean")
    }
    if spec.reference_mode == "paired_relaxations":
        starts = {k: cache[sample.relaxations.clean] for k, sample in spec.samples.items() if sample.relaxations}
        structures_by_role["initial_slab"] = {k: dict(data, fractional=data["start"].tolist()) for k, data in starts.items()}
    for role, structures in structures_by_role.items():
        source = "clean_relaxation" if role == "initial_slab" else role
        evidence = [dict(row, source_sha256=row[source + "_sha256"]) for row in observed]
        # Method compatibility was checked above. The geometry matcher buckets by
        # method first; equivalent grid encodings and DOS options must not split
        # one physical parent into independent groups. Leave XML evidence intact.
        geometry_inputs = {
            sid: dict(data, method={k: v for k, v in data["method"].items() if k not in {"kpoints", "NEDOS", "LORBIT"}})
            for sid, data in structures.items()
        }
        if issues := conflicts(evidence, ["material_id", "parent_id"], geometry_inputs):
            raise ValueError("cross_group_geometry:" + role + ":" + issues[0].split(":")[0])
    common.update(
        reference_mode=spec.reference_mode, isolated_sha256=spec.isolated.source_sha256, isolated_method=gas["method"],
        isolated_coefficient=amount.model_dump(), isolated_species=gas["symbols"],
        isolated_cell_angstrom=gas["lattice_angstrom"], potential_titles=titles,
    )
    common.update(cell_comparison=spec.cell_comparison, in_plane_axes_1based=axes, cells=cells)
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
    # Compare only actual input columns. Parent IDs, site declarations and XML
    # fingerprints are provenance, not features available to the regressor.
    vectors: dict[tuple[float, ...], list[JsonDict]] = {}
    for row in train:
        vectors.setdefault(tuple(row["values"]), []).append(row)
    audit.update(
        repeated_feature_vectors=len(train) - len(vectors),
        feature_collisions=[
            dict(sample_ids=sorted(r["sample_id"] for r in cohort),
                 structure_fingerprints=len({r["structure_sha256"] for r in cohort if r["structure_sha256"]}),
                 distinct_labels=len({r["label"] for r in cohort}),
                 label_range_ev_per_cell=[min(r["label"] for r in cohort), max(r["label"] for r in cohort)])
            for cohort in vectors.values() if len(cohort) > 1
        ],
        collision_scope="Identical supplied features cannot distinguish these rows in one deterministic fit. "
                        "Different fingerprints or labels do not establish distinct sites. Check structures, "
                        "site assignments and feature sources; no rows removed.",
    )
    samples = [Sample.model_validate(row) for row in train]
    groups = components(samples)
    request = None
    reason = None
    if axes and not strains:
        reason = "strain_unverified"
    elif strains and max(strains) - min(strains) > 1e-6:
        reason = "different_equibiaxial_strains"
    elif len(set(groups)) < spec.folds:
        reason = "insufficient_independent_material_parent_groups"
    else:
        request = dict(operation="grouped_regression_v1", rows=train, target=target,
                       features=[c.model_dump() for c in spec.features], seed=spec.seed, folds=spec.folds)
        GroupedRegression.model_validate(request)
    return dict(
        equivalent_slab_grids=equivalent_grids,
        substrate_audit=dict(
            element_holdout=element_holdout_support(samples, groups),
            by_sample=substrate_rows, unary_elements=sorted(materials_by_element),
            fragmented_material_ids={k: sorted(v) for k, v in materials_by_element.items() if len(v) > 1},
            adsorbate_formula=_cell_formula(spec.species), isolated_formula=_cell_formula(gas["symbols"]),
            scope="XML cell counts only; null element for mixed substrates. Independent groups are not "
                  "independent elements. For new-element validation hold out all sites and materials of each "
                  "element together. Declared sites and molecular identity are not verified.",
        ),
        strain_comparison=(
            "not_assessed_fixed_cell" if not axes else "unverified" if not strains
            else "matched_equibiaxial" if max(strains) - min(strains) <= 1e-6 else "different_equibiaxial"
        ),
        rows=observed, export=export, descriptor_table=audit, dos_required=False, conditions=common, independent_groups=len(set(groups)),
        regression_request=request, unavailable_reason=reason,
        convention=f"Vasprun.final_energy: adsorbed - clean slab - ({amount.numerator}/{amount.denominator}) "
                   f"* isolated reference (eV per adsorbed cell); {spec.reference_mode}",
        scope="Static electronic energy only. No DOS required. Facet, site, coverage and descriptors declared. "
              "Unstrained reference status declared, not proven. Equal ML need not imply equal areal density. "
              "Not a free energy, energy per molecule or atom, activity, model validation or selection.",
    )


class ReviewedPair(SavedRegression):
    """Explicit site and adsorbate mapping for one reviewed static triple."""

    atoms_1based: list[Annotated[int, Field(ge=1)]] = Field(min_length=1, max_length=128)
    facet: ExactIdentifier
    site_label: ExactIdentifier
    coverage_ml: float = Field(gt=0, allow_inf_nan=False)


class ReviewedAdsorptionTable(CsvReference):
    """Request preparation only. One shared isolated cell per covered cell."""

    operation: Literal["adsorption_table_v1"]
    reference_mode: Literal["frozen_slab"]
    species: list[ExactIdentifier] = Field(min_length=1, max_length=128)
    features: list[Column] = Field(min_length=1, max_length=64)
    reviewed_samples: dict[ExactIdentifier, ReviewedPair] = Field(min_length=1, max_length=64)


def reviewed_table_request(project: Path, spec: ReviewedAdsorptionTable) -> JsonDict:
    """Bind reviewed roles, not review energies. Reuse the normal XML entry point separately."""
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file

    entries, _ = _parse(spec.features, spec, read_table(project, spec), [])
    if len(entries) != len(spec.reviewed_samples) or {e["sample_id"] for e in entries} != spec.reviewed_samples.keys():
        raise ValueError("adsorption_csv_sample_mismatch")
    samples: JsonDict = {}
    sources: JsonDict = {}
    stamps = []
    isolated: JsonDict | None = None
    protocol: tuple[str, str, str] | None = None
    covered: set[str] = set()
    roles = {"slab_adsorbate", "clean_slab", "isolated_adsorbate"}
    remaining = 512_000_000
    for entry in entries:
        sid = entry["sample_id"]
        pin = spec.reviewed_samples[sid]
        data = _read_project_json(project, pin)
        if "result" in data and data.get("call_status") == "ok":
            data = data["result"]
        if not isinstance(data, dict) or not all(isinstance(data.get(k), dict) for k in (
            "observations", "declared_basis", "covered_partition", "method_review", "clean_geometry_transfer",
        )) or (data.get("tool") != "vasp_real_adsorption_qualify"
                or data.get("status") != "review" or data.get("reference_review_only") is not True
                or data.get("missing_for_absolute") != [] or data.get("supplied_without_energy") != []
                or data.get("method_review", {}).get("blockers") != []):
            raise ValueError("complete_compatible_reference_review_required:" + sid)
        obs = data["observations"]
        basis = data["declared_basis"]
        partition = data["covered_partition"]
        if (not roles <= obs.keys() or not all(isinstance(row, dict) for row in obs.values())
                or type(basis.get("isolated_reference_units")) is not int or basis["isolated_reference_units"] != 1
                or not all(is_identifier(basis.get(k)) for k in ("method_profile_ref", "reference_state_ref", "structure_package_ref"))
                or data.get("clean_geometry_transfer", {}).get("status") != ("matched" if "clean_relaxation" in obs else "not_declared")):
            raise ValueError("confirmed_static_roles_and_unit_basis_required:" + sid)
        if (entry.get("task_id") != obs["slab_adsorbate"]["task_id"]
                or not all(is_identifier(entry.get(k)) for k in ("material_id", "parent_id", "rotation_group"))):
            raise ValueError("adsorption_descriptor_identity_mismatch:" + sid)
        indices = set(pin.atoms_1based)
        count = sum(obs["slab_adsorbate"]["counts"])
        if (partition.get("status") != "declared_rows_only" or partition["remaining_atoms"] != Counter(spec.species)
                or len(indices) != len(spec.species) or len(indices) != len(pin.atoms_1based)
                or count != len(indices) + len(partition["substrate_indices_1based"])
                or sorted([*indices, *partition["substrate_indices_1based"]]) != list(range(1, count + 1))):
            raise ValueError("reviewed_atom_partition_mismatch:" + sid)
        linked = {}
        for role in sorted(roles | ({"clean_relaxation"} & obs.keys())):
            row = obs[role]
            mode = "ionic_converged" if role == "clean_relaxation" else "static"
            if row["geometry_evidence"] != mode or set(row["parser_blockers"]) - {"authorized_execution_evidence_required"}:
                raise ValueError(f"unverified_review_role:{sid}:{role}")
            task = row["task_id"]
            for name, sha in (("POSCAR", row["poscar_sha256"]), ("CONTCAR", row["contcar_sha256"]),
                              ("OUTCAR", row["output_sha256"]["OUTCAR"]), ("vasprun.xml", row["output_sha256"]["vasprun.xml"])):
                path = str(Path(row["output_directory"]) / name)
                _check_dataset_paths(project, {path})
                ref = StaticEnergy(task_id=task, path=path, source_sha256=sha).model_dump()
                stamp = verified_file(project, ref, min(remaining, 128_000_000), incremental=True)
                remaining -= stamp[1][2]
                stamps.append(stamp)
                if name == "vasprun.xml":
                    linked[role] = ref
        xml = linked["slab_adsorbate"]["source_sha256"]
        if xml in covered or entry.get("source_sha256", xml).lower() != xml:
            raise ValueError("reviewed_duplicate_or_mismatched_covered_source:" + sid)
        covered.add(xml)
        gas = linked["isolated_adsorbate"]
        current = (basis["reference_state_ref"], basis["method_profile_ref"], gas["source_sha256"])
        if protocol is not None and current != protocol:
            raise ValueError("mixed_reviewed_reference_or_method:" + sid)
        protocol, isolated = current, isolated or gas
        samples[sid] = dict(adsorbed=linked["slab_adsorbate"], clean=linked["clean_slab"],
                            **pin.model_dump(exclude={"receipt_path", "expected_file_sha256"}))
        sources[sid] = dict(review_sha256=pin.expected_file_sha256, declared_basis=basis, roles=linked)
    unchanged(stamps)
    assert isolated is not None
    request = AdsorptionTable(**spec.model_dump(exclude={"reviewed_samples"}), samples=samples, isolated=isolated)
    return dict(static_request=request.model_dump(exclude_none=True), sources=sources,
                scope="Request only. No labels or execution authentication. Check species, site, coverage, groups "
                      "and method independently before replay. Only the separate XML checks can produce labels.")
