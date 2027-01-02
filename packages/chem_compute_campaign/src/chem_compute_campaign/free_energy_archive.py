"""Bind explicit VASP static and local frequency sources to signed adsorption free-energy rows."""

import hashlib
import io
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Annotated, Any, Literal

from chem_compute_core.energy_evidence import same_evidence_value
from chem_compute_vasp.calculation_analysis import (
    _read_single_vasp,
    _reference_coefficients,
    frequency_reference_blockers,
)
from chem_compute_vasp.force_metrics import poscar_mask_text
from pydantic import BaseModel, ConfigDict, Field

from .free_energy_checks import formula_counts, reference_ledger

Record = dict[str, Any]


_SURFACE_TAGS = ("ENCUT", "ISPIN", "LSORBIT", "LNONCOLLINEAR")


def same_surface_cell(left: object, right: object) -> bool:
    """Use the VASP electronic adsorption tolerance (Å), not area or atom counts alone."""
    import numpy as np

    a, b = np.asarray(left), np.asarray(right)
    if any(cell.shape != (3, 3) or cell.dtype.kind not in "iuf" or not np.isfinite(cell).all()
           for cell in (a, b)):
        raise ValueError("che_surface_cell_invalid")
    return bool(np.allclose(a, b, atol=1e-5, rtol=0))


def _check_surface_settings(points: list[Record]) -> None:
    """Flag direct reuse, not whether a converged alternative could be justified."""
    from chem_compute_vasp.adsorption_method import slab_smearing
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches

    groups: dict[str, dict[str, str]] = {}
    cells: dict[str, object] = {}
    for point in points:
        # A cell change is itself a conflict within a shared support, not
        # another settings group that can bypass the comparison.
        system, cell = point.get("system_ref"), point.get("cell_ang")
        if not isinstance(system, str) or not system or cell is None:
            continue
        if not same_surface_cell(cells.setdefault(system, cell), cell):
            raise ValueError("che_surface_cell_mismatch")
        review = point.get("surface_settings")
        if not review:
            continue
        if not isinstance(review, dict):
            raise ValueError("invalid_che_surface_settings")
        # Only the same support in the same cell under one declared protocol.
        identity = [point.get(k) for k in ("system_ref", "method_profile", "method_version")]
        if not all(identity):
            continue
        seen = groups.setdefault(json.dumps(identity), {})
        effective = {}
        for source in ("INCAR", "OUTCAR"):
            values = review.get(source, {})
            if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
                raise ValueError("invalid_che_surface_settings")
            effective.update(values)
        # ISPIN is not a collinear spin selector in noncollinear runs.
        if any(effective.get(k, "").strip(".").upper() in {"T", "TRUE"} for k in ("LSORBIT", "LNONCOLLINEAR")):
            effective.pop("ISPIN", None)
        # The archive uses sigma->0 energies, not TOTEN. An extrapolation
        # alone does not prove two occupation schemes gave converged limits.
        mode, width = slab_smearing(effective.get("ISMEAR", ""), effective.get("SIGMA", ""))
        if mode is not None:
            effective["ISMEAR"] = str(mode)
        else:
            effective.pop("ISMEAR", None)
        if width is None:
            effective.pop("SIGMA", None)
        for tag in (*_SURFACE_TAGS, "mesh", "ISMEAR", "SIGMA"):
            value = effective.get(tag)
            if value and not outcar_method_setting_matches(tag, seen.setdefault(tag, value), value):
                raise ValueError("che_surface_settings_review_required:" + tag)


def check_che_interfaces(points: Iterable[Record]) -> None:
    """Compare explicit slab declarations only, never gas or composition-dependent NELECT."""
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches

    points = list(points)
    observed = {}
    for point in points:
        interface = point.get("vasp_interface", {})
        if not isinstance(interface, dict):
            raise ValueError("invalid_vasp_interface")
        active = False
        for settings in interface.values():
            if not isinstance(settings, dict) or not all(isinstance(v, str) for v in settings.values()):
                raise ValueError("invalid_vasp_interface")
            if "EFERMI_REF" in settings and not outcar_method_setting_matches(
                "EFERMI_REF", settings["EFERMI_REF"], "0"
            ):
                raise ValueError("constant_potential_control_in_fixed_charge_che")
            active |= settings.get("LSOL", "").strip(".").upper() in {"T", "TRUE"}
        # Dielectric parameters are not evidence of activation on their own.
        for settings in interface.values():
            for tag in (("LSOL", "ISOL", "EB_K", "TAU", "LAMBDA_D_K") if active else ("LSOL",)):
                if tag in settings:
                    value = settings[tag]
                    if not outcar_method_setting_matches(tag, observed.setdefault(tag, value), value):
                        raise ValueError("che_surface_solvent_mismatch:" + tag)

    _check_surface_settings(points)


class SurfaceReview(BaseModel):
    """Optional common target for same-cell, neutral, collinear CHE static previews."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    periodic_boundary_flags: list[bool] = Field(default_factory=list, min_length=3, max_length=3)
    kpoints: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list, min_length=3, max_length=3)
    shift: list[float] = Field(default_factory=list, min_length=3, max_length=3)
    kpoints_strategy: Literal["gamma", "monkhorst-pack"] | None = None
    incar_overrides: dict[str, str | float | int | bool] = Field(default_factory=dict)
    neutral: bool | None = Field(default=None, description="Explicit neutral fresh SCF only; no NELECT transfer.")
    state_magmom: dict[str, str] = Field(default_factory=dict, description="Per state_id, in that POSCAR order.")
    support_magmom: dict[str, str] = Field(default_factory=dict, description="Per system_ref, in bare POSCAR order.")

    def review(self, point: Record, poscar: Path, count: int, issues: list[str]) -> Record:
        from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches
        from chem_compute_vasp.incar_annotations import normalize_incar_tags
        from chem_compute_vasp.magnetic_seeds import magmom_blocker
        from chem_compute_vasp.periodic_sampling import grid_problems

        sources = {k: point["surface_settings"][k] | point["vasp_interface"][k] for k in ("INCAR", "OUTCAR")}
        observed = sources["INCAR"] | sources["OUTCAR"]
        target = normalize_incar_tags(self.incar_overrides)
        compare = dict(target)
        if self.kpoints:
            compare["mesh"] = " ".join(map(str, self.kpoints))
        differences = {key: dict(archive=observed[key], target=value) for key, value in compare.items()
                       if key in observed and not outcar_method_setting_matches(key, str(value), observed[key])}
        item = dict(source_dir=point["source_dir"], origin=point["origin"], input_sha256=point["input_hashes"],
                    outcar_sha256=point["artifact_sha256"], poscar_sha256=point["geometry_hash"],
                    settings=sources, differences=differences, unknown=sorted(compare.keys() - observed.keys()),
                    system_ref=point["system_ref"], status="review_only")
        if not compare:
            return item
        if "EFERMI_REF" in observed and not outcar_method_setting_matches("EFERMI_REF", observed["EFERMI_REF"], "0"):
            issues.append("constant_potential_control_in_fixed_charge_che")
        if "NELECT" in sources["INCAR"]:
            issues.append("explicit_charge_review_required")
        for key in ("LNONCOLLINEAR", "LSORBIT", "LDAU", "LHFCALC", "METAGGA", "IVDW", "LDIPOL"):
            if key in observed and observed[key].strip(".").upper() not in {"F", "FALSE", "0", "--", "NONE"}:
                issues.append("special_method_review:" + key)
        required = {"ENCUT", "GGA", "ISPIN", "ISMEAR", "SIGMA", "LSOL"}
        solvent = str(target.get("LSOL")).strip(".").upper()
        if solvent in {"T", "TRUE"}:
            required.add("EB_K")
        elif solvent not in {"F", "FALSE"}:
            issues.append("explicit_solvent_switch_required")
        issues.extend(sorted(required - target.keys()))
        allowed = required | {"ISOL", "LAMBDA_D_K", "TAU", "EDIFF", "PREC", "ISTART", "ICHARG"}
        issues.extend("unsupported_target:" + k for k in sorted(target.keys() - allowed))
        if self.neutral is not True:
            issues.append("explicit_neutral_target_required")
        if not (self.kpoints and self.shift and self.kpoints_strategy and sum(self.periodic_boundary_flags) == 2):
            issues.append("explicit_surface_grid_required")
        else:
            issues.extend(grid_problems(self.periodic_boundary_flags, self.kpoints, self.shift))
        seed = (self.state_magmom.get(point["state_id"]) if "state_id" in point else
                self.support_magmom.get(point["system_ref"]))
        spin = str(target.get("ISPIN"))
        if spin not in {"1", "2"} or (spin == "1" and seed is not None):
            issues.append("collinear_spin_required")
        if differences and spin == "2":
            if not seed:
                issues.append("MAGMOM")
            else:
                target["MAGMOM"] = seed
                if issue := magmom_blocker(target, count):
                    issues.append(issue)
        for tag, value in (("ISTART", 0), ("ICHARG", 2)):
            if str(target.setdefault(tag, value)) != str(value):
                issues.append("fresh_scf_required:" + tag)
        if issues:
            item["needs_review"] = issues
            return item
        if not differences:
            if not item["unknown"]:
                item["status"] = "reuse_candidate"
            return item
        item["status"] = "preview_candidate"
        item["preview_arguments"] = dict(
            task_family="static", write=False, defer_potcar=True, prefer_vaspkit=False,
            workdir=str(poscar.parent / ("preview-" + point["geometry_hash"][:16])),
            poscar_path=str(poscar), expected_structure_sha256=point["geometry_hash"],
            periodic_boundary_flags=self.periodic_boundary_flags, kpoints_strategy=self.kpoints_strategy,
            kpoints=self.kpoints, shift=self.shift, incar_overrides=target,
        )
        return item



def _origin_pins(value: object, references: Iterable[str]) -> dict[str, Record]:
    """Match a whole archived state by role, never by order or a subset of its files."""
    roles = {"adsorbed", "support", *("reference:" + name for name in references)}
    pins: dict[str, Record] = {}
    if not isinstance(value, list):
        raise ValueError("expected_static_origins_required")
    for entry in value:
        role = entry.get("role") if isinstance(entry, dict) else None
        if not isinstance(role, str) or role not in roles or role in pins:
            raise ValueError("invalid_expected_static_origin_role")
        pins[role] = entry
    if roles - pins.keys():
        raise ValueError("expected_static_origin_missing:" + ",".join(sorted(roles - pins.keys())))
    return pins


class StaticArchive:
    """One request, one project and energy convention. Never cache across requests."""

    def __init__(self, request: Record, assess: Callable[[Record, Record, str], Record]) -> None:
        self.project = Path(request["project_root"]).expanduser().resolve()
        self.table = request["vasp_sources"]
        self.profile = request["method_profile"]
        self.temperature = request["temperature_k"]
        self.che = "che_profile" in request
        self.coverage = "coverage_series" in request.get("che_profile", {})
        self.pin_origins = any("expected_static_origins" in row for row in request["states"])
        self.target = None
        if "surface_review" in self.table:
            if not self.che or not request["che_profile"].get("pathways"):
                raise ValueError("surface_review_requires_che_pathways")
            self.target = SurfaceReview.model_validate(self.table["surface_review"])
        self.pairs: dict[str, tuple[Record, Record]] = {}
        self.poscars: dict[str, Path] = {}
        self.assess = assess
        self.cache: dict[str, Record] = {}
        self.structures: dict[str, str] = {}

    def _interface(self, result: Record) -> tuple[Record, Record]:
        """Keep only explicit surface controls; bind any second read to the assessed bytes."""
        from chem_compute_core.log_stream import scan_text_log
        from chem_compute_vasp.calculation_analysis import collect_outcar_method, incar_values
        from chem_compute_vasp.execution_settings import OutcarSettings
        from chem_compute_vasp.periodic_sampling import OutcarGrid

        log = OutcarSettings()
        grid = OutcarGrid()
        tags = ("LSOL", "ISOL", "EB_K", "LAMBDA_D_K", "TAU", "EFERMI_REF", "NELECT")
        incar = Path(result["input_dir"]) / "INCAR"
        outcar = Path(result["source_dir"]) / "OUTCAR"
        if any(f.is_symlink() or not f.resolve().is_relative_to(self.project) for f in (incar, outcar)):
            raise ValueError("vasp_static_input_path_changed")
        raw = incar.read_bytes()
        if hashlib.sha256(raw).hexdigest() != result["input_sha256"][str(incar)]:
            raise ValueError("vasp_static_incar_changed")
        declared = incar_values(raw.decode())
        printed: dict[str, str] = {}

        def observe(block: str) -> None:
            log.consume(block)
            lines = [line.split("!", 1)[0].split("#", 1)[0] for line in block.splitlines()]
            for line in lines:
                grid.consume(line)
            collect_outcar_method(lines, printed)

        scan = scan_text_log(outcar, observe)
        if not scan["source_unchanged"] or scan["source_sha256"] != result["summary"]["source_sha256"]:
            raise ValueError("vasp_static_outcar_changed")
        sources = {"INCAR": declared, "OUTCAR": printed}
        interface = {source: {k: values[k] for k in tags if k in values} for source, values in sources.items()}
        settings = {source: {k: values[k] for k in _SURFACE_TAGS if k in values}
                    for source, values in sources.items()}
        fields = ("ISMEAR", "SIGMA")
        if self.target:
            fields += ("GGA", "LDAU", "LHFCALC", "METAGGA", "IVDW", "LDIPOL")
        for key, values in (("INCAR", declared), ("OUTCAR", log.parameters)):
            settings[key].update({k: values[k] for k in fields if k in values})
        if grid.mesh:
            settings["OUTCAR"]["mesh"] = " ".join(map(str, grid.mesh))
        return interface, settings

    def _read(self, location: Record, *, gas: bool = False) -> Record:
        key = json.dumps([location, gas], sort_keys=True, allow_nan=False)
        if key in self.cache:
            return self.cache[key]
        method = dict(method_profile=self.profile, method_version=self.table["method_version"])
        result = self.assess(location, method, "static")
        if result["status"] != "accepted" or result["blockers"]:
            raise ValueError("vasp_static_assessment_failed:" + ",".join(result["blockers"]))
        if not result["original_species_metric_eligible"]:
            issues = result["endpoint_identity"]["evidence_gaps"]
            if not result["endpoint_structure"]["matches_output_frame"]:
                issues = [*issues, "static_frame_unverified"]
            raise ValueError("vasp_static_species_unverified:" + ",".join(issues))
        if any(result[k] != expected for k, expected in method.items()):
            raise ValueError("vasp_static_method_mismatch")
        text = self._poscar(result)
        geometry = result["endpoint_structure"]["sha256"]
        self.structures[geometry] = text
        if self.target and not gas:
            self.poscars[key] = Path(result["input_dir"]) / "POSCAR"
        atoms = _read_single_vasp(io.StringIO(text))
        point = dict(
            **method, energy_reference=self.table["energy_reference"], energy_kind="e_0_energy",
            energy_unit="eV", energy_ev=result["original_species_energy_ev"],
            electronic_converged=result["numerical_convergence"]["electronic"],
            artifact_sha256=result["summary"]["source_sha256"], geometry_hash=geometry,
            formula=atoms.get_chemical_formula(),
            origin=result["origin"], source_dir=str(Path(result["source_dir"]).relative_to(self.project)),
            input_hashes={Path(key).name: val for key, val in result["input_sha256"].items()
                           if Path(key).parent == Path(result["input_dir"])},
            method_profile_source=result["method_profile_source"], warnings=result["warnings"],
        )
        if self.che:
            point["vasp_interface"], settings = self._interface(result)
            if not gas:
                point["surface_settings"] = settings
        if self.coverage or (self.che and not gas):
            point["cell_ang"] = atoms.cell.array.tolist()
        # Keep declared source metadata attached for the existing cross-role
        # checks. The table's common reference must not mask a conflicting one.
        spec = result["assessed_spec"]
        point["energy_source"] = {field: spec[field] for field in (
            "unit", "energy_unit", "energy_reference", "energy_kind", "state_id", "formula",
            "adsorbate_indices_1based", "reference_state",
            "system_ref", "support_id", "temperature_k", "charge", "sites", "site", "multiplicity",
        ) if field in spec}
        self.cache[key] = point
        return point

    def bind(self, state: Record, coefficients: object) -> Record:
        if {"static_sources", "delta_static_ev", "delta_g_ev"} & state.keys():
            raise ValueError("choose_archive_or_manual_static_energy")
        if "vasp_static" not in state:
            raise ValueError("vasp_harmonics_require_bound_static")
        name = state["state_id"]
        system = state.get("system_ref")
        if not isinstance(system, str) or system not in self.table["supports"]:
            raise ValueError("vasp_static_support_missing:" + str(system))
        refs = _reference_coefficients(coefficients)
        missing = refs.keys() - self.table["references"].keys()
        if missing:
            raise ValueError("vasp_static_reference_missing:" + ",".join(sorted(missing)))
        row = dict(state)
        pins = _origin_pins(row.pop("expected_static_origins", None), refs) if self.pin_origins else {}

        def read(role: str, source: Record) -> Record:
            try:
                point = self._read(source, gas=role.startswith("reference:"))
            except (ValueError, OSError, KeyError) as exc:
                if pins:
                    raise ValueError(f"static_origin_unavailable:{role}:{exc}") from exc
                raise
            if pins:
                # These are the fields emitted in the CHE plot's static_origins.
                # Never use a path from a plot to locate or read a file.
                expected = pins[role]
                for field in ("origin", "source_dir", "artifact_sha256", "geometry_hash", "energy_ev",
                              "energy_kind", "energy_unit", "method_version", "formula"):
                    if field not in expected or not same_evidence_value(expected[field], point[field]):
                        raise ValueError(f"static_origin_changed:{role}:{field}")
            return point

        adsorbed = dict(read("adsorbed", row.pop("vasp_static")), state_id=name, system_ref=system)
        support = dict(read("support", self.table["supports"][system]), system_ref=system)
        if self.target and not pins:
            self.pairs[name] = adsorbed, support
        if self.che:
            check_che_interfaces([adsorbed, support])
        references = {}
        for key in refs:
            location = self.table["references"][key]
            if not isinstance(location, dict):
                raise ValueError("invalid_reference_source:" + key)
            source = {k: v for k, v in location.items() if k != "thermal_correction"}
            references[key] = dict(read("reference:" + key, source), state_id=key)
            if "thermal_correction" in location:
                references[key]["thermal_correction"] = location["thermal_correction"]
        if self.target and pins:
            self.pairs[name] = adsorbed, support
        # Use exact atom counts; a slab with the same reduced formula but a
        # different thickness cannot be subtracted as the same support.
        issue = "vasp_static_support_or_adsorbate_composition_mismatch"
        expected = Counter(formula_counts(support["formula"], issue))
        expected.update(formula_counts(state.get("net_formula"), issue))
        if expected != formula_counts(adsorbed["formula"], issue):
            raise ValueError(issue)
        for key, value in dict(
            unit="eV", method_profile=self.profile, method_version=self.table["method_version"],
            temperature_k=self.temperature, energy_reference=self.table["energy_reference"],
        ).items():
            if row.setdefault(key, value) != value:
                raise ValueError("vasp_static_context_mismatch:" + key)
        if "converged" not in row:
            row["converged"] = all(p["electronic_converged"] for p in (adsorbed, support, *references.values()))
            row["convergence_basis"] = "static_electronic_only"
        ledger = reference_ledger(row, references, {key: float(n) for key, n in refs.items()})
        if ledger:
            if "delta_reference_ev" in row or "reference_corrections" in row:
                raise ValueError("choose_shared_or_per_state_reference_correction")
            formulas = row.get("reference_formulas", {})
            if not isinstance(formulas, dict):
                raise ValueError("invalid_reference_formulas")
            # A chemical key (H2, CO, ...) already claims a composition.
            # Only fill missing non-formula aliases from the checked gas term.
            row["reference_formulas"] = dict(formulas)
            for key, item in ledger.items():
                try:
                    formula_counts(key, "not_a_formula")
                except ValueError:
                    row["reference_formulas"].setdefault(key, item["source"]["formula"])
            row["reference_corrections"] = ledger
            row["delta_reference_ev"] = math.fsum(item["signed_ev"] for item in ledger.values())
        evidence = row.get("evidence")
        if isinstance(evidence, str):
            evidence = [evidence]
        if "evidence" not in row and ledger and "vasp_adsorbate_harmonics" in row:
            evidence = []  # Both nonstatic terms bring their own source references.
        elif not isinstance(evidence, list) or not evidence:
            raise ValueError("vasp_free_energy_correction_evidence_required")
        evidence = [*evidence, *(item["source"]["evidence_ref"] for item in ledger.values())]
        points = [adsorbed, support, *references.values()]
        row["evidence"] = [*evidence, *(p["artifact_sha256"] for p in points)]
        if "vasp_adsorbate_harmonics" in row:
            self._harmonics(row, adsorbed)
        row["static_sources"] = dict(adsorbed=adsorbed, support=support, references=references)
        row["delta_static_ev"] = math.fsum([
            adsorbed["energy_ev"], -support["energy_ev"],
            *(float(n) * references[key]["energy_ev"] for key, n in refs.items()),
        ])
        return row

    def review_result(self, states: list[Record], unavailable: Record) -> Record:
        if self.target is None:
            return {}
        report: Record = dict(
            states={}, supports={}, target=self.target.model_dump(exclude_unset=True),
            scope="Static POSCAR candidates only. Verify PAWs, charge, spin, grid offsets, constraints and corrections. "
                  "Not relaxation, equivalence or authority to run. Re-read sources before preview.",
            preview_tool="vasp_input_bundle_compile",
        )
        for state in states:
            name = state["state_id"]
            if name not in self.pairs:
                report["states"][name] = dict(status="not_assessed", issue=unavailable.get(name))
                continue
            covered, support = self.pairs[name]
            system = support["system_ref"]
            issues = []
            if not same_surface_cell(covered["cell_ang"], support["cell_ang"]):
                issues.append("different_cell")
            try:
                counts = Counter(formula_counts(support["formula"], "support_formula"))
                counts.update(formula_counts(state.get("net_formula"), "net_formula"))
                if counts != formula_counts(covered["formula"], "covered_formula"):
                    issues.append("composition_mismatch")
            except ValueError as exc:
                issues.append(str(exc))
            for role, label, point, source in (
                ("states", name, covered, state["vasp_static"]),
                ("supports", system, support, self.table["supports"][system]),
            ):
                if label in report[role]:
                    continue
                poscar = self.poscars[json.dumps([source, False], sort_keys=True, allow_nan=False)]
                count = len(_read_single_vasp(io.StringIO(self.structures[point["geometry_hash"]])))
                blockers = list(issues)
                if role == "states" and state.get("charge") != 0:
                    blockers.append("neutral_state_unconfirmed")
                report[role][label] = self.target.review(point, poscar, count, blockers)
            if name in unavailable:
                report["states"][name]["issue"] = unavailable[name]
        return {"surface_review": report}

    def _poscar(self, result: Record) -> str:
        # Read exactly the POSCAR bound by the assessment, not a neighbouring
        # or later CONTCAR. Bind the composition check to the same byte digest.
        poscar = Path(result["input_dir"]) / "POSCAR"
        if poscar.is_symlink() or not poscar.resolve().is_relative_to(self.project):
            raise ValueError(f"vasp_{result['stage']}_input_path_changed")
        raw = poscar.read_bytes()
        geometry = hashlib.sha256(raw).hexdigest()
        if geometry != result["endpoint_structure"]["sha256"]:
            raise ValueError(f"vasp_{result['stage']}_poscar_changed")
        return raw.decode()

    def _harmonics(self, row: Record, adsorbed: Record) -> None:
        """Apply only the adsorbate F_vib, not a frequency-run energy or gas correction."""
        if "delta_frequency_ev" in row or "adsorbate_harmonics" in row:
            raise ValueError("choose_archive_or_manual_frequency_correction")
        method = dict(method_profile=self.profile, method_version=self.table["method_version"])
        result = self.assess(row.pop("vasp_adsorbate_harmonics"), method, "frequency")
        if result["status"] != "accepted" or result["blockers"]:
            raise ValueError("vasp_frequency_assessment_failed:" + ",".join(result["blockers"]))
        if (not result["endpoint_structure"]["matches_output_frame"]
                or not result["geometry"]["frequency_reference_verified"]
                or result["endpoint_identity"]["changes"]
                or not result["numerical_convergence"]["electronic"]):
            raise ValueError("vasp_frequency_reference_unverified")
        thermal = result["thermochemistry"]
        if not thermal or thermal["model"] != "ASE.HarmonicThermo.adsorbate":
            raise ValueError("vasp_adsorbate_harmonics_required")
        if thermal["imaginary_corrections"] or not same_evidence_value(row.setdefault("imaginary_modes", 0), 0):
            raise ValueError("vasp_frequency_minimum_not_verified")
        spec = result["assessed_spec"]
        for field, expected in {**method, "temperature_k": self.temperature}.items():
            if not same_evidence_value(spec.get(field), expected):
                raise ValueError("vasp_frequency_context_mismatch:" + field)
        for field in ("state_id", "system_ref", "charge", "multiplicity", "energy_reference",
                      "reference_state", "sites", "site", "adsorbate_indices_1based"):
            for source in (spec, adsorbed["energy_source"]):
                if field in source and not same_evidence_value(source[field], row.get(field)):
                    raise ValueError("vasp_frequency_context_mismatch:" + field)

        # Selective dynamics can differ between the two POSCARs. Match the
        # ordered atoms and undisplaced cell/positions with the native frame check.
        text = self._poscar(result)
        atoms = _read_single_vasp(io.StringIO(text))
        static = _read_single_vasp(io.StringIO(self.structures[adsorbed["geometry_hash"]]))
        frame = dict(cell_ang=static.cell.array, positions_direct=static.get_scaled_positions(wrap=False))
        if (static.get_chemical_symbols() != atoms.get_chemical_symbols()
                or frequency_reference_blockers(frame, text)):
            raise ValueError("vasp_frequency_static_geometry_mismatch")
        mask = poscar_mask_text(text, project_lattice=True)
        active = [i for i, flags in enumerate(mask, 1) if all(flags)]
        indices = row.get("adsorbate_indices_1based")
        issue = "vasp_frequency_requires_adsorbate_only_3n"
        if (not isinstance(indices, list) or any(type(i) is not int for i in indices)
                or sorted(indices) != active or 3 * len(active) != thermal["expected_modes"]
                or Counter(atoms[i - 1].symbol for i in active) != formula_counts(row["net_formula"], issue)):
            raise ValueError(issue)
        row["adsorbate_harmonics"] = dict(
            **thermal, **method, energy_unit="eV", active_indices_1based=active,
            origin=result["origin"], source_dir=str(Path(result["source_dir"]).relative_to(self.project)),
            artifact_sha256=result["summary"]["source_sha256"],
            geometry_hash=result["endpoint_structure"]["sha256"],
            static_geometry_hash=adsorbed["geometry_hash"],
            minimum_frequency_cm1=min(m["cm1"] for m in result["electronic"]["modes"]),
            low_frequency_treatment="harmonic_without_cutoff", scope="frozen_support_adsorbate_only",
            method_profile_source=result["method_profile_source"], warnings=result["warnings"],
        )
        row["delta_frequency_ev"] = thermal["frequency_correction_ev"]
        row["evidence"].append(thermal["correction_term"]["evidence_ref"])
