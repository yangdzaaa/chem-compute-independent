"""Bind explicit VASP static and local frequency sources to signed adsorption free-energy rows."""

import hashlib
import io
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from chem_compute_core.energy_evidence import same_evidence_value
from chem_compute_vasp.calculation_analysis import (
    _read_single_vasp,
    _reference_coefficients,
    frequency_reference_blockers,
)
from chem_compute_vasp.force_metrics import poscar_mask_text

from .free_energy_checks import formula_counts, reference_ledger

Record = dict[str, Any]


_SURFACE_TAGS = ("ENCUT", "ISPIN", "LSORBIT", "LNONCOLLINEAR")


def _check_surface_settings(points: list[Record]) -> None:
    """Flag direct reuse, not whether a converged alternative could be justified."""
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches

    groups: dict[str, dict[str, str]] = {}
    for point in points:
        review = point.get("surface_settings")
        if not review:
            continue
        if not isinstance(review, dict):
            raise ValueError("invalid_che_surface_settings")
        # Only the same support in the same cell under one declared protocol.
        identity = [point.get(k) for k in ("system_ref", "method_profile", "method_version", "cell_ang")]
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
        for tag in (*_SURFACE_TAGS, "mesh"):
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


class StaticArchive:
    """One request, one project and energy convention. Never cache across requests."""

    def __init__(self, request: Record, assess: Callable[[Record, Record, str], Record]) -> None:
        self.project = Path(request["project_root"]).expanduser().resolve()
        self.table = request["vasp_sources"]
        self.profile = request["method_profile"]
        self.temperature = request["temperature_k"]
        self.che = "che_profile" in request
        self.coverage = "coverage_series" in request.get("che_profile", {})
        self.assess = assess
        self.cache: dict[str, Record] = {}
        self.structures: dict[str, str] = {}

    def _interface(self, result: Record) -> tuple[Record, Record]:
        """Keep only explicit surface controls; bind any second read to the assessed bytes."""
        from chem_compute_core.log_stream import scan_text_log
        from chem_compute_vasp.calculation_analysis import collect_outcar_method, incar_values
        from chem_compute_vasp.periodic_sampling import OutcarGrid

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
        adsorbed = dict(self._read(row.pop("vasp_static")), state_id=name, system_ref=system)
        support = dict(self._read(self.table["supports"][system]), system_ref=system)
        if self.che:
            check_che_interfaces([adsorbed, support])
        references = {}
        for key in refs:
            location = self.table["references"][key]
            if not isinstance(location, dict):
                raise ValueError("invalid_reference_source:" + key)
            source = {k: v for k, v in location.items() if k != "thermal_correction"}
            references[key] = dict(self._read(source, gas=True), state_id=key)
            if "thermal_correction" in location:
                references[key]["thermal_correction"] = location["thermal_correction"]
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
