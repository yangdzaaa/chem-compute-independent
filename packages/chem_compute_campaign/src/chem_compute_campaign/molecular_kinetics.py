"""Unimolecular IRC-verified paths from molecular.reaction.v1."""

import math
import re
from collections import Counter
from typing import NotRequired, TypedDict

import numpy as np
from ase.data import atomic_numbers
from chem_compute_core.energy_evidence import energy_evidence_issue
from scipy.constants import (
    Avogadro,
    Boltzmann,
    Planck,
    R,
    atm,
    c,
    elementary_charge,
    physical_constants,
)
from scipy.special import logsumexp, softmax

from .bridge_thermochemistry import (
    EV_TO_KJ_MOL,
    checked_enthalpy,
    checked_gibbs_entropy,
    directional_enthalpy,
)
from .kinetic_handoff import eyring_pair, propagate_closed_network

EH = physical_constants["Hartree energy"][0]
KJ_PER_HARTREE = EH * Avogadro / 1000


def _check_source(record: object) -> None:
    if not isinstance(record, dict):
        raise ValueError("molecular_analysis_blocked")
    if issue := energy_evidence_issue(record):
        raise ValueError(f"molecular_analysis_blocked:{issue}")


def _check_molecular_record(record: object) -> None:
    # The molecular reader reports electronic in Hartree. In a periodic
    # receipt the same key contains a structured SCF assessment.
    if not isinstance(record, dict):
        raise ValueError("molecular_analysis_blocked")
    if type(record.get("electronic")) in (float, int):
        if not math.isfinite(record["electronic"]):
            raise ValueError("invalid_molecular_electronic_energy")
        _check_source({k: v for k, v in record.items() if k != "electronic"})
    else:
        _check_source(record)
    for key in ("segment", "energy_evidence", "frequency_evidence", "optimization"):
        if key in record:
            _check_source(record[key])


def _incomplete_reason(run, reason):
    """Name explicitly absent refinements without prescribing another TS search."""
    missing = [
        f"{row['species']}[{row['index']}]"
        for row in run.get("conformers", [])
        if isinstance(row, dict) and row.get("status") == "blocked"
        and row.get("reason") == "explicit_single_point_source_required"
        and row.get("species") and type(row.get("index")) is int
    ]
    return reason + (":explicit_single_point_source_required:" + ",".join(missing) if missing else "")


def _receipt(report):
    if "result" in report:
        if report.get("status") != "ok" or report.get("blockers"):
            raise ValueError("molecular_analysis_blocked")
        _check_source(report)
        report = report["result"]
    if report.get("schema_version") == "molecular.reaction.v1" and report.get("status") == "partial":
        raise ValueError(_incomplete_reason(report, "complete_molecular_analysis_required"))
    # A cycle collection may contain other, unsuccessful cases. Only the
    # explicitly selected, complete run supplies energies.
    if report.get("schema_version") == "molecular.cycles.v1" and report.get("status") == "partial":
        _check_source({k: v for k, v in report.items() if k != "status"})
    else:
        try:
            _check_source(report)
        except ValueError as exc:
            if report.get("schema_version") == "molecular.reaction.v1":
                raise ValueError(_incomplete_reason(report, str(exc))) from exc
            raise
    return report


def _cycle(report, case):
    matches = [run for run in report["runs"] if run["id"] == case]
    if len(matches) != 1 or not report["analysis_id"]:
        raise ValueError("one_complete_molecular_case_required")
    run = matches[0]
    if run["status"] != "complete":
        raise ValueError(_incomplete_reason(run, "one_complete_molecular_case_required"))
    energies = {}
    kinetic = []
    for row in run["reactions"]:
        _check_source(row)
        label = row["label"]
        coeff = Counter(row["products"])
        coeff.subtract(row["reactants"])
        if (
            row["status"] != "complete"
            or not label
            or label in energies
            or dict(coeff) != row["stoichiometry"]
            or any(
                type(v) is not int or v <= 0
                for side in ("reactants", "products")
                for v in row[side].values()
            )
        ):
            raise ValueError("invalid_cycle_stoichiometry")
        value = (
            math.fsum(v * run["ensembles"][k]["g_hartree"] for k, v in coeff.items())
            * EH
            * Avogadro
            / 1000
        )
        if not all(
            math.isclose(value, row[k], abs_tol=1e-6, rel_tol=0)
            for k in ("cycle_energy_kj_mol", "delta_g_kj_mol")
        ):
            raise ValueError("cycle_energy_mismatch")
        energies[label] = (coeff, value)
        if row.get("ts"):
            kinetic.append(row)
    covered = set()
    for closure in run["closures"]:
        if closure.get("status", "closed") != "closed":
            raise ValueError("nonclosing_thermochemical_cycle")
        _check_source({k: v for k, v in closure.items() if k != "status"})
        terms = closure["terms"]
        total = Counter()
        if len(terms) < 2 or any(type(w) is not int or not w for w in terms.values()):
            raise ValueError("signed_cycle_terms_required")
        for label, w in terms.items():
            total.update({k: v * w for k, v in energies[label][0].items()})
        residual = math.fsum(energies[k][1] * v for k, v in terms.items())
        if (
            any(total.values())
            or abs(residual) > 1e-6
            or not math.isclose(residual, closure["residual_kj_mol"], rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError("nonclosing_thermochemical_cycle")
        covered.update(terms)
    if not kinetic or any(r["label"] not in covered for r in run["reactions"] if not r.get("ts")):
        raise ValueError("missing_barrier_or_closure")
    return dict(run, reactions=kinetic), dict(
        case_id=case,
        analysis_id=report["analysis_id"],
        closures=run["closures"],
        kinetic_channels=[r["label"] for r in kinetic],
    )


def bind_thermal(data):
    """Transfer a verified conformer correction to an explicitly aligned electronic zero."""
    request = dict(data)
    binding = request.pop("molecular_thermal")
    _check_source(binding)
    receipt = _receipt(binding["report"])
    cycle = None
    if receipt["schema_version"] == "molecular.cycles.v1":
        receipt, cycle = _cycle(receipt, binding["case_id"])
    conditions = receipt["conditions"]
    if "required_environment" in binding and (
        not isinstance(binding["required_environment"], str)
        or not binding["required_environment"].strip()
        or binding["required_environment"] != conditions.get("environment")
    ):
        raise ValueError("molecular_environment_missing_or_mismatched")
    name = binding["species"]
    row = request["species"][name]
    targets = [r for r in receipt["conformers"] if r["species"] == name]
    ensemble = binding.get("conformer_ensemble", False)
    if type(ensemble) is not bool:
        raise ValueError("molecular_conformer_ensemble_flag_must_be_boolean")
    if ensemble:
        identities = [member.get("stationary_identity") for member in targets]
        if not (
            receipt.get("reader")
            and binding.get("required_environment")
            and all(isinstance(identity, str) and identity for identity in identities)
            and len(set(identities)) == len(targets)
        ):
            raise ValueError(
                "molecular_ensemble_requires_distinct_stationary_sources_and_environment"
            )
    segment = binding.get("segment_index")
    if "segment_index" in binding and (type(segment) is not int or segment < 0):
        raise ValueError("molecular_thermal_requires_nonnegative_segment_index")
    anchors = [
        member
        for member in targets
        if member["sha256"] == binding["sha256"]
        and (segment is None or member["segment_index"] == segment)
    ]
    if (
        len(anchors) != 1
        or (not ensemble and (len(targets) != 1 or anchors[0]["degeneracy"] != 1))
        or any(
            target["imaginary_cm1"]
            or "single_point" in target
            or row["charge"] != target["state"][0]
            for target in targets
        )
        or len({tuple(target["state"]) for target in targets}) != 1
        or row["sites"]
        or "g_ev" in row
        or binding.get("energy_kind", "electronic") != "electronic"
        or binding.get("applied_corrections")
        or row["temperature_k"] != conditions["temperature_k"]
        or row["reference_state"] != {"1atm": "gas-1atm", "1M": "solution-1M"}[conditions["target"]]
        or binding["formula"] != row["formula"]
        or binding["method_profile"] != row["method_profile"]
        or not binding["alignment_ref"]
    ):
        raise ValueError("molecular_reference_or_species_mismatch")
    (anchor,) = anchors
    names = sorted(
        {k for r in receipt["reactions"] for side in ("reactants", "products") for k in r[side]}
    )
    if name not in names:
        raise ValueError("molecular_species_not_in_reaction")
    from .open_kinetics import _kinetic_composition

    composition = _kinetic_composition(row["formula"])
    # IRC atom numbers encode nuclear charge, not mass. Keep D distinct in
    # the kinetic inventory and require mass evidence for an explicit D label.
    deuterium = composition.pop("D", 0)
    atoms = Counter({atomic_numbers[k]: v for k, v in composition.items()})
    if deuterium:
        atoms[1] += deuterium
    saddle_names = {
        r["ts"] for r in receipt["reactions"] if name in r["reactants"] or name in r["products"]
    }
    paths = [r["irc"] for r in receipt["conformers"] if r["species"] in saddle_names]
    checked_formula = bool(paths) and all("atomnos" in path for path in paths)
    if (receipt.get("reader") and not checked_formula) or any(
        Counter(path["atomnos"]) != atoms for path in paths if "atomnos" in path
    ):
        raise ValueError("molecular_irc_formula_mismatch")
    masses = anchor.get("isotope_masses_amu")
    if deuterium:
        if not checked_formula or masses is None:
            raise ValueError("deuterium_requires_mapped_molecular_isotopes")
        for saddle in receipt["conformers"]:
            if saddle["species"] not in saddle_names:
                continue
            numbers = saddle["irc"]["atomnos"]
            isotope = _isotope_masses(saddle.get("isotope_masses_amu"), len(numbers))
            hydrogen = [m for z, m in zip(numbers, isotope, strict=True) if z == 1]
            expected = [1.007825] * composition.get("H", 0) + [2.014102] * deuterium
            if not _same_isotope_masses(sorted(hydrogen), expected):
                raise ValueError("molecular_thermal_deuterium_count_mismatch")
    if "isotope_masses_amu" in binding or any("isotope_masses_amu" in r for r in targets):
        count = atoms.total()
        aligned = _mapped_isotope_masses(binding, count)
        stationary = _isotope_masses(masses, count)
        if not _same_isotope_masses(stationary, aligned) or any(
            not _same_isotope_masses(
                stationary, _isotope_masses(target.get("isotope_masses_amu"), count)
            )
            for target in targets
        ):
            raise ValueError("molecular_thermal_isotope_alignment_mismatch")
    thermal = molecular_transient(
        dict(
            molecular=binding["report"],
            initial={k: float(k == name) for k in names},
            time_s=0.0,
            **{
                key: binding[key]
                for key in (
                    "case_id",
                    "enthalpy_evidence",
                    "gibbs_entropy_evidence",
                )
                if key in binding
            },
        ),
        validate_only=True,
    )
    ensemble_g = receipt["ensembles"][name]["g_hartree"]
    correction = (ensemble_g - anchor["electronic_hartree"]) * EH / elementary_charge
    request["species"] = {
        **request["species"],
        name: dict(row, g_ev=binding["aligned_electronic_ev"] + correction),
    }
    enthalpy = thermal.get("standard_enthalpies_kj_mol", {}).get(name)
    entropy = thermal.get("standard_entropies_j_mol_k", {}).get(name)
    return request, dict(
        species=name,
        cycle=thermal.get("cycle", cycle),
        aligned_electronic_ev=binding["aligned_electronic_ev"],
        components_ev=dict(
            thermal_correction=anchor["thermal_correction_hartree"] * EH / elementary_charge,
            standard_shift=anchor["standard_shift_hartree"] * EH / elementary_charge,
            qh_shift=anchor["qh_shift_hartree"] * EH / elementary_charge,
            bsse=anchor["bsse_hartree"] * EH / elementary_charge,
            rotor=_rotor_shift(anchor, conditions) * EH / elementary_charge,
            **(
                {
                    "ensemble_minus_anchor_gibbs": (ensemble_g - anchor["g_hartree"])
                    * EH
                    / elementary_charge
                }
                if ensemble
                else {}
            ),
        ),
        rotor_evidence=_rotor_record(anchor),
        **(
            {
                "conformer_ensemble": [
                    dict(
                        sha256=target["sha256"],
                        segment_index=target["segment_index"],
                        degeneracy=target["degeneracy"],
                        stationary_identity=target["stationary_identity"],
                    )
                    for target in targets
                ]
            }
            if ensemble
            else {}
        ),
        molecular_formula_verified=checked_formula,
        isotope_evidence_status="aligned" if masses is not None else "not_verified",
        **({"isotope_masses_amu": masses} if masses is not None else {}),
        analysis_id=receipt["analysis_id"],
        conditions=conditions,
        correction_ev=correction,
        standard_gibbs_ev=request["species"][name]["g_ev"],
        standard_enthalpy_ev=(
            binding["aligned_electronic_ev"]
            + (enthalpy - anchor["electronic_hartree"] * KJ_PER_HARTREE) / EV_TO_KJ_MOL
            if enthalpy is not None
            else None
        ),
        standard_entropy_ev_per_k=(
            entropy / (1000 * EV_TO_KJ_MOL) if entropy is not None else None
        ),
        thermal_sources=thermal.get("thermal_sources", {}).get(name),
        alignment_ref=binding["alignment_ref"],
        sha256=binding["sha256"],
        segment_index=anchor["segment_index"],
    )


def _rotor_record(row):
    return row.get("integrated_rotor") or row.get("external_rotor")


def _rotor_shift(row, conditions):
    external, integrated = row.get("external_rotor"), row.get("integrated_rotor")
    if external is None and integrated is None:
        return 0.0
    rotor = _rotor_record(row)
    index = rotor["mode_index"]
    frequency = rotor["frequency_cm1"]
    temperature = conditions["temperature_k"]
    if (
        (external is not None and integrated is not None)
        or conditions.get("rrho_confirmed") is not True
        or "qh_cutoff_cm1" in conditions
        or row["qh_shift_hartree"] != 0
        or rotor["temperature_k"] != temperature
        or rotor["stationary_sha256"] != row["sha256"]
        or rotor["segment_index"] != row["segment_index"]
        or not re.fullmatch(r"[0-9a-f]{64}", rotor["scan_sha256"])
        or rotor["scan_sha256"] == row["sha256"]
        or not rotor["scan_path"]
        or not rotor["method"]
        or type(index) is not int
        or not 0 <= index < len(row["frequencies_cm1"])
        or not math.isfinite(frequency)
        or frequency <= 0
        or row["frequencies_cm1"][index] != frequency
        or not 0 < row["scan_max_step_deg"] < 360
        or not math.isfinite(row["scan_closure_kj_mol"])
    ):
        raise ValueError("inconsistent_rotor_evidence")
    delta = rotor["replacement_minus_rrho_kj_mol"] / KJ_PER_HARTREE
    if not math.isfinite(delta):
        raise ValueError("inconsistent_rotor_energy")
    if external is not None:
        if rotor.get("model", "external") != "external":
            raise ValueError("inconsistent_rotor_model")
        return delta
    x = Planck * c * 100 * frequency / (Boltzmann * temperature)
    log_rrho = -x / 2 - math.log(-math.expm1(-x))
    log_rotor = rotor["log_q_rotor"]
    predicted = -(R * temperature / 1000) * (log_rotor - log_rrho) / KJ_PER_HARTREE
    if (
        rotor["model"] != "classical_1d_v1"
        or any(
            rotor[k].casefold() != conditions[k].casefold()
            for k in ("method", "basis", "environment")
        )
        or rotor["separate_conformer_wells"] is not False
        or not math.isfinite(rotor["moment_amu_angstrom2"])
        or rotor["moment_amu_angstrom2"] <= 0
        or type(rotor["symmetry_number"]) is not int
        or rotor["symmetry_number"] <= 0
        or abs(row["scan_closure_kj_mol"]) > 0.5
        or row["scan_max_step_deg"] > 30
        or not 0 <= rotor["reference_offset_kj_mol"] <= 0.5
        or not math.isclose(rotor["log_q_rrho"], log_rrho, rel_tol=0, abs_tol=1e-9)
        or not math.isclose(delta, predicted, rel_tol=0, abs_tol=1e-10)
        or not math.isclose(
            delta, rotor["replacement_minus_rrho_hartree"], rel_tol=0, abs_tol=1e-10
        )
    ):
        raise ValueError("inconsistent_integrated_rotor")
    return delta


def _electronic_shift(row, conditions):
    model = conditions.get("single_point_model")
    point = row.get("single_point")
    if model is None and point is None and "electronic_shift_hartree" not in row:
        return 0.0
    if point is not None:
        _check_molecular_record(point)
    if (
        not model
        or not point
        or row.get("energy_scope") != "molecular"
        or row["bsse_hartree"] != 0
        or any(point[k] != model[k] for k in ("method", "basis", "environment"))
        or point["state"] != row["state"]
        or not point["sha256"]
        or point["sha256"] == row["sha256"]
        or not 0 <= row["single_point_rmsd_angstrom"] <= model["max_rmsd_angstrom"]
    ):
        raise ValueError("inconsistent_single_point_evidence")
    delta = point["energy_hartree"] - row["electronic_hartree"]
    if not math.isfinite(delta) or not math.isclose(
        delta, row["electronic_shift_hartree"], rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("inconsistent_single_point_energy")
    return delta


def _same_isotope_masses(left, right):
    return len(left) == len(right) and all(
        math.isclose(a, b, rel_tol=0, abs_tol=0.02) for a, b in zip(left, right, strict=True)
    )


def _isotope_masses(masses, count):
    if (
        not isinstance(masses, list)
        or len(masses) != count
        or any(type(m) not in (int, float) or not math.isfinite(m) or m <= 0 for m in masses)
    ):
        raise ValueError("missing_or_invalid_molecular_isotope_evidence")
    return masses


def _isotope_atom_map(order, count):
    if (
        not isinstance(order, list)
        or any(type(index) is not int for index in order)
        or sorted(order) != list(range(count))
    ):
        raise ValueError("invalid_molecular_isotope_atom_map")
    return order


def _mapped_isotope_masses(record, count):
    masses = _isotope_masses(record.get("isotope_masses_amu"), count)
    order = _isotope_atom_map(record.get("atom_map", list(range(count))), count)
    return [masses[index] for index in order]


def _check_isotope_path(path, saddle, endpoints, sources):
    count = len(path["atomnos"])
    mapped = _isotope_masses(saddle.get("isotope_masses_amu"), count)
    for role in ("forward", "reverse", "reactant", "product"):
        record = path["records"][role]
        if not _same_isotope_masses(mapped, _mapped_isotope_masses(record, count)):
            raise ValueError(f"molecular_irc_isotope_mismatch:{role}")
    for role, endpoint in endpoints.items():
        expected = _mapped_isotope_masses(path["records"][role], count)
        # Both receipts refer to the same output segment but may use different atom maps.
        actual = _isotope_masses(endpoint.get("isotope_masses_amu"), count)
        station_order = _isotope_atom_map(endpoint.get("atom_map", list(range(count))), count)
        by_original_index = dict(zip(station_order, actual, strict=True))
        reordered = [by_original_index[index] for index in path["records"][role]["atom_map"]]
        if not _same_isotope_masses(expected, reordered) or any(
            not _same_isotope_masses(
                actual, _isotope_masses(member.get("isotope_masses_amu"), count)
            )
            for member in sources[endpoint["species"]]
        ):
            raise ValueError(f"molecular_stationary_isotope_mismatch:{role}")


def _check_molecular_modes(row, *, saddle):
    """Check the signed wavenumbers and optional zero-based producer records."""
    imaginary = row.get("imaginary_cm1")
    if (
        not isinstance(imaginary, list)
        or len(imaginary) != int(saddle)
        or any(type(v) not in (int, float) or not math.isfinite(v) or v >= 0 for v in imaginary)
    ):
        raise ValueError("unverified_saddle" if saddle else "unverified_molecular_minimum")
    indices = None
    if "frequencies_cm1" in row:
        spectrum = row["frequencies_cm1"]
        count = row.get("expected_mode_count")
        if (
            not isinstance(spectrum, list)
            or not spectrum
            or (count is not None and (type(count) is not int or count != len(spectrum)))
            or any(type(v) not in (int, float) or not math.isfinite(v) or v == 0 for v in spectrum)
        ):
            raise ValueError("invalid_molecular_spectrum")
        indices = [i for i, value in enumerate(spectrum) if value < 0]
        if [spectrum[i] for i in indices] != imaginary:
            raise ValueError("molecular_imaginary_mode_mismatch")
    if "imaginary_modes" in row:
        modes = row["imaginary_modes"]
        if not isinstance(modes, list) or len(modes) != len(imaginary):
            raise ValueError("molecular_imaginary_mode_mismatch")
        if saddle:
            mode = modes[0]
            if (
                not isinstance(mode, dict)
                or type(mode.get("mode_index")) is not int
                or mode["mode_index"] < 0
                or (indices is not None and [mode["mode_index"]] != indices)
                or mode.get("frequency_cm1") != imaginary[0]
            ):
                raise ValueError("molecular_imaginary_mode_mismatch")


class _Endpoint(TypedDict):
    sha256: str
    segment: dict[str, int]
    electronic: NotRequired[float]


class _IRC(TypedDict):
    status: str
    records: dict[str, _Endpoint]


class _Conformer(TypedDict):
    species: str
    sha256: str
    segment_index: int
    status: str
    state: list[int]
    degeneracy: int
    imaginary_cm1: list[float]
    observed_temperature_k: NotRequired[float]
    observed_pressure_atm: NotRequired[float]
    standard_shift_hartree: float
    printed_g_hartree: float
    electronic_hartree: float
    thermal_correction_hartree: float
    g_hartree: float
    qh_shift_hartree: float
    bsse_hartree: float
    irc: NotRequired[_IRC]


def _rate_source_review(report):
    """Carry existing log pins for an optional project review. Never open a receipt path."""
    engine = report.get("engine")
    if not report.get("reader") or engine not in ("gaussian", "orca"):
        return {}
    level = "SCF" if engine == "gaussian" else "FINAL"
    logs = {}
    for row in report["conformers"]:
        irc = row.get("irc")
        records = irc.get("records") if isinstance(irc, dict) else None
        for record in (row, *(records.values() if isinstance(records, dict) else ())):
            if not isinstance(record, dict):
                continue
            for field, source in (("stationary", record), ("optimization", record.get("optimization")),
                                  ("single_point", record.get("single_point"))):
                if not isinstance(source, dict):
                    continue
                path, digest = source.get("path"), source.get("sha256")
                if not isinstance(path, str) or not path or not isinstance(digest, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", digest
                ):
                    continue
                segment = source.get("segment")
                index = segment.get("segment_index") if isinstance(segment, dict) else source.get("segment_index")
                model = source.get("method") if field == "single_point" else level
                if type(index) is not int or index < 0 or not isinstance(model, str) or not model:
                    continue
                logs[path, digest, index, model] = dict(
                    engine=engine, path=path, expected_sha256=digest, segment_index=index, level=model,
                )
    return dict(source_review=dict(
        current_files="not_checked", scope="recorded_molecular_logs_only", sources=list(logs.values()),
    ))


def molecular_transient(data, *, validate_only=False):
    report = _receipt(data["molecular"])
    if report["schema_version"] == "molecular.cycles.v1":
        request = dict(data)
        request["molecular"], audit = _cycle(report, request.pop("case_id"))
        result = molecular_transient(request, validate_only=validate_only)
        if enthalpies := result.get("standard_enthalpies_kj_mol"):
            full_run = next(row for row in report["runs"] if row["id"] == audit["case_id"])
            changes = {
                row["label"]: math.fsum(
                    count * enthalpies[name] for name, count in row["stoichiometry"].items()
                )
                for row in full_run["reactions"]
            }
            residuals = [
                math.fsum(changes[name] * count for name, count in closure["terms"].items())
                for closure in audit["closures"]
            ]
            if any(abs(value) > 1e-6 for value in residuals):
                raise ValueError("nonclosing_enthalpy_cycle")
            audit.update(
                reaction_enthalpies_kj_mol=changes, enthalpy_closure_residuals_kj_mol=residuals
            )
        return dict(result, cycle=audit)
    c = report["conditions"]
    t = c["temperature_k"]
    if (
        set(data) - {"enthalpy_evidence", "gibbs_entropy_evidence"}
        != {"initial", "time_s", "molecular"}
        or report["schema_version"] != "molecular.reaction.v1"
        or report["status"] != "complete"
        or not report["analysis_id"]
        or not report["reactions"]
        or type(t) not in (int, float)
        or not math.isfinite(t)
        or t <= 0
        or type(data["time_s"]) not in (int, float)
        or not math.isfinite(data["time_s"])
        or (not validate_only and data["time_s"] <= 0)
        or {c["target"], c["reference"]} - {"1atm", "1M"}
    ):
        raise ValueError("complete_molecular_analysis_required")
    rt = Boltzmann * t / EH
    equivalent_pressure = R * t * 1000 / atm
    shift = rt * math.log(equivalent_pressure) * ((c["target"] == "1M") - (c["reference"] == "1M"))
    pressure = 1.0 if c["reference"] == "1atm" else equivalent_pressure
    pressure_tol = 1e-4 if c["reference"] == "1atm" else 5e-3
    initial = data["initial"]
    idx = {k: i for i, k in enumerate(initial)}
    if (
        not all(type(v) in (int, float) and 0 <= v <= 1 for v in initial.values())
        or abs(sum(initial.values()) - 1) > 1e-10
    ):
        raise ValueError("invalid_molecular_fractions")
    energies = {}
    sources = {}
    seen = set()
    producer_enthalpies = report.get("enthalpy_evidence")
    if producer_enthalpies is not None and report.get("enthalpy_evidence_status") != "complete":
        raise ValueError("invalid_molecular_producer_enthalpy_status")
    if (
        producer_enthalpies is not None
        and "enthalpy_evidence" in data
        and data["enthalpy_evidence"] != producer_enthalpies
    ):
        raise ValueError("conflicting_molecular_enthalpy_sources")
    input_enthalpies = data.get("enthalpy_evidence", producer_enthalpies)
    input_thermal = data.get("gibbs_entropy_evidence")
    enthalpies = {}
    entropies = {}
    thermal_sources = {}
    if (input_enthalpies is not None or "enthalpy_evidence" in data) and not isinstance(
        input_enthalpies, dict
    ):
        raise ValueError("enthalpy_evidence_by_conformer_source_required")
    if "gibbs_entropy_evidence" in data and (
        not isinstance(input_thermal, dict) or input_enthalpies is None
    ):
        raise ValueError("independent_gibbs_entropy_requires_complete_enthalpy_evidence")
    by_species: dict[str, list[_Conformer]] = {}
    for conformer in report["conformers"]:
        by_species.setdefault(conformer["species"], []).append(conformer)
    if by_species.keys() != report["ensembles"].keys():
        raise ValueError("incomplete_ensemble")
    for name, entry in report["ensembles"].items():
        _check_source(entry)
        rows = by_species[name]
        if (
            entry["status"] != "complete"
            or type(entry["requested"]) is not int
            or type(entry["used"]) is not int
            or not len(rows) == entry["requested"] == entry["used"]
        ):
            raise ValueError("incomplete_ensemble")
        origin = rows[0]["g_hartree"]
        terms, state_enthalpies, state_entropies = [], [], []
        for row in rows:
            _check_molecular_record(row)
            key = (row["sha256"], row["segment_index"])
            state = row["state"]
            if (
                key in seen
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or not isinstance(state, list)
                or len(state) != 2
                or any(type(v) is not int for v in state)
                or state[1] < 1
                or state != rows[0]["state"]
                or row["status"] != "used"
                or type(row["segment_index"]) is not int
                or row["segment_index"] < 0
                or type(row["degeneracy"]) is not int
                or row["degeneracy"] < 1
            ):
                raise ValueError("invalid_conformer_source")
            seen.add(key)
            g = row["printed_g_hartree"]
            has_observed_state = any(
                k in row for k in ("observed_pressure_atm", "observed_temperature_k")
            )
            if (report.get("reader") or has_observed_state) and (
                type(row["observed_temperature_k"]) not in (int, float)
                or type(row["observed_pressure_atm"]) not in (int, float)
                or not math.isclose(row["observed_temperature_k"], t, rel_tol=0, abs_tol=1e-3)
                or not math.isclose(
                    row["observed_pressure_atm"], pressure, rel_tol=0, abs_tol=pressure_tol
                )
            ):
                raise ValueError("molecular_observed_standard_state_mismatch")
            electronic_shift = _electronic_shift(row, c)
            rotor_shift = _rotor_shift(row, c)
            if (
                any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in (
                        row["standard_shift_hartree"], row["printed_g_hartree"],
                        row["electronic_hartree"], row["thermal_correction_hartree"],
                        row["g_hartree"], row["qh_shift_hartree"], row["bsse_hartree"],
                    )
                )
                or not math.isclose(row["standard_shift_hartree"], shift, abs_tol=1e-10)
                or not math.isclose(
                    g,
                    row["electronic_hartree"] + row["thermal_correction_hartree"],
                    rel_tol=0,
                    abs_tol=1e-9,
                )
                or not math.isclose(
                    row["g_hartree"],
                    g
                    + shift
                    + row["qh_shift_hartree"]
                    + row["bsse_hartree"]
                    + electronic_shift
                    + rotor_shift,
                    rel_tol=0,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError("inconsistent_thermal_components")
            terms.append(math.log(row["degeneracy"]) - (row["g_hartree"] - origin) / rt)
            if input_enthalpies is not None:
                digest = row["sha256"]
                segment = str(row["segment_index"])
                evidence = input_enthalpies.get(digest, {}).get(segment)
                electronic = row["electronic_hartree"] + electronic_shift
                if (rotor_shift or row["qh_shift_hartree"]) and (
                    not isinstance(evidence, dict) or "components" in evidence
                ):
                    raise ValueError("modified_thermal_model_requires_independent_total_enthalpy")
                state_enthalpies.append(
                    checked_enthalpy(
                        evidence,
                        temperature=t,
                        reference=c["target"],
                        source=digest,
                        electronic_kj_mol=electronic * KJ_PER_HARTREE,
                    )
                )
                source = dict(
                    sha256=digest,
                    segment_index=row["segment_index"],
                    enthalpy=evidence["evidence_ref"],
                )
                if input_thermal is not None:
                    pair = input_thermal.get(digest, {}).get(segment)
                    if not isinstance(pair, dict) or set(pair) != {"gibbs", "entropy"}:
                        raise ValueError("gibbs_entropy_evidence_required_per_conformer")
                    state_entropies.append(
                        checked_gibbs_entropy(
                            pair,
                            state_enthalpies[-1],
                            temperature=t,
                            reference=c["target"],
                            source=digest,
                            gibbs=row["g_hartree"] * KJ_PER_HARTREE,
                        )
                    )
                    source.update(
                        gibbs=pair["gibbs"]["evidence_ref"],
                        entropy=pair["entropy"]["evidence_ref"],
                    )
                thermal_sources.setdefault(name, []).append(source)
        energies[name] = float(origin - rt * logsumexp(terms))
        if type(entry["g_hartree"]) not in (int, float) or not math.isclose(
            energies[name], entry["g_hartree"], rel_tol=0, abs_tol=1e-9
        ):
            raise ValueError("inconsistent_ensemble_energy")
        sources[name] = rows
        if input_enthalpies is not None:
            weights = softmax(terms)
            enthalpies[name] = math.fsum(weights * state_enthalpies)
            if input_thermal is not None:
                # The mixing term includes each member's physical degeneracy exactly once.
                mixing = -R * math.fsum(
                    w * (math.log(w) - math.log(row["degeneracy"]))
                    for w, row in zip(weights, rows, strict=True)
                    if w > 0
                )
                entropy = math.fsum(weights * state_entropies) + mixing
                if not math.isclose(
                    enthalpies[name] - t * entropy / 1000,
                    energies[name] * KJ_PER_HARTREE,
                    abs_tol=1e-4,
                    rel_tol=0,
                ):
                    raise ValueError("ensemble_thermal_closure_failed")
                entropies[name] = entropy
    if input_enthalpies is not None and {
        (digest, segment) for digest, segments in input_enthalpies.items() for segment in segments
    } != {(digest, str(segment)) for digest, segment in seen}:
        raise ValueError("enthalpy_sources_must_match_molecular_conformers")
    if input_thermal is not None and {
        (digest, segment) for digest, segments in input_thermal.items() for segment in segments
    } != {(digest, str(segment)) for digest, segment in seen}:
        raise ValueError("gibbs_entropy_sources_must_match_molecular_conformers")
    generator = np.zeros((len(idx), len(idx)))
    rates = []
    saddles = set()
    saddle_origins = {}
    for r in report["reactions"]:
        _check_source(r)
        if (
            r["status"] != "complete"
            or list(r["reactants"].values()) != [1]
            or list(r["products"].values()) != [1]
            or any(type(v) is not int for side in ("reactants", "products") for v in r[side].values())
        ):
            raise ValueError("complete_unimolecular_step_required")
        a, b, ts = next(iter(r["reactants"])), next(iter(r["products"])), r["ts"]
        if (
            a == b
            or ts in saddles
            or ts in idx
            or len({x["state"][0] for n in (a, b, ts) for x in sources[n]}) != 1
        ):
            raise ValueError("invalid_molecular_step")
        saddles.add(ts)
        for endpoint in (a, b):
            for minimum in sources[endpoint]:
                _check_molecular_modes(minimum, saddle=False)
        check_isotopes = any(
            "isotope_masses_amu" in row for key in (a, b, ts) for row in sources[key]
        )
        for row in sources[ts]:
            _check_molecular_modes(row, saddle=True)
            if row["irc"]["status"] != "matched":
                raise ValueError("unverified_saddle")
            # Matching the endpoint hashes does not repair a failed IRC segment.
            _check_source({k: v for k, v in row["irc"].items() if k != "status"})
            for record in row["irc"]["records"].values():
                _check_molecular_record(record)
            endpoints = {}
            for side, key in (("reactant", a), ("product", b)):
                end = row["irc"]["records"][side]
                if type(end["segment"]["segment_index"]) is not int:
                    raise ValueError("irc_endpoint_mismatch")
                matched = next(
                    (
                        x
                        for x in sources[key]
                        if not x["imaginary_cm1"]
                        and x["sha256"] == end["sha256"]
                        and x["segment_index"] == end["segment"]["segment_index"]
                    ),
                    None,
                )
                if matched is None or (
                    type(end.get("electronic")) in (int, float)
                    and end["electronic"] != matched["electronic_hartree"]
                ):
                    raise ValueError("irc_endpoint_mismatch")
                endpoints[side] = matched
            if check_isotopes:
                _check_isotope_path(row["irc"], row, endpoints, sources)
            # A different SP correction or label is not an independent path.
            # Require an exact positive match, never infer duplication from
            # shared endpoints, an empirical formula or equal energies.
            identity = row.get("stationary_identity")
            records = row["irc"]["records"]
            if identity and "forward" in records and "reverse" in records:
                origins = [
                    (records[key].get("sha256"), records[key].get("segment", {}).get("segment_index"))
                    for key in ("forward", "reverse", "reactant", "product")
                ]
                if all(digest and type(index) is int for digest, index in origins):
                    key = (identity, tuple(sorted(origins[:2])), tuple(sorted(origins[2:])))
                    previous = saddle_origins.setdefault(key, ts)
                    if previous != ts:
                        raise ValueError(f"duplicate_stationary_irc_channel:{previous}:{ts}")
        fwd, rev = [(energies[ts] - energies[n]) * EH / elementary_charge for n in (a, b)]
        for field, value in (
            ("forward_barrier", fwd),
            ("reverse_barrier", rev),
            ("delta_g", fwd - rev),
        ):
            if type(r[field + "_kj_mol"]) not in (int, float) or not math.isclose(
                r[field + "_kj_mol"], value * elementary_charge * Avogadro / 1000, abs_tol=1e-6
            ):
                raise ValueError("inconsistent_reaction_energy")
        forward, reverse = eyring_pair(Boltzmann * t, fwd, rev)
        i, j = idx[a], idx[b]
        generator[[i, j], i] += [-forward, forward]
        generator[[i, j], j] += [reverse, -reverse]
        rates.append(
            dict(
                reactant=a,
                product=b,
                ts=ts,
                forward_barrier_ev=fwd,
                reverse_barrier_ev=rev,
                forward_s_inv=forward,
                reverse_s_inv=reverse,
                reaction_ev=fwd - rev,
                **(
                    directional_enthalpy(enthalpies[a], enthalpies[ts], enthalpies[b])
                    if enthalpies
                    else dict(
                        reaction_enthalpy_kj_mol=None,
                        reaction_enthalpy_status="independent_enthalpy_evidence_unavailable",
                    )
                ),
                **(
                    {"isotope_evidence": "mapped_stationary_and_bidirectional_irc"}
                    if check_isotopes
                    else {}
                ),
            )
        )
    if set(idx) != {r[k] for r in rates for k in ("reactant", "product")}:
        raise ValueError("molecular_species_mismatch")
    thermal = dict(
        **(
            {"standard_enthalpies_kj_mol": enthalpies, "thermal_sources": thermal_sources}
            if enthalpies
            else {}
        ),
        **(
            {
                "standard_entropies_j_mol_k": entropies,
                "standard_gibbs_kj_mol": {k: v * KJ_PER_HARTREE for k, v in energies.items()},
            }
            if entropies
            else {}
        ),
    )
    if validate_only:
        return thermal
    x, propagation = propagate_closed_network(generator, data["time_s"], np.array(list(initial.values())))
    if not np.isfinite(x).all() or min(x) < -1e-12 or abs(sum(x) - 1) > 1e-8:
        raise ValueError("molecular_balance_failure")
    return dict(
        kind="prediction",
        analysis_id=report["analysis_id"],
        propagation=propagation,
        conditions=c,
        rates=rates,
        time_s=data["time_s"],
        fractions=dict(zip(idx, x.tolist(), strict=True)),
        residual_s_inv=float(max(abs(generator @ x))),
        **_rate_source_review(report),
        **thermal,
    )
