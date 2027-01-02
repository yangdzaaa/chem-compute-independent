from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import TypeGuard

from chem_compute_core.energy_evidence import (
    energy_evidence_issue,
    energy_source_layers,
    same_evidence_value,
    species_metric_issue,
)
from chem_compute_core.file_output import write_new_text
from chem_mcp_shared import JsonDict, ToolSpec, object_schema

HARTREE_TO_KJMOL = 2625.49962
ISOTOPE_CASE_ERRORS = (ValueError, KeyError, TypeError, IndexError, ArithmeticError)


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            "reaction_profile_profile",
            "Return reaction-profile boundaries.",
            object_schema({}),
            reaction_profile_profile,
        ),
        ToolSpec(
            "reaction_profile_from_gaussian_gates",
            "Build a reaction profile from Gaussian gate records.",
            profile_schema(),
            reaction_profile_from_gaussian_gates,
        ),
        ToolSpec(
            "reaction_profile_energy_table",
            "Compute relative energy table.",
            profile_schema(),
            reaction_profile_energy_table,
        ),
        ToolSpec(
            "reaction_profile_isotope_rates",
            "氢氘动力学同位素效应 H/D KIE: 换氘或氘代引起的单步反应速率比。"
            "先用 visualization_molecular_analysis 的 reaction_free_energies 核对两套 cases。"
            "Compare forward and reverse Eyring rates from matching isotope cases of a "
            "reaction_free_energies batch, optionally with ensemble-weighted Wigner correction. "
            "Report harmonic ZPE separately for complete single-conformer channels.",
            object_schema({
                "molecular": {"type": "object", "description": "The molecular.cycles.v1 report."},
                "rate_model": {
                    "type": "string",
                    "enum": ["classical_eyring", "wigner"],
                    "default": "classical_eyring",
                    "description": (
                        "Classical Eyring by default. Wigner applies the low-order "
                        "1 + (h c nu_imag / kT)^2 / 24 correction only within the "
                        "explicit frequency and dimensionless-frequency bounds."
                    ),
                },
                "wigner_max_imaginary_cm1": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1000,
                    "default": 1000,
                    "description": "Upper bound for |imaginary TS frequency| in cm^-1.",
                },
                "wigner_max_dimensionless_frequency": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 2,
                    "default": 2,
                    "description": "Upper bound for h c |nu_imag|/(k T) in the low-order expansion.",
                },
                "pairs": {
                    "type": "array", "minItems": 1, "maxItems": 16,
                    "items": object_schema({
                        "numerator": {"type": "string", "minLength": 1},
                        "denominator": {"type": "string", "minLength": 1},
                    }, required=["numerator", "denominator"]),
                },
            }, required=["molecular", "pairs"]),
            reaction_profile_isotope_rates,
        ),
        ToolSpec(
            "reaction_profile_missing_nodes",
            "List shared references, distinguishing states and missing controls. distinct_barrier_priority "
            "counts hypothesis pairs distinguished by absent barrier records, not supplied records pending review. "
            "Node completeness does not assign mechanism.",
            profile_schema(
                {
                    "hypotheses": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "description": "Name states and references for each pathway. Use distinct evidence "
                            "labels for barriers, solvation and experimental controls. Each requires "
                            "verified=true and a nonblank evidence_ref. A label can serve the same role "
                            "in several hypotheses. For a TS log include completed optimization, a "
                            "single imaginary frequency and the matched bidirectional irc receipt. "
                            "Inspect barrier_issues before requesting new evidence.",
                            "required": ["name", "required_labels"],
                            "properties": {
                                "name": {"type": "string", "minLength": 1},
                                **{
                                    key: {
                                        "type": "array",
                                        "items": {"type": "string", "minLength": 1},
                                    }
                                    for key in (
                                        "required_labels",
                                        "references",
                                        "barriers",
                                        "solvation",
                                        "controls",
                                        "missing_evidence",
                                    )
                                },
                            },
                        },
                    },
                }
            ),
            reaction_profile_missing_nodes,
        ),
        ToolSpec(
            "reaction_profile_plot_data",
            "Export plot-ready reaction-profile XY data.",
            profile_schema({"output_path": {"type": "string"}}),
            reaction_profile_plot_data,
        ),
    ]


def profile_schema(extra: JsonDict | None = None) -> JsonDict:
    props: JsonDict = {
        "nodes": {
            "type": "array", "items": {"type": "object"},
            "description": "Use unique labels. For G or H tables supply explicit energy_hartree "
            "and a common positive temperature_k. Declared energy units must be Hartree and "
            "reference_state must be shared. Never infer thermal values from SCF. A withdrawn "
            "reference, ineligible conformer screen or inconsistent trajectory cannot supply "
            "a target state. Set intact_target=true for intact intermediates. A dissociated "
            "endpoint needs its own confirmed product node (identity_valid=true), not an "
            "intact label. For CP2K endpoints keep the converged numbered optimization frame. "
            "For a refined single point bind its geometry_hash to the same hash on selected_frame. "
            "Optional mapped "
            "trajectory endpoints use atomic_numbers and zero-based bonds in a common atom order.",
        },
        "required_labels": {"type": "array", "items": {"type": "string"}},
        "reference_requirements": {
            "type": "object",
            "description": "Expected method, charge, multiplicity, energy_kind and geometry_hash by label. "
            "Include temperature_k for thermal data. Explicit source records must agree with the reference.",
        },
    }
    props.update(extra or {})
    return object_schema(props)


def reaction_profile_profile(_arguments: JsonDict) -> JsonDict:
    return boundary(
        {"tools": [tool.name for tool in tools()]}, status="ok", side_effect_level="P0_readonly"
    )


def reaction_profile_from_gaussian_gates(arguments: JsonDict) -> JsonDict:
    return reaction_profile_energy_table(arguments)


def reaction_profile_isotope_rates(arguments: JsonDict) -> JsonDict:
    from chem_compute_campaign.molecular_kinetics import molecular_transient
    from scipy.constants import Boltzmann, elementary_charge

    rate_model = arguments.get("rate_model", "classical_eyring")
    if rate_model not in {"classical_eyring", "wigner"}:
        raise ValueError("unsupported_isotope_rate_model")
    max_frequency = arguments.get("wigner_max_imaginary_cm1", 1000.0)
    max_dimensionless = arguments.get("wigner_max_dimensionless_frequency", 2.0)
    if (
        type(max_frequency) not in (int, float)
        or not math.isfinite(max_frequency)
        or not 0 < max_frequency <= 1000
        or type(max_dimensionless) not in (int, float)
        or not math.isfinite(max_dimensionless)
        or not 0 < max_dimensionless <= 2
    ):
        raise ValueError("invalid_wigner_low_order_boundary")

    report = arguments["molecular"]
    if report.get("schema_version") != "molecular.cycles.v1" or not report.get("analysis_id"):
        raise ValueError("molecular_cycles_report_required")
    runs = {run["id"]: run for run in report["runs"]}
    if len(runs) != len(report["runs"]):
        raise ValueError("duplicate_molecular_case")
    calculated = {}
    rejected = {}

    def evaluate(case):
        if case in rejected:
            raise ValueError(rejected[case])
        if case not in calculated:
            try:
                run = runs[case]
                if run["status"] != "complete":
                    raise ValueError("complete_isotope_case_required")
                graphs, masses = _isotope_case_evidence(run)
                sides = dict.fromkeys(
                    species for row in run["reactions"] if row.get("ts")
                    for side in ("reactants", "products") for species in row[side]
                )
                if not sides:
                    raise ValueError("isotope_rate_channels_required")
                initial = dict.fromkeys(sides, 0)
                initial[next(iter(sides))] = 1
                result = molecular_transient({
                    "molecular": report, "case_id": case, "initial": initial, "time_s": 1e-12,
                })
                rates = result["rates"]
                if rate_model == "wigner":
                    rates = _apply_wigner_correction(run, rates, max_frequency, max_dimensionless)
            except ISOTOPE_CASE_ERRORS as exc:
                rejected[case] = str(exc)
                raise
            calculated[case] = (graphs, masses, rates)
        return calculated[case]

    rows = []
    for pair in arguments["pairs"]:
        first, second = pair["numerator"], pair["denominator"]
        row = {**pair, "status": "blocked"}
        rows.append(row)
        try:
            a, b = runs[first], runs[second]
            if a["engine"] != b["engine"] or a["conditions"] != b["conditions"]:
                raise ValueError("isotope_cases_require_same_engine_and_conditions")
            (graphs_a, models_a), masses_a, rates_a = evaluate(first)
            (graphs_b, models_b), masses_b, rates_b = evaluate(second)
            if graphs_a != graphs_b:
                raise ValueError("isotope_cases_require_same_mapped_reaction")
            if models_a != models_b:
                raise ValueError("isotope_cases_require_same_conformer_states_and_energy_models")
            if masses_a.keys() != masses_b.keys() or all(
                [round(value) for value in masses_a[name]] == [round(value) for value in masses_b[name]]
                for name in masses_a
            ):
                raise ValueError("distinct_isotope_inventories_required")
            kbt_ev = Boltzmann * a["conditions"]["temperature_k"] / elementary_charge
            contrasts = []
            roles = ("reactant", "product", "ts")
            indexed_a = {tuple(rate[key] for key in roles): rate for rate in rates_a}
            indexed_b = {tuple(rate[key] for key in roles): rate for rate in rates_b}
            if indexed_a.keys() != indexed_b.keys():
                raise ValueError("isotope_cases_require_same_rate_channels")
            for channel, left in indexed_a.items():
                right = indexed_b[channel]
                rate = dict(zip(roles, channel, strict=True))
                log_correction = 0.0
                if rate_model == "wigner":
                    log_correction = math.log(left["wigner_factor"] / right["wigner_factor"])
                for side in ("forward", "reverse"):
                    key = side + "_barrier_ev"
                    log_ratio = (right[key] - left[key]) / kbt_ev + log_correction
                    try:
                        ratio = math.exp(log_ratio) or None
                    except OverflowError:
                        ratio = None
                    rate[side] = {"numerator_s_inv": left[side + "_s_inv"],
                                  "denominator_s_inv": right[side + "_s_inv"],
                                  "numerator_barrier_ev": left[key],
                                  "denominator_barrier_ev": right[key],
                                  "log_rate_ratio": log_ratio, "rate_ratio": ratio}
                    if rate_model == "wigner":
                        rate[side + "_wigner_factor"] = left["wigner_factor"]
                if rate_model == "wigner":
                    members_a, members_b = left["wigner_members"], right["wigner_members"]
                    rate["wigner"] = {
                        "numerator_factor": left["wigner_factor"],
                        "denominator_factor": right["wigner_factor"],
                        "numerator_members": members_a,
                        "denominator_members": members_b,
                    }
                    if len(members_a) == len(members_b) == 1:
                        for prefix, (member,) in (("numerator", members_a), ("denominator", members_b)):
                            rate["wigner"][prefix + "_imaginary_cm1"] = member["imaginary_cm1"]
                            rate["wigner"][prefix + "_dimensionless_frequency"] = member["dimensionless_frequency"]
                rate["harmonic_zpe"] = _isotope_zpe(a, b, rate)
                contrasts.append(rate)
            row.update(status="compared", temperature_k=a["conditions"]["temperature_k"],
                       conditions=a["conditions"],
                       numerator_isotope_masses_amu=masses_a, denominator_isotope_masses_amu=masses_b,
                       rates=contrasts)
        except ISOTOPE_CASE_ERRORS as exc:
            row["reason"] = str(exc)
    successes = sum(row["status"] == "compared" for row in rows)
    payload = {
        "analysis_id": report["analysis_id"], "comparisons": rows,
        "estimated_cases": len(calculated), "rate_model": rate_model,
    }
    if rate_model == "wigner":
        payload.update(
            tunneling_model="wigner_low_order",
            wigner_boundary={
                "max_imaginary_cm1": max_frequency,
                "max_dimensionless_frequency": max_dimensionless,
                "formula": "1 + (h*c*100*abs(nu_imag_cm1)/(k*T))^2/24",
            },
        )
    return boundary(payload, status="ok" if successes == len(rows) else "partial" if successes else "BLOCK",
        side_effect_level="P0_readonly")


def _isotope_zpe(a, b, rate):
    """Diagnostic only: exclude the unstable coordinate; never change Eyring barriers."""
    from scipy.constants import Avogadro, Planck, c

    factor = 0.5 * Planck * c * 100 * Avogadro / 1000  # cm^-1 to kJ/mol
    states = {}
    try:
        for side, run in (("numerator", a), ("denominator", b)):
            terms = {}
            for role in ("reactant", "product", "ts"):
                rows = [r for r in run["conformers"] if r["species"] == rate[role]]
                if len(rows) != 1:
                    return {"status": "unavailable", "reason": "single_conformer_per_state_required"}
                member = rows[0]
                modes = member.get("frequencies_cm1")
                if role == "ts":
                    _wigner_mode(member)  # validates the unique imaginary mode, not a rate correction
                elif (
                    not isinstance(modes, list) or not modes or len(modes) != member.get("expected_mode_count")
                    or member.get("imaginary_cm1") != []
                    or any(not _finite_number(v) or v <= 0 for v in modes)
                ):
                    raise ValueError("incomplete_minimum_frequencies")
                positive = [v for v in modes if v > 0]
                terms[role] = dict(
                    zpe_kj_mol=factor * math.fsum(positive), real_modes=len(positive),
                    excluded_imaginary_cm1=member["imaginary_cm1"],
                    sha256=member["sha256"], segment_index=member["segment_index"],
                )
            states[side] = dict(
                states=terms,
                forward_kj_mol=terms["ts"]["zpe_kj_mol"] - terms["reactant"]["zpe_kj_mol"],
                reverse_kj_mol=terms["ts"]["zpe_kj_mol"] - terms["product"]["zpe_kj_mol"],
            )
    except ISOTOPE_CASE_ERRORS:
        return {"status": "unavailable", "reason": "complete_harmonic_mode_evidence_required"}
    return dict(
        status="compared", **states,
        denominator_minus_numerator_kj_mol={
            direction: states["denominator"][key] - states["numerator"][key]
            for direction, key in (("forward", "forward_kj_mol"), ("reverse", "reverse_kj_mol"))
        },
        scope="Half-sum of positive supplied wavenumbers only; TS minus each minimum. "
              "Not a Gibbs barrier or an additional correction to the reported barriers.",
    )


def _apply_wigner_correction(run, rates, max_frequency_cm1, max_dimensionless_frequency):
    from scipy.constants import Boltzmann, Planck, c, physical_constants
    from scipy.special import softmax

    kt = Boltzmann * run["conditions"]["temperature_k"]
    rt = kt / physical_constants["Hartree energy"][0]
    by_species = {}
    for row in run["conformers"]:
        by_species.setdefault(row["species"], []).append(row)
    corrected = []
    for rate in rates:
        candidates = by_species[rate["ts"]]
        origin = min(row["g_hartree"] for row in candidates)
        weights = softmax([
            math.log(row["degeneracy"]) - (row["g_hartree"] - origin) / rt for row in candidates
        ])
        members = []
        used_paths = set()
        for row, weight in zip(candidates, weights, strict=True):
            frequency, index = _wigner_mode(row)
            if len(candidates) > 1:
                records = row["irc"]["records"]
                directions = (records["forward"], records["reverse"])
                paths = {
                    (record["sha256"], record["segment"]["segment_index"], record.get("path_direction"))
                    for record in directions
                }
                if len(paths) != 2 or used_paths.intersection(paths):
                    raise ValueError("wigner_requires_independent_irc_for_each_ts_conformer")
                used_paths.update(paths)
            if frequency > max_frequency_cm1:
                raise ValueError("wigner_imaginary_frequency_outside_low_order_boundary")
            dimensionless = Planck * c * 100 * frequency / kt
            if dimensionless > max_dimensionless_frequency:
                raise ValueError("wigner_dimensionless_frequency_outside_low_order_boundary")
            members.append({
                "sha256": row["sha256"], "segment_index": row["segment_index"],
                "mode_index": index, "imaginary_cm1": frequency, "dimensionless_frequency": dimensionless,
                "weight": float(weight), "factor": 1 + dimensionless**2 / 24,
            })
        # A shared factor for both directions preserves the channel's equilibrium constant.
        factor = math.fsum(member["weight"] * member["factor"] for member in members)
        item = dict(rate, wigner_members=members, wigner_factor=factor)
        for side in ("forward", "reverse"):
            item[side + "_s_inv"] *= factor
        corrected.append(item)
    return corrected


def _wigner_mode(row):
    frequencies = row.get("frequencies_cm1")
    if not isinstance(frequencies, list) or not frequencies or any(
        type(value) not in (int, float) or not math.isfinite(value) or value == 0
        for value in frequencies
    ):
        raise ValueError("wigner_requires_complete_ts_frequencies")
    negative = [(index, value) for index, value in enumerate(frequencies) if value < 0]
    if len(negative) != 1:
        raise ValueError("wigner_requires_one_imaginary_frequency")
    index, frequency = negative[0]
    alignment = row.get("irc_mode_alignment")
    if (
        len(frequencies) != row.get("expected_mode_count")
        or row.get("imaginary_cm1") != [frequency]
        or row.get("imaginary_modes") != [{"mode_index": index, "frequency_cm1": frequency}]
        or (
            alignment is not None
            and (not isinstance(alignment, dict) or alignment.get("frequency_cm1") != frequency)
        )
    ):
        raise ValueError("wigner_ts_frequency_evidence_mismatch")
    return abs(frequency), index


def _isotope_case_evidence(run):
    masses = {}
    graphs = {}
    models = {}
    for row in run["conformers"]:
        name = row["species"]
        values = row.get("isotope_masses_amu")
        if not values or any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("isotope_comparison_requires_printed_mapped_masses")
        if any(
            not math.isclose(left, right, rel_tol=0, abs_tol=0.01)
            for left, right in zip(masses.setdefault(name, values), values, strict=True)
        ):
            raise ValueError("mixed_isotopes_in_case_ensemble")
        # Match state and degeneracy per mapped path, retaining repeated pathways.
        key = (tuple(row["state"]), row["degeneracy"])
        if irc := row.get("irc"):
            endpoints = [
                (tuple(map(tuple, record["bonds"])), record.get("stereo_sign"))
                for record in (irc["records"]["reactant"], irc["records"]["product"])
            ]
            key += (tuple(irc["atomnos"]), tuple(endpoints))
            graphs.setdefault(name, Counter())[key] += 1
        rotor = row.get("integrated_rotor") or row.get("external_rotor") or {}
        model = (
            row.get("energy_scope", "molecular"), row.get("layer_model"),
            "single_point" in row, "fragments" in row, bool(row.get("quasi_rrho_printed")),
            rotor.get("model", "external") if rotor else None, rotor.get("method"),
            rotor.get("mode_index"), rotor.get("symmetry_number"),
        )
        models.setdefault(name, Counter())[key + model] += 1
    if not graphs:
        raise ValueError("matched_bidirectional_irc_required")
    return (graphs, models), masses


def _energy_layers(node: JsonDict) -> tuple[JsonDict, JsonDict, JsonDict, bool, bool] | None:
    """Resolve the same energy family for inventory and numerical evaluation."""
    parsed = node.get("parsed", node)
    if not isinstance(parsed, dict):
        return None
    family = parsed.get("family_evidence", {})
    printed = parsed.get("printed_electronic", {})
    if not isinstance(family, dict) or not isinstance(printed, dict):
        return None
    oniom = "oniom_gridpoints" in family or family.get("oniom_extrapolated_energy_hartree") is not None
    cp = bool(family.get("counterpoise_detected")) or family.get("counterpoise_corrected_energy_hartree") is not None
    return parsed, family, printed, oniom, cp


def _selected_family(node: JsonDict) -> JsonDict | None:
    layers = _energy_layers(node)
    if layers is None:
        return None
    parsed, family, printed, oniom, cp = layers
    if oniom or cp or parsed.get("energy_scope") == "qmmm":
        return family
    if not _thermal_node(node) and printed.get("correlated_total_hartree"):
        return printed
    return {}


def _native_frame_issue(sources, require_endpoint: bool) -> str | None:
    """SCF and segment termination do not identify the relaxed geometry."""
    single_points = []
    endpoints = []
    for source in sources:
        mode = source.get("source_calculation_mode")
        if not any(key in source for key in (
            "source_calculation_mode", "source_optimization_termination", "cp2k_optimization_frame",
        )):
            continue
        if source.get("scf") != "converged":
            return "native_frame_scf_unverified"
        if "source_optimization_termination" in source and source["source_optimization_termination"] != "converged":
            return "optimization_termination_unverified"
        if mode == "single_point":
            single_points.append(source)
            if "source_optimization_termination" not in source and "cp2k_optimization_frame" not in source:
                continue
        frame = source.get("cp2k_optimization_frame")
        step = source.get("native_step")
        origin = source.get("source")
        if (mode not in ("ionic_steps", "mixed")
                or (isinstance(origin, dict) and origin.get("format", "cp2k_xyz") != "cp2k_xyz")
                or source.get("source_optimization_termination") != "converged"
                or not isinstance(frame, dict) or frame.get("role") != "converged_numbered_step"
                or frame.get("program_ended") is not True
                or type(step) is not int or step < 0
                or type(frame.get("last_numbered_step")) is not int or frame["last_numbered_step"] != step):
            return "optimization_endpoint_frame_unverified"
        endpoints.append(source)
    if require_endpoint and single_points:
        # Keep standalone electronic energies readable, but don't infer that
        # their geometry is a stationary point from an outer converged flag.
        if not endpoints:
            return "single_point_not_optimization_endpoint"
        geometry = endpoints[0].get("geometry_hash")
        if not all(_reference_matches("geometry_hash", geometry, record.get("geometry_hash"))
                   for record in [*endpoints, *single_points]):
            return "single_point_endpoint_geometry_unverified"
    return None


def _profile_identity_issue(node: JsonDict, *, require_endpoint: bool = False) -> str | None:
    from chem_compute_campaign.free_energy_checks import (
        reaction_identity_issue,
        reaction_source_layers,
    )

    if issue := reaction_identity_issue(node):
        return issue
    sources = reaction_source_layers(node)
    if selected := _selected_family(node):
        sources.extend(reaction_source_layers(selected))
    # An optimizer may converge on a broken bond without a DFT endpoint.
    # Keep the candidate identifiable, but never promote the seed via verified=true.
    for source in sources:
        warnings = source.get("warnings")
        if (source.get("role") == "preoptimization_seed_only"
                or source.get("evidence_boundary") == "MLIP prescreen only; not final DFT/scientific evidence"
                or (isinstance(warnings, (list, tuple))
                    and "preoptimization_is_candidate_screening_and_not_vasp_evidence" in warnings)):
            return "preoptimization_candidate_only"
    require_endpoint = require_endpoint or any(
        source.get("endpoint") is True or "intact_target" in source or "dissociated" in source
        for source in sources
    )
    if issue := _native_frame_issue(sources, require_endpoint):
        return issue
    # Confirming the identity of a product cannot make it an intact intermediate.
    if any(source.get("dissociated") for source in sources):
        if any(source.get("intact_target", False) is not False for source in sources):
            return "dissociated_endpoint_for_intact_target"
        if node.get("identity_valid") is not True:
            return "dissociated_product_identity_unverified"
    return None


def _excluded(node: JsonDict, *, identity_checked: bool = False) -> bool:
    from chem_compute_campaign.free_energy_checks import (
        reaction_identity_issue,
        reaction_source_layers,
    )

    if (_selected_source_conflicts(node) or species_metric_issue(node)
            or (not identity_checked and _profile_identity_issue(node))
            or energy_evidence_issue(node, allow_dissociation=True)):
        return True
    if any(source.get("connectivity_verified", True) is not True for source in reaction_source_layers(node)):
        return True
    selected = _selected_family(node)
    if selected is None:
        return True
    return (selected.get("connectivity_verified", True) is not True
            or reaction_identity_issue(selected) is not None
            or species_metric_issue(selected) is not None
            or energy_evidence_issue(selected, allow_dissociation=True) is not None)


def _finite_number(value: object) -> TypeGuard[float]:
    try:
        return (type(value) is int or type(value) is float) and math.isfinite(value)
    except OverflowError:
        return False


def _reference_matches(key: str, expected: object, actual: object) -> bool:
    if key in {"charge", "multiplicity"}:
        if type(expected) is not int or type(actual) is not int:
            return False
        if key == "multiplicity" and expected < 1:
            return False
    elif key == "temperature_k":
        if not _finite_number(expected) or not _finite_number(actual) or expected <= 0:
            return False
    elif key in {"method", "fidelity", "energy_kind", "geometry_hash", "reference_state"} and (
        not isinstance(expected, str) or not expected.strip()
    ):
        return False
    return expected is not None and expected != "" and same_evidence_value(expected, actual)


def _thermal_node(node: JsonDict) -> bool:
    return str(node.get("energy_kind", "")).strip().lower() in {
        "g", "h", "gibbs", "enthalpy", "free_energy", "gibbs_free_energy",
    }


def _selected_source_conflicts(node: JsonDict) -> bool:
    """Check the declared quantity only. A separate parsed SCF can differ from G."""
    from chem_compute_campaign.free_energy_checks import reaction_source_layers

    fields = ("method", "energy_kind", "temperature_k", "reference_state", "geometry_hash",
              "charge", "multiplicity", "atom_order", "constraints", "settings", "frame_id")
    seen = {k: node[k] for k in fields if k in node}
    selected = node.get("energy_source")
    quantity = reaction_source_layers(selected) if isinstance(selected, dict) else []
    for source in reaction_source_layers(node)[1:]:
        for key in fields:
            # A separately parsed SCF is not the thermal quantity selected for the table.
            if (key in ("temperature_k", "energy_kind") and _thermal_node(node)
                    and not any(source is item for item in quantity)):
                continue
            if key in source and not _reference_matches(key, seen.setdefault(key, source[key]), source[key]):
                return True
    for layer in quantity:
        if "energy_hartree" in layer:
            value = layer["energy_hartree"]
            if not _finite_number(value) or value != normalize_nodes([node])[0]["energy_hartree"]:
                return True
    return False


def reaction_profile_energy_table(arguments: JsonDict) -> JsonDict:
    from chem_compute_campaign.free_energy_checks import reaction_source_layers

    raw = arguments.get("nodes") or []
    if arguments.get("required_labels") or arguments.get("reference_requirements"):
        inventory = reaction_profile_missing_nodes(arguments)
        if inventory["status"] == "BLOCK":
            return boundary(
                {"blockers": ["incomplete_node_inventory"], "missing": inventory["missing"],
                 "reference_conflicts": inventory.get("reference_conflicts", {}), "table": []},
                status="BLOCK", side_effect_level="P0_readonly",
            )
    mixed = [
        field
        for field in ("energy_kind", "temperature_k")
        if any(field in n for n in raw)
        and not all(_reference_matches(field, raw[0].get(field), n.get(field)) for n in raw)
    ]
    if raw and _thermal_node(raw[0]) and "temperature_k" not in raw[0]:
        mixed.append("temperature_k")
    # Compare selected sources across nodes even when a caller did not copy
    # their methods to the outer labels. Historical attempts are not selected.
    layers = [reaction_source_layers(node) for node in raw]
    for field in ("method", "fidelity", "reference_state"):
        values = [[source[field] for source in group if field in source] for group in layers]
        if any(values) and (not all(values) or not all(
            _reference_matches(field, values[0][0], value)
            for group in values for value in group
        )):
            mixed.append(field)
    # Native molecular.cycles conformers keep the refinement model on
    # single_point, separate from the optimization/frequency route. A bare
    # thermal result and a refined result are not the same energy scale.
    refinements = [
        [source.get("single_point") for source in group if "stationary_identity" in source
         and ("single_point" in source or "electronic_shift_hartree" in source)]
        for group in layers
    ]
    if any(refinements):
        models = [point for group in refinements for point in group]
        if not all(refinements) or not all(isinstance(point, dict) for point in models):
            mixed.append("single_point_model")
        else:
            for key in ("method", "basis", "environment"):
                values = [point.get(key) for point in models]
                if not all(isinstance(v, str) and v.strip() and v == values[0] for v in values):
                    mixed.append(f"single_point.{key}")
    if any(
        str(source.get(key, "hartree")).strip().lower() not in {"hartree", "eh", "ha"}
        for node in raw
        for source in energy_source_layers(node)
        for key in ("unit", "energy_unit")
    ):
        mixed.append("energy_unit")
    if mixed:
        return boundary(
            {"blockers": ["incomparable_reference_data"], "fields": mixed, "table": []},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    nodes = normalize_nodes(arguments.get("nodes") or [])
    if (
        any(n["energy_source"] == "unresolved" for n in nodes)
        or len({n["energy_source"] for n in nodes}) > 1
        or any(_excluded(node) for node in raw)
        or any("label" in node and not isinstance(node["label"], str) for node in raw)
        or len({node["label"] for node in nodes}) != len(nodes)
        or any(not node["label"].strip() for node in nodes)
    ):
        return boundary(
            {"blockers": ["incompatible_or_incomplete_energy_sources"], "table": []},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    if not nodes:
        return boundary(
            {"blockers": ["nodes_missing"], "table": []},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    energies = [node["energy_hartree"] for node in nodes if node["energy_hartree"] is not None]
    if not energies:
        return boundary(
            {"blockers": ["energies_missing"], "table": []},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    if len(energies) != len(nodes):
        return boundary(
            {"blockers": ["incomplete_node_energies"], "table": []},
            status="BLOCK", side_effect_level="P0_readonly",
        )
    reference = min(energies)
    table = []
    for index, node in enumerate(nodes):
        rel = (node["energy_hartree"] - reference) * HARTREE_TO_KJMOL
        if not math.isfinite(rel):
            return boundary(
                {"blockers": ["relative_energy_out_of_range"], "table": []},
                status="BLOCK", side_effect_level="P0_readonly",
            )
        table.append({**node, "index": index, "relative_kj_mol": rel})
    return boundary(
        {"table": table, "reference_energy_hartree": reference},
        status="ok",
        side_effect_level="P0_readonly",
    )


def _barrier_issues(node: JsonDict) -> list[str]:
    """A reviewed estimate need not be a TS log. Check supplied saddle evidence together."""
    from chem_compute_campaign.free_energy_checks import reaction_source_layers

    layers = reaction_source_layers(node)
    modes = [layer["imaginary_frequency_count"] for layer in layers if "imaginary_frequency_count" in layer]
    optimization = [layer[key] for layer in layers for key in ("optimization_completed", "optimization_converged")
                    if key in layer]
    paths = [layer["irc"] for layer in layers if "irc" in layer]
    issues = []
    for layer in layers:
        refinement_issue = layer.get("reason") in (
            "explicit_single_point_source_required", "single_point_geometry_mismatch",
        )
        if refinement_issue:
            issues.append(layer["reason"])
        if "imaginary_modes" not in layer:
            continue
        if not (isinstance(layer["imaginary_modes"], list) and layer.get("stationary_identity")
                and layer.get("sha256") and layer.get("frequencies_cm1")):
            modes.append(layer["imaginary_modes"])
            continue
        # Native molecular conformers carry signed modes, not a count.
        # The reader checks the stationary geometry before marking a row used.
        from chem_compute_campaign.molecular_kinetics import _check_molecular_modes

        try:
            _check_molecular_modes(layer, saddle=True)
        except ValueError:
            modes.append(0)
        else:
            modes.append(1)
        if layer.get("status") == "used":
            optimization.append(True)
        elif not refinement_issue:
            issues.append("molecular_stationary_record_unverified")
    if any(type(n) is not int or n != 1 for n in modes) or any(
        layer.get("invalid_frequency_count") for layer in layers
    ):
        issues.append("invalid_barrier_modes")
    saddle_record = bool(paths or (modes and optimization)) or any(
        "imaginary_frequency_count" in layer or "optimization_completed" in layer for layer in layers
    )
    if saddle_record and not modes:
        issues.append("missing_barrier_modes")
    if (saddle_record and not optimization) or any(done is not True for done in optimization):
        issues.append("optimization_completion_unverified")
    if saddle_record and not paths:
        issues.append("irc_not_supplied")
    for path in paths:
        if not isinstance(path, dict):
            issues.append("irc_not_matched")
            continue
        blockers = path.get("blockers", [])
        if path.get("status") != "matched" or not isinstance(blockers, list) or blockers:
            issues.append("irc_not_matched")
            if isinstance(blockers, list):
                issues.extend(reason for reason in blockers if isinstance(reason, str) and reason)
            continue
        assignment = path.get("assignment")
        if assignment not in (
            {"forward": "reactant", "reverse": "product"},
            {"forward": "product", "reverse": "reactant"},
        ) or any(path.get(key, assignment) != assignment for key in ("expected_assignment", "observed_assignment")):
            issues.append("irc_endpoint_assignment_unverified")
    return list(dict.fromkeys(issues))


def reaction_profile_missing_nodes(arguments: JsonDict) -> JsonDict:
    from chem_compute_campaign.free_energy_checks import reaction_source_layers

    nodes = arguments.get("nodes") or []
    identifiers = [node["label"] for node in nodes if "label" in node]
    identifiers.extend(arguments.get("required_labels") or [])
    identifiers.extend(arguments.get("reference_requirements") or {})
    for hypothesis in arguments.get("hypotheses", []):
        identifiers.append(hypothesis["name"])
        for key in ("required_labels", "references", "barriers", "solvation", "controls"):
            identifiers.extend(hypothesis.get(key) or [])
    if any(not isinstance(key, str) or not key.strip() for key in identifiers):
        return boundary(
            {"blockers": ["invalid_node_identifier"], "missing": [], "node_inventory": "incomplete",
             "mechanism": "not_evaluated", "mechanism_evidence": "insufficient_evidence"},
            status="BLOCK", side_effect_level="P0_readonly",
        )
    counts = Counter(str(node["label"]) for node in nodes if node.get("label"))
    by_label = {node["label"]: node for node in nodes if node.get("label")}
    labels = set(counts)
    duplicate_labels = {label for label, count in counts.items() if count > 1}
    endpoint_labels = set(arguments.get("required_labels") or []) | {
        label for hypothesis in arguments.get("hypotheses", [])
        for role in ("required_labels", "barriers") for label in hypothesis.get(role, [])
    }
    identity_issues = {
        label: issue for label, node in by_label.items()
        if (issue := _profile_identity_issue(node, require_endpoint=label in endpoint_labels))
    }
    unusable = set(identity_issues) | {
        node["label"]
        for node in nodes
        if node.get("label") and _excluded(node, identity_checked=True)
    }
    labels.difference_update(duplicate_labels | unusable)
    required = [str(label) for label in arguments.get("required_labels") or []]
    requirements = arguments.get("reference_requirements") or {}
    conflicts = {label: ["ambiguous"] for label in duplicate_labels}
    for label, expected in requirements.items():
        required.append(label)
        if not isinstance(expected, dict):
            conflicts[label] = ["invalid_reference_requirement"]
            continue
        fields = {"method", "charge", "multiplicity", "energy_kind", "geometry_hash", *expected}
        if expected.get("energy_kind") != "electronic":
            fields.add("temperature_k")
        if counts[label] != 1:
            conflicts[label] = ["ambiguous" if counts[label] else "absent"]
        else:
            node = by_label[label]
            sources = reaction_source_layers(node)
            mismatch = sorted(
                key
                for key in fields
                if any(not _reference_matches(key, expected.get(key), source.get(key))
                       for source in sources if source is node or key in source)
                or (key == "geometry_hash" and any(
                    source.get("geometry_changed", False) is not False for source in sources
                ))
            )
            if mismatch:
                conflicts[label] = mismatch
            elif label in unusable:
                conflicts[label] = [identity_issues.get(label, "reference_unusable")]
    labels.difference_update(conflicts)
    hypotheses = []
    coverage = {}
    verified = {
        node["label"]
        for node in nodes
        if node.get("label") in labels and node.get("verified") is True
        and isinstance(node.get("evidence_ref"), str) and node["evidence_ref"].strip()
    }
    declared = {}
    evidence_gaps = {}
    reference_users: dict[str, list[str]] = {label: [] for label in requirements}
    roles: dict[str, set[str]] = {}
    for hypothesis in arguments.get("hypotheses", []):
        for field in ("barriers", "solvation", "controls"):
            for label in hypothesis.get(field) or []:
                roles.setdefault(label, set()).add(field)
    ambiguous = {label: sorted(fields) for label, fields in roles.items() if len(fields) > 1}
    barrier_issues = {
        label: issues for label, fields in roles.items()
        if "barriers" in fields and label in by_label and (issues := _barrier_issues(by_label[label]))
    }
    for hypothesis in arguments.get("hypotheses", []):
        name = hypothesis["name"]
        if name in declared:
            raise ValueError("duplicate_hypothesis_name")
        states = list(dict.fromkeys(hypothesis["required_labels"]))
        references = list(dict.fromkeys(hypothesis.get("references") or []))
        for label in dict.fromkeys([*references, *(s for s in states if s in requirements)]):
            reference_users.setdefault(label, []).append(name)
        needed = list(dict.fromkeys([*states, *references]))
        declared[name] = set(needed)
        required.extend(needed)
        gaps = [label for label in needed if label not in labels]
        for label in gaps:
            coverage.setdefault(label, []).append(name)
        review = {}
        for field in ("barriers", "solvation", "controls"):
            expected = list(dict.fromkeys(hypothesis.get(field) or []))
            absent = [label for label in expected if label not in verified or label in ambiguous
                      or (field == "barriers" and label in barrier_issues)]
            review[field] = {
                "status": "not_specified"
                if not expected
                else "incomplete"
                if absent
                else "evidence_present",
                "unverified": absent,
            }
            if field == "barriers":
                review[field]["not_supplied"] = [label for label in absent if not counts[label]]
                review[field]["supplied_for_review"] = [label for label in absent if counts[label]]
            for label in absent:
                users = evidence_gaps.setdefault(label, [])
                if name not in users:
                    users.append(name)
        hypotheses.append(
            {
                **hypothesis,
                "missing": gaps,
                "missing_states": [label for label in states if label not in labels],
                "missing_references": [label for label in references if label not in labels],
                "unspecified_reference_checks": [
                    label for label in references if label not in requirements
                ],
                "unverified_nodes": [
                    label for label in needed if label in labels and label not in verified
                ],
                "review": review,
                "mechanism": "not_evaluated",
            }
        )
    missing = [label for label in dict.fromkeys(required) if label not in labels]
    missing.sort(key=lambda label: -len(coverage.get(label, [])))
    # Pairwise symmetric differences distinguish branch-specific gaps from shared prerequisites.
    from itertools import combinations

    contrasts = []
    distinguishing = Counter()
    # An unverified saddle may already have outputs. Review it rather than
    # suggesting another calculation. Never treat controls as missing TS jobs.
    absent_barriers = {
        label: set(users) for label, users in evidence_gaps.items()
        if roles[label] == {"barriers"} and not counts[label]
    }
    barrier_priority = Counter()
    for first, second in combinations(declared, 2):
        unique = declared[first] ^ declared[second]
        distinguishing.update(x for x in missing if x in unique)
        distinct = [
            label for label, users in absent_barriers.items() if (first in users) != (second in users)
        ]
        barrier_priority.update(distinct)
        contrasts.append(
            {
                "hypotheses": [first, second],
                "missing_distinct_nodes": [x for x in missing if x in unique],
                "missing_distinct_barriers": distinct,
                "shared_missing_barriers": [
                    label for label, users in absent_barriers.items() if first in users and second in users
                ],
                "shared_missing_nodes": [
                    x for x in missing if x in declared[first] & declared[second]
                ],
            }
        )
    review_pending = not required or any(
        h["missing"]
        or h["unverified_nodes"]
        or not h["required_labels"]
        or not h.get("references")
        or h["unspecified_reference_checks"]
        or h.get("missing_evidence")
        or any(r["status"] != "evidence_present" for r in h["review"].values())
        for h in hypotheses
    )
    return boundary(
        {
            "missing": missing,
            "hypotheses": hypotheses,
            "affected_hypotheses": coverage,
            "hypothesis_contrasts": contrasts,
            "distinct_node_priority": [
                {"label": label, "contrasting_pairs": count}
                for label, count in distinguishing.most_common()
            ],
            "distinct_barrier_priority": [
                {"label": label, "contrasting_pairs": count}
                for label, count in barrier_priority.most_common()
            ],
            "unverified_evidence": evidence_gaps,
            "ambiguous_evidence_roles": ambiguous,
            "barrier_issues": barrier_issues,
            "invalid_barrier_modes": sorted(
                label for label, issues in barrier_issues.items() if "invalid_barrier_modes" in issues
            ),
            "excluded_nodes": sorted(unusable),
            "identity_issues": identity_issues,
            "node_inventory": "not_evaluated"
            if not required
            else "incomplete"
            if missing
            else "complete",
            "mechanism_evidence": "not_evaluated"
            if not hypotheses
            else "insufficient_evidence"
            if review_pending or missing
            else "ready_for_review",
            "reference_conflicts": conflicts,
            "reference_usage": {
                label: {
                    "hypotheses": users,
                    "requirements_matched": label in requirements and label not in conflicts,
                    "verified": label in verified,
                }
                for label, users in reference_users.items()
            },
            "mechanism": "not_evaluated",
            "review": ["barriers", "solvation", "experimental_controls"],
        },
        status="BLOCK" if missing else "REVIEW" if review_pending else "PASS",
        side_effect_level="P0_readonly",
    )


def reaction_profile_plot_data(arguments: JsonDict) -> JsonDict:
    table = reaction_profile_energy_table(arguments)
    points = [
        {"x": row["index"], "y": row["relative_kj_mol"], "label": row["label"]}
        for row in table.get("table", [])
        if row.get("relative_kj_mol") is not None
    ]
    if table["status"] == "ok" and arguments.get("output_path"):
        path = Path(str(arguments["output_path"])).absolute()
        try:
            write_new_text(path, json.dumps({"points": points}, indent=2))
        except FileExistsError:
            return boundary(
                {"blockers": ["local_output_exists"]},
                status="BLOCK",
                side_effect_level="P0_readonly",
            )
        table["output_refs"] = [str(path)]
        table["output_path"] = str(path)
        table["side_effect_level"] = "P1_local_file_write"
    table["points"] = points
    return table


def normalize_nodes(raw_nodes: list[object]) -> list[JsonDict]:
    nodes = []
    for raw in raw_nodes:
        if not isinstance(raw, dict):
            continue
        node = {
            "label": str(raw.get("label", raw.get("task_id") or len(nodes))),
            "energy_hartree": None,
            "gate_status": raw.get("scientific_gate_status"),
            "energy_source": "unresolved",
        }
        nodes.append(node)
        layers = _energy_layers(raw)
        if layers is None:
            continue
        parsed, family, printed, oniom, cp = layers
        source = "standard"
        energy = parsed.get("last_scf_energy_hartree")
        if oniom or cp or parsed.get("energy_scope") == "qmmm":
            energy, source = None, "unresolved"
            if oniom and not cp and family.get("oniom_layers_complete") is True:
                energy = family.get("oniom_extrapolated_energy_hartree")
                source = "oniom_extrapolated"
            elif cp and not oniom and _finite_number(family.get("bsse_energy_hartree")):
                energy = family.get("counterpoise_corrected_energy_hartree")
                source = "counterpoise_corrected"
            if energy is None or _thermal_node(raw):
                source = "unresolved"
        elif _thermal_node(raw):
            energy, source = raw.get("energy_hartree"), "explicit_thermal"
        elif totals := printed.get("correlated_total_hartree"):
            level = raw.get("level")
            energy = totals.get(level) if isinstance(totals, dict) and isinstance(level, str) else None
            source = level if energy is not None else "unresolved"
        elif energy is None:
            energy = raw.get("energy_hartree")
        node.update(
            energy_hartree=float(energy) if _finite_number(energy) else None,
            energy_source=source,
        )
    return nodes


def boundary(payload: JsonDict, *, status: str, side_effect_level: str) -> JsonDict:
    return {
        "status": status,
        "scheduler_completed": None,
        "gaussian_normal_termination": None,
        "scientific_gate_status": "unknown",
        "publication_ready": False,
        "can_promote_to_success": False,
        "side_effect_level": side_effect_level,
        "warnings": payload.pop("warnings", []),
        "blockers": payload.pop("blockers", []),
        "input_refs": payload.pop("input_refs", []),
        "output_refs": payload.pop("output_refs", []),
        "provenance": {
            "engine": "chem-reaction-profile",
            "boundary": "post-gate analysis helper only",
        },
        **payload,
    }
