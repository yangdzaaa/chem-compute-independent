from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from chem_mcp_shared import JsonDict, ToolSpec, object_schema

HARTREE_TO_KJMOL = 2625.49962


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
            "Compare classical forward and reverse Eyring rates from selected isotope cases "
            "of one complete reaction_free_energies batch.",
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
            "List shared references, distinguishing states and missing controls. Node completeness does not assign mechanism.",
            profile_schema(
                {
                    "hypotheses": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "description": "Required state labels, reference labels and evidence labels for each proposed pathway. A control is verified only by a node with evidence_ref and verified=true.",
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
                    "reference_requirements": {
                        "type": "object",
                        "description": "Expected method, charge, multiplicity, energy_kind and geometry_hash by label. Include temperature_k for thermal data.",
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
        "nodes": {"type": "array", "items": {"type": "object"}},
        "required_labels": {"type": "array", "items": {"type": "string"}},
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
    from scipy.constants import Boltzmann, Planck, c, elementary_charge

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

    def evaluate(case):
        if case not in calculated:
            run = runs[case]
            if run["status"] != "complete":
                raise ValueError("complete_isotope_case_required")
            graphs, masses = _isotope_case_evidence(run)
            sides = dict.fromkeys(
                species for row in run["reactions"] if row.get("ts")
                for side in ("reactants", "products") for species in row[side]
            )
            initial = dict.fromkeys(sides, 0)
            initial[next(iter(sides))] = 1
            result = molecular_transient({
                "molecular": report, "case_id": case, "initial": initial, "time_s": 1e-12,
            })
            rates = result["rates"]
            if rate_model == "wigner":
                rates = _apply_wigner_correction(
                    run,
                    rates,
                    temperature_k=run["conditions"]["temperature_k"],
                    max_frequency_cm1=max_frequency,
                    max_dimensionless_frequency=max_dimensionless,
                    planck=Planck,
                    speed_of_light=c,
                    boltzmann=Boltzmann,
                )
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
            graphs_a, masses_a, rates_a = evaluate(first)
            graphs_b, masses_b, rates_b = evaluate(second)
            if graphs_a != graphs_b:
                raise ValueError("isotope_cases_require_same_mapped_reaction")
            if masses_a.keys() != masses_b.keys() or masses_a == masses_b:
                raise ValueError("distinct_isotope_inventories_required")
            kbt_ev = Boltzmann * a["conditions"]["temperature_k"] / elementary_charge
            contrasts = []
            for left, right in zip(rates_a, rates_b, strict=True):
                roles = ("reactant", "product", "ts")
                if any(left[key] != right[key] for key in roles):
                    raise ValueError("isotope_cases_require_same_rate_channels")
                rate = {key: left[key] for key in roles}
                for side in ("forward", "reverse"):
                    key = side + "_barrier_ev"
                    log_ratio = (right[key] - left[key]) / kbt_ev
                    if rate_model == "wigner":
                        log_ratio += math.log(left[side + "_wigner_factor"])
                        log_ratio -= math.log(right[side + "_wigner_factor"])
                    try:
                        ratio = math.exp(log_ratio) or None
                    except OverflowError:
                        ratio = None
                    rate[side] = {"numerator_s_inv": left[side + "_s_inv"],
                                  "denominator_s_inv": right[side + "_s_inv"],
                                  "log_rate_ratio": log_ratio, "rate_ratio": ratio}
                    if rate_model == "wigner":
                        rate[side + "_wigner_factor"] = left[side + "_wigner_factor"]
                if rate_model == "wigner":
                    rate["wigner"] = {
                        "numerator_imaginary_cm1": left["wigner_imaginary_cm1"],
                        "denominator_imaginary_cm1": right["wigner_imaginary_cm1"],
                        "numerator_dimensionless_frequency": left["wigner_dimensionless_frequency"],
                        "denominator_dimensionless_frequency": right["wigner_dimensionless_frequency"],
                        "numerator_factor": left["forward_wigner_factor"],
                        "denominator_factor": right["forward_wigner_factor"],
                    }
                contrasts.append(rate)
            row.update(status="compared", temperature_k=a["conditions"]["temperature_k"],
                       numerator_isotope_masses_amu=masses_a, denominator_isotope_masses_amu=masses_b,
                       rates=contrasts)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, StopIteration) as exc:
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
                "formula": "1 + (h*c*abs(nu_imag)/(k*T))^2/24",
            },
        )
    return boundary(payload, status="ok" if successes == len(rows) else "partial" if successes else "BLOCK",
        side_effect_level="P0_readonly")


def _apply_wigner_correction(
    run,
    rates,
    *,
    temperature_k,
    max_frequency_cm1,
    max_dimensionless_frequency,
    planck,
    speed_of_light,
    boltzmann,
):
    corrected = []
    for rate in rates:
        candidates = [row for row in run["conformers"] if row["species"] == rate["ts"]]
        if len(candidates) != 1:
            raise ValueError("wigner_requires_one_ts_conformer")
        frequencies = candidates[0].get("imaginary_cm1")
        if not isinstance(frequencies, list) or len(frequencies) != 1:
            raise ValueError("wigner_requires_one_imaginary_frequency")
        frequency = frequencies[0]
        if (
            type(frequency) not in (int, float)
            or not math.isfinite(frequency)
            or frequency >= 0
        ):
            raise ValueError("wigner_requires_negative_imaginary_frequency")
        frequency = abs(frequency)
        if frequency > max_frequency_cm1:
            raise ValueError("wigner_imaginary_frequency_outside_low_order_boundary")
        dimensionless = planck * speed_of_light * 100 * frequency / (boltzmann * temperature_k)
        if dimensionless > max_dimensionless_frequency:
            raise ValueError("wigner_dimensionless_frequency_outside_low_order_boundary")
        factor = 1 + dimensionless**2 / 24
        item = dict(rate)
        for side in ("forward", "reverse"):
            item[side + "_s_inv"] *= factor
            item[side + "_wigner_factor"] = factor
        item["wigner_imaginary_cm1"] = frequency
        item["wigner_dimensionless_frequency"] = dimensionless
        corrected.append(item)
    return corrected


def _isotope_case_evidence(run):
    masses = {}
    graphs = {}
    degeneracies = {}
    for row in run["conformers"]:
        name = row["species"]
        values = row.get("isotope_masses_amu")
        if values is None:
            raise ValueError("isotope_comparison_requires_printed_mapped_masses")
        if masses.setdefault(name, values) != values:
            raise ValueError("mixed_isotopes_in_case_ensemble")
        degeneracies.setdefault(name, []).append(row["degeneracy"])
        if irc := row.get("irc"):
            endpoints = [
                (tuple(map(tuple, record["bonds"])), record.get("stereo_sign"))
                for record in (irc["records"]["reactant"], irc["records"]["product"])
            ]
            key = (tuple(irc["atomnos"]), tuple(row["state"]), tuple(endpoints))
            graphs.setdefault(name, set()).add(key)
    if not graphs:
        raise ValueError("matched_bidirectional_irc_required")
    return (graphs, {key: sorted(values) for key, values in degeneracies.items()}), masses


def reaction_profile_energy_table(arguments: JsonDict) -> JsonDict:
    raw = arguments.get("nodes") or []
    mixed = [
        field
        for field in ("energy_kind", "method", "temperature_k")
        if any(field in n for n in raw)
        and (any(n.get(field) is None for n in raw) or len({str(n[field]) for n in raw}) > 1)
    ]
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
    reference = min(energies)
    table = []
    for index, node in enumerate(nodes):
        rel = (
            None
            if node["energy_hartree"] is None
            else (node["energy_hartree"] - reference) * HARTREE_TO_KJMOL
        )
        table.append({**node, "index": index, "relative_kj_mol": rel})
    return boundary(
        {"table": table, "reference_energy_hartree": reference},
        status="ok",
        side_effect_level="P0_readonly",
    )


def reaction_profile_missing_nodes(arguments: JsonDict) -> JsonDict:
    nodes = arguments.get("nodes") or []
    counts = Counter(str(node["label"]) for node in nodes if node.get("label"))
    labels = set(counts)
    duplicate_labels = {label for label, count in counts.items() if count > 1}
    unusable = {
        node["label"]
        for node in nodes
        if node.get("label")
        and (
            node.get("verified") is False
            or node.get("identity_valid") is False
            or str(node.get("scientific_gate_status", "")).upper()
            in {"BLOCK", "BLOCKED", "FAIL", "FAILED", "REJECTED"}
        )
    }
    labels.difference_update(duplicate_labels | unusable)
    required = [str(label) for label in arguments.get("required_labels") or []]
    requirements = arguments.get("reference_requirements") or {}
    conflicts = {label: ["ambiguous"] for label in duplicate_labels}
    for label, expected in requirements.items():
        required.append(label)
        matches = [node for node in nodes if node.get("label") == label]
        fields = {"method", "charge", "multiplicity", "energy_kind", "geometry_hash", *expected}
        if expected.get("energy_kind") != "electronic":
            fields.add("temperature_k")
        if len(matches) != 1:
            conflicts[label] = ["ambiguous" if matches else "absent"]
        else:
            mismatch = sorted(
                key
                for key in fields
                if expected.get(key) in (None, "") or matches[0].get(key) != expected[key]
            )
            if mismatch:
                conflicts[label] = mismatch
    labels.difference_update(conflicts)
    hypotheses = []
    coverage = {}
    verified = {
        node["label"]
        for node in nodes
        if node.get("label") in labels and node.get("verified") is True and node.get("evidence_ref")
    }
    declared = {}
    evidence_gaps = {}
    for hypothesis in arguments.get("hypotheses", []):
        name = hypothesis["name"]
        if name in declared:
            raise ValueError("duplicate_hypothesis_name")
        states = list(dict.fromkeys(hypothesis["required_labels"]))
        references = list(dict.fromkeys(hypothesis.get("references") or []))
        needed = list(dict.fromkeys([*states, *references]))
        declared[name] = set(needed)
        required.extend(needed)
        gaps = [label for label in needed if label not in labels]
        for label in gaps:
            coverage.setdefault(label, []).append(name)
        review = {}
        for field in ("barriers", "solvation", "controls"):
            expected = list(dict.fromkeys(hypothesis.get(field) or []))
            absent = [label for label in expected if label not in verified]
            review[field] = {
                "status": "not_specified"
                if not expected
                else "incomplete"
                if absent
                else "evidence_present",
                "unverified": absent,
            }
            for label in absent:
                evidence_gaps.setdefault(label, []).append(name)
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
    for first, second in combinations(declared, 2):
        unique = declared[first] ^ declared[second]
        distinguishing.update(x for x in missing if x in unique)
        contrasts.append(
            {
                "hypotheses": [first, second],
                "missing_distinct_nodes": [x for x in missing if x in unique],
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
            "unverified_evidence": evidence_gaps,
            "excluded_nodes": sorted(unusable),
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
    if arguments.get("output_path"):
        path = Path(str(arguments["output_path"])).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps({"points": points}, indent=2))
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
        parsed = raw.get("parsed") if isinstance(raw.get("parsed"), dict) else raw
        family = parsed.get("family_evidence") or {}
        oniom = (
            "oniom_gridpoints" in family
            or family.get("oniom_extrapolated_energy_hartree") is not None
        )
        cp = (
            family.get("counterpoise_detected")
            or family.get("counterpoise_corrected_energy_hartree") is not None
        )
        source = "standard"
        energy = parsed.get("last_scf_energy_hartree")
        if oniom or cp or parsed.get("energy_scope") == "qmmm":
            energy, source = None, "unresolved"
            if oniom and not cp and family.get("oniom_layers_complete"):
                energy = family.get("oniom_extrapolated_energy_hartree")
                source = "oniom_extrapolated"
            elif cp and not oniom and family.get("bsse_energy_hartree") is not None:
                energy = family.get("counterpoise_corrected_energy_hartree")
                source = "counterpoise_corrected"
            if energy is None or raw.get("scientific_gate_status") == "BLOCK":
                source = "unresolved"
        elif totals := (parsed.get("printed_electronic") or {}).get("correlated_total_hartree"):
            level = raw.get("level")
            energy = totals.get(level)
            source = level if energy is not None else "unresolved"
        elif energy is None:
            energy = raw.get("energy_hartree")
        nodes.append(
            {
                "label": str(raw.get("label") or raw.get("task_id") or len(nodes)),
                "energy_hartree": float(energy) if energy is not None else None,
                "gate_status": raw.get("scientific_gate_status"),
                "energy_source": source,
            }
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
