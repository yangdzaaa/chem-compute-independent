from __future__ import annotations

import json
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
