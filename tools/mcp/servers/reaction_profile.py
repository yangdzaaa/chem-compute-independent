from __future__ import annotations

import json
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
            "Prioritize shared references across hypotheses. A complete node list cannot assign mechanism.",
            profile_schema({
                "hypotheses": {"type": "array", "items": {"type": "object",
                    "description": "name, required_labels, controls, missing_evidence"}},
                "reference_requirements": {"type": "object",
                    "description": "Expected method, charge, multiplicity, energy_kind and geometry_hash by label. Include temperature_k for thermal data."},
            }),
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
    mixed = [field for field in ("energy_kind", "method", "temperature_k")
             if any(field in n for n in raw) and
             (any(n.get(field) is None for n in raw) or len({str(n[field]) for n in raw}) > 1)]
    if mixed:
        return boundary({"blockers": ["incomparable_reference_data"], "fields": mixed, "table": []},
                        status="BLOCK", side_effect_level="P0_readonly")
    nodes = normalize_nodes(arguments.get("nodes") or [])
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
    labels = {str(node.get("label")) for node in nodes}
    required = [str(label) for label in arguments.get("required_labels") or []]
    requirements = arguments.get("reference_requirements") or {}
    conflicts = {}
    for label, expected in requirements.items():
        required.append(label)
        matches = [node for node in nodes if node.get("label") == label]
        fields = {"method", "charge", "multiplicity", "energy_kind", "geometry_hash", *expected}
        if expected.get("energy_kind") != "electronic":
            fields.add("temperature_k")
        if len(matches) != 1:
            conflicts[label] = ["ambiguous" if matches else "absent"]
        else:
            mismatch = sorted(key for key in fields if expected.get(key) in (None, "")
                              or matches[0].get(key) != expected[key])
            if mismatch:
                conflicts[label] = mismatch
    labels.difference_update(conflicts)
    hypotheses = []
    coverage = {}
    for hypothesis in arguments.get("hypotheses", []):
        needed = list(dict.fromkeys(hypothesis["required_labels"]))
        required.extend(needed)
        gaps = [label for label in needed if label not in labels]
        for label in gaps:
            coverage.setdefault(label, []).append(hypothesis["name"])
        hypotheses.append({**hypothesis, "missing": gaps, "mechanism": "not_evaluated"})
    missing = [label for label in dict.fromkeys(required) if label not in labels]
    missing.sort(key=lambda label: -len(coverage.get(label, [])))
    return boundary(
        {"missing": missing, "hypotheses": hypotheses, "affected_hypotheses": coverage,
         "reference_conflicts": conflicts, "mechanism": "not_evaluated",
         "review": ["barriers", "solvation", "experimental_controls"]},
        status="PASS" if not missing else "BLOCK",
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
        energy = parsed.get("last_scf_energy_hartree")
        if energy is None:
            energy = raw.get("energy_hartree")
        nodes.append(
            {
                "label": str(raw.get("label") or raw.get("task_id") or len(nodes)),
                "energy_hartree": float(energy) if energy is not None else None,
                "gate_status": raw.get("scientific_gate_status"),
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
