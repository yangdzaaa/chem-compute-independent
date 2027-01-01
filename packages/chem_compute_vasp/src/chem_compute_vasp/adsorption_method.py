"""Explicit Hamiltonian evidence from the three collected adsorption calculations."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from typing import Any

from chem_compute_vasp.execution_settings import XmlSettings
from chem_compute_vasp.input_validation import ldau_species_settings

JsonDict = dict[str, Any]
METHOD_FIELDS = {
    "GGA", "METAGGA", "LHFCALC", "AEXX", "HFSCREEN",
    "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ",
}


def observation(method: XmlSettings) -> JsonDict:
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches

    params = {
        k: v for k, v in method.values["parameters"].items()
        if k in METHOD_FIELDS and len(v) <= 4096 and v.upper() not in {"", "--", "?", "UNKNOWN", "N/A"}
    }
    if not params:
        return {}
    repeated = sorted(
        k for k, prior in method.prior["parameters"].items()
        if k in params and any(not outcar_method_setting_matches(k, params[k], value) for value in prior)
    )
    return {
        "adsorption_parameters": params,
        **({"ambiguous_adsorption_parameters": repeated} if repeated else {}),
    }


def _channel(tags: dict[str, str], block: JsonDict) -> dict[str, float]:
    """Ignore dummy values on disabled channels; Dudarev uses U-J, not U alone."""
    if block.get("LDAUL") == -1:
        return {"active": 0}
    if "LDAUL" not in block:
        return {}
    values = {k: block[k] for k in ("LDAUL", "LDAUU", "LDAUJ") if k in block}
    if tags.get("LDAUTYPE") == "2" and {"LDAUU", "LDAUJ"} <= values.keys():
        effective = values.pop("LDAUU") - values.pop("LDAUJ")
        if not math.isfinite(effective):
            return {}
        values["U_eff"] = effective
        values["active"] = float(effective != 0)
    return values


def _channels(
    role: str, evidence: JsonDict, structure: JsonDict, blockers: list[str],
) -> dict[str, dict[str, float]]:
    tags = evidence["parameters"]
    species = structure.get("species", [])
    if tags.get("LDAU", "").strip(".").upper() in {"FALSE", "F"}:
        return {symbol: {"active": 0} for symbol in species}
    if not structure.get("valid"):
        return {}
    try:
        order = ldau_species_settings(tags, {"symbols": species, "counts": structure["counts"]})
    except ValueError as exc:
        blockers.append(f"{role}:xml_method:{exc}")
        return {}
    if not order:
        return {}
    # An element may represent several distinct potentials. Do not choose a
    # site by element alone if its blocks have different settings.
    unique: dict[str, dict[str, float]] = {}
    ambiguous: set[str] = set()
    for block in order["blocks"]:
        element = block["symbol"]
        channel = _channel(tags, block)
        if unique.setdefault(element, channel) != channel:
            ambiguous.add(element)
    if ambiguous:
        evidence["unresolved_species_blocks"] = sorted(ambiguous)
    return {key: value for key, value in unique.items() if key not in ambiguous}


def adsorption_method_review(runs: JsonDict) -> JsonDict:
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches

    details: JsonDict = {}
    blockers: list[str] = []
    channels: dict[str, dict[str, dict[str, float]]] = {}
    for role, package in runs.items():
        data = package.parsed_result.data
        xml = data.get("vasprun_summary", {})
        tags = xml.get("adsorption_parameters", {})
        structure = data.get("contcar_summary", {})
        entry = details[role] = {
            "task_id": package.task_id, "parameters": tags,
            "species_order": structure.get("species", []),
            "source": "vasprun.xml.parameters" if tags else "not_observed",
        }
        for tag in xml.get("ambiguous_adsorption_parameters", []):
            blockers.append(f"{role}:ambiguous_xml_method:{tag}")
        order = xml.get("adsorption_species_blocks")
        if order and structure.get("valid"):
            entry["xml_species_blocks"] = order
            if (order["counts"] != structure["counts"]
                    or any(declared.isalpha() and len(declared) <= 2 and actual != declared
                           for actual, declared in zip(order["species"], structure["species"], strict=True))):
                blockers.append(f"{role}:xml_species_blocks_mismatch")
                channels[role] = {}
                continue
        channels[role] = _channels(role, entry, structure, blockers)

    conflicts: list[JsonDict] = []
    for left, right in combinations(details, 2):
        a, b = details[left]["parameters"], details[right]["parameters"]
        keys = {"GGA", "METAGGA", "LHFCALC"}
        if all(s.get("LHFCALC", "").strip(".").upper() in {"T", "TRUE"} for s in (a, b)):
            keys.update(("AEXX", "HFSCREEN"))
        for tag in sorted(keys & a.keys() & b.keys()):
            if not outcar_method_setting_matches(tag, a[tag], b[tag]):
                conflicts.append(dict(roles=[left, right], tag=tag, values=[a[tag], b[tag]]))
        for element in sorted(channels[left].keys() & channels[right].keys()):
            x, y = channels[left][element], channels[right][element]
            fields = x.keys() & y.keys()
            if x.get("active") == 0 or y.get("active") == 0:
                fields &= {"active"}
            elif ("LDAUL" in fields and "LDAUTYPE" in a and "LDAUTYPE" in b
                  and not outcar_method_setting_matches("LDAUTYPE", a["LDAUTYPE"], b["LDAUTYPE"])):
                conflicts.append(dict(roles=[left, right], element=element, tag="LDAUTYPE",
                                      values=[a["LDAUTYPE"], b["LDAUTYPE"]]))
                continue
            for key in sorted(fields):
                if not math.isclose(x[key], y[key], rel_tol=1e-6, abs_tol=1e-6):
                    conflicts.append(dict(roles=[left, right], element=element,
                                          tag="LDAU" if key == "active" else key, values=[x[key], y[key]]))
    for difference in conflicts:
        suffix = ":" + difference["element"] if "element" in difference else ""
        blockers.append(f"adsorption_method_mismatch:{difference['tag']}{suffix}")
    return {
        "scope": "explicit XML XC and shared species DFT+U only; not proof of matching methods",
        "runs": details, "conflicts": conflicts, "blockers": list(dict.fromkeys(blockers)),
    }


def constraint_summary(text: str, mask: tuple, structure: JsonDict) -> JsonDict:
    """Use the same POSCAR bytes as the active-force check. Keep reordered sites together."""
    lines = text.splitlines()
    start = 9 if lines[7].strip().lower().startswith("s") else 8
    direct = lines[start - 1].strip().lower().startswith("d")
    rows = defaultdict(list)
    offset = 0
    for symbol, count in zip(structure["species"], structure["counts"], strict=True):
        for i in range(offset, offset + count):
            flags = "".join("T" if free else "F" for free in mask[i])
            site = tuple(map(float, lines[start + i].split()[:3])) if direct else ()
            rows[symbol].append((site, flags))
        offset += count
    summary = {}
    for symbol, atoms in rows.items():
        entry = summary[symbol] = dict(counts=dict(Counter(flags for _, flags in atoms)))
        sites = sorted(site for site, _ in atoms)
        if direct and len(set(sites)) == len(sites):
            entry["direct_sites_sha256"] = sha256(repr(sites).encode()).hexdigest()
            entry["masked_sites_sha256"] = sha256(repr(sorted(atoms)).encode()).hexdigest()
    return summary


def surface_review(runs: JsonDict) -> JsonDict:
    """Test the shared slab basis only; the isolated reference has its own boundary conditions."""
    data = {role: run.parsed_result.data for role, run in runs.items()}
    slabs = ("clean_slab", "slab_adsorbate")
    cells = {role: data[role]["contcar_summary"].get("lattice_angstrom") for role in slabs}
    mismatch = all(cells.values()) and any(
        abs(x - y) > 2e-5
        for a, b in zip(*cells.values(), strict=True)
        for x, y in zip(a, b, strict=True)
    )
    masks = {role: d["force_summary"].get("poscar_constraints", {}) for role, d in data.items()}
    clean, covered = (masks[role] for role in slabs)
    shared = set(data["isolated_adsorbate"]["contcar_summary"]["species"]) & clean.keys()
    checks = {}
    for symbol in sorted((clean.keys() & covered.keys()) - shared):
        a, b = clean[symbol], covered[symbol]
        if a["counts"] != b["counts"]:
            checks[symbol] = "different_direct_mask_counts"
        elif a.get("direct_sites_sha256") and a["direct_sites_sha256"] == b.get("direct_sites_sha256"):
            checks[symbol] = ("same_masks_at_same_direct_sites"
                              if a["masked_sites_sha256"] == b["masked_sites_sha256"]
                              else "different_masks_at_same_direct_sites")
        else:
            checks[symbol] = "same_counts_only"
    static = [role for role in slabs if data[role]["outcar_summary"].get("static_observation", {}).get("mode_verified")]
    blockers = ["covered_clean_cell_mismatch"] if mismatch else []
    if not static and any(result.startswith("different_") for result in checks.values()):
        blockers.append("covered_clean_constraint_mismatch")
    return dict(
        slab_cells_angstrom=cells, static_slabs=static, substrate_mask_check=checks,
        unresolved_shared_species=sorted(shared), poscar_direct_mask_counts={
            role: {symbol: m["counts"] for symbol, m in block.items()} for role, block in masks.items()
        },
        blockers=blockers,
        scope="Compare slab CONTCAR cells and substrate-only POSCAR Direct freedoms. "
              "Counts do not prove atom identity. Static forces do not establish relaxation. "
              "The isolated reference need not share the slab cell or fixed layers.",
    )
