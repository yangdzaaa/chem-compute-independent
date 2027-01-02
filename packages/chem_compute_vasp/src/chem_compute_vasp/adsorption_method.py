"""Explicit Hamiltonian evidence from the three collected adsorption calculations."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from typing import Any

from chem_compute_vasp.execution_settings import XmlSettings
from chem_compute_vasp.input_validation import ldau_species_settings

JsonDict = dict[str, Any]
_NO_WIDTH = {-2, -3, -4, -5}
METHOD_FIELDS = {
    "GGA", "METAGGA", "LHFCALC", "AEXX", "HFSCREEN",
    "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ",
}


def energy_settings(text: str, method: XmlSettings, xml: JsonDict, *, pair_out: JsonDict | None = None) -> JsonDict:
    """Use executed parameters only, never current INCAR/KPOINTS or PAW ENMAX."""
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches
    from chem_compute_vasp.execution_settings import OutcarSettings, within_print_resolution
    from chem_compute_vasp.periodic_sampling import OutcarGrid

    log, sampling = OutcarSettings(), OutcarGrid()
    log.consume(text)
    for line in text.splitlines():
        sampling.consume(line)
    sources = {}
    issues = []
    cutoff = selected = None
    for source, tags, prior, key in (
        ("vasprun.xml.parameters.ENMAX", method.values["parameters"], method.prior["parameters"], "ENMAX"),
        ("vasprun.xml.parameters.ENCUT", method.values["parameters"], method.prior["parameters"], "ENCUT"),
        ("OUTCAR.parameters.ENCUT", log.parameters, log.prior_parameters, "ENCUT"),
    ):
        if key not in tags:
            continue
        for token in [tags[key], *prior.get(key, [])]:
            try:
                value = float(token.upper().replace("D", "E"))
            except ValueError:
                continue
            if not math.isfinite(value) or value <= 0 or len(token) > 48:
                continue
            sources.setdefault(source, []).append(token)
            if cutoff is None:
                cutoff, selected = value, token
            elif (not math.isclose(cutoff, value, rel_tol=1e-6)
                  and not within_print_resolution("ENCUT", selected, token, source)):
                issues.append("ENCUT")

    grid = xml.get("adsorption_grid", {})
    mesh = None if grid.get("ambiguous") else grid.get("divisions")
    center = grid.get("centering", "").lower()
    shift = grid.get("usershift")
    offsets = None
    if mesh and shift and center in ("gamma", "monkhorst", "monkhorst-pack"):
        offsets = [(s + (0.5 if center != "gamma" and n % 2 == 0 else 0)) % 1
                   for s, n in zip(shift, mesh, strict=True)]
    if mesh and sampling.mesh and mesh != sampling.mesh:
        issues.append("k_mesh")

    # Only trust the executed settings of an unambiguous OUTCAR segment.
    headers = list(re.finditer(r"^[ \t]*vasp\.\d", text, re.M))
    bound = len(headers) == 1

    def collect(tags, parameters, conflicts):
        for tag in tags:
            records = {}
            for source, values, previous in (
                ("vasprun.xml", method.values["parameters"], method.prior["parameters"]),
                ("OUTCAR", log.parameters if bound else {}, log.prior_parameters),
            ):
                if tag not in values or values[tag].upper() in {"", "--", "?", "UNKNOWN", "N/A"}:
                    continue
                records[source] = values[tag]
                first = next(iter(records.values()))
                if any(not outcar_method_setting_matches(tag, first, value)
                       and not within_print_resolution(tag, first, value, source)
                       for value in (values[tag], *previous.get(tag, []))):
                    conflicts.append(tag)
            if records:
                parameters[tag] = records

    smearing: JsonDict = {}
    smearing_conflicts: list[str] = []
    if pair_out is not None:
        expected = {"mesh": mesh, "shift": shift, "centering": "Gamma" if center == "gamma" else "Monkhorst"} if offsets else None
        check = sampling.compare(expected, None) if bound else {"status": "unverified_run_header"}
        pair_out.update(kpoints=check, parameters={}, conflicts=[])
        if check["status"] == "mismatch":
            pair_out["conflicts"].append("k_mesh" if check.get("mesh_conflict") else "k_shift")
        if bound:
            pair_out["outcar_titles"] = re.findall(
                r"^[ \t]*TITEL[ \t]*=[ \t]*([^\n]{1,200})$", text[headers[0].end():], re.M,
            )
        collect(("ISMEAR", "SIGMA", "ISPIN", "NELECT", "NUPDOWN", "LSORBIT", "LNONCOLLINEAR"),
                pair_out["parameters"], pair_out["conflicts"])
    else:
        collect(("ISMEAR", "SIGMA"), smearing, smearing_conflicts)
    return dict(
        cutoff_ev=None if "ENCUT" in issues else cutoff,
        cutoff_sources=sources, xml_grid=grid, outcar_mesh=sampling.mesh,
        smearing=smearing, smearing_conflicts=sorted(set(smearing_conflicts)),
        mesh=mesh or sampling.mesh, offsets=offsets, conflicts=issues,
    )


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


def _slab_smearing(settings: JsonDict) -> tuple[int | None, float | None]:
    """Keep missing or ambiguous output distinct from a measured difference."""
    tags = settings.get("smearing", {})
    conflicts = settings.get("smearing_conflicts", [])

    def value(key: str) -> str:
        return "" if key in conflicts else next(iter(tags.get(key, {}).values()), "")

    return slab_smearing(value("ISMEAR"), value("SIGMA"))


def slab_smearing(ismear: str, sigma: str) -> tuple[int | None, float | None]:
    """Read explicit slab occupation settings without inventing missing widths."""
    try:
        mode = int(ismear)
    except ValueError:
        return None, None
    # Fixed occupations and ordinary tetrahedra do not use the printed width.
    if mode in _NO_WIDTH:
        return mode, None
    try:
        width = float(sigma.upper().replace("D", "E"))
    except ValueError:
        return mode, None
    return mode, width if math.isfinite(width) and width >= 0 else None


def adsorption_method_review(runs: JsonDict, *, covered_group: bool = False) -> JsonDict:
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
            "energy_settings": data["outcar_summary"].get("adsorption_energy_settings", {}),
            "energy_source": data["energy_summary"]["selected_energy_source"],
            "geometry_evidence": "static" if data["outcar_summary"].get("static_observation", {}).get("mode_verified")
            else "ionic_converged" if data["convergence_summary"]["ionic_converged"] else "unverified",
            "species_order": structure.get("species", []),
            "source": "vasprun.xml.parameters" if tags else "not_observed",
        }
        for tag in entry["energy_settings"].get("conflicts", []):
            blockers.append(f"{role}:conflicting_energy_setting:{tag}")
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
        checks = ["cutoff_ev"]
        compare_slabs = covered_group or {left, right} == {"clean_slab", "slab_adsorbate"}
        if compare_slabs:
            checks.extend(("mesh", "offsets"))
        for key in checks:
            x, y = (details[r]["energy_settings"].get(key) for r in (left, right))
            if x is None or y is None:
                continue
            if key == "cutoff_ev":
                different = not math.isclose(x, y, rel_tol=1e-6)
            elif key == "offsets":
                different = any(abs(math.remainder(u - v, 1)) > 1e-8 for u, v in zip(x, y, strict=True))
            else:
                different = x != y
            if different:
                tag = {"cutoff_ev": "ENCUT", "mesh": "k_mesh", "offsets": "k_shift"}[key]
                conflicts.append(dict(roles=[left, right], tag=tag, values=[x, y]))
        if compare_slabs:
            # TOTEN is the electronic free energy. A matching cell and mesh do
            # not remove dependence on the occupation scheme. Gas is independent.
            (ma, wa), (mb, wb) = (_slab_smearing(details[r]["energy_settings"]) for r in (left, right))
            for role, mode in ((left, ma), (right, mb)):
                for tag in details[role]["energy_settings"].get("smearing_conflicts", []):
                    if tag == "ISMEAR" or (mode is not None and mode not in _NO_WIDTH):
                        blockers.append(f"{role}:conflicting_energy_setting:{tag}")
            if ma is not None and mb is not None and ma != mb:
                conflicts.append(dict(roles=[left, right], tag="ISMEAR", values=[ma, mb]))
            elif wa is not None and wb is not None and not math.isclose(wa, wb, rel_tol=1e-6):
                conflicts.append(dict(roles=[left, right], tag="SIGMA", values=[wa, wb]))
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
    advice = ""
    if any(c["tag"] in {"ISMEAR", "SIGMA"} for c in conflicts):
        advice = ("For slab TOTEN choose a common occupation scheme and applicable width. Reuse matched "
                  "records; obtain only missing static energies on checked geometries. Check active forces "
                  "under the target settings before claiming relaxation. Do not substitute sigma->0 or "
                  "energy without entropy for TOTEN. ")
    return {
        "scope": "Observed cutoff, clean/covered slab sampling and occupation settings, XML XC and shared species DFT+U. "
                 "Null means unknown, not agreement. Gas grids are independent. Not proof of matching methods.",
        "next_check": advice + "Check only disputed or missing settings first. For a cutoff change, look for an existing "
                      "static energy at the intended cutoff; verify its POSCAR against the relaxed CONTCAR. "
                      "Match sampling between slabs, not to an isolated molecule. Do not repeat relaxation by default.",
        "runs": details, "conflicts": conflicts, "blockers": list(dict.fromkeys(blockers)),
    }


def configuration_method_review(runs: JsonDict, evidence: JsonDict) -> JsonDict:
    """Same-composition covered pair only: unlike gas/slab comparisons NELECT must agree."""
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches

    review = adsorption_method_review(runs, covered_group=True)
    labels = {}
    for role, item in evidence.items():
        observation = review["runs"][role]
        species = observation["species_order"]
        for source in ("outcar_titles", "xml_titles"):
            # Only compare complete, ordered PAW title records. They are not file hashes.
            titles = [" ".join(v.split()) for v in item.pop(source, [])]
            if not titles or len(titles) != len(species):
                continue
            matches = [re.fullmatch(r"PAW\w* ([A-Z][a-z]?)(?:_[\w.-]+)? \d{1,2}[A-Za-z]{3}\d{4}", t)
                       for t in titles]
            if not all(matches):
                continue
            item[source] = titles
            if any(re.fullmatch("[A-Z][a-z]?", element) and match[1] != element
                   for match, element in zip(matches, species, strict=True)):
                item["conflicts"].append("PAW_species")
            if labels.setdefault(role, titles) != titles:
                item["conflicts"].append("PAW_TITEL")
        item["paw_label_status"] = "reported" if role in labels else "not_verified"
        if any(tag.startswith("PAW_") for tag in item["conflicts"]):
            item["paw_label_status"] = "conflict"
        item["conflicts"] = sorted(set(item["conflicts"]))
        observation["configuration_evidence"] = item
        for tag in item["conflicts"]:
            issue = f"{role}:conflicting_energy_setting:{tag}"
            if issue not in review["blockers"]:
                review["blockers"].append(issue)
    left, right = evidence
    a, b = (evidence[role]["parameters"] for role in (left, right))
    for tag in sorted((a.keys() & b.keys()) | {"PAW_TITEL"}):
        if tag == "PAW_TITEL":
            if len(labels) != 2 or labels[left] == labels[right]:
                continue
            values = [labels[left], labels[right]]
        else:
            values = [next(iter(row[tag].values())) for row in (a, b)]
            if outcar_method_setting_matches(tag, *values):
                continue
        review["conflicts"].append(dict(roles=[left, right], tag=tag, values=values))
        review["blockers"].append(f"adsorption_method_mismatch:{tag}")
    review.update(potential_file_identity_verified=False, final_electronic_state_verified=False)
    review["scope"] += (" For this pair only: compare printed spin controls, electron count, smearing "
                        "and ordered PAW titles where available. Missing evidence is unknown. "
                        "NKPTS is not the full mesh; equal labels or ISPIN do not verify files or final states.")
    return review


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
