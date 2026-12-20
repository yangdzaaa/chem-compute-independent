"""Lossless ORCA input inspection; scientific choices stay explicit in the input.

The native molecular route supports one job with Cartesian xyz/xyzfile geometry.
Other ORCA blocks are preserved rather than normalized into another engine's model.
"""

from __future__ import annotations

import math
import re
from typing import Any

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
ATOM = re.compile(rf"^\s*([A-Za-z]{{1,2}})\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*(?:#.*)?$")
GEOMETRY = re.compile(
    r"^[ \t]*\*[ \t]*(xyzfile|xyz)[ \t]+([+-]?\d+)[ \t]+([1-9]\d*)(?=\s|$)([^\r\n]*)",
    re.M | re.I,
)
PAL_SHORTHAND = re.compile(r"(?<!\S)PAL(\d+)(?=\s|$)", re.I)


def printed_number(raw: str) -> float:
    """Decode a Fortran token. Callers decide whether nonfinite values are admissible."""
    return float(raw.replace("D", "E").replace("d", "e"))


def angstrom_per_unit(unit: str) -> float:
    if unit == "bohr":
        from ase.units import Bohr

        return Bohr
    return 1.0


def replace_positions(parsed, positions_angstrom):
    """Replace only the coordinate fields, retaining comments and line endings."""
    text = parsed["text"]
    factor = angstrom_per_unit(parsed["input_length_unit"])
    parts, cursor = [], 0
    for (start, end), position in zip(parsed["atom_rows"], positions_angstrom, strict=True):
        tokens = list(re.finditer(r"\S+", text[start:end]))
        parts.append(text[cursor : start + tokens[1].start()])
        parts.append("  ".join(f"{v / factor:.15f}" for v in position))
        cursor = start + tokens[3].end()
    parts.append(text[cursor:])
    return "".join(parts)


def conformer_input(candidate, settings):
    cores, memory = settings["nprocs"], settings["maxcore_mb"]
    if any(type(v) is not int or v < 1 for v in (cores, memory)):
        raise ValueError("positive_orca_resources_required")
    text = (
        f"! {settings['keywords']}\n%pal nprocs {cores} end\n%maxcore {memory}\n"
        f"# {candidate['candidate_id']}\n* xyz {candidate['charge']} {candidate['multiplicity']}\n"
        f"{candidate['coordinates']}\n*\n"
    )
    audit = audit_input(text)
    if audit["blockers"]:
        raise ValueError(",".join(audit["blockers"]))
    if audit["input_length_unit"] == "bohr":
        # Candidate and IRC geometries are supplied in angstrom irrespective of route.
        parsed = inspect_input(text)
        return replace_positions(parsed, (row for _, row in parsed["atoms"]))
    return text


def inspect_input(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or "\0" in text:
        raise ValueError("orca_input_text_invalid")
    # Replace comment bytes with spaces to retain exact offsets for edits.
    visible = re.sub(r"#[^\r\n]*", lambda m: " " * len(m[0]), text)
    keywords = list(re.finditer(r"^[ \t]*!([^\r\n]*)", visible, re.M))
    geometries = list(GEOMETRY.finditer(visible))
    pal = list(re.finditer(r"%pal\b[^%]*?\bend\b", visible, re.I))
    nprocs = list(re.finditer(r"\bnprocs\s+(\d+)(?=\s|$)", pal[0][0], re.I)) if len(pal) == 1 else []
    maxcore = list(re.finditer(r"%maxcore\s+(\d+)(?=\s|$)", visible, re.I))
    blockers = []
    if not keywords:
        blockers.append("orca_explicit_keywords_required")
    if len(geometries) != 1:
        blockers.append("orca_one_explicit_xyz_geometry_required")
    if re.search(r"\$(?:new_job|compound)\b", visible, re.I):
        blockers.append("orca_multiple_jobs_require_separate_tasks")
    if len(pal) > 1 or len(nprocs) > 1 or len(maxcore) > 1:
        blockers.append("orca_duplicate_resource_blocks")
    if len(re.findall(r"%pal\b", visible, re.I)) != len(pal):
        blockers.append("orca_pal_block_unterminated")
    if len(re.findall(r"%maxcore\b", visible, re.I)) != len(maxcore):
        blockers.append("orca_maxcore_invalid")
    words = " ".join(m[1].strip() for m in keywords)
    shorthand = PAL_SHORTHAND.findall(words)
    if (shorthand and pal) or len(shorthand) > 1:
        blockers.append("orca_parallel_resource_conflict")
    cores = int(nprocs[0][1]) if nprocs else int(shorthand[0]) if shorthand else 1
    if (pal and not nprocs) or cores < 1:
        blockers.append("orca_nprocs_invalid")
    geometry = geometries[0] if len(geometries) == 1 else None
    atoms = []
    rows = []
    dependencies = []
    geometry_source = None
    if geometry:
        if geometry[1].lower() == "xyzfile":
            filename = re.fullmatch(r'\s*(?:"([^"\r\n]+)"|([^\s]+))\s*', geometry[4])
            if not filename:
                blockers.append("orca_xyzfile_reference_invalid")
            else:
                geometry_source = filename[1] or filename[2]
                dependencies.append(geometry_source)
        else:
            if geometry[4].strip():
                blockers.append("orca_xyz_state_line_invalid")
            closing = re.search(r"^[ \t]*\*[ \t\r]*$", visible[geometry.end() :], re.M)
            if not closing:
                blockers.append("orca_xyz_geometry_unterminated")
            else:
                start = visible.find("\n", geometry.end()) + 1
                end = geometry.end() + closing.start()
                offset = start
                for line in text[start:end].splitlines(keepends=True):
                    if line.strip() and not line.lstrip().startswith("#"):
                        match = ATOM.fullmatch(line.rstrip("\r\n"))
                        if not match:
                            blockers.append("orca_cartesian_atom_invalid")
                        else:
                            values = [printed_number(v) for v in match.groups()[1:]]
                            atoms.append((match[1].capitalize(), values))
                            rows.append((offset, offset + len(line)))
                    offset += len(line)
                if not atoms:
                    blockers.append("orca_xyz_geometry_empty")
    moinp = re.findall(r'(?i)(?<![\w])%?moinp\s+"([^"\r\n]+)"', visible)
    dependencies.extend(moinp)
    for match in re.finditer(r'(?im)^\s*%pointcharges\s+"([^"\r\n]+)"', visible):
        dependencies.append(match[1])
    hessians = re.findall(r'(?i)\b(?:InHessName|Hess_Filename)\s+"([^"\r\n]+)"', visible)
    dependencies.extend(hessians)
    if geometry_source is not None and any(
        geometry_source.casefold() == filename.casefold() for filename in (*moinp, *hessians)
    ):
        blockers.append("orca_geometry_dependency_has_conflicting_role")
    solvents = re.findall(r"(?i)\b(CPCM|SMD)\(([^)]+)\)", words)
    solvents.extend(("SMD", m[1]) for m in re.finditer(r'(?i)\bSMDsolvent\s+"([^"]+)"', visible))
    task_words = set(words.lower().split())
    if "bohrs" in task_words and "angs" in task_words:
        blockers.append("orca_conflicting_coordinate_units")
    reads_orbitals = "moread" in task_words or bool(re.search(r"(?i)\bguess\s+moread\b", visible))
    if reads_orbitals and not moinp:
        blockers.append("orca_moread_requires_explicit_moinp")
    if len(moinp) > 1:
        blockers.append("orca_multiple_moinp_references")
    if moinp and not reads_orbitals:
        blockers.append("orca_moinp_requires_moread")
    if re.search(r"(?i)\bInHess\s+Read\b", visible) and not hessians:
        blockers.append("orca_inhess_read_requires_explicit_hessian")
    ts = "optts" in task_words
    scan = re.search(r"(?is)%geom\b(?:(?!\bend\b).)*?\bscan\b(.*?)\bend\b", visible)
    grid = (
        re.fullmatch(
            rf"\s*[BAD]\s+(?:\d+\s*){{2,4}}=\s*{NUMBER}\s*,\s*{NUMBER}\s*,\s*(\d+)\s*",
            scan[1],
            re.I,
        )
        if scan
        else None
    )
    td = re.search(r"(?is)%(?:tddft|cis)\b(.*?)\bend\b", visible)
    roots = re.search(r"(?i)\bnroots\s+(\d+)\b", td[1]) if td else None
    return {
        "text": text,
        "keywords": words,
        "input_length_unit": "bohr" if "bohrs" in task_words else "angstrom",
        "keyword_matches": keywords,
        "geometry_match": geometry,
        "pal_matches": pal,
        "nprocs_matches": nprocs,
        "maxcore_matches": maxcore,
        "nprocs": cores,
        "maxcore_mb": int(maxcore[0][1]) if len(maxcore) == 1 else None,
        "charge": int(geometry[2]) if geometry else None,
        "multiplicity": int(geometry[3]) if geometry else None,
        "atoms": atoms,
        "atom_rows": rows,
        "dependencies": list(dict.fromkeys(dependencies)),
        "geometry_source": geometry_source,
        "orbital_source": moinp[0] if len(moinp) == 1 else None,
        "hessian_sources": list(dict.fromkeys(hessians)),
        "solvent_requests": [
            {"model": model.upper(), "solvent": solvent} for model, solvent in solvents
        ],
        "transition_state_requested": ts,
        "scan_requested": bool(scan),
        "scan_point_count": int(grid[1]) if grid else None,
        "irc_requested": "irc" in task_words,
        "nmr_requested": "nmr" in task_words,
        "excited_states_requested": bool(td or task_words & {"tddft", "tda", "cis"}),
        "requested_roots": int(roots[1]) if roots else None,
        "optimization_requested": ts
        or bool(scan)
        or bool(task_words & {"opt", "tightopt", "looseopt", "verytightopt", "copt"}),
        "frequency_requested": bool(task_words & {"freq", "anfreq", "numfreq"}),
        "blockers": list(dict.fromkeys(blockers)),
    }


def geometry_blockers(atoms, charge, multiplicity):
    from ase.data import atomic_numbers

    if any(
        symbol not in atomic_numbers or not all(math.isfinite(v) for v in xyz)
        for symbol, xyz in atoms
    ):
        return ["orca_unknown_element_or_nonfinite_coordinate"]
    if atoms and charge is not None and multiplicity is not None:
        electrons = sum(atomic_numbers[symbol] for symbol, _ in atoms) - charge
        unpaired = multiplicity - 1
        if electrons <= 0 or unpaired > electrons or (electrons - unpaired) % 2:
            return ["orca_electron_multiplicity_parity_mismatch"]
    return []


def audit_input(text: str) -> dict[str, Any]:
    from .electronic_methods import input_methods

    parsed = inspect_input(text)
    blockers = parsed["blockers"].copy()
    atoms = parsed["atoms"]
    blockers.extend(geometry_blockers(atoms, parsed["charge"], parsed["multiplicity"]))
    return {
        key: parsed[key]
        for key in (
            "keywords",
            "input_length_unit",
            "nprocs",
            "maxcore_mb",
            "charge",
            "multiplicity",
            "dependencies",
            "geometry_source",
            "orbital_source",
            "hessian_sources",
            "solvent_requests",
            "optimization_requested",
            "frequency_requested",
            "transition_state_requested",
            "scan_requested",
            "scan_point_count",
            "irc_requested",
            "nmr_requested",
            "excited_states_requested",
            "requested_roots",
        )
    } | {
        "blockers": list(dict.fromkeys(blockers)),
        "warnings": [],
        "atom_count": len(atoms),
        "electronic_model_request": input_methods(parsed["keywords"], text),
        "defaults_applied": False,
    }
