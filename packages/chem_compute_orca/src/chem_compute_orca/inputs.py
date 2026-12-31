"""Lossless ORCA input inspection; scientific choices stay explicit in the input.

The native molecular route supports one job with Cartesian xyz/xyzfile geometry.
Other ORCA blocks are preserved rather than normalized into another engine's model.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
ATOM = re.compile(rf"^\s*([A-Za-z]{{1,2}})\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*(?:#.*)?$")
GEOMETRY = re.compile(
    r"^[ \t]*\*[ \t]*(xyzfile|xyz)[ \t]+([+-]?[0-9]{1,16})[ \t]+([1-9][0-9]{0,15})(?=\s|$)([^\r\n]*)",
    re.M | re.I,
)
PAL_SHORTHAND = re.compile(r"(?<!\S)PAL(\d+)(?=\s|$)", re.I)


def state_value(value: object, *, minimum: int | None = None) -> int | None:
    """Require an exact integer label before any formatting or comparison."""
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]{1,16}", value.strip()):
        value = int(value)
    if type(value) is not int or abs(value) >= 2**53 or (minimum is not None and value < minimum):
        return None
    return value


def printed_number(raw: str) -> float:
    """Decode a Fortran token. Callers decide whether nonfinite values are admissible."""
    return float(raw.replace("D", "E").replace("d", "e"))


def angstrom_per_unit(unit: str) -> float:
    if unit == "bohr":
        from ase.units import Bohr

        return Bohr
    return 1.0


def replace_positions(parsed: dict[str, Any], positions_angstrom: Iterable[Sequence[float]]) -> str:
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


def conformer_template(
    content: bytes,
    settings: dict[str, Any],
) -> tuple[Callable[[dict[str, Any], dict[str, Any]], str], dict[str, Any]]:
    """Bind one self-contained inline ORCA input to reviewed deck order, once per batch."""
    from chem_compute_core.molecular_candidates import candidates

    text = content.decode("utf-8")
    parsed = inspect_input(text)
    audit = audit_input(text)
    if audit["blockers"]:
        raise ValueError(",".join(audit["blockers"]))
    visible = re.sub(r"#[^\r\n]*", "", text)
    blocks = {key.casefold() for key in re.findall(r"%(\w+)", visible)}
    if (
        audit["dependencies"]
        or not parsed["atoms"]
        or blocks - {"pal", "maxcore", "geom", "freq", "scf", "cpcm"}
        or re.search(
            r"(?im)^\s*[@$]|\b(?:moread|autostart|restart|moinp|inhessname|hess_filename)\b",
            visible,
        )
    ):
        raise ValueError("orca_template_requires_self_contained_inline_job")
    if (
        not audit["keywords"].strip()
        or not audit["maxcore_mb"]
        or not (parsed["pal_matches"] or PAL_SHORTHAND.search(audit["keywords"]))
    ):
        raise ValueError("orca_template_explicit_keywords_and_resources_required")
    if any(audit[key] != settings[key] for key in ("charge", "multiplicity")):
        raise ValueError("orca_template_electronic_state_mismatch")

    # Comparing element sequences alone misses switches between inequivalent
    # centres of the same element, including indexed constraints.
    scale = angstrom_per_unit(parsed["input_length_unit"])
    atoms = parsed["atoms"]
    coordinates = "\n".join(
        symbol + " " + " ".join(str(component * scale) for component in position)
        for symbol, position in atoms
    )
    xyz = f"{len(atoms)}\ntemplate\n{coordinates}\n"
    list(
        candidates(
            xyz.encode(),
            {k: settings[k] for k in ("smiles", "charge", "multiplicity")},
            single_frame=True,
        )
    )
    title = re.compile(r"(?m)^[ \t]*#[ \t]*([a-f0-9]{64})[ \t]*\r?$")
    tags = list(title.finditer(text))
    if len(tags) > 1:
        raise ValueError("orca_template_multiple_candidate_tags")
    newline = "\r\n" if "\r\n" in text else "\n"

    def render(candidate: dict[str, Any], _: dict[str, Any]) -> str:
        coords = [
            list(map(float, line.split()[1:])) for line in candidate["coordinates"].splitlines()
        ]
        generated = replace_positions(parsed, coords)
        label: str = candidate["candidate_id"]
        if tags:
            return title.sub(lambda match: match[0].replace(match[1], label), generated)
        offset: int = parsed["geometry_match"].start()
        return generated[:offset] + "# " + label + newline + generated[offset:]

    return render, {
        key: audit[key]
        for key in (
            "keywords",
            "input_length_unit",
            "charge",
            "multiplicity",
            "nprocs",
            "maxcore_mb",
            "solvent_requests",
            "constraints_requested",
            "optimization_requested",
            "frequency_requested",
            "scan_requested",
        )
    }


def conformer_input(candidate: dict[str, Any], settings: dict[str, Any]) -> str:
    if not isinstance(settings.get("keywords"), str):
        raise ValueError("orca_explicit_keywords_required")
    cores, memory = settings["nprocs"], settings["maxcore_mb"]
    if any(type(v) is not int or v < 1 for v in (cores, memory)):
        raise ValueError("positive_orca_resources_required")
    charge = state_value(candidate.get("charge"))
    mult = state_value(candidate.get("multiplicity"), minimum=1)
    if charge is None or mult is None:
        raise ValueError("invalid_orca_charge_or_multiplicity")
    if "spin_multiplicity" in candidate and state_value(candidate["spin_multiplicity"]) != mult:
        raise ValueError("conflicting_spin_multiplicity")
    frozen = candidate.get("frozen_coordinates")
    geometry = ""
    if frozen:
        if re.search(r"(?i)%geom\b", settings["keywords"]):
            raise ValueError("candidate_conflicting_orca_geom")
        directives = [
            "    { " + item["kind"] + " " + " ".join(map(str, item["deck_atom_indices"])) + " C }"
            for item in frozen
        ]
        geometry = "\n".join(["%geom", "  Constraints", *directives, "  end", "end", ""])
    text = (
        f"! {settings['keywords']}\n%pal nprocs {cores} end\n%maxcore {memory}\n{geometry}"
        f"# {candidate['candidate_id']}\n* xyz {charge} {mult}\n"
        f"{candidate['coordinates']}\n*\n"
    )
    audit = audit_input(text)
    if audit["blockers"]:
        raise ValueError(",".join(audit["blockers"]))
    if frozen and (
        not audit["optimization_requested"] or not audit["constraints_requested"]
        or audit["frequency_requested"] or audit["irc_requested"]
        or set(audit["keywords"].lower().split()) & {"sp", "copt"}
    ):
        raise ValueError("candidate_orca_internal_coordinate_opt_required")
    if audit["input_length_unit"] == "bohr":
        # Candidate and IRC geometries are supplied in angstrom irrespective of route.
        parsed = inspect_input(text)
        return replace_positions(parsed, (row for _, row in parsed["atoms"]))
    return text


def _geometry_options(visible: str, atom_count: int | None) -> dict[str, Any]:
    """Read explicit zero-based constraints and the supported one-coordinate grid."""
    if not re.search(r"(?i)%geom\b", visible):
        return {"constraints_requested": False, "scan_requested": False, "scan_point_count": None, "blockers": []}
    blockers = []
    arity = {"B": 2, "A": 3, "D": 4, "C": 1}

    def check_indices(role: str, indices: list[int]) -> None:
        if len(set(indices)) != len(indices) or (
            atom_count is not None and any(index >= atom_count for index in indices)
        ):
            blockers.append(f"orca_{role}_atom_index_invalid")

    # Constraints and Scan are sibling blocks, each with its own end. A
    # quoted filename (e.g. "scan.hess") cannot introduce either directive.
    stripped = re.sub(r'"[^"\r\n]*"', '""', visible)
    bodies = re.findall(r"(?ims)%geom\b(.*?)(?=%|^[ \t]*[!*]|\Z)", stripped)
    constraints = []
    scans = []
    for body in bodies:
        constraints.extend(re.findall(r"(?is)\bconstraints\b(.*?)\bend\b", body))
        scans.extend(re.findall(r"(?is)\bscan\b(.*?)\bend\b", body))
    for section in constraints:
        for entry in re.findall(r"\{([^{}]+)\}", section):
            tokens = entry.upper().split()
            if not tokens or tokens[0] not in arity or tokens[-1] != "C":
                continue
            indices = tokens[1:1 + arity[tokens[0]]]
            # Ranges, wildcards and other native forms remain in the raw input.
            if len(indices) == arity[tokens[0]] and all(token.isdecimal() for token in indices):
                check_indices("constraint", [int(token) for token in indices])
    count = None
    if len(scans) == 1 and (grid := re.fullmatch(
        rf"\s*([BAD])\s+(\d+(?:\s+\d+)*)\s*=\s*({NUMBER})\s*,\s*({NUMBER})\s*,\s*(\d+)\s*",
        scans[0], re.I,
    )):
        atoms = [int(token) for token in grid[2].split()]
        if len(atoms) != arity[grid[1].upper()]:
            blockers.append("orca_scan_atom_index_invalid")
        check_indices("scan", atoms)
        count = int(grid[5])
        if count < 2 or not all(math.isfinite(printed_number(v)) for v in (grid[3], grid[4])):
            blockers.append("orca_scan_grid_invalid")
    return {
        "constraints_requested": bool(constraints), "scan_requested": bool(scans),
        "scan_point_count": count, "blockers": blockers,
    }


def inspect_input(text: str, *, external_atom_count: int | None = None) -> dict[str, Any]:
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
    if not any(keyword[1].strip() for keyword in keywords):
        blockers.append("orca_explicit_keywords_required")
    # Count malformed declarations too. A valid sibling must not hide a
    # second xyz/xyzfile block with an unparseable charge or multiplicity.
    headers = re.findall(r"(?im)^[ \t]*\*[ \t]*xyz(?:file)?\b", visible)
    if len(geometries) != 1 or len(headers) != 1:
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
    geometry = geometries[0] if len(geometries) == len(headers) == 1 else None
    charge = state_value(geometry[2]) if geometry else None
    multiplicity = state_value(geometry[3], minimum=1) if geometry else None
    if geometry and (charge is None or multiplicity is None):
        blockers.append("invalid_orca_charge_or_multiplicity")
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
    if {name.casefold() for name in moinp}.intersection(name.casefold() for name in hessians):
        blockers.append("orca_restart_dependency_has_conflicting_role")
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
    options = _geometry_options(visible, len(atoms) if atoms else external_atom_count)
    blockers.extend(options.pop("blockers"))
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
        "charge": charge,
        "multiplicity": multiplicity,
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
        **options,
        "irc_requested": "irc" in task_words,
        "nmr_requested": "nmr" in task_words,
        "excited_states_requested": bool(td or task_words & {"tddft", "tda", "cis"}),
        "requested_roots": int(roots[1]) if roots else None,
        "optimization_requested": ts
        or options["scan_requested"]
        or bool(task_words & {"opt", "tightopt", "looseopt", "verytightopt", "copt"}),
        "frequency_requested": bool(task_words & {"freq", "anfreq", "numfreq"}),
        "blockers": list(dict.fromkeys(blockers)),
    }


def geometry_blockers(
    atoms: Sequence[tuple[str, Sequence[float]]], charge: int | None, multiplicity: int | None,
) -> list[str]:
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
            "constraints_requested",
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
