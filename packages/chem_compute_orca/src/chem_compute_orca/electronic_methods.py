"""Explicit ORCA method requests and segment-local electronic energy evidence."""

import math
import re
from typing import Any

from .inputs import NUMBER

CORRELATED_METHODS = {
    "MP2": ("MP2 TOTAL ENERGY",),
    "RI-MP2": ("MP2 TOTAL ENERGY",),
    "CCSD": ("E(TOT)", "E(CCSD)"),
    "DLPNO-CCSD": ("E(TOT)", "E(CCSD)"),
    "CCSD(T)": ("E(CCSD(T))",),
    "DLPNO-CCSD(T)": ("E(CCSD(T))",),
    "DLPNO-CCSD(T1)": ("E(CCSD(T1))", "E(CCSD(T))"),
}
_MULTIREFERENCE = {"CASSCF", "CASCI", "NEVPT2", "SC-NEVPT2", "FIC-NEVPT2",
                   "DLPNO-NEVPT2", "QD-NEVPT2", "CASPT2", "MRCI", "MRACPF", "MRAQCC"}
_CAS_BLOCK = re.compile(r"(?ism)^[ \t]*%casscf\b(.*?)(?=\bend\b|^[ \t]*%|\Z)")
_ECHO = re.compile(r"(?m)^[ \t]*\|[ \t]*\d+>[ \t]?([^\r\n]*)")
_CAS_CONVERGED = r"THE CAS-SCF (?:ENERGY|GRADIENT)[ \t]+HAS CONVERGED"
_CAS_STATE_BLOCK = re.compile(
    r"(?im)^[ \t]*CAS-SCF STATES FOR BLOCK[ \t]+(\d+)[ \t]+MULT=[ \t]*(\d+)[ \t]+NROOTS=[ \t]*(\d+)"
)
_CAS_ROOT = re.compile(rf"(?im)^[ \t]*ROOT[ \t]+(\d+):[ \t]+E=[ \t]*({NUMBER})[ \t]+Eh\b")
_CAS_OCCUPATION = re.compile(r"(?im)^[ \t]*N\(occ\)[ \t]*=[ \t]*([^\r\n]+)")
_CAS_FINAL_PRINT = re.compile(r"(?im)^[ \t]*-+[ \t]*DOING ONE FINAL ITERATION FOR PRINTING[ \t]*-+")
_CAS_RESULTS = re.compile(r"(?im)^[ \t]*CASSCF RESULTS[ \t\r]*$")
_NEVPT2_HEADER = re.compile(r"(?im)^[ \t]*NEVPT2 TOTAL ENERGIES[ \t\r]*$")
_NEVPT2_ROOT = re.compile(
    rf"(?im)^[ \t]*(\d+):[ \t]+(\d+)[ \t]+(\d+)[ \t]+({NUMBER})[ \t]+EDIAG\[\d+\]",
)
NORMAL_END = re.compile(r"(?im)^[ \t]*\*+[ \t]*ORCA TERMINATED NORMALLY[ \t]*\*+")
RUN_ERROR = re.compile(
    r"SCF (?:HAS )?NOT CONVERGED|TERMINATED ABNORMALLY|FINISHED BY ERROR|ERROR TERMINATION", re.I,
)
_ENERGY_LABELS = {label for labels in CORRELATED_METHODS.values() for label in labels}
CORRELATION_MARKER = "|".join(re.escape(label) for label in sorted(_ENERGY_LABELS))
RESULT_LINE = re.compile(
    r"(?im)^[ \t]*(?:FINAL SINGLE POINT ENERGY|VIBRATIONAL FREQUENCIES|IR SPECTRUM|RAMAN SPECTRUM|"
    r"(?:Total Charge(?:[ \t]+Charge)?|Multiplicity(?:[ \t]+Mult)?)[ \t]*\.{2,}[ \t]*[+-]?\d+|"
    r"CARTESIAN (?:COORDINATES|GRADIENT)\b|(?:\*+[ \t]*)?THE OPTIMIZATION HAS CONVERGED\b|"
    r"(?:\*+[ \t]*)?GEOMETRY OPTIMIZATION CYCLE\b|"
    r"ABSORPTION SPECTRUM|CHEMICAL SHIELDING SUMMARY|ELECTRONIC G-MATRIX|g\(tot\)|Raw HFC matrix|A\(Tot\)|"
    r"THERMOCHEMISTRY[ \t]+AT\b|(?:Temperature|Pressure|Total Enthalpy|Final Gibbs free (?:energy|enthalpy)|"
    r"Electronic energy|Total thermal energy|Thermal Enthalpy correction|Rotational entropy)[ \t]+\.|"
    r"Point Group:[^\r\n]*Symmetry Number:|G-E\(el\)[ \t]*\.|NORMAL MODES\b|"
    r"CAS-SCF STATES FOR BLOCK|NEVPT2 TOTAL ENERGIES|(?:"
    + CORRELATION_MARKER + r")[ \t]*(?:\.+|:))"
)
STREAM_MARKER = (
    CORRELATION_MARKER + r"|CAS-SCF STATES FOR BLOCK|THE CAS-SCF|^[ \t]*ROOT[ \t]+\d+:"
    r"|THE COUPLED-CLUSTER ITERATIONS HAVE|ITERATIVE TRIPLES"
    r"|NEVPT2 TOTAL ENERGIES|NEVPT2 TRANSITION ENERGIES|EDIAG\["
    r"|^[ \t]*(?:\|[ \t]*\d+>[ \t]*)?%casscf\b"
    r"|DOING ONE FINAL ITERATION FOR PRINTING|CASSCF RESULTS|N\(occ\)"
)


def input_methods(keywords: str, text: str) -> dict[str, Any]:
    words = set(keywords.upper().split())
    methods = sorted(words & CORRELATED_METHODS.keys())
    multireference = words & _MULTIREFERENCE
    active: dict[str, int | list[int] | str] = {}
    blocks = _CAS_BLOCK.findall(re.sub(r"#[^\r\n]*", "", text))
    if blocks:
        multireference.add("CASSCF")
    if len(blocks) == 1:
        for label, field in (("nel", "electrons"), ("norb", "orbitals"), ("mult", "multiplicities"),
                             ("nroots", "roots_per_multiplicity")):
            values = re.findall(rf"(?i)\b{label}[ \t]+(\d+(?:[ \t]*,[ \t]*\d+)*)", blocks[0])
            if len(values) == 1:
                numbers = [int(value) for value in values[0].split(",")]
                if field in {"electrons", "orbitals"}:
                    if len(numbers) == 1:
                        active[field] = numbers[0]
                else:
                    active[field] = numbers
        perturbation = re.findall(r"(?i)\bptmethod[ \t]+([\w-]+)", blocks[0])
        if len(perturbation) == 1:
            active["perturbation"] = perturbation[0].upper().replace("_", "-")
    return {"correlated_methods": methods, "multireference_methods": sorted(multireference),
            "active_space": active, "casscf_block_count": len(blocks)}


def echoed_methods(segment: str, route: str) -> dict[str, Any]:
    if "|" not in segment and "%casscf" not in segment.lower():
        return input_methods(route, "")
    echo = "\n".join(_ECHO.findall(segment))
    # Text previews can contain the original, unnumbered input.
    return input_methods(route, echo or segment)


def _value(raw: str) -> float:
    return float(re.sub("[Dd]", "E", raw))


def corroborate_total(segment: str, level: str, energy: float) -> dict[str, Any]:
    """Tie a requested post-HF energy to its printed total before job termination."""
    ending = NORMAL_END.search(segment)
    stop = ending.start() if ending else len(segment)
    if RUN_ERROR.search(segment):
        raise ValueError("orca_electronic_termination_invalid")
    labels = CORRELATED_METHODS[level]
    if level not in {"MP2", "RI-MP2"}:
        if not re.search(r"(?i)The Coupled-Cluster iterations have converged", segment[:stop]):
            raise ValueError("orca_coupled_cluster_convergence_unverified")
        if level.endswith("(T1)") and not re.search(r"(?im)^[ \t]*[^\r\n]*iterative triples[^\r\n]*", segment[:stop]):
            labels = ("E(CCSD(T1))",)
    pattern = re.compile(
        rf"(?im)^[ \t]*({'|'.join(map(re.escape, labels))})[ \t]*(?:\.+|:)[ \t]*([^\r\n]*)",
    )
    matches = list(pattern.finditer(segment, 0, stop))
    if not matches:
        raise ValueError("orca_correlated_energy_evidence_missing")
    for match in matches:
        value = re.fullmatch(rf"({NUMBER})(?:[ \t]+Eh)?", match[2].strip(), re.I)
        if not value:
            raise ValueError("orca_correlated_energy_evidence_invalid")
        reference = _value(value[1])
        if not math.isfinite(reference) or not math.isclose(reference, energy, rel_tol=0, abs_tol=5e-8):
            raise ValueError("orca_correlated_energy_mismatch")
    return {"method": level, "label": matches[-1][1], "printed_total_hartree": reference,
            "final_total_hartree": energy}


def casscf_states(segment: str) -> list[dict[str, Any]]:
    """Read printed converged CI roots, separate from iterative E(CAS)."""
    ending = NORMAL_END.search(segment)
    limit = ending.start() if ending else len(segment)
    convergence = list(re.compile(_CAS_CONVERGED, re.I).finditer(segment, 0, limit))
    if not convergence:
        return []
    blocks = list(_CAS_STATE_BLOCK.finditer(segment, convergence[-1].end(), limit))
    rows: list[dict[str, Any]] = []
    seen = set()
    for i, block in enumerate(blocks):
        ordinal, multiplicity, expected = map(int, block.groups())
        stop = blocks[i + 1].start() if i + 1 < len(blocks) else limit
        roots = [(int(match[1]), _value(match[2])) for match in _CAS_ROOT.finditer(segment, block.end(), stop)]
        if (
            ordinal in seen or not roots or len(roots) != expected
            or any(root != offset for offset, (root, _) in enumerate(roots))
            or any(not math.isfinite(energy) for _, energy in roots)
        ):
            return []
        seen.add(ordinal)
        rows.extend(dict(block=ordinal, multiplicity=multiplicity, root=root, energy_hartree=energy)
                    for root, energy in roots)
    return rows


def active_occupations(segment: str, space: dict[str, Any]) -> dict[str, Any]:
    results = list(_CAS_RESULTS.finditer(segment))
    start = next(reversed(list(_CAS_FINAL_PRINT.finditer(segment))), None)
    if start is None or not results or results[-1].start() < start.end():
        return {"status": "unavailable", "reason": "orca_final_occupation_block_unavailable"}
    rows = list(_CAS_OCCUPATION.finditer(segment, start.end(), results[-1].start()))
    if len(rows) != 1:
        return {"status": "unavailable", "reason": "orca_final_occupation_row_missing_or_repeated"}
    tokens = rows[0][1].split()
    if any(re.fullmatch(NUMBER, token) is None for token in tokens):
        return {"status": "inconsistent", "reason": "orca_final_occupation_row_invalid"}
    occupations = list(map(_value, tokens))
    if (
        len(occupations) != space.get("orbitals")
        or any(not 0 <= value <= 2 for value in occupations)
        or not math.isclose(math.fsum(occupations), space.get("electrons", -1),
                            rel_tol=0, abs_tol=len(occupations) * 0.00005)
    ):
        return {"status": "inconsistent", "reason": "orca_final_occupation_inventory_mismatch"}
    return {"status": "observed", "label": "N(occ)", "occupations_e": occupations,
            "sum_e": math.fsum(occupations), "scope": "active_space_final_iteration"}


def root_inventory(roots: list[dict[str, Any]], space: dict[str, Any]) -> dict[str, Any]:
    observed: dict[int, dict[str, int]] = {}
    for root in roots:
        block = observed.setdefault(root["block"], {"multiplicity": root["multiplicity"], "root_count": 0})
        block["root_count"] += 1
    multiplicities, counts = space.get("multiplicities"), space.get("roots_per_multiplicity")
    if not observed:
        status = "unavailable"
    elif (
        (multiplicities is not None and multiplicities != [row["multiplicity"] for row in observed.values()])
        or (counts is not None and counts != [row["root_count"] for row in observed.values()])
    ):
        status = "inconsistent"
    else:
        status = "matched" if multiplicities is not None and counts is not None else "observed"
    return {"status": status, "blocks": [{"block": index, **row} for index, row in observed.items()]}


def multireference_evidence(segment: str, route: str) -> dict[str, Any] | None:
    if "%casscf" not in segment.lower() and not (set(route.upper().split()) & _MULTIREFERENCE):
        return None
    method = echoed_methods(segment, route)
    if not method["multireference_methods"]:
        return None
    ending = NORMAL_END.search(segment)
    if ending is None or RUN_ERROR.search(segment):
        return {"status": "unverified_termination", "request": method}
    scoped = segment[:ending.start()]
    roots = casscf_states(scoped)
    inventory = root_inventory(roots, method["active_space"])
    headings = list(_NEVPT2_HEADER.finditer(scoped))
    perturbative = []
    if len(headings) == 1:
        stop = re.search(r"(?im)^[ \t]*NEVPT2 TRANSITION ENERGIES\b", scoped[headings[0].end():])
        if stop is not None:
            block = scoped[headings[0].end():headings[0].end() + stop.start()]
            rows = [dict(state=int(i), root=int(j), multiplicity=int(m), energy_hartree=_value(v))
                    for i, j, m, v in _NEVPT2_ROOT.findall(block)]
            if (
                all(math.isfinite(row["energy_hartree"]) for row in rows)
                and [row["state"] for row in rows] == list(range(len(rows)))
                and len({(r["root"], r["multiplicity"]) for r in rows}) == len(rows)
                and {(r["root"], r["multiplicity"]) for r in rows}
                == {(r["root"], r["multiplicity"]) for r in roots}
            ):
                perturbative = rows
    status = "observed" if roots else "roots_unavailable"
    if inventory["status"] == "inconsistent":
        status = "root_inventory_mismatch"
    return {"status": status, "root_inventory": inventory,
            "request": method, "casscf_roots": roots, "nevpt2_roots": perturbative,
            "active_occupations": active_occupations(scoped, method["active_space"]),
            "scientifically_qualified": False}
