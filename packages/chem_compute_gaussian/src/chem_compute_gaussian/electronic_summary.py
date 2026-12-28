"""Gaussian total energies, NPA charges and explicitly printed Wiberg blocks."""

import re
from typing import Any

from .family_evidence import NUMBER, finite_numbers
from .log_segments import RESULT_LINE

COMPOSITE_METHODS = (
    "CBS-APNO", "CBS-QB3", "G3MP2B3", "G3B3", "G4MP2", "W1BD", "G4", "G3",
)
_METHOD = re.compile(
    r"(?i)(?<![\w-])(?P<method>"
    + "|".join((*COMPOSITE_METHODS, r"(?:RO|R|U)?MP(?:[23]|4(?:\((?:SDTQ|SDQ|DQ)\))?)",
                r"CCSD(?:\(T\))?", "CASSCF", "CASPT2", "NEVPT2"))
    + r")(?=\s|/|=|$|\(\d+\s*,)"
)
_ACTIVE_SPACE = re.compile(r"(?i)\bCASSCF\s*\(\s*(\d+)\s*,\s*(\d+)(?=[,\s)])")
_MP_TOTAL = re.compile(rf"^[ \t]*(?:E[23]\s*=\s*{NUMBER}\s+)?E((?:RO|R|U)?MP[23])\s*=\s*({NUMBER})[ \t\r]*$")
_MP4_TOTAL = re.compile(
    rf"^[ \t]*E4\((DQ|SDQ|SDTQ)\)[ \t]*=[ \t]*{NUMBER}[ \t]+"
    rf"((?:RO|R|U)?MP4\(\1\))[ \t]*=[ \t]*({NUMBER})[ \t\r]*$"
)
_CC_TOTAL = re.compile(rf"^[ \t]*(CCSD(?:\(T\))?)\s*=\s*({NUMBER})[ \t\r]*$")
# Identify the method even when the last value is truncated or overflows.
_TOTAL_ASSIGNMENT = re.compile(
    r"^\s*(?:(?:E[23]|E4\((?:DQ|SDQ|SDTQ)\))\s*=\s*\S*\s+)?"
    r"(?:E(?:RO|R|U)?(MP[23])|(?:RO|R|U)?(MP4\((?:DQ|SDQ|SDTQ)\))|(CCSD(?:\(T\))?))\s*="
)
_COMPOSITE_TOTAL = re.compile(
    rf"^[ \t]*({'|'.join(COMPOSITE_METHODS)})[ \t]*\(0[ \t]*K\)[ \t]*=[ \t]*({NUMBER})"
    rf"(?:[ \t]+\1 Energy[ \t]*=[ \t]*({NUMBER}))?[ \t\r]*$", re.I,
)
_COMPOSITE_THERMAL = re.compile(
    rf"^[ \t]*({'|'.join(COMPOSITE_METHODS)}) Enthalpy[ \t]*=[ \t]*({NUMBER})"
    rf"[ \t]+\1 Free Energy[ \t]*=[ \t]*({NUMBER})[ \t\r]*$", re.I,
)
_COMPOSITE_CONDITIONS = re.compile(
    rf"^[ \t]*Temperature[ \t]*=[ \t]*({NUMBER})[ \t]+Pressure[ \t]*=[ \t]*({NUMBER})[ \t\r]*$"
)
_COMPOSITE_ASSIGNMENT = re.compile(
    rf"^\s*({'|'.join(COMPOSITE_METHODS)})\s*(?:\(0\s*K\)|Enthalpy)\s*=", re.I
)
ENERGY_MARKERS = ("MP2", "MP3", "MP4", "CCSD", "CBS-", "G3", "G4", "W1BD", "Temperature=")
_NORMAL_END = re.compile(r"^[ \t]*Normal termination of Gaussian\b", re.I)


def route_methods(route: str) -> dict[str, Any]:
    methods = [match["method"].upper() for match in _METHOD.finditer(route)]
    active = [dict(electrons=int(match[1]), orbitals=int(match[2])) for match in _ACTIVE_SPACE.finditer(route)]
    return {"methods": list(dict.fromkeys(methods)), "active_spaces": active}


class ElectronicSummary:
    def __init__(self) -> None:
        self.energies: dict[str, float] = {}
        self.energy_labels: dict[str, str] = {}
        self.composite: dict[str, dict[str, Any]] = {}
        self.duplicate_composite = False
        self.composite_conditions: dict[str, float] | None = None
        self.composite_thermal_method: str | None = None
        self.terminated = False
        self.post_termination_energy = False
        self.results_after_termination = False
        self.atom_count: int | None = None
        self._reset_population()

    def _reset_population(self) -> None:
        self.section: str | None = None
        self.charges: dict[int, dict[str, Any]] = {}
        self.npa_complete = False
        self.columns: list[int] = []
        self.bonds: dict[tuple[int, int], float] = {}
        self.complete = False
        self.matrix_size: int | None = None
        self.row_count = 0

    def consume(self, line: str) -> None:
        if "NAtoms" in line and (atoms := re.match(r"\s*NAtoms\s*=\s*(\d+)\b", line)):
            self.atom_count = int(atoms[1])
        if self.terminated and RESULT_LINE.match(line):
            self.results_after_termination = True
        if "SCF Done:" in line or line.lstrip().startswith("#"):
            self._reset_population()
            self.energies.clear()
            self.energy_labels.clear()
            self.composite.clear()
            self.composite_conditions = None
            self.composite_thermal_method = None
        if any(marker in line for marker in ENERGY_MARKERS):
            self.consume_correlated(line)
        if _NORMAL_END.match(line):
            self.terminated = True
        if "Summary of Natural Population Analysis" in line:
            self._reset_population()
            self.section = "npa"
        elif "Wiberg bond index matrix" in line:
            self.section = "wiberg"
            self.columns = []
            self.bonds = {}
            self.complete = False
            self.matrix_size = None
            self.row_count = 0
        elif self.section == "npa":
            match = re.match(rf"\s*([A-Z][a-z]?)\s+(\d+)\s+({NUMBER})\s+", line)
            if match and (values := finite_numbers(match[3])):
                if int(match[2]) != len(self.charges) + 1:
                    self.section = None
                    return
                self.charges[int(match[2]) - 1] = dict(element=match[1], charge_e=values[0])
            elif re.match(r"\s*[A-Z][a-z]?\s+\d+\s+", line):
                # A nonnumeric or overflowed charge must not disappear before
                # the footer and leave the preceding atoms marked complete.
                self.section = None
            elif "* Total *" in line or (self.charges and not line.strip()):
                self.npa_complete = bool(
                    self.charges and "* Total *" in line
                    and self.atom_count in (None, len(self.charges))
                )
                self.section = None
        elif self.section == "wiberg":
            self._wiberg_line(line)

    def _wiberg_line(self, line: str) -> None:
        # Each column block repeats every atom row. The footer alone does
        # not establish a complete matrix, nor can it repair a missing row.
        if "Wiberg bond index, Totals" in line:
            self.complete = bool(
                self.columns and self.row_count == self.columns[-1] + 1
                and self.matrix_size in (None, self.row_count)
                and self.atom_count in (None, self.row_count)
                and (not self.npa_complete or len(self.charges) == self.row_count)
            )
            self.section = None
        elif re.match(r"\s*Atom\s+\d+", line):
            first = self.columns[-1] + 1 if self.columns else 0
            if self.columns:
                if not self.row_count or self.matrix_size not in (None, self.row_count):
                    self.section = None
                    return
                self.matrix_size = self.row_count
            self.row_count = 0
            self.columns = [int(i) - 1 for i in re.findall(r"\d+", line)]
            if self.columns != list(range(first, first + len(self.columns))):
                self.section = None
        elif self.columns and (match := re.match(r"\s*(\d+)\.\s+([A-Z][a-z]?)\s+(.*)", line)):
            i = int(match[1]) - 1
            tokens = match[3].split()
            if (
                i != self.row_count or len(tokens) != len(self.columns)
                or any(not re.fullmatch(NUMBER, token) for token in tokens)
                or (i in self.charges and self.charges[i]["element"] != match[2])
            ):
                self.section = None
                return
            values = finite_numbers(match[3])
            if len(values) != len(tokens):
                self.section = None
                return
            for j, value in zip(self.columns, values, strict=True):
                if i != j:
                    pair = (min(i, j), max(i, j))
                    if self.bonds.setdefault(pair, value) != value:
                        self.section = None
                        return
            self.row_count += 1

    def consume_correlated(self, line: str) -> None:
        if (match := _MP_TOTAL.match(line)) and (values := finite_numbers(match[2])):
            level = re.sub(r"^(?:RO|R|U)(?=MP)", "", match[1].upper())
            label = "E" + match[1]
        elif (match := _MP4_TOTAL.match(line)) and (values := finite_numbers(match[3])):
            level, label = f"MP4({match[1]})", match[2]
        elif (match := _CC_TOTAL.match(line)) and (values := finite_numbers(match[2])):
            level = label = match[1]
        elif (match := _COMPOSITE_TOTAL.match(line)) and (values := finite_numbers(match[2])):
            if self.terminated:
                self.post_termination_energy = True
            else:
                self.duplicate_composite |= match[1].upper() in self.composite
                self.composite[match[1].upper()] = {
                    "energy_0k_hartree": values[0], "label": match[0].split("=", 1)[0].strip(),
                }
                if self.composite_conditions is not None:
                    self.composite[match[1].upper()].update(self.composite_conditions)
                    if match[3] is not None and (thermal := finite_numbers(match[3])):
                        self.composite[match[1].upper()]["internal_energy_hartree"] = thermal[0]
                        self.composite_thermal_method = match[1].upper()
            return
        elif match := _COMPOSITE_THERMAL.match(line):
            if self.terminated:
                self.post_termination_energy = True
            elif self.composite_thermal_method is not None and match[1].upper() == self.composite_thermal_method:
                total = self.composite[self.composite_thermal_method]
                thermal = finite_numbers(f"{match[2]} {match[3]}")
                if len(thermal) == 2 and "gibbs_hartree" not in total:
                    total["enthalpy_hartree"], total["gibbs_hartree"] = thermal
                else:
                    self.duplicate_composite = True
            return
        elif match := _COMPOSITE_CONDITIONS.match(line):
            values = finite_numbers(f"{match[1]} {match[2]}")
            # A new temperature/pressure line opens another thermal block. A
            # subsequent H/G pair must have its own 0 K and internal energies.
            self.composite_conditions = self.composite_thermal_method = None
            if not self.terminated and len(values) == 2 and min(values) > 0:
                self.composite_conditions = dict(temperature_kelvin=values[0], pressure_atm=values[1])
            return
        elif composite := _COMPOSITE_ASSIGNMENT.match(line):
            # A damaged repeated record makes the same block ambiguous.
            self.post_termination_energy |= self.terminated
            self.duplicate_composite |= composite[1].upper() in self.composite
            self.composite_thermal_method = None
            return
        elif assignment := _TOTAL_ASSIGNMENT.match(line):
            level = next(name for name in assignment.groups() if name)
            self.energies.pop(level, None)
            self.energy_labels.pop(level, None)
            self.post_termination_energy |= self.terminated
            return
        else:
            return
        if self.terminated:
            self.post_termination_energy = True
            return
        self.energies[level] = values[0]
        self.energy_labels[level] = label

    def result(self) -> dict[str, Any]:
        return {
            "correlated_total_hartree": dict(self.energies),
            "correlated_total_labels": dict(self.energy_labels),
            "composite_totals": dict(self.composite) if not self.duplicate_composite else {},
            "correlated_after_termination": self.post_termination_energy,
            "npa": [{"atom_index": i, **row} for i, row in self.charges.items()]
            if self.npa_complete
            else [],
            "npa_complete": self.npa_complete,
            "npa_observed_count": len(self.charges),
            "wiberg_complete": self.complete,
            "wiberg": [{"atoms": list(pair), "order": order} for pair, order in self.bonds.items()]
            if self.complete
            else [],
        }
