"""Gaussian total energies, NPA charges and explicitly printed Wiberg blocks."""

import re

from .family_evidence import NUMBER, finite_numbers

_COMPOSITE_METHODS = (
    "CBS-APNO", "CBS-QB3", "G3MP2B3", "G3B3", "G4MP2", "W1BD", "G4", "G3",
)
_METHOD = re.compile(
    r"(?i)(?<![\w-])(?P<method>"
    + "|".join((*_COMPOSITE_METHODS, r"(?:RO|R|U)?MP[234]", r"CCSD(?:\(T\))?", "CASSCF", "CASPT2", "NEVPT2"))
    + r")(?=\s|/|\(|=|$)"
)
_ACTIVE_SPACE = re.compile(r"(?i)\bCASSCF\s*\(\s*(\d+)\s*,\s*(\d+)(?=[,\s)])")
_MP_TOTAL = re.compile(rf"^[ \t]*(?:E2\s*=\s*{NUMBER}\s+)?E((?:RO|R|U)?MP[234])\s*=\s*({NUMBER})[ \t\r]*$")
_CC_TOTAL = re.compile(rf"^[ \t]*(CCSD(?:\(T\))?)\s*=\s*({NUMBER})[ \t\r]*$")
_COMPOSITE_TOTAL = re.compile(
    rf"^[ \t]*(?:E\()?(CBS-APNO|CBS-QB3|G3MP2B3|G3B3|G4MP2|W1BD|G4|G3)"
    rf"(?:\))?[ \t]*(?:\(0[ \t]*K\))?[ \t]*=[ \t]*({NUMBER})[ \t\r]*$",
    re.I,
)
_NORMAL_END = re.compile(r"^[ \t]*Normal termination of Gaussian\b", re.I)


def route_methods(route):
    methods = [match["method"].upper() for match in _METHOD.finditer(route)]
    active = [dict(electrons=int(match[1]), orbitals=int(match[2])) for match in _ACTIVE_SPACE.finditer(route)]
    return {"methods": list(dict.fromkeys(methods)), "active_spaces": active}


class ElectronicSummary:
    def __init__(self):
        self.energies = {}
        self.energy_labels = {}
        self.terminated = False
        self.post_termination_energy = False
        self.section = None
        self.charges = {}
        self.columns = []
        self.bonds = {}
        self.complete = False

    def consume(self, line):
        if "SCF Done:" in line:
            self.energies.clear()
            self.energy_labels.clear()
        if any(marker in line.upper() for marker in ("MP", "CCSD", "CBS-", "G3", "G4", "W1")):
            self.consume_correlated(line)
        if _NORMAL_END.match(line):
            self.terminated = True
        if "Summary of Natural Population Analysis" in line:
            self.section = "npa"
            self.charges = {}
        elif "Wiberg bond index matrix" in line:
            self.section = "wiberg"
            self.columns = []
            self.bonds = {}
            self.complete = False
        elif self.section == "npa":
            match = re.match(rf"\s*([A-Z][a-z]?)\s+(\d+)\s+({NUMBER})\s+", line)
            if match and (values := finite_numbers(match[3])):
                self.charges[int(match[2]) - 1] = dict(element=match[1], charge_e=values[0])
            elif "* Total *" in line or (self.charges and not line.strip()):
                self.section = None
        elif self.section == "wiberg":
            if "Wiberg bond index, Totals" in line:
                self.complete = True
                self.section = None
            elif re.match(r"\s*Atom\s+\d+", line):
                self.columns = [int(i) - 1 for i in re.findall(r"\d+", line)]
            elif self.columns and (match := re.match(r"\s*(\d+)\.\s+[A-Z][a-z]?\s+(.*)", line)):
                values = finite_numbers(match[2])
                if len(values) != len(self.columns):
                    self.section = None
                    return
                i = int(match[1]) - 1
                for j, value in zip(self.columns, values, strict=True):
                    if j > i:
                        self.bonds[(i, j)] = value

    def consume_correlated(self, line):
        if (match := _MP_TOTAL.match(line)) and (values := finite_numbers(match[2])):
            level = re.sub(r"^(?:RO|R|U)(?=MP)", "", match[1].upper())
            label = "E" + match[1]
        elif (match := _CC_TOTAL.match(line)) and (values := finite_numbers(match[2])):
            level = label = match[1]
        elif (match := _COMPOSITE_TOTAL.match(line)) and (values := finite_numbers(match[2])):
            level = match[1].upper()
            label = match[0].split("=", 1)[0].strip()
        else:
            return
        if self.terminated:
            self.post_termination_energy = True
            return
        self.energies[level] = values[0]
        self.energy_labels[level] = label

    def result(self):
        return {
            "correlated_total_hartree": dict(self.energies),
            "correlated_total_labels": dict(self.energy_labels),
            "correlated_after_termination": self.post_termination_energy,
            "npa": [{"atom_index": i, **row} for i, row in self.charges.items()],
            "wiberg_complete": self.complete,
            "wiberg": [{"atoms": list(pair), "order": order} for pair, order in self.bonds.items()]
            if self.complete
            else [],
        }
