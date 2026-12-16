"""Gaussian total energies, NPA charges and explicitly printed Wiberg blocks."""

import re

from .family_evidence import NUMBER, finite_numbers


class ElectronicSummary:
    def __init__(self):
        self.energies = {}
        self.section = None
        self.charges = {}
        self.columns = []
        self.bonds = {}
        self.complete = False

    def consume(self, line):
        if "SCF Done:" in line:
            self.energies.clear()
        if "MP2" in line or "CCSD" in line:
            for label, value in re.findall(
                rf"\b(E(?:U|R|RO)?MP2|CCSD\(T\)|CCSD)\s*=\s*({NUMBER})(?=\s|$)", line
            ):
                numbers = finite_numbers(value)
                if numbers:
                    self.energies["MP2" if "MP2" in label else label] = numbers[0]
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

    def result(self):
        return {
            "correlated_total_hartree": dict(self.energies),
            "npa": [{"atom_index": i, **row} for i, row in self.charges.items()],
            "wiberg_complete": self.complete,
            "wiberg": [{"atoms": list(pair), "order": order} for pair, order in self.bonds.items()]
            if self.complete
            else [],
        }
