"""Bounded VASP run settings from the same byte streams as the energy and forces."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

# Restrict comparisons to direct INCAR quantities. In particular, an ENMAX
# record in the OUTCAR PAW section is NOT the executed plane-wave cutoff.
METHOD_ARRAYS = frozenset({"MAGMOM", "SAXIS", "LDAUL", "LDAUU", "LDAUJ", "DIPOL"})
METHOD_TAGS = METHOD_ARRAYS | frozenset({
    "ENCUT", "ISPIN", "LSORBIT", "LNONCOLLINEAR", "NUPDOWN", "LORBIT", "NELECT",
    "ISMEAR", "SIGMA", "ISYM", "PREC", "LREAL", "LASPH", "ICHARG", "ISTART",
    "LWAVE", "LCHARG", "LVTOT", "LVHAR", "LELF", "LAECHG", "ADDGRID",
    "GGA", "METAGGA", "ALGO", "IALGO",
    "EDIFF", "EDIFFG", "NELM", "NELMIN", "IBRION", "ISIF", "NSW", "NFREE", "POTIM",
    "LDAU", "LDAUTYPE", "LHFCALC", "HFSCREEN", "AEXX", "LDIPOL", "IDIPOL", "IVDW",
})
# A large vector cannot be verified from a truncated prefix.
MAX_SETTING_LENGTH = 131072
_HEADER = re.compile(r"^[ \t]*vasp\.\d", re.M)
_ASSIGN = re.compile(r"(?:^|;)[ \t]*([A-Z][A-Z0-9_]*)[ \t]*=[ \t]*([^;!#\r\n]*)")
# VASP 6.3.2 example: atomate2 Si_mp_meta_gga_relax/r2scan_final_static.
# A five-character display field on this composite line is not a functional alias.
_METAGGA_FIELD = re.compile(
    r"\s*METAGGA\s*=\s*[A-Z0-9_-]{5}    LMAXTAU\s*=\s*\d+\s+LMIXTAU\s*=\s*[TF]\s*"
)
_NUMBER = re.compile(r"(?:\d+\*)?[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?")


def canonical_precision(value: str) -> str:
    """VASP can print Accurate as Accura in both OUTCAR and XML parameters."""
    return "accurate" if value.lower() == "accura" else value.lower()


def within_print_resolution(tag: str, expected: str, observed: str, source: str) -> bool:
    """An effective scalar printed with fewer digits can be ambiguous, never an exact match."""
    if tag not in {"ENCUT", "EDIFF", "EDIFFG", "SIGMA", "NELECT", "NUPDOWN", "POTIM"}:
        return False
    # XML stores fixed-point numbers; the native INCAR echo in OUTCAR is text.
    if source == "outcar.incar" or "." not in observed or max(len(observed), len(expected)) > 48:
        return False
    try:
        a, b = (Decimal(value.upper().replace("D", "E")) for value in (expected, observed))
        if not all(n.is_finite() and abs(n.adjusted()) <= 300 for n in (a, b)):
            return False
        return abs(a - b) <= Decimal("0.5").scaleb(int(b.as_tuple().exponent))
    except (ValueError, InvalidOperation):
        return False


def remember_setting(
    values: dict[str, str], prior: dict[str, list[str]], tag: str, value: str,
) -> None:
    """Keep a bounded record of repeated settings so a late copy cannot hide drift."""
    previous = values.get(tag)
    if previous is not None and previous != value:
        alternatives = prior.setdefault(tag, [])
        if previous not in alternatives and len(alternatives) <= 3:
            alternatives.append(previous if len(alternatives) < 3 else "<ambiguous>")
    values[tag] = value


class XmlSettings:
    """One comparison contract for streamed XML and a captured directory snapshot."""

    def __init__(self) -> None:
        self.values: dict[str, dict[str, str]] = {"incar": {}, "parameters": {}}
        self.prior: dict[str, dict[str, list[str]]] = {"incar": {}, "parameters": {}}

    def record(self, section: str, tag: str, text: str) -> None:
        if (tag not in METHOD_TAGS and tag != "ENMAX") or len(text) > MAX_SETTING_LENGTH:
            return
        # NELM can occur again in a separate response-function section.
        if tag != "NELM" or tag not in self.values[section]:
            remember_setting(self.values[section], self.prior[section], tag, text.strip())

    def snapshot(self) -> dict[str, Any]:
        return {"method_settings": {**self.values, "prior": self.prior}}


class OutcarSettings:
    """Keep the INCAR echo separate from parameters printed by the program."""

    def __init__(self) -> None:
        self.echo: dict[str, str] = {}
        self.parameters: dict[str, str] = {}
        self.prior_echo: dict[str, list[str]] = {}
        self.prior_parameters: dict[str, list[str]] = {}
        self.in_echo = False
        self.short_metagga_field = False
        self.unique_native_isif = False

    def consume(self, block: str) -> None:
        # scan_text_log supplies whole lines, even when a run spans blocks.
        has_header = "vasp." in block
        if not has_header and not self.in_echo and "=" not in block and "INCAR:" not in block:
            return
        for line in block.splitlines():
            if has_header and "vasp." in line and _HEADER.match(line):
                self.echo.clear()
                self.parameters.clear()
                self.prior_echo.clear()
                self.prior_parameters.clear()
                self.unique_native_isif = False
                self.short_metagga_field = False
                self.in_echo = False
                continue
            if "=" not in line:
                if "INCAR:" in line and line.strip() == "INCAR:":
                    self.in_echo = True
                elif self.in_echo:
                    self.in_echo = False
                continue
            if not line.lstrip()[:1].isalpha():
                continue
            self._assign(line.upper() if self.in_echo and line.lstrip()[:1].islower() else line)

    def _assign(self, line: str) -> None:
        if self.in_echo and ("number of steps for IOM" in line or "ionic relax" in line):
            self.in_echo = False
        for match in _ASSIGN.finditer(line.split("#", 1)[0].split("!", 1)[0]):
            key = match[1]
            if key not in METHOD_TAGS:
                continue
            raw = match[2].strip()
            if len(raw) > MAX_SETTING_LENGTH:
                continue
            if key in METHOD_ARRAYS:
                # Some versions append a description after a numeric vector.
                tokens = []
                for token in raw.split():
                    if not _NUMBER.fullmatch(token):
                        break
                    tokens.append(token)
                value = " ".join(tokens)
            else:
                value = raw.split(maxsplit=1)[0] if raw else ""
            if self.in_echo:
                remember_setting(self.echo, self.prior_echo, key, value)
            else:
                if key == "ISIF":
                    # A lone bare assignment may be an input echo from a partial log.
                    self.unique_native_isif = key not in self.parameters and bool(
                        re.fullmatch(r"\s*ISIF\s*=\s*[0-8]\s+stress and relaxation\s*", line)
                    )
                if key == "METAGGA":
                    self.short_metagga_field = (
                        key not in self.parameters and _METAGGA_FIELD.fullmatch(line) is not None
                    )
                remember_setting(self.parameters, self.prior_parameters, key, value)
