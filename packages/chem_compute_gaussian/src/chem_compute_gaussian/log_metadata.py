"""Bounded, shared observations from Gaussian output, without scientific qualification."""

from __future__ import annotations

import math
import re
from typing import Any

NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
# G16 can fill the entire fixed-width field. cclib 1.8.1 expects a separate
# token after MaxMem= on the Link 1 timing line (gaussianparser.py).
CCLIB_MAXMEM = re.compile(r"(?m)^([ \t]*Leave Link[ \t]+1[ \t]+at[^\r\n]*MaxMem=)(?=\d)")
THERMAL_LABELS = {
    "zero_point_correction_hartree": "Zero-point correction",
    "thermal_correction_energy_hartree": "Thermal correction to Energy",
    "thermal_correction_enthalpy_hartree": "Thermal correction to Enthalpy",
    "thermal_correction_gibbs_hartree": "Thermal correction to Gibbs Free Energy",
    "sum_electronic_zero_point_hartree": "Sum of electronic and zero-point Energies",
    "sum_electronic_thermal_energy_hartree": "Sum of electronic and thermal Energies",
    "sum_electronic_thermal_enthalpy_hartree": "Sum of electronic and thermal Enthalpies",
    "sum_electronic_thermal_gibbs_hartree": "Sum of electronic and thermal Free Energies",
}
_THERMAL_PATTERNS = {
    key: re.compile(rf"^\s*{re.escape(label)}\s*=\s*({NUMBER_PATTERN})(?:\s+\(Hartree/Particle\))?\s*$", re.I)
    for key, label in THERMAL_LABELS.items()
}
_THERMAL_KEYS = {label.casefold(): key for key, label in THERMAL_LABELS.items()}
# A damaged or incomplete new T/P line still starts a new block. Keep
# composite-method "Temperature= ... Pressure= ..." records separate.
THERMAL_HEADER = re.compile(
    r"(?:Temperature|Pressure)[ \t]+(?=[+*.\d-]|[^=\r\n]*\b(?:Kelvin|Pressure|Atm)\b)", re.I,
)
_CONDITIONS = re.compile(
    rf"Temperature\s+({NUMBER_PATTERN})\s+Kelvin\.\s+Pressure\s+({NUMBER_PATTERN})\s+Atm\.?",
    re.I,
)
_CHARGE = re.compile(r"Charge\s*=\s*([+-]?\d+)\s+Multiplicity\s*=\s*(\d+)", re.I)
_SYMMETRY_NUMBER = re.compile(r"Rotational\s+symmetry\s+number\b(.*)", re.I)
ROTATIONAL_OVERFLOW = re.compile(
    r"^[ \t]*Rotational temperatures?[ \t]+\(Kelvin\)[^\r\n]*\*{3,}", re.I | re.M,
)
_METHOD_BASIS = re.compile(r"[A-Za-z][A-Za-z0-9+().,-]*/[A-Za-z0-9+*(),.\-]+")
_OUTPUT_START = re.compile(
    r"^(?:SCF Done:|Frequencies --|Temperature\b|Charge\s*=|(?:Normal|Error) termination\b|"
    r"Optimization completed\b|Zero-point correction|Thermal correction|Sum of electronic)",
    re.I,
)


def finite_number(value: str) -> float:
    number = float(value.replace("D", "E").replace("d", "e"))
    if not math.isfinite(number):
        raise ValueError("gaussian_nonfinite_number")
    return number


_FREQUENCY_ROW = re.compile(r"^[ \t]*Frequencies[ \t]+--(?!-)[ \t]*(.*)$")


def frequency_observations(text: str) -> tuple[list[float], int]:
    values: list[float] = []
    invalid_count = 0
    for line in text.splitlines():
        # Freq=HPModes repeats the modes before the regular two-dash table.
        if not (match := _FREQUENCY_ROW.match(line)):
            continue
        tokens = match[1].split()
        if not tokens:
            invalid_count += 1
            continue
        for token in tokens:
            if re.fullmatch(NUMBER_PATTERN, token) is None:
                invalid_count += 1
                continue
            try:
                values.append(finite_number(token))
            except ValueError:
                invalid_count += 1
    return values, invalid_count


def frequency_values(text: str) -> list[float]:
    return frequency_observations(text)[0]


def _route_metadata(route: str) -> dict[str, Any]:
    tokens = route.lstrip("#").strip().split()
    if tokens and tokens[0].lower() in {"p", "n", "t"}:
        tokens = tokens[1:]
    # Only identify one unambiguous method/basis pair. ONIOM and option slashes
    # remain in the original route rather than being guessed as a single method.
    pairs = [token for token in tokens if _METHOD_BASIS.fullmatch(token)]
    if any(token.lower().startswith("oniom") for token in tokens):
        pairs = []
    pair = pairs[0] if len(pairs) == 1 else None
    method, basis = pair.split("/", 1) if pair else (None, None)
    return {
        "route_line": route,
        "method": method,
        "basis": basis,
        "job_keywords": [token for token in tokens if token != pair],
    }


def join_route_lines(lines: list[str]) -> str:
    """Gaussian 16 wraps its route after 70 printed characters, even within tokens."""
    parts = []
    for i, line in enumerate(lines):
        if i and len(lines[i - 1]) == 71 and lines[i - 1].startswith(" ") and line.startswith(" "):
            parts.append(line[1:])
        else:
            parts.append((" " if i else "") + line.lstrip())
    return "".join(parts).strip()


class GaussianMetadataScanner:
    """Consume complete lines; retain the latest route's latest thermal block."""

    def __init__(self) -> None:
        self.history: list[dict[str, Any]] = []
        self.history_truncated = False
        self.route_lines: list[str] = []
        self.route_size = 0
        self.collecting_route = False
        self.thermal: dict[str, float | None] = dict.fromkeys(THERMAL_LABELS)
        self.invalid_thermal_fields: set[str] = set()
        self.symmetry_number: int | None = None
        self.rotational_overflow = False
        self.conditions: dict[str, float | None] = dict.fromkeys(
            ("temperature_kelvin", "pressure_atm")
        )
        self.charge: int | None = None
        self.multiplicity: int | None = None

    def _finish_route(self) -> None:
        if not self.collecting_route:
            return
        self.history.append(_route_metadata(join_route_lines(self.route_lines)))
        if len(self.history) > 64:
            del self.history[0]
            self.history_truncated = True
        self.collecting_route = False

    def consume(self, text: str) -> None:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") and not stripped.startswith("# OF "):
                self._finish_route()
                self.route_lines = []
                self.route_size = 0
                self.collecting_route = True
                self.thermal = dict.fromkeys(THERMAL_LABELS)
                self.symmetry_number = None
                self.invalid_thermal_fields.clear()
                self.rotational_overflow = False
                self.conditions = dict.fromkeys(self.conditions)
                self.charge = self.multiplicity = None
            if self.collecting_route:
                if not stripped or set(stripped) <= {"-"} or _OUTPUT_START.match(stripped):
                    self._finish_route()
                else:
                    self.route_size += len(line) + 1
                    if self.route_size > 16_384:
                        raise ValueError("gaussian_route_metadata_exceeds_limit")
                    self.route_lines.append(line)
                    continue
            lower = stripped.lower()
            if lower.startswith(("temperature", "pressure")) and THERMAL_HEADER.match(stripped):
                self.thermal = dict.fromkeys(THERMAL_LABELS)
                self.symmetry_number = None
                self.invalid_thermal_fields.clear()
                self.rotational_overflow = False
                self.conditions = dict.fromkeys(self.conditions)
                if conditions := _CONDITIONS.fullmatch(stripped):
                    try:
                        temperature = finite_number(conditions[1])
                        pressure = finite_number(conditions[2])
                        self.conditions = {"temperature_kelvin": temperature, "pressure_atm": pressure}
                        if temperature <= 0 or pressure <= 0:
                            self.invalid_thermal_fields.add("conditions")
                    except ValueError:
                        self.invalid_thermal_fields.add("conditions")
                else:
                    self.invalid_thermal_fields.add("conditions")
            if lower.startswith("rotational") and ROTATIONAL_OVERFLOW.match(line):
                self.rotational_overflow = True
            if lower.startswith("rotational") and (row := _SYMMETRY_NUMBER.fullmatch(stripped)):
                match = re.fullmatch(r"([1-9]\d{0,8})(?:\.0*)?", row[1].strip())
                number = int(match[1]) if match else None
                if number is None or self.symmetry_number not in (None, number):
                    self.invalid_thermal_fields.add("rotational_symmetry_number")
                self.symmetry_number = (
                    None if "rotational_symmetry_number" in self.invalid_thermal_fields else number
                )
            if "charge" in lower and (charge := _CHARGE.search(line)):
                self.charge, self.multiplicity = int(charge[1]), int(charge[2])
            if lower.startswith(("zero-point correction", "thermal correction", "sum of electronic")) and (
                key := _THERMAL_KEYS.get(lower.partition("=")[0].strip())
            ):
                match = _THERMAL_PATTERNS[key].match(line)
                try:
                    value = finite_number(match[1]) if match else None
                except ValueError:
                    value = None
                if value is None or self.thermal[key] not in (None, value):
                    self.invalid_thermal_fields.add(key)
                self.thermal[key] = None if key in self.invalid_thermal_fields else value

    def result(self) -> dict[str, Any]:
        self._finish_route()
        route = self.history[-1] if self.history else _route_metadata("")
        return {
            "route": route["route_line"] or None,
            "route_metadata": route,
            "route_history": list(self.history),
            "route_history_truncated": self.history_truncated,
            "thermochemistry": dict(self.thermal),
            "rotational_symmetry_number": self.symmetry_number,
            "invalid_thermal_fields": sorted(self.invalid_thermal_fields),
            "rotational_temperature_overflow": self.rotational_overflow,
            "thermochemistry_available": any(value is not None for value in self.thermal.values()),
            "thermochemistry_requested": any(
                re.match(r"^freq(?:\b|=|\()", token, re.I) for token in route["job_keywords"]
            ),
            "conditions": dict(self.conditions),
            "charge": self.charge,
            "multiplicity": self.multiplicity,
        }


def parse_log_metadata(text: str) -> dict[str, Any]:
    scanner = GaussianMetadataScanner()
    scanner.consume(text)
    return scanner.result()
