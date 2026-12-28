"""Retain the last frame and the printed vibrational records for a log segment."""

import re

GAUSSIAN_STATE = re.compile(
    r"charge\s*=.*multiplicity\s*=|normal termination|error termination|optimization stopped|"
    r"convergence failure|counterpoise:|counterpoise corrected energy",
    re.I,
)
ORCA_STATE = re.compile(
    r"^\s*(?:Total Charge|Multiplicity)|terminated normally|error termination|NOT CONVERGED|QM/?MM",
    re.I,
)
GAUSSIAN_FREQUENCY = re.compile(r"Frequencies[ \t]+--(?!-)", re.I)
ORCA_FREQUENCY = "VIBRATIONAL FREQUENCIES"
GAUSSIAN_OBSERVATIONS = (
    "charge", "normal termination", "error termination", "optimization stopped",
    "convergence failure", "counterpoise", "orientation:", "atmwgt=",
    "has atomic number", "scf done:", "frequencies", "ir inten",
)


class LogObservations:
    def __init__(self, engine: str) -> None:
        self.gaussian = engine == "gaussian"
        self.frame: list[str] = []
        self.frame_open = False
        self.frame_rules = (re.compile(r"(?:Standard|Input) orientation:", re.I)
                            if self.gaussian else re.compile(r"CARTESIAN COORDINATES \(ANGSTROEM\)", re.I))
        self.scalar_lines: set[str] = set()
        self.mass_lines: list[str] = []
        self.mass_open = False
        self.step_line = 1
        self.sample_lines: list[str] = []
        self.sample_open = False
        self.sample_start = 1
        self.sample_end = 0
        self.sample_count = 0
        self.vibration_table: str | None = None
        self.vibration_table_count = 0
        self.line_number = 0

    def consume_block(self, text: str) -> None:
        if self.gaussian and not self.frame_open:
            lower = text.lower()
            if not any(marker in lower for marker in GAUSSIAN_OBSERVATIONS):
                self.line_number += len(text.splitlines())
                return
        for line in text.splitlines(keepends=True):
            self.consume(line)

    def consume(self, line: str) -> None:
        self.line_number += 1
        stripped = line.strip()
        if self.frame_rules.fullmatch(stripped):
            self.frame = [line]
            self.frame_open = True
        elif self.frame_open:
            self.frame.append(line)
            fields = stripped.split()
            if self.gaussian:
                self.frame_open = len(self.frame) < 6 or (len(fields) == 6 and fields[0].isdigit())
            else:
                self.frame_open = len(self.frame) < 3 or (len(fields) == 4 and fields[0].isalpha())

        if self.gaussian:
            if GAUSSIAN_STATE.search(line):
                self.scalar_lines.add(line)
            if stripped.startswith("AtmWgt=") or ("has atomic number" in line and stripped.startswith("Atom")):
                self.mass_lines.append(line)
        else:
            if ORCA_STATE.search(line):
                self.scalar_lines.add(line)
            if stripped.startswith("NO") and stripped.split() == ["NO", "LB", "ZA", "FRAG", "MASS", "X", "Y", "Z"]:
                self.mass_open = True
                self.mass_lines.append(line)
            elif self.mass_open:
                self.mass_lines.append(line)
                self.mass_open = bool(stripped) and len(stripped.split()) == 8

        step = "SCF Done:" if self.gaussian else "FINAL SINGLE POINT ENERGY"
        if stripped.startswith(step):
            if self.sample_open:
                self.sample_end = self.line_number - 1
            self.step_line = self.line_number
            self.sample_open = False
        frequency_heading = (
            bool(GAUSSIAN_FREQUENCY.search(stripped)) if self.gaussian
            else ORCA_FREQUENCY in stripped.upper()
        )
        if frequency_heading:
            if not self.sample_open:
                self.sample_count += 1
                self.sample_start = self.step_line
                self.sample_lines = []
                self.sample_open = True
            if not self.gaussian:
                self.vibration_table_count += 1
                self.vibration_table = "frequency"
                self.sample_lines = []
        if self.gaussian:
            if self.sample_open and stripped.startswith(("Frequencies", "IR Inten")):
                self.sample_lines.append(line)
        elif self.vibration_table or stripped in {"IR SPECTRUM", "NORMAL MODES"}:
            if stripped == "IR SPECTRUM" or stripped == "VIBRATIONAL FREQUENCIES":
                self.vibration_table = "ir" if stripped == "IR SPECTRUM" else "frequency"
                self.sample_lines.append(line)
            elif stripped.startswith(("NORMAL MODES", "RAMAN SPECTRUM", "THERMOCHEMISTRY")):
                self.sample_lines.append(line)
                self.vibration_table = None
            elif (self.vibration_table and stripped and
                  (stripped[0].isdigit() or stripped.lower().startswith("mode") or "km/mol" in line)):
                self.sample_lines.append(line)

    def geometry_text(self) -> str:
        return "".join([*sorted(self.scalar_lines), *self.mass_lines, *self.frame])

    def vibration_text(self) -> str:
        return "".join(self.sample_lines)

    def sample_scope(self) -> dict[str, int]:
        if not self.sample_count:
            raise ValueError("spectral_sample_unavailable")
        return dict(
            sample_index=self.sample_count - 1,
            sample_count=self.sample_count,
            sample_start_line=self.sample_start,
            sample_end_line=self.line_number if self.sample_open else self.sample_end,
        )
