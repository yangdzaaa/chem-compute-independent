"""Explicit Gaussian invocation/step boundaries, consuming complete log lines."""

from __future__ import annotations

import re

from .log_metadata import THERMAL_HEADER

_BOUNDARY = re.compile(
    r"^\s*(?:Entering Gaussian System\b|"
    r"Link1:\s+Proceeding to internal job step number\s+\d+\b|--Link1--\s*$)",
    re.I,
)
_TERMINATION = re.compile(r"^\s*(?:Normal termination of Gaussian|Error termination\b)", re.I)
_LINK_ENTRY = (
    r"(?:\(Enter[ \t]+|Entering Link[ \t]+\d+[ \t]*=[ \t]*)"
    r"(?:[^\r\n]*[/\\])?(l\d+\.exe)(?=[) \t\r\n]|$)"
)
INTERNAL_LINK_ENTRY = re.compile(r"(?im)^[ \t]*\(Enter[ \t]+(?:[^()\r\n]*[/\\])?l1\.exe\)\s*\Z")
ENTER_LINK = re.compile(r"^[ \t]*" + _LINK_ENTRY, re.I | re.M)
# A concatenated restart can be missing the banner and end before its first
# energy. Its Link entry or molecular specification still invalidates the total.
RESULT_LINE = re.compile(
    r"(?i)^[ \t]*(?:SCF Done:|Frequencies[ \t]+--|Excited State[ \t]+\d+|"
    r"Symbolic Z-matrix:|Charge[ \t]*=[ \t]*[+-]?\d+[ \t]+Multiplicity[ \t]*=|"
    + _LINK_ENTRY + r"|"
    r"(?:Standard|Input|Z-Matrix)[ \t]+orientation:|Optimization (?:completed|stopped)\b|"
    r"Center[ \t]+Atomic[ \t]+Forces[ \t]+\(Hartrees/Bohr\)|"
    r"\d+[ \t]+[A-Z][a-z]?[ \t]+Isotropic[ \t]*=|g_iso[ \t]*=|"
    r"Normal termination of Gaussian\b|" + THERMAL_HEADER.pattern + r"|"
    r"Rotational[ \t]+(?:temperatures?[ \t]+\(Kelvin\)|symmetry[ \t]+number\b)|"
    r"IR Inten[ \t]+--|Raman Activ[ \t]+--|"
    r"Summary of Natural Population Analysis\b|Wiberg bond index matrix\b|"
    r"Thermal correction to|Sum of electronic and|Zero-point correction[ \t]*=|"
    r"Counterpoise corrected energy|BSSE energy|ONIOM:[ \t]*(?:gridpoint|extrapolated energy))"
)


class GaussianLogBoundary:
    """A route alone is not a boundary: generated Opt/Freq routes can repeat."""

    def __init__(self) -> None:
        self.line_number = 0
        self.start_line = 1
        self.segment_count = 1
        self.has_content = False
        self.terminated = False

    def consume_line(self, line: str) -> bool:
        self.line_number += 1
        # An external G16 Link1 can restart at Initial command without a
        # second Gaussian System banner. Its L1 entry belongs to the new job.
        explicit = bool(_BOUNDARY.match(line)) or (
            self.terminated and line.strip().casefold() == "initial command:"
        )
        new_route = line.lstrip().startswith("#") and self.terminated
        boundary = self.has_content and (explicit or new_route)
        if boundary:
            self.start_line = self.line_number
            self.segment_count += 1
            self.has_content = False
            self.terminated = False
        if not explicit and line.strip():
            self.has_content = True
        if _TERMINATION.match(line):
            self.terminated = True
        return boundary


def current_gaussian_segment_text(text: str) -> str:
    """Select a supplied excerpt with the same boundaries as the full parser."""
    boundary = GaussianLogBoundary()
    lines = text.splitlines(keepends=True)
    for line in lines:
        boundary.consume_line(line)
    return "".join(lines[boundary.start_line - 1 :])
