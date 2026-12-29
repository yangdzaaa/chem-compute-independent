"""Exact Gaussian state labels for Python callers and native text files."""

from __future__ import annotations

import re
from collections.abc import Mapping

# Keep state labels exactly representable across JSON readers, as in the
# project structure declarations. This is not an estimate of ion stability.
MAX_STATE_INTEGER = 2**53 - 1


def state_integer(value: object, field: str) -> int:
    if isinstance(value, str):
        token = value.strip()
        if re.fullmatch(r"[+-]?[0-9]{1,16}", token):
            value = int(token)
    if (type(value) is not int or abs(value) > MAX_STATE_INTEGER
            or (field == "multiplicity" and value < 1)
            or (field == "electron_count" and value < 0)):
        raise ValueError("invalid_" + field)
    return value


def multiplicity(args: Mapping[str, object]) -> int:
    mult = state_integer(args.get("multiplicity"), "multiplicity")
    if "spin_multiplicity" in args and state_integer(args["spin_multiplicity"], "multiplicity") != mult:
        raise ValueError("conflicting_spin_multiplicity")
    return mult


def explicit_state(args: Mapping[str, object]) -> tuple[int, int]:
    return state_integer(args.get("charge"), "charge"), multiplicity(args)


STATE_LINE = re.compile(r"^[ \t]*Charge[ \t]*=[^\r\n]*", re.I | re.M)


def printed_state(line: str) -> tuple[int, int] | None:
    """None for unrelated output. A damaged state line cannot be skipped."""
    if not re.match(r"^[ \t]*Charge[ \t]*=", line, re.I):
        return None
    # G16's multipole report prints an integrated charge in electrons.
    if re.fullmatch(r"\s*Charge\s*=\s*\S+\s+electrons\s*", line, re.I):
        return None
    match = re.fullmatch(r"[ \t]*Charge\s*=\s*(\S+)\s+Multiplicity\s*=\s*(\S+)\s*", line, re.I)
    if not match:
        raise ValueError("invalid_printed_state")
    return state_integer(match[1], "charge"), state_integer(match[2], "multiplicity")


class PrintedState:
    """Track a unique state within one job, even when a later record is malformed."""

    def __init__(self) -> None:
        self.value: tuple[int, int] | None = None
        self.invalid = False

    def observe(self, line: str) -> None:
        if self.invalid:
            return
        try:
            value = printed_state(line)
        except ValueError:
            self.invalid = True
        else:
            if value is None:
                return
            self.invalid = self.value not in (None, value)
            self.value = value
        if self.invalid:
            self.value = None
