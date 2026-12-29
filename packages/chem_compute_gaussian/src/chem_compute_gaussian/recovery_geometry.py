"""Bind a recovered Gaussian frame to the input during the normal log scan."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

from .state_values import PrintedState, explicit_state

_INTERNAL_STEP = re.compile(r"Link1:\s+Proceeding to internal job step number\s+(\d+)\.?", re.I)
_ORIENTATIONS = {"input orientation:", "standard orientation:"}
_Positions = list[list[float]]


def _matches(expected: _Positions, printed: _Positions, *, rotate: bool) -> bool:
    # Standard orientation changes the origin and axes. Fit a proper rotation
    # with fixed atom order, never a reflection or a permutation of like atoms.
    if rotate:
        from ase import Atoms
        from ase.build import minimize_rotation_and_translation

        frame = Atoms(positions=printed)
        align: Callable[[Atoms, Atoms], None] = minimize_rotation_and_translation
        align(Atoms(positions=expected), frame)
        printed = frame.positions.tolist()
    # Coordinates are printed to six decimal places in angstroms.
    return all(math.dist(a, b) <= (3e-6 if rotate else 1e-6)
               for a, b in zip(expected, printed, strict=True))


class RecoveryGeometry:
    """Keep only the latest complete orientation and one table in progress."""

    def __init__(self, original: dict[str, Any]) -> None:
        from ase.data import atomic_numbers

        self.numbers = [atomic_numbers[s] for s in original["symbols"]]
        self.expected: _Positions = original["positions"]
        self.last: _Positions | None = None
        self.pending: _Positions | None = None
        self.standard = False
        self.step = 1
        self.checkpoint = False
        self.error: str | None = None
        self.expected_state = explicit_state(original["metadata"]) if "metadata" in original else None
        self.printed_state = PrintedState()

    def _check_state(self) -> None:
        if self.expected_state is None:
            return
        state = self.printed_state.value
        if state is None:
            self.error = "gaussian_final_geometry_state_missing_or_mixed"
        elif state[0] != self.expected_state[0]:
            self.error = "gaussian_final_geometry_charge_mismatch"
        elif state[1] != self.expected_state[1]:
            self.error = "gaussian_final_geometry_multiplicity_mismatch"

    def consume(self, line: str, *, boundary: bool) -> None:
        if self.error:
            return
        text = line.strip().lower()
        if boundary:
            step = _INTERNAL_STEP.fullmatch(text)
            if not step or step[1] != str(self.step + 1) or not self.last or self.pending is not None:
                self.error = "gaussian_final_geometry_multiple_jobs"
                return
            self._check_state()
            if self.error:
                return
            self.printed_state = PrintedState()
            self.step += 1
            self.expected, self.last = self.last, None
            self.checkpoint = False
        if text.startswith("charge"):
            self.printed_state.observe(line)
        if text.startswith("structure from the checkpoint file:"):
            self.checkpoint = True
        if self.pending is None:
            if text in _ORIENTATIONS:
                self.standard = text.startswith("standard")
                self.pending = []
                self.header = 0
            return
        if self.header < 4:
            self.header += 1
            if self.header == 2 and "coordinates (angstroms)" not in text:
                self.error = "gaussian_recovery_orientation_invalid"
            return
        index = len(self.pending)
        if text.startswith("-----"):
            if index != len(self.numbers):
                self.error = "gaussian_recovery_orientation_incomplete"
            elif self.last is None:
                if self.step > 1 and not self.checkpoint:
                    self.error = "gaussian_final_geometry_multiple_jobs"
                elif not _matches(self.expected, self.pending, rotate=self.standard or self.step > 1):
                    self.error = ("gaussian_initial_coordinates_input_mismatch" if self.step == 1
                                  else "gaussian_recovery_checkpoint_geometry_mismatch")
            self.last, self.pending = self.pending, None
            return
        fields = text.split()
        try:
            if (len(fields) not in (5, 6) or index >= len(self.numbers)
                    or int(fields[0]) != index + 1 or int(fields[1]) != self.numbers[index]):
                raise ValueError
            xyz = [float(v) for v in fields[-3:]]
            if not all(map(math.isfinite, xyz)):
                raise ValueError
            self.pending.append(xyz)
        except ValueError:
            self.error = "gaussian_recovery_orientation_invalid"

    def verify(self, final: _Positions) -> None:
        if not self.error:
            self._check_state()
        if self.error:
            raise ValueError(self.error)
        if self.pending is not None or not self.last:
            raise ValueError("gaussian_recovery_orientation_incomplete")
        if not _matches(self.last, final, rotate=True):
            raise ValueError("gaussian_final_geometry_readback_mismatch")
