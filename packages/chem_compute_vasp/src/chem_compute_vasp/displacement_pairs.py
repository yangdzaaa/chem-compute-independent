"""Diagonal force-response evidence for explicit VASP IBRION=5, NFREE=2 runs."""

from __future__ import annotations

import math
import re
from typing import Any

from chem_compute_vasp.force_metrics import ForceMetrics

# Same allowance as frequency_reference_blockers for printed Cartesian coordinates.
_TOL = 2e-5


class DisplacementPairs:
    """Retain scalar responses, never a full force table per displacement."""

    def __init__(self) -> None:
        self.settings: dict[str, str] = {}
        self.frames = 0
        self.reference: dict[str, Any] = {}
        self.forces: list[tuple[float, float, float]] = []
        self.rows: dict[tuple[int, int], dict[str, Any]] = {}
        self.issues: dict[str, int | None] = {}

    def configure(self, line: str) -> None:
        for part in ForceMetrics.segment_parts(line):
            match = re.match(r"\s*(IBRION|NFREE)\s*=\s*(\S+)", part)
            if match:
                self.settings[match[1]] = match[2]

    @property
    def enabled(self) -> bool:
        return self.settings == {"IBRION": "5", "NFREE": "2"}

    def collect(self, forces: ForceMetrics, geometry: Any, cycles: Any) -> None:
        """Locate the moved Cartesian DOF by coordinates, not loop order."""
        import numpy as np

        from chem_compute_vasp.endpoint_identity import endpoint_images

        self.frames = forces.steps
        iteration = forces.block_iteration
        recent = cycles.recent[-1] if cycles.recent else {}
        scf = recent.get("scf_converged") if iteration and recent.get("ionic_iteration") == iteration else None
        info = {"ionic_iteration": iteration, "force_table_line": geometry.step["force_table_line"],
                "scf_converged": scf}
        if scf is not True:
            self.issues.setdefault("scf_failed" if scf is False else "scf_unknown", self.frames)
        cell = geometry.input_cell
        positions = geometry.input_positions
        if (not forces.last or not cell or not positions or len(forces.last_positions) != len(positions)
                or (forces.mask and len(positions) != len(forces.mask))):
            self.issues.setdefault("reference_unavailable", self.frames)
            return
        try:
            if np.linalg.matrix_rank(cell) != 3:
                raise ValueError("singular_cell")
            delta, _ = endpoint_images(np.asarray(forces.last_positions) - np.asarray(positions) @ cell, cell)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            self.issues.setdefault("reference_unavailable", self.frames)
            return
        moved = np.argwhere(np.abs(delta) > _TOL)
        if not len(moved) and not self.reference:
            self.reference = info
            self.forces = forces.last
            return
        if len(moved) != 1:
            self.issues.setdefault("unexpected_displacement", self.frames)
            return
        atom, axis = map(int, moved[0])
        if forces.mask and not forces.mask[atom][axis]:
            self.issues.setdefault("fixed_component_displaced", self.frames)
            return
        row = self.rows.setdefault((atom, axis), {"atom_1based": atom + 1, "axis": "xyz"[axis]})
        shift = float(delta[atom, axis])
        side = "plus" if shift > 0 else "minus"
        if side in row:
            self.issues.setdefault("duplicate_displacement", self.frames)
            return
        row[side] = {**info, "displacement_ang": shift, "force_ev_per_ang": forces.last[atom][axis]}

    def review(self, forces: ForceMetrics, cycles: int, modes: int) -> dict[str, Any]:
        expected = sum(sum(flags) for flags in forces.mask) if forces.mask else None
        issues = dict(self.issues)
        if not self.reference or not forces.latest_complete or self.frames != cycles:
            issues.setdefault("incomplete_force_series", None)
        complete = 0
        for (atom, axis), row in self.rows.items():
            plus, minus = row.get("plus"), row.get("minus")
            if not plus or not minus:
                continue
            x, y = plus["displacement_ang"], minus["displacement_ang"]
            if abs(x + y) > 2 * _TOL:
                issues.setdefault("unequal_opposite_displacements", None)
                continue
            complete += 1
            if self.forces:
                row["reference_force_ev_per_ang"] = self.forces[atom][axis]
        # Without a POSCAR we can test the directions actually printed, but
        # neither CONTCAR nor the mode count establishes the requested mask.
        if expected is None and complete and modes and complete != modes:
            issues.setdefault("printed_mode_pair_count_mismatch", None)
        directions = len(self.rows) if expected is None else expected
        if complete != directions or (not directions and self.reference):
            issues.setdefault("missing_opposite_displacements", None)
        if not issues:
            for row in self.rows.values():
                plus, minus = row["plus"], row["minus"]
                a, b = plus["force_ev_per_ang"], minus["force_ev_per_ang"]
                k = (b - a) / (plus["displacement_ang"] - minus["displacement_ang"])
                if math.isfinite(k):
                    row["diagonal_ev_per_ang2"] = k
                    row["mean_force_minus_reference_ev_per_ang"] = a / 2 + b / 2 - row["reference_force_ev_per_ang"]
        return {
            "scope": "IBRION=5 NFREE=2; printed Cartesian diagonal -dF/dx only, not a Hessian or mode validation",
            "status": "needs_review" if issues else "paired" if expected is not None else "observed_pairs_only",
            "reference": self.reference or None, "complete_tables": self.frames,
            "expected_pairs": expected, "aligned_pairs": complete, "position_tolerance_ang": _TOL,
            "first_problem_table_1based": issues,
            "pairs": list(self.rows.values())[:24], "pairs_omitted": max(0, len(self.rows) - 24),
            "blockers": ["frequency_" + reason for reason in issues],
        }
