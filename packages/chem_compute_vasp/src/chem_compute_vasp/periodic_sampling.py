"""Physical periodicity of a model, distinct from its VASP supercell."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

# Review heuristic on gaps between nuclei. Not a vacuum convergence criterion.
_GAP_HINT_ANGSTROM = 8.0


def kspacing_review(
    incar: Mapping[str, Any], grid: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Explain input precedence, not convergence or what a particular run executed.

    Call only with the primary KPOINTS present. VASP Wiki: KSPACING.
    The VASPKIT mesh generator's spacing is not an INCAR tag.
    """
    if "KSPACING" not in incar:
        return None
    mode = grid.get("centering") or grid.get("mode")
    return {
        "code": "incar_kspacing_ignored_by_kpoints",
        "effective_source": "KPOINTS",
        "mode": mode,
        "mesh": grid.get("mesh"),
        "shift": grid.get("shift"),
        "ignored_incar": {"KSPACING": str(incar["KSPACING"])},
        "message": (
            "主采样由 KPOINTS 决定。INCAR 的 KSPACING 不生效。"
            "请核对网格或路径。如需按间距选网格可在推荐时明确周期方向和目标间距后重新预览。"
        ),
    }


def planned_kspacing_review(
    incar: Mapping[str, Any], plan: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Match readback names; native previews do not know their divisions yet."""
    mode = plan["mode"]
    return kspacing_review(incar, {
        "mode": {"Slab-2D": "Gamma", "Monkhorst-Pack": "Monkhorst"}.get(mode, mode),
        "mesh": plan["mesh"],
        "shift": plan.get("shift", [0.0] * 3 if plan["mesh"] else None),
    })


def periodic_flags(value: object) -> list[bool] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 3 or not all(type(v) is bool for v in value):
        raise ValueError("periodic_boundary_flags_require_three_booleans")
    return value


def grid_problems(flags: Sequence[bool], mesh: Sequence[int], shift: Sequence[float]) -> list[str]:
    return [
        f"vacuum_axis_{'abc'[i]}_requires_one_point_zero_shift"
        for i, periodic in enumerate(flags)
        if not periodic and (mesh[i] != 1 or shift[i] != 0)
    ]


def boundary_geometry(
    lattice: list[list[float]], fractional: list[list[float]], flags: list[bool] | None,
) -> dict[str, Any]:
    """Measure periodic largest gaps perpendicular to each opposing cell face."""
    import numpy as np

    cell = np.asarray(lattice, dtype=float)
    points = np.asarray(fractional, dtype=float)
    if (cell.shape != (3, 3) or points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(cell).all() or not np.isfinite(points).all()):
        raise ValueError("boundary_requires_finite_structure")
    try:
        dual = np.linalg.inv(cell).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("boundary_requires_nonsingular_lattice") from exc
    norms = np.linalg.norm(dual, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("invalid_reciprocal_lengths")
    heights = 1.0 / norms
    ordered = np.sort(points % 1.0, axis=0)
    gaps = np.diff(ordered, axis=0, append=ordered[:1] + 1.0)
    largest = gaps.max(axis=0) * heights
    starts = ordered[(gaps.argmax(axis=0) + 1) % len(points), np.arange(3)]
    return {
        "method": "periodic_face_gap.v1",
        "periodic_boundary_flags": flags,
        "source": "explicit" if flags is not None else "unknown",
        "axis_order": ["a", "b", "c"],
        "candidate_flags": (largest < _GAP_HINT_ANGSTROM).tolist(),
        "candidate_gap_threshold_angstrom": _GAP_HINT_ANGSTROM,
        "largest_gap_angstrom": largest.tolist(),
        "unique_largest_gap": (
            np.isclose(gaps * heights, largest, rtol=1e-10, atol=1e-8).sum(axis=0) == 1
        ).tolist(),
        "vacuum_gap_angstrom_by_axis": (
            [None if active else float(largest[i]) for i, active in enumerate(flags)]
            if flags is not None else None
        ),
        "height_angstrom": heights.tolist(),
        "start_after_gap_fractional": starts.tolist(),
        "reciprocal_lengths_inv_angstrom": (math.tau * norms).tolist(),
        "normal_aligned": (
            np.linalg.norm(np.cross(cell, dual), axis=1) <= 1e-10
        ).tolist(),
    }


def sampling_mesh(
    flags: list[bool], profile: list[int], lengths: list[float],
    spacing: float | list[float | None] | None,
) -> tuple[list[int], list[float | None] | None]:
    """Use reciprocal lengths including 2π. Never refine a vacuum direction."""
    mesh = profile.copy() if all(flags) else [max(profile) if active else 1 for active in flags]
    if spacing is None:
        return mesh, None
    if isinstance(spacing, list):
        if len(spacing) != 3 or all(value is None for value in spacing):
            raise ValueError("invalid_convergence_reciprocal_spacing_limit")
        limits = spacing
    else:
        limits = [spacing if active else None for active in flags]
    for i, limit in enumerate(limits):
        if limit is None:
            continue
        if not flags[i]:
            raise ValueError("vacuum_axis_spacing_limit_must_be_null")
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
            raise ValueError("reciprocal_spacing_must_be_positive_finite")
        count = lengths[i] / limit
        if not math.isfinite(count) or count > 2**31 - 1:
            raise ValueError("reciprocal_spacing_exceeds_mesh_integer_range")
        nearest = round(count)
        # Avoid a whole extra division from roundoff after a rigid rotation.
        if math.isclose(count, nearest, rel_tol=1e-14):
            count = nearest
        mesh[i] = max(1, math.ceil(count))
    return mesh, limits if any(flags) else None


def native_spacing_prediction(
    incar: bytes, lattice: list[list[float]], fractional: list[list[float]],
) -> dict[str, Any]:
    """INCAR-only prediction; caller must establish that primary KPOINTS is absent."""
    from chem_compute_vasp.calculation_analysis import incar_values

    incar_text = re.sub(r"\\[ \t]*\r?\n", " ", incar.decode("utf-8", "replace"))
    tags = incar_values(incar_text)
    for name in ("KSPACING", "KGAMMA"):
        if sum(name in incar_values(entry) for line in incar_text.splitlines()
               for entry in re.split(r"[#!]", line, maxsplit=1)[0].split(";")) > 1:
            raise ValueError(f"incar_{name.lower()}_ambiguous")
    value = tags.get("KSPACING", "")
    if not re.fullmatch(r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?", value):
        raise ValueError("incar_kspacing_positive_number_required")
    spacing = float(value.lower().replace("d", "e"))
    gamma = tags.get("KGAMMA", "T").upper()
    if gamma not in {"T", "TRUE", ".TRUE.", "F", "FALSE", ".FALSE."}:
        raise ValueError("incar_kgamma_invalid")
    # VASP Wiki KSPACING: ceil(2π |b_i| / spacing) on ALL axes, even vacuum.
    lengths = boundary_geometry(lattice, fractional, None)["reciprocal_lengths_inv_angstrom"]
    mesh, _ = sampling_mesh([True] * 3, [1] * 3, lengths, spacing)
    center = "Gamma" if gamma.strip(".").startswith("T") else "Monkhorst"
    grid = {"mesh": mesh, "centering": center, "shift": [0.0] * 3}
    return {
        "effective_source": "INCAR.KSPACING", "scope": "predicted_initial_mesh",
        "kspacing_inv_angstrom": spacing, "kgamma": center == "Gamma", "kgamma_default": "KGAMMA" not in tags,
        "mode": center, **grid,
    }


class OutcarGrid:
    """Read primary regular-grid evidence, independently of today's input files."""

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.mesh: list[int] | None = None
        self.source: str | None = None
        self.nkpts: int | None = None
        self.points: list[list[float]] = []
        self.reading = False
        self.closed = False
        self.echo = False
        self.spacing: float | None = None

    def consume(self, line: str) -> None:
        if line.lstrip().lower().startswith("vasp."):
            self._reset()
        if line.strip() == "INCAR:":
            self.echo = True
        elif self.echo:
            if "=" not in line:
                self.echo = False
            elif match := re.match(r"\s*KSPACING\s*=\s*([^!#;\s]+)", line, re.I):
                try:
                    value = float(match[1].upper().replace("D", "E"))
                    self.spacing = value if math.isfinite(value) and value > 0 else None
                except ValueError:
                    self.spacing = None
        if "Grid dimensions derived from KSPACING:" in line:
            self.source = "INCAR.KSPACING"
        elif "Grid dimensions read from file:" in line:
            self.source = "KPOINTS"
        if "k-points" in line.lower() and (match := re.search(
            r"generate k-points for:\s*(\d{1,10})\s+(\d{1,10})\s+(\d{1,10})\b", line, re.I,
        )):
            mesh = list(map(int, match.groups()))
            self.mesh = mesh if min(mesh) else None
            self.points.clear()
            self.nkpts = None
            self.closed = False
        if "NKPTS" in line and (match := re.search(r"\bNKPTS\s*=\s*(\d{1,10})\b", line)):
            self.nkpts = int(match[1])
        if "k-points in reciprocal lattice and weights:" in line:
            self.reading = True
            self.closed = False
            self.points.clear()
        elif self.reading:
            fields = line.split()
            if len(fields) == 4:
                try:
                    values = [float(x.upper().replace("D", "E")) for x in fields]
                    if all(math.isfinite(x) for x in values):
                        self.points.append(values[:3])
                        return
                except ValueError:
                    pass
            self.reading = False
            self.closed = not fields

    def compare(self, expected: Mapping[str, Any] | None, source: str | None) -> dict[str, Any]:
        count = len(self.points)
        complete = bool(count and (count == self.nkpts if self.nkpts is not None else self.closed))
        result: dict[str, Any] = {
            "status": "insufficient_evidence", "observed_mesh": self.mesh,
            "observed_source": self.source, "input_source": source,
            "outcar_nkpts": self.nkpts, "reciprocal_points_read": count,
            "coordinate_table_complete": complete,
        }
        if self.spacing is not None:
            result["outcar_incar_echo_kspacing_inv_angstrom"] = self.spacing
        if source and self.source and source != self.source:
            result.update(status="mismatch", source_conflict=True)
        if not expected or not expected.get("mesh"):
            return result
        center = expected.get("centering") or expected.get("mode")
        mesh, shift = expected["mesh"], expected["shift"]
        result.update(input_mesh=mesh, input_shift=shift, input_centering=center)
        if source == "INCAR.KSPACING" and "kspacing_inv_angstrom" in expected:
            result["input_prediction"] = expected
            if (self.spacing is not None and self.source == source
                    and not math.isclose(self.spacing, expected["kspacing_inv_angstrom"], rel_tol=1e-12)):
                result.update(status="mismatch", spacing_echo_conflict=True)
        if self.mesh is None:
            return result
        if mesh != self.mesh:
            result.update(status="mismatch", mesh_conflict=True)
        elif count:
            # Coordinates are printed to 8 places. Odd MP and Gamma are equivalent.
            offsets = [
                s + (0.5 if center == "Monkhorst" and n % 2 == 0 else 0)
                for s, n in zip(shift, mesh, strict=True)
            ]
            matches = all(
                math.isfinite(x * n) and abs(math.remainder(x * n - s, 1)) <= n * 5.01e-9
                for point in self.points for x, n, s in zip(point, mesh, offsets, strict=True)
            )
            result.update(reciprocal_points_checked=count, coordinates_match=matches,
                          scope="mesh and observed reciprocal coordinates, not irreducible weights")
            if not matches:
                result["status"] = "mismatch"
            elif complete and result["status"] != "mismatch":
                result["status"] = "consistent"
        return result
