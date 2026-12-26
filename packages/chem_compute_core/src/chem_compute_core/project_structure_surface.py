"""Surface geometry shared by project candidates and structure adapters."""

from __future__ import annotations

import math
from typing import Any, cast

from chem_compute_core.project_scientific import ScientificEditError

DEFAULT_LAYER_TOLERANCE_ANGSTROM = 0.35


def surface_frame(lattice: list[list[float]]) -> tuple[list[float], float]:
    """Return the c-positive unit normal and the projected period in angstrom."""
    a, b, c = lattice
    cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
    norm = math.sqrt(sum(value * value for value in cross))
    if not math.isfinite(norm) or norm <= 1e-10:
        raise ScientificEditError(
            "cannot determine slab surface normal from POSCAR lattice vectors a and b"
        )
    normal = [value / norm for value in cross]
    c_projection = sum(c[axis] * normal[axis] for axis in range(3))
    if not math.isfinite(c_projection) or abs(c_projection) <= 1e-8:
        raise ScientificEditError(
            "POSCAR c vector has no periodic component along the slab surface normal"
        )
    if c_projection < 0:
        normal = [-value for value in normal]
        c_projection = -c_projection
    return normal, c_projection


def periodic_normal_gap(
    positions: list[list[float]],
    indices: list[int],
    normal: list[float],
    period: float,
    *,
    tolerance_angstrom: float | None = None,
) -> tuple[float, float, dict[int, float]]:
    """Cut at the largest vacuum gap. Only layer assignment requires a unique gap."""
    wrapped = sorted((math.sumprod(positions[i], normal) % period, i) for i in indices)
    gaps = [
        (wrapped[index + 1][0] - wrapped[index][0])
        if index + 1 < len(wrapped)
        else (wrapped[0][0] + period - wrapped[index][0])
        for index in range(len(wrapped))
    ]
    largest_gap_index = max(range(len(gaps)), key=gaps.__getitem__)
    vacuum_gap = gaps[largest_gap_index]
    if tolerance_angstrom is not None and len(gaps) > 1:
        second_largest_gap = max(
            gap for index, gap in enumerate(gaps) if index != largest_gap_index
        )
        if vacuum_gap - second_largest_gap <= tolerance_angstrom:
            raise ScientificEditError(
                "slab vacuum gap is ambiguous; provide a slab with one clearly identifiable "
                "periodic vacuum region"
            )
    if tolerance_angstrom is not None and vacuum_gap <= tolerance_angstrom:
        raise ScientificEditError("could not identify a slab vacuum gap along the surface normal")

    origin = wrapped[(largest_gap_index + 1) % len(wrapped)][0]
    projection_by_source_index = {
        atom_index: (projection - origin) % period for projection, atom_index in wrapped
    }
    return vacuum_gap, origin, projection_by_source_index


def surface_cell(lattice: list[list[float]]) -> Any:
    # Use the normal as the nonperiodic vector. An oblique c otherwise shifts
    # a wrapped vector by potentially many in-plane cells.
    import numpy as np

    cell = np.array(lattice, dtype=float)
    cell[2] = np.cross(cell[0], cell[1])
    return cell


def site_centroid(
    positions: list[list[float]],
    lattice: list[list[float]],
    indices: list[int],
    *,
    unwrap_c: bool = True,
    origin: float | None = None,
) -> list[float]:
    """Unwrap c by entire lattice vectors, then find nearest in-plane images."""
    import numpy as np
    from ase.geometry import find_mic

    cell = np.asarray(lattice)
    points = np.array([positions[i] for i in indices], dtype=float)
    if unwrap_c:
        normal, period = surface_frame(lattice)
        # Shift by the complete c vector, including its lateral components.
        if origin is None:
            _, origin, _ = periodic_normal_gap(
                positions,
                list(range(len(positions))),
                normal,
                period,
                tolerance_angstrom=DEFAULT_LAYER_TOLERANCE_ANGSTROM,
            )
        projections = [math.sumprod(positions[i], normal) for i in indices]
        unfolded = [origin + (value % period - origin) % period for value in projections]
        shifts = np.rint((np.asarray(unfolded) - projections) / period)
        points += shifts[:, None] * cell[2]
    if len(indices) == 1:
        return list(map(float, points[0]))
    # Use the actual normal as the nonperiodic direction, even for a sheared c.
    plane = surface_cell(lattice)
    mic = cast(Any, find_mic)
    offsets, _ = mic(points[1:] - points[0], plane, pbc=[True, True, False])
    points[1:] = points[0] + offsets
    if len(indices) > 2:
        projected = offsets @ cell[:2].T
        if np.linalg.matrix_rank(projected) < 2:
            raise ScientificEditError("hollow site requires non-collinear surface atoms")
        # A centroid spanning different images is not a local hollow.
        i, j = np.triu_indices(len(points), 1)
        pairs = points[i] - points[j]
        _, lengths = mic(pairs, plane, pbc=[True, True, False])
        if not np.allclose(np.linalg.norm(pairs, axis=1), lengths, rtol=0, atol=1e-8):
            raise ScientificEditError("site_indices do not form a consistent local periodic site")
    return list(map(float, points.mean(axis=0)))
