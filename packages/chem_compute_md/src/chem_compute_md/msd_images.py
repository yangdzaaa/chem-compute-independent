"""Integrate all saved MIC steps before subsampling the block-MSD origins."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sample_path(
    state: dict[str, Any],
    xyz: Array,
    box: Array,
    raw: int,
    stride: int,
    vectors: Callable[[Array, Array], Array],
    *,
    origins: Array | None = None,
) -> Array:
    """Stream one post-discard chunk, even if it contributes no selected frames.

    The lattice-image counter gives the laboratory position in a changing
    cell. The separate Cartesian integral removes affine cell deformation.
    Seed both sums with the preceding raw frame so chunking and segment
    boundaries do not change the order of floating-point addition.
    """
    if not np.isfinite(xyz).all() or not np.isfinite(box).all() or np.any(np.linalg.det(box) <= 0):
        raise ValueError("invalid pre-stride MSD coordinates or cell")
    inv = np.linalg.inv(box)
    # With measured unwrapped laboratory coordinates, remove only the
    # instantaneous origin and affine cell deformation for the material path.
    frac = (xyz if origins is None else xyz - origins[:, None]) @ inv
    carry = state.get("image_path")
    if carry is None:
        if raw:
            raise ValueError("missing pre-stride MSD path; replay from start")
        previous = frac[:1]
        image = displacement = np.zeros_like(previous)
    else:
        previous, image, displacement = np.asarray(carry, dtype=float)[:, None]
    delta = np.diff(frac, axis=0, prepend=previous)
    selected = slice((-raw) % stride, None, stride)
    if origins is None:
        steps = vectors(delta @ box, box)
        # The difference of the nearest and raw fractional displacements is
        # an integer lattice translation, including in an unreduced basis.
        shifts = np.rint(steps @ inv - delta)
        images = np.cumsum(np.concatenate((image, shifts)), axis=0)[1:]
        image = images[-1:]
        path = [frac[selected], images[selected]]
    else:
        steps = delta @ box
        path = [xyz[selected]]
    cumulative = np.cumsum(np.concatenate((displacement, steps)), axis=0)[1:]
    state["image_path"] = [a[-1].tolist() for a in (frac, image, cumulative)]
    half_height = 0.5 / np.linalg.norm(inv, axis=1).max(axis=1)
    ratio = np.linalg.norm(steps, axis=2) / half_height[:, None]
    state["flagged_intervals"] = state.get("flagged_intervals", 0) + int(
        np.any(ratio >= 0.9, axis=1).sum()
    )
    state["max_image_ratio"] = max(state.get("max_image_ratio", 0.0), float(ratio.max()))
    state["image_stride"] = stride
    return np.stack([*path, cumulative[selected]], axis=1)


def block_paths(coords: Array, cell: Array) -> tuple[Array, Array]:
    if coords.shape[1] == 2:
        # Explicit images fix the laboratory origin even in a changing cell.
        return coords[:, 1] - coords[:1, 1], coords[:, 0]
    frac, images, displacement = coords.transpose(1, 0, 2, 3)
    # The first retained position of each block fixes that block's image
    # origin, as in the existing stride=1 estimator.
    return displacement - displacement[:1], (frac + (images - images[:1])) @ cell
