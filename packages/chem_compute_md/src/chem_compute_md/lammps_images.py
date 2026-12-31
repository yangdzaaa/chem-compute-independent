"""Read explicit LAMMPS trajectories independently of the display coordinate columns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
VERSION = "lammps-path-v1"


class PeriodicFrame(Protocol):
    def get_celldisp(self) -> Array: ...


def box_origin_nm(frame: PeriodicFrame) -> Array:
    origin = np.asarray(frame.get_celldisp(), dtype=np.float64).reshape(3) * 0.1
    if not np.isfinite(origin).all():
        raise ValueError("nonfinite LAMMPS box origin")
    return origin


@dataclass(frozen=True)
class ImageColumns:
    encoding: str
    scaled_display: bool
    wrapped_display: bool
    direct: tuple[int, ...]
    flags: tuple[int, ...]

    @classmethod
    def parse(cls, columns: list[str]) -> ImageColumns | None:
        def locate(names: list[str]) -> tuple[int, ...]:
            matches = tuple(columns.index(name) for name in names if name in columns)
            if matches and len(matches) != 3:
                raise ValueError(f"incomplete LAMMPS coordinate columns: {names}")
            return matches

        direct = locate(["xu", "yu", "zu"])
        scaled = locate(["xsu", "ysu", "zsu"])
        flags = locate(["ix", "iy", "iz"])
        if direct and scaled:
            raise ValueError("choose only one explicit LAMMPS unwrapped coordinate triplet")
        if not (direct or scaled or flags):
            return None
        wrapped = bool(locate(["x", "y", "z"]) or locate(["xs", "ys", "zs"]))
        scaled_display = "x" not in columns and ("xs" in columns or not direct)
        encoding = (
            "xu" if direct else "xsu" if scaled else "xs+images" if scaled_display else "x+images"
        )
        return cls(encoding, scaled_display, wrapped, direct or scaled, flags)

    def values(self, row: list[str]) -> list[float]:
        return [float(row[i]) for i in self.direct] + [int(row[i]) for i in self.flags]

    def decode(
        self, values: Array, positions: Array, cell: Array, origin: Array
    ) -> tuple[Array, Array]:
        """Return stored and unwrapped Cartesian nm. Images multiply row lattice vectors."""
        # ASE scaled positions exclude the separately recorded lower box origin.
        if self.scaled_display:
            positions = positions + origin
        if not self.direct:
            lab = positions + values @ cell
        else:
            lab = values[:, :3] * 0.1 if self.encoding == "xu" else values[:, :3] @ cell + origin
            if self.wrapped_display:
                shift = (lab - positions) @ np.linalg.inv(cell)
                images = values[:, 3:] if self.flags else np.rint(shift)
                if not np.allclose(shift, images, rtol=0, atol=1e-4):
                    raise ValueError("LAMMPS wrapped coordinates disagree with explicit images")
        if not np.isfinite(lab).all():
            raise ValueError("nonfinite LAMMPS unwrapped positions")
        return positions, lab


def explicit_displacements(lab: Array, cell: Array, origins: Array) -> tuple[Array, Array]:
    """Preserve all crossings; remove affine cell and box-origin motion only in the material path."""
    fractional = (lab - origins[:, None, :]) @ np.linalg.inv(cell)
    steps = np.diff(fractional, axis=0) @ cell[1:]
    displacement = np.concatenate([np.zeros_like(lab[:1]), np.cumsum(steps, axis=0)])
    return displacement, lab
