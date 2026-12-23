"""Descriptive checks on a collected band. Preserve the separate saddle qualification gate."""
from __future__ import annotations

import hashlib
import math
import re
from itertools import pairwise
from pathlib import Path

from chem_compute_vasp.walltime_monitor import parse_outcar_loop_seconds


class BandTrace:
    """Consume the same stream as ForceMetrics without a second OUTCAR scan."""

    def __init__(self):
        self.history = []
        self.climbing = None
        self.elapsed = 0.0
        self.samples = 0
        self._projection = None

    def consume(self, line):
        if "NEB:" in line:
            if match := re.search(r"NEB:\s+LCLIMB\s+([TF])\b", line):
                self.climbing = match[1] == "T"
            if match := re.search(r"forces: par spring, perp REAL, dneb\s+\S+\s+(\S+)", line):
                self._projection = match[1]
        elif "TOTAL-FORCE" in line:
            self._projection = None
        elif self._projection is not None and "FORCES: max atom," in line:
            try:
                perp = float(self._projection)
                maximum = float(line.split("RMS", 1)[1].strip(" =").split()[0])
                if all(math.isfinite(v) and v >= 0 for v in (perp, maximum)):
                    self.history.append([perp, maximum])
            except (IndexError, ValueError):
                pass
            self._projection = None
        if "LOOP:" in line and (sample := parse_outcar_loop_seconds(line)):
            self.elapsed += sample[1]
            self.samples += 1

    def summary(self):
        return dict(lclimb_reported=self.climbing, force_samples=len(self.history),
                    recent_perpendicular_and_optimizer_ev_per_ang=self.history[-10:],
                    mean_loop_seconds=self.elapsed / self.samples if self.samples else None)


def geometry_review(dirs: list[Path], peak: int | None):
    """Use exact ordered images and minimum-image steps. Never infer a saddle from a peak."""
    if len(dirs) < 3:
        return {"status": "missing_images"}
    paths = [p / ("POSCAR" if i in (0, len(dirs)-1) else "CONTCAR") for i, p in enumerate(dirs)]
    result = {"status": "incomplete", "missing_images": [
        p.parent.name for p in paths if p.parent.is_symlink() or p.is_symlink() or not p.is_file()
    ]}
    if result["missing_images"]:
        return result
    try:
        import numpy as np
        from ase.data import covalent_radii
        from ase.geometry import find_mic
        from ase.io import read
        from ase.neighborlist import neighbor_list

        structures = [read(p, format="vasp") for p in paths]
        first = structures[0]
        if any(a.get_chemical_symbols() != first.get_chemical_symbols()
               or not np.allclose(a.cell, first.cell, atol=1e-6, rtol=0)
               or not np.isfinite(a.positions).all() or a.get_volume() < 1e-6 for a in structures):
            return {"status": "incompatible_images"}
        contacts = []
        for i, atoms in enumerate(structures):
            # Screen only severe overlaps. The ratio is a warning, never a bond assignment.
            a, b, d = neighbor_list("ijd", atoms, 0.6 * covalent_radii[atoms.numbers])
            if len(d):
                j = int(np.argmin(d))
                contacts.append(dict(index=i, atoms_zero_based=[int(a[j]), int(b[j])], distance_ang=float(d[j])))
        steps = [find_mic(b.positions-a.positions, first.cell)[0].ravel() for a, b in pairwise(structures)]
        gaps = [float(np.linalg.norm(delta)) for delta in steps]
        result.update(status="screened", close_contacts=contacts, adjacent_displacements_ang=gaps,
                      repeated_after=[i for i, gap in enumerate(gaps) if gap < 1e-8],
                      backward_turn_indices=[i for i, (a, b) in enumerate(pairwise(steps), 1) if a @ b < 0])
        if peak is not None and 0 < peak < len(paths)-1:
            source = paths[peak]
            result["ts_candidate"] = dict(image=source.parent.name, source=str(source),
                                          sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                          next_gate="vasp_neb_qualify_barrier", saddle_verified=False)
    except ImportError:
        return {"status": "modeling_dependencies_unavailable"}
    except (OSError, ValueError, IndexError, RuntimeError, StopIteration, KeyError, ArithmeticError, TypeError):
        return {"status": "invalid_geometry"}
    return result
