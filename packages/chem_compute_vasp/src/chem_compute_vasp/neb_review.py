"""Descriptive checks on a collected band. Preserve the separate saddle qualification gate."""
from __future__ import annotations

import hashlib
import re
from collections import deque
from itertools import pairwise
from pathlib import Path

from chem_compute_vasp.neb_band_reader import _ITER, optimizer_summary
from chem_compute_vasp.neb_progress import _perpendicular
from chem_compute_vasp.walltime_monitor import parse_outcar_loop_seconds


class BandTrace:
    """Consume the same stream as ForceMetrics without a second OUTCAR scan."""

    def __init__(self):
        self._reset()

    def _reset(self):
        self.history = deque(maxlen=10)
        self._pairs = 0
        self._step = self._scf = None
        self.climbing = None
        self.elapsed = 0.0
        self.samples = 0
        self._begin_frame()

    def _begin_frame(self):
        self._table = False
        self._invalid = False
        self._neb_line = ""
        self._projection = self._optimizer = None
        self._has_projection = self._has_summary = False

    def _pair(self):
        if self._invalid or not self._has_summary or (self._step and not self._table):
            return [None, None]
        return [self._projection, self._optimizer]

    def _complete_frame(self):
        pair = self._pair()
        if None not in pair:
            self.history.append(pair)
            self._pairs += 1
        self._begin_frame()

    def consume(self, line):
        if line.lstrip().startswith("vasp."):
            self._reset()
        elif "Iteration" in line and (iteration := _ITER.search(line)):
            step, scf = int(iteration[1]), int(iteration[2])
            if self._step is not None and (
                step < self._step or (step == self._step and (scf == 1 or scf < self._scf))
            ):
                self._reset()
            if step != self._step:
                self._complete_frame()
            elif self._table:
                self._invalid = True
            self._step, self._scf = step, scf
        elif "TOTAL-FORCE" in line:
            if self._step is None:
                self._complete_frame()
            elif self._table:
                self._invalid = True
            else:
                self._begin_frame()
            self._table = True
        elif "NEB:" in line:
            if match := re.search(r"NEB:\s+LCLIMB\s+([TF])\b", line):
                self.climbing = match[1] == "T"
            self._neb_line = line
            if re.match(r"\s*NEB:\s*forces:", line):
                self._invalid |= self._has_projection or self._has_summary
                self._projection = _perpendicular(line)
                self._has_projection = True
        elif "FORCES:" in line and re.match(r"\s*FORCES:\s*max atom\b", line):
            self._invalid |= self._has_summary
            self._has_summary = True
            if summary := optimizer_summary(self._neb_line + line):
                self._optimizer = summary[1]
        if "LOOP:" in line and (sample := parse_outcar_loop_seconds(line)):
            self.elapsed += sample[1]
            self.samples += 1

    def summary(self):
        latest = self._pair()
        complete = None not in latest
        history = list(self.history) + ([latest] if complete else [])
        return dict(lclimb_reported=self.climbing, force_samples=self._pairs + int(complete),
                    latest_ionic_step=self._step,
                    latest_perpendicular_and_optimizer_ev_per_ang=latest,
                    recent_perpendicular_and_optimizer_ev_per_ang=history[-10:],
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
