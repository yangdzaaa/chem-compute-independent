"""Read complete trajectory_segment_extxyz samples, never candidates or labels."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Iterator
from typing import Any

import numpy as np
from ase import units
from ase.constraints import FixAtoms
from ase.io import read

from .aimd_models import Segment
from .aimd_trajectory_sources import SourceFrame


def mlmd_frames(segment: Segment, audit: dict[str, Any]) -> Iterator[SourceFrame]:
    """Read one bounded frame at a time, without ASE's whole-file frame index."""
    assert segment.timestep_fs is not None
    with segment.path.open() as stream:
        index = 0
        while header := stream.readline():
            count = int(header)
            if not 1 <= count <= 128:
                raise ValueError("atom count outside MLMD producer bounds")
            lines = [stream.readline() for _ in range(count + 1)]
            if not lines[-1]:
                raise EOFError("incomplete MLMD extxyz sample")
            atoms = read(io.StringIO(header + "".join(lines)), format="extxyz")
            assert not isinstance(atoms, list)
            info = atoms.info
            if (
                info.get("label_status") != "unlabeled"
                or "candidate_id" in info
                or "mlp_energy_ev" not in info
                or "momenta" not in atoms.arrays
                or atoms.calc is not None
            ):
                raise ValueError("expected a complete unlabeled MLMD sample with ASE momenta")
            if tuple(atoms.pbc) != segment.pbc:
                raise ValueError("MLMD PBC differs from declared periodicity")
            if str(info.get("trajectory_id", "")) != segment.trajectory_id:
                raise ValueError("MLMD trajectory_id differs from declared identity")
            parent = str(info.get("parent_id", ""))
            model = str(info.get("model_sha256", ""))
            if not parent or not re.fullmatch("[0-9a-f]{64}", model):
                raise ValueError("missing MLMD parent or model digest")
            if any(not isinstance(c, FixAtoms) for c in atoms.constraints):
                raise ValueError("MLMD supports only whole-atom constraints")
            identity = dict(
                parent_id=parent,
                model_sha256=model,
                fixed_indices=sorted(int(i) for c in atoms.constraints for i in c.get_indices()),
                timestep_fs=segment.timestep_fs,
                step_interval=segment.step_interval,
                checkpoint_chain_verified=False,
            )
            if audit.setdefault("mlmd", identity) != identity:
                raise ValueError("MLMD parent, model or constraints changed within the segment")
            step = info["md_step"]
            if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
                raise ValueError("MLMD requires integral md_step")
            step = int(step)
            time, energy = float(info["time_fs"]), float(info["mlp_energy_ev"])
            expected = step * segment.timestep_fs
            if step % segment.step_interval or not math.isclose(
                time, expected, rel_tol=0, abs_tol=4 * math.ulp(expected)
            ):
                raise ValueError("MLMD md_step or time_fs disagrees with declared integration clock")
            if not math.isfinite(energy) or not math.isfinite(time):
                raise ValueError("nonfinite MLMD energy or time")
            yield SourceFrame(
                native_step=step,
                source_frame=index,
                symbols=tuple(atoms.symbols),
                positions=atoms.positions,
                cell=atoms.cell.array,
                time_fs=time,
                thermo={"mlp_energy_ev": energy},
                calculation_mode="md",
                velocities=atoms.arrays["momenta"] * units.fs / atoms.get_masses()[:, None],
                velocity_source="mlmd_ase_momenta",
            )
            index += 1
