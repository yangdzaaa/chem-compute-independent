"""GRO snapshots for new input preparation, not cross-engine checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def velocity_scope(system: Any, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Report virtual slots in TOP order without expanding repeated solvents."""
    excluded = []
    for block in blocks:
        start = block["start_index"]
        size = block["atoms_per_molecule"]
        local = [i for i in range(size) if system.isVirtualSite(start + i)]
        if local:
            excluded.append(
                dict(
                    name=block["name"],
                    start_index=start,
                    count=block["count"],
                    atoms_per_molecule=size,
                    virtual_sites_local=local,
                )
            )
    if not excluded:
        return {}
    return dict(
        velocity_scope=(
            "Half-step velocities apply only to positive-mass particles. Virtual-site "
            "slots are preserved checkpoint placeholders, not measured velocities. "
            "Do not use them for currents or velocity statistics. Both start_index "
            "and virtual_sites_local are zero-based; repeat with atoms_per_molecule stride."
        ),
        virtual_site_blocks=excluded,
    )


def write_final_gro(
    staging: Path,
    source: Path,
    run: dict[str, Any],
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
    box: NDArray[np.float64],
    time_ps: float,
) -> dict[str, Any]:
    """Keep the input's fixed identifiers, not OpenMM's normalized names or guessed elements."""
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != run["input_identity"]["coordinate_sha256"]:
        raise ValueError("source GRO changed since input preparation")
    if not np.isfinite(velocities).all():
        raise ValueError("nonfinite checkpoint velocities")
    lines = data.splitlines()
    if len(lines) != len(positions) + 3:
        raise ValueError("final GRO export requires a single input frame")
    with staging.open("wb") as stream:
        stream.write(
            f"OpenMM seed {run['seed']} step {run['last_step']} t= {time_ps}\n{len(positions)}\n".encode(
                "ascii"
            )
        )
        for record, xyz, v in zip(lines[2:-1], positions, velocities, strict=True):
            prefix = record[:20]
            if not prefix.isascii() or len(prefix) != 20:
                raise ValueError("expected 20 ASCII columns of GRO atom identifiers")
            fields = "".join(f"{x:8.3f}" for x in xyz) + "".join(f"{x:8.4f}" for x in v)
            if len(fields) != 48:
                raise ValueError("position or velocity exceeds GRO fixed width")
            stream.write(prefix + fields.encode("ascii") + b"\n")
        stream.write(_box_line(box))
    return dict(
        velocity_unit="nm/ps",
        velocity_convention="OpenMM LangevinMiddle leapfrog half-step, not on-step",
        position_resolution_nm=0.001,
        velocity_resolution_nm_ps=0.0001,
        source_checkpoint_sha256=run["checkpoint_chain"]["last_checkpoint_sha256"],
        source_coordinate_sha256=run["input_identity"]["coordinate_sha256"],
        topology_sha256=run["input_identity"]["topology_sha256"],
        scope="New input only. No integrator, restraint or coupling state; not a restart.",
    )


def _box_line(box: NDArray[np.float64]) -> bytes:
    # GROMACS stores the diagonal first, then the other two components per vector.
    fields = box.ravel()[[0, 4, 8, 1, 2, 3, 5, 6, 7]]
    if not fields[3:].any():
        fields = fields[:3]
    return (" " + " ".join(f"{value:.12f}" for value in fields) + "\n").encode("ascii")
