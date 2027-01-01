"""OpenMM fixed-charge velocity current sampled at native LangevinMiddle half steps."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray

from .openmm_thermo import _read_series


def fixed_charges(xml: str, gromacs: Any = None) -> NDArray[np.float64]:
    return ordered_charge_data(xml, gromacs, positions_only=False)[0]


def ordered_charge_data(
    xml: str, gromacs: Any, *, positions_only: bool
) -> tuple[NDArray[np.float64], int]:
    """A recorded site position supports charge density, not a velocity current."""
    from openmm import NonbondedForce, XmlSerializer, unit  # type: ignore[import-untyped]

    system = XmlSerializer.deserialize(xml)
    (force,) = [f for f in system.getForces() if isinstance(f, NonbondedForce)]
    if force.getNumParticleParameterOffsets() or (
        gromacs is not None
        and any(
            len(row) > 8
            for name, _ in gromacs._molecules
            for row in gromacs._moleculeTypes[name].atoms
        )
    ):
        raise ValueError("require fixed unperturbed charges without alchemical states")
    virtual_sites = sum(system.isVirtualSite(i) for i in range(system.getNumParticles()))
    if virtual_sites and not positions_only:
        raise ValueError("current requires fixed unperturbed charges without virtual sites")
    q = np.array(
        [
            force.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            for i in range(system.getNumParticles())
        ]
    )
    if not np.any(q) or abs(math.fsum(q)) > 1e-6:
        raise ValueError("require a neutral system with nonzero charges")
    return q, virtual_sites


def current_inputs(
    file: Callable[[str], Path], seed: int, start_ps: float
) -> tuple[JsonDict, JsonDict]:
    manifest, protocol, rows, hashes, identity = _read_series(file, seed)
    if not protocol.record_current:
        raise ValueError("require OpenMM production with record_current=true")
    values = np.asarray(rows)
    volume = values[0, 4]
    if np.any(values[:, 4] != volume):
        raise ValueError("current requires fixed OpenMM production volume")
    delta = protocol.output_stride
    steps = protocol.nvt_steps + protocol.npt_steps + delta * np.arange(1, len(rows) + 1)
    times = values[:, 5]
    first = int(np.searchsorted(times, math.nextafter(start_ps, -math.inf)))
    if first == len(times):
        raise ValueError("start time excludes all current samples")
    current = np.ascontiguousarray(values[:, 6:], dtype="<f8")
    evidence = dict(
        seed=seed,
        source_sha256=manifest,
        current_history_sha256=hashlib.sha256(current).hexdigest(),
        ordered_charges_sha256=identity["ordered_charges_sha256"],
        system_sha256=identity["base_system_sha256"],
        segments=[dict(source_sha256=value) for value in hashes],
        step_range=[int(steps[first]), int(steps[-1])],
        observed_window_ps=[float(times[first]), float(times[-1])],
        row_count=len(times),
        selected_rows=len(times) - first,
        volume_nm3=float(volume),
        sample_interval_ps=delta * protocol.dt_ps,
        velocity_offset_ps=-0.5 * protocol.dt_ps,
        current_unit="e nm/ps",
        friction_per_ps=protocol.friction_per_ps,
        scope="Sum over all particle charges times native OpenMM LangevinMiddle leapfrog velocities; not current density. NVT setpoint, not measured temperature. Thermostat, cutoff, charge model and sampling can affect transport. No equilibration or convergence test.",
    )
    return dict(
        time_ps=times[first:],
        observable=current[first:],
        observable_unit="e_nm_ps",
        temperature_k=protocol.temperature_k,
        volume_nm3=float(volume),
    ), evidence
