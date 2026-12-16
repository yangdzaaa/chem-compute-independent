"""Ensemble-specific AIMD diagnostics and conditional decorrelation estimates."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .aimd_sampling_interface import InterfaceAnalysis, InterfaceOptions
from .aimd_trajectory import trajectory_metadata, trajectory_snapshot

PROFILE = "chem.compute.md.aimd-sampling.v1"
OBSERVABLE_UNITS = dict(
    temperature_k="K",
    potential_ev="eV",
    nve_total_ev="eV",
    extended_conserved_ev="eV",
    interface_oxygen_count="count",
    surface_coordination_sum="count",
    interfacial_water_count="count",
    volume_angstrom3="angstrom^3",
)


class SamplingWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    first_step: int | None = None
    last_step: int | None = None

    def sql_args(self) -> tuple:
        first = self.first_step if self.first_step is not None else -(2**63)
        last = self.last_step if self.last_step is not None else 2**63 - 1
        if first > last:
            raise ValueError("analysis window first_step exceeds last_step")
        return first, last


class SamplingOptions(SamplingWindow):
    ensemble: Literal["NVE", "NVT", "NPT", "unknown"] = "unknown"
    target_temperature_k: float | None = Field(default=None, gt=0)
    temperature_tolerance_k: float | None = Field(default=None, ge=0)
    max_abs_drift_ev_per_atom_ps: float | None = Field(default=None, ge=0)
    extended_energy_applicable: bool = False
    observable: Literal[
        "temperature_k",
        "potential_ev",
        "nve_total_ev",
        "extended_conserved_ev",
        "interface_oxygen_count",
        "surface_coordination_sum",
        "interfacial_water_count",
        "volume_angstrom3",
    ] = "potential_ev"
    maximum_lag_frames: int = Field(default=128, ge=4, le=4096)
    interface: InterfaceOptions | None = None


def frame_observables(thermo: dict, volume: float | None) -> dict:
    potential = thermo.get("potential_ev", thermo.get("electronic_free_energy_ev"))
    kinetic = thermo.get("kinetic_ev")
    extended = thermo.get("cp2k_conserved_ev")
    if extended is None and all(
        thermo.get(key) is not None
        for key in ("vasp_oszicar_e_ev", "thermostat_potential_ev", "thermostat_kinetic_ev")
    ):
        extended = thermo["vasp_oszicar_e_ev"]
    return dict(
        temperature_k=thermo.get("temperature_k"),
        potential_ev=potential,
        volume_angstrom3=volume,
        nve_total_ev=potential + kinetic if potential is not None and kinetic is not None else None,
        extended_conserved_ev=extended,
    )


class _Moments:
    """Centered online variance and regression, with actual times as the x-axis."""

    def __init__(self):
        self.n = self.nt = 0
        self.mean = self.m2 = self.time = self.reg_mean = self.sxx = self.sxy = 0.0

    def add(self, value, time=None):
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)
        if time is not None:
            self.nt += 1
            dx = time - self.time
            self.time += dx / self.nt
            self.reg_mean += (value - self.reg_mean) / self.nt
            self.sxx += dx * (time - self.time)
            self.sxy += dx * (value - self.reg_mean)

    def report(self):
        return dict(
            observations=self.n,
            mean=self.mean if self.n else None,
            sample_sd=math.sqrt(max(0, self.m2) / (self.n - 1)) if self.n > 1 else None,
        )

    def drift(self, natoms: int):
        if self.nt == self.n and self.n >= 3 and self.sxx > 0:
            return self.sxy / self.sxx * 1000 / natoms
        return None


class _Correlation:
    """Bounded chunked Pearson lag correlations using only within-block pairs."""

    def __init__(self, lags):
        self.lags = lags
        self.n = self.blocks = 0
        self.origin = None
        self.tail = np.empty(0)
        self.pending = []
        self.sums = np.zeros((6, lags))

    def add(self, value):
        if self.origin is None:
            self.origin = value
        self.n += 1
        self.pending.append(value - self.origin)
        if len(self.pending) >= 2048:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        values = np.concatenate((self.tail, self.pending))
        for index in range(min(self.lags, len(values) - 1)):
            lag = index + 1
            start = max(lag, len(self.tail))
            x = values[start - lag : len(values) - lag]
            y = values[start:]
            self.sums[:, index] += (len(x), x.sum(), y.sum(), x @ x, y @ y, x @ y)
        self.tail = values[-self.lags :]
        self.pending.clear()

    def end_block(self):
        if self.pending or len(self.tail):
            self.blocks += 1
        self.flush()
        self.tail = np.empty(0)

    def result(self, interval):
        self.end_block()
        result = dict(
            observations=self.n,
            contributing_blocks=self.blocks,
            interval_fs=interval,
            statistical_inefficiency=None,
            effective_samples=None,
            recommended_stride_frames=None,
        )
        if interval is None or self.n < 16:
            return dict(
                result,
                status="unknown",
                reason="need_at_least_16_observations_and_a_uniform_time_grid",
            )
        coefficients = []
        crossing = False
        for count, sx, sy, x2, y2, xy in self.sums.T:
            if count < 8:
                break
            denominator = (x2 - sx * sx / count) * (y2 - sy * sy / count)
            if denominator <= 0:
                break
            coefficient = float(np.clip((xy - sx * sy / count) / math.sqrt(denominator), -1, 1))
            coefficients.append(coefficient)
            if len(coefficients) % 2 == 0 and sum(coefficients[-2:]) <= 0:
                crossing = True
                break
        if not crossing:
            return dict(
                result,
                status="unknown",
                tested_lags=len(coefficients),
                reason="constant_or_insufficient_series_or_positive_correlation_at_lag_limit",
            )
        g = min(self.n, max(1.0, 1.0 + 2.0 * sum(coefficients[:-2])))
        return dict(
            result,
            status="conditional_estimate",
            tested_lags=len(coefficients),
            statistical_inefficiency=g,
            effective_samples=self.n / g,
            recommended_stride_frames=math.ceil(g),
            recommended_spacing_fs=math.ceil(g) * interval,
            estimator="paired_positive_lag_sum_of_within_block_pearson_correlations",
        )


def analyze_aimd_trajectory(store_path: str | Path, options: dict | None = None) -> dict:
    """Describe a selected window, with explicit ensemble and evidence applicability."""
    request = SamplingOptions.model_validate(options or {})
    with trajectory_snapshot(store_path) as connection:
        metadata = trajectory_metadata(connection)
        if not metadata["frame_count"]:
            raise ValueError("trajectory has no committed frames")
        needs_geometry = (
            request.interface is not None
            or request.observable == "volume_angstrom3"
            or request.ensemble == "NPT"
        )
        fields = "step, time_fs, gap_before, thermo, scf, forces IS NOT NULL AS has_forces"
        if needs_geometry:
            fields += ", structure"
        rows = connection.execute(
            f"SELECT {fields} FROM frames WHERE step BETWEEN ? AND ? ORDER BY step",
            request.sql_args(),
        )
        return _analyze(metadata, request, rows, needs_geometry)


def _analyze(metadata, request, rows, geometry):
    natoms = len(metadata["symbols"])
    interface = (
        InterfaceAnalysis(request.interface, metadata["symbols"], metadata["pbc"])
        if request.interface
        else None
    )
    drift_key = {
        "NVE": "nve_total_ev",
        "NVT": "extended_conserved_ev",
        "NPT": "extended_conserved_ev",
    }.get(request.ensemble)
    if request.ensemble in {"NVT", "NPT"} and not request.extended_energy_applicable:
        drift_key = None
    moments = {name: _Moments() for name in OBSERVABLE_UNITS}
    block = _Moments()
    correlation = _Correlation(request.maximum_lag_frames)
    first, last, previous_time, previous_step = None, None, None, None
    uniform_interval, nonuniform, drift, drift_blocks = None, False, None, 0
    n, force_frames, gaps, variable_cell = 0, 0, 0, None
    time_observations = 0
    initial_cell, scf = None, Counter()

    def finish_block(stats):
        nonlocal drift, drift_blocks
        value = stats.drift(natoms)
        if value is not None:
            drift_blocks += 1
            if drift is None or abs(value) > abs(drift):
                drift = value

    for row in rows:
        step, time = row["step"], row["time_fs"]
        break_before = bool(row["gap_before"]) and previous_step is not None
        if break_before:
            gaps += 1
            finish_block(block)
            block = _Moments()
            correlation.end_block()
        elif previous_time is not None and time is not None:
            interval = time - previous_time
            if uniform_interval is None:
                uniform_interval = interval
            elif not math.isclose(interval, uniform_interval, rel_tol=1e-5, abs_tol=0.001):
                nonuniform = True
        elif previous_step is not None:
            nonuniform = True
        thermo = json.loads(row["thermo"])
        cell = None
        if geometry:
            structure = json.loads(row["structure"])
            cell = structure["cell_angstrom"]
            if initial_cell is None:
                initial_cell, variable_cell = cell, False
            elif not variable_cell:
                variable_cell = not np.allclose(cell, initial_cell, rtol=0, atol=2e-6)
        values = frame_observables(thermo, float(np.linalg.det(cell)) if cell is not None else None)
        if interface is not None:
            values.update(
                interface.frame(
                    np.asarray(structure["positions_angstrom"]),
                    cell,
                    step,
                    time,
                    reset=break_before,
                )
            )
        for key, stats in moments.items():
            if values.get(key) is not None:
                stats.add(values[key])
        drift_value = values.get(drift_key)
        if drift_value is None or time is None:
            finish_block(block)
            block = _Moments()
        else:
            block.add(drift_value, time)
        value = values.get(request.observable)
        if value is None or time is None:
            correlation.end_block()
        else:
            correlation.add(value)
        if first is None:
            first = step
        last, previous_step, previous_time = step, step, time
        n += 1
        time_observations += int(time is not None)
        scf[row["scf"]] += 1
        force_frames += row["has_forces"]
    if not n:
        raise ValueError("analysis window contains no frames")
    finish_block(block)
    sampling = correlation.result(None if nonuniform else uniform_interval)
    temperature = moments["temperature_k"]
    mean_offset = (
        temperature.mean - request.target_temperature_k
        if temperature.n and request.target_temperature_k
        else None
    )
    limit = request.max_abs_drift_ev_per_atom_ps
    temp_limit = request.temperature_tolerance_k
    if variable_cell is None and first == metadata["first_step"] and last == metadata["last_step"]:
        variable_cell = metadata["variable_cell"]
    return dict(
        schema_version=PROFILE,
        units=OBSERVABLE_UNITS,
        scientific_qualification="not_evaluated",
        settings=request.model_dump(mode="json"),
        source_segments=metadata["segments"],
        frames=n,
        first_step=first,
        last_step=last,
        discontinuities=gaps,
        irregular_or_incomplete_time_grid=nonuniform or time_observations < n,
        variable_cell=variable_cell,
        scf_status_counts=dict(scf),
        force_frames=force_frames,
        observables={key: stats.report() for key, stats in moments.items()},
        ensemble_health=dict(
            temperature_target_applicable=request.ensemble in {"NVT", "NPT"},
            mean_temperature_offset_k=mean_offset,
            temperature_within_limit=(
                abs(mean_offset) <= temp_limit
                if mean_offset is not None
                and temp_limit is not None
                and request.ensemble in {"NVT", "NPT"}
                and temperature.n == n
                else None
            ),
            drift_energy=drift_key,
            worst_block_drift_ev_per_atom_ps=drift,
            fitted_drift_blocks=drift_blocks,
            drift_within_limit=(
                abs(drift) <= limit
                if drift is not None
                and limit is not None
                and drift_blocks == 1
                and gaps == 0
                and time_observations == n
                and moments[drift_key].n == n
                else None
            ),
            pressure_equilibration="not_evaluated",
        ),
        sampling=dict(observable=request.observable, **sampling),
        interface=interface.result() if interface is not None else None,
        limitations=[
            "caller_selects_equilibration_window",
            "stationarity_and_replica_agreement_not_evaluated",
            "autocorrelation_spacing_does_not_establish_independence",
            "per_frame_thermo_terms_use_engine_specific_energy_conventions",
        ],
    )
