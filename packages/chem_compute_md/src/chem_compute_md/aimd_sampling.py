"""Ensemble-specific AIMD diagnostics and conditional decorrelation estimates."""

from __future__ import annotations

import json
import math
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
from ase import units
from ase.data import atomic_masses, atomic_numbers

from .aimd_lag import LagCorrelation, interval_exceeds
from .aimd_models import SamplingOptions
from .aimd_sampling_interface import InterfaceAnalysis, _indices
from .aimd_trajectory import trajectory_metadata, trajectory_snapshot

PROFILE = "chem.compute.md.aimd-sampling.v2"
OBSERVABLE_UNITS = dict(
    temperature_k="K",
    potential_ev="eV",
    nve_total_ev="eV",
    extended_conserved_ev="eV",
    interface_oxygen_count="count",
    surface_coordination_sum="count",
    interfacial_water_count="count",
    interface_oxygen_per_angstrom2="1/angstrom^2",
    interfacial_water_per_angstrom2="1/angstrom^2",
    volume_angstrom3="angstrom^3",
    hydrostatic_pressure_from_stress_gpa="GPa",
    reported_hydrostatic_pressure_gpa="GPa",
    reported_thermodynamic_pressure_gpa="GPa",
    mass_density_g_cm3="g/cm^3",
    velocity_kinetic_ev="eV",
    velocity_temperature_k="K",
    velocity_total_ev="eV",
)


def frame_observables(thermo: dict, volume: float | None) -> dict:
    potential = thermo.get(
        "potential_ev", thermo.get("electronic_free_energy_ev", thermo.get("qe_total_energy_ev"))
    )
    if "mlp_energy_ev" in thermo:
        potential = thermo["mlp_energy_ev"]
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
        hydrostatic_pressure_from_stress_gpa=thermo.get("hydrostatic_pressure_from_stress_gpa"),
        reported_hydrostatic_pressure_gpa=thermo.get("reported_hydrostatic_pressure_gpa"),
        reported_thermodynamic_pressure_gpa=thermo.get("reported_thermodynamic_pressure_gpa"),
    )


def _energy_bases(thermo, values):
    if "mlp_energy_ev" in thermo:
        potential = "mlmd_predicted_potential"
    elif thermo.get("qe_total_energy_ev") is not None:
        potential = (
            "qe_pwscf_fixed_occupation_total_energy"
            if "potential_ev" in thermo
            else "qe_pwscf_free_energy_with_smearing"
            if "electronic_free_energy_ev" in thermo
            else "qe_pwscf_printed_total_energy_occupation_basis_unresolved"
        )
    elif thermo.get("potential_ev") is not None:
        potential = "cp2k_potential"
    elif thermo.get("vasp_xml_free_energy_ev") is not None:
        potential = "vasp_xml_electronic_free_energy_without_pstress_volume_term"
    else:
        potential = "vasp_oszicar_f" if values["potential_ev"] is not None else None
    extended = None
    if values["extended_conserved_ev"] is not None:
        extended = (
            "cp2k_conserved" if thermo.get("cp2k_conserved_ev") is not None else "vasp_oszicar_e"
        )
    return potential, extended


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
        self.origins = np.empty((2, lags))
        self.tail = np.empty(0)
        self.pending = []
        self.sums = np.zeros((6, lags))

    def add(self, value):
        self.n += 1
        self.pending.append(value)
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
            # Anchor each marginal to a contributing observation. An unpaired
            # frame across a gap must not give a constant series roundoff variance.
            if self.sums[0, index] == 0:
                self.origins[:, index] = x[0], y[0]
            x = x - self.origins[0, index]
            y = y - self.origins[1, index]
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
            var_x, var_y = x2 - sx * sx / count, y2 - sy * sy / count
            if var_x <= 0 or var_y <= 0:
                break
            denominator = var_x * var_y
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


class _BlockMeans:
    def __init__(self, length):
        self.length = length
        self.pending = _Moments()
        self.completed = _Moments()
        self.means = array("d")
        self.discarded = 0

    def add(self, value):
        self.pending.add(value)
        if self.pending.n == self.length:
            self.completed.add(self.pending.mean)
            self.means.append(self.pending.mean)
            self.pending = _Moments()

    def end(self):
        self.discarded += self.pending.n
        self.pending = _Moments()

    def report(self, interval, compatible):
        self.end()
        count = self.completed.n
        split = None
        if compatible and interval is not None and count >= 4:
            midpoint = count // 2
            means = np.frombuffer(self.means, dtype=np.float64)
            first, second = means[:midpoint], means[midpoint:]
            split = dict(
                status="descriptive_split_half",
                first_mean=float(first.mean()),
                second_mean=float(second.mean()),
                mean_difference=float(second.mean() - first.mean()),
                first_blocks=int(first.size),
                second_blocks=int(second.size),
            )
        report = dict(
            method="nonoverlapping_equal_frame_block_means",
            block_frames=self.length,
            complete_blocks=count,
            discarded_observations=self.discarded,
            interval_fs=interval,
            status="unequal_or_unverified_cadence_or_source",
            mean=None,
            standard_error=None,
            interval_95=None,
            equilibration=split,
        )
        if not compatible or interval is None:
            return report
        if count < 3:
            return report | {"status": "insufficient_complete_blocks"}
        from scipy.stats import t

        mean = self.completed.mean
        error = self.completed.report()["sample_sd"] / math.sqrt(count)
        radius = float(t.ppf(0.975, count - 1)) * error
        return report | dict(
            status="conditional_on_independent_stationary_block_means",
            mean=mean,
            standard_error=error,
            interval_95=[mean - radius, mean + radius],
        )


def analyze_aimd_trajectory(
    store_path: str | Path, options: dict | None = None, *, check_source=None
) -> dict:
    """Describe a selected window, with explicit ensemble and evidence applicability."""
    request = SamplingOptions.model_validate(options or {})
    with trajectory_snapshot(store_path, check_source=check_source) as connection:
        metadata = trajectory_metadata(connection)
        if not metadata["frame_count"]:
            raise ValueError("trajectory has no committed frames")
        needs_geometry = (
            request.interface is not None
            or request.observable
            in {
                "volume_angstrom3",
                "mass_density_g_cm3",
                "velocity_temperature_k",
                "velocity_total_ev",
            }
            or request.ensemble == "NPT"
            or (request.ensemble == "NVE" and metadata["variable_cell"])
            or request.nve_kinetic_source == "velocities"
            or request.kinetic_degrees_of_freedom is not None
            or request.dynamics_context is not None
            or request.frozen_atoms
            or request.pressure_tensor_statistics
        )
        fields = "step, time_fs, segment, gap_before, thermo, scf, forces IS NOT NULL AS has_forces"
        if needs_geometry:
            fields += ", structure"
        rows = connection.execute(
            f"SELECT {fields} FROM frames WHERE step BETWEEN ? AND ? ORDER BY step",
            request.sql_args(),
        )
        return _analyze(metadata, request, rows, needs_geometry)


def _analyze(metadata, request, rows, geometry):
    natoms = len(metadata["symbols"])
    masses = np.array([atomic_masses[atomic_numbers[symbol]] for symbol in metadata["symbols"]])
    for atom, mass in request.mass_overrides_amu.items():
        if atom >= natoms:
            raise ValueError("mass override index is outside the trajectory")
        masses[atom] = mass
    dof = request.kinetic_degrees_of_freedom
    frozen = _indices(request.frozen_atoms, metadata["symbols"])
    active_dof = 3 * (natoms - len(frozen))
    if dof is not None and dof > active_dof:
        raise ValueError("kinetic degrees of freedom exceed 3N for active atoms")
    context = request.dynamics_context
    accounted_dof = None
    if context is not None and None not in (
        context.constraint_dof_beyond_frozen,
        context.removed_com_dof,
    ):
        accounted_dof = active_dof - context.constraint_dof_beyond_frozen - context.removed_com_dof
        if accounted_dof < 1 or dof not in (None, accounted_dof):
            raise ValueError(
                "constraint and COM degrees of freedom disagree with active kinetic DOF"
            )
        dof = accounted_dof
    total_mass_density_factor = float(masses.sum() * units._amu * 1e27)
    kinetic_masses = masses * (0.5 / units.fs**2)
    kinetic_masses[frozen] = 0
    tensor = [_Moments() for _ in range(6)] if request.pressure_tensor_statistics else None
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
    if request.ensemble == "NVE" and request.nve_kinetic_source == "velocities":
        drift_key = "velocity_total_ev"
    moments = {name: _Moments() for name in OBSERVABLE_UNITS}
    block = _Moments()
    correlation = _Correlation(request.maximum_lag_frames)
    physical_lags = (
        LagCorrelation(request.correlation_lag_edges_fs)
        if request.correlation_lag_edges_fs
        else None
    )
    uncertainty = (
        _BlockMeans(request.uncertainty_block_frames) if request.uncertainty_block_frames else None
    )
    first, last, previous_time, previous_step = None, None, None, None
    uniform_interval, nonuniform, drift, drift_blocks = None, False, None, 0
    n, force_frames, gaps, variable_cell = 0, 0, 0, None
    time_observations = 0
    initial_cell, scf = None, Counter()
    last_cell, volume = None, None
    excluded = 0
    reset_interface = False
    velocity_origins = Counter()
    stress_origins = Counter()
    potential_origins, extended_origins = Counter(), Counter()
    calculation_modes = Counter()
    modes_by_segment = {item["index"]: item["calculation_mode"] for item in metadata["segments"]}
    previous_velocity_origin = None
    previous_potential_origin = previous_extended_origin = None
    velocity_observable = request.observable in {"velocity_temperature_k", "velocity_total_ev"}

    def end_sampling_block():
        correlation.end_block()
        if physical_lags is not None:
            physical_lags.end_block()
        if uncertainty is not None:
            uncertainty.end()

    def finish_block(stats):
        nonlocal drift, drift_blocks
        value = stats.drift(natoms)
        if value is not None:
            drift_blocks += 1
            if drift is None or abs(value) > abs(drift):
                drift = value

    for row in rows:
        step, time = row["step"], row["time_fs"]
        scf[row["scf"]] += 1
        if row["scf"] not in {"unknown", "converged"} or (
            request.scf_policy == "converged_only" and row["scf"] != "converged"
        ):
            excluded += 1
            finish_block(block)
            block = _Moments()
            end_sampling_block()
            reset_interface = True
            previous_step, previous_time = None, None
            continue
        break_before = bool(row["gap_before"]) and previous_step is not None
        if break_before:
            gaps += 1
            finish_block(block)
            block = _Moments()
            end_sampling_block()
        elif previous_time is not None and time is not None:
            interval = time - previous_time
            if (
                physical_lags is not None
                and request.max_correlation_interval_fs is not None
                and interval_exceeds(previous_time, time, request.max_correlation_interval_fs)
            ):
                physical_lags.end_block()
            if uniform_interval is None:
                uniform_interval = interval
            elif abs(interval - uniform_interval) > max(
                1e-5 * uniform_interval, 4 * math.ulp(time)
            ):
                nonuniform = True
            if 8 * math.ulp(time) > interval:
                nonuniform = True
        elif previous_step is not None:
            nonuniform = True
            if physical_lags is not None:
                physical_lags.end_block()
        thermo = json.loads(row["thermo"])
        cell = None
        if geometry:
            structure = json.loads(row["structure"])
            cell = structure["cell_angstrom"]
            if initial_cell is None:
                initial_cell, variable_cell = cell, False
            elif not variable_cell and cell != initial_cell:
                variable_cell = not np.allclose(cell, initial_cell, rtol=0, atol=2e-6)
            if cell != last_cell:
                volume = float(np.linalg.det(cell))
                last_cell = cell
        values = frame_observables(thermo, volume)
        potential_origin, extended_origin = _energy_bases(thermo, values)
        if potential_origin is not None:
            potential_origins[potential_origin] += 1
            if previous_potential_origin not in (None, potential_origin):
                if drift_key in {"nve_total_ev", "velocity_total_ev"}:
                    finish_block(block)
                    block = _Moments()
                if request.observable in {"potential_ev", "nve_total_ev", "velocity_total_ev"}:
                    end_sampling_block()
            previous_potential_origin = potential_origin
        if extended_origin is not None:
            extended_origins[extended_origin] += 1
            if previous_extended_origin not in (None, extended_origin):
                if drift_key == "extended_conserved_ev":
                    finish_block(block)
                    block = _Moments()
                if request.observable == "extended_conserved_ev":
                    end_sampling_block()
            previous_extended_origin = extended_origin
        if volume is not None and all(metadata["pbc"]):
            values["mass_density_g_cm3"] = total_mass_density_factor / volume
        if geometry and (velocities := structure.get("velocities_angstrom_per_fs")) is not None:
            origin = structure.get("velocity_source") or "unknown"
            velocity_origins[origin] += 1
            if previous_velocity_origin not in (None, origin):
                if drift_key == "velocity_total_ev":
                    finish_block(block)
                    block = _Moments()
                if velocity_observable:
                    end_sampling_block()
            previous_velocity_origin = origin
            kinetic = float(np.dot(kinetic_masses, np.square(velocities).sum(axis=1)))
            values["velocity_kinetic_ev"] = kinetic
            if dof is not None:
                values["velocity_temperature_k"] = 2 * kinetic / (dof * units.kB)
            if values["potential_ev"] is not None:
                values["velocity_total_ev"] = values["potential_ev"] + kinetic
        if tensor is not None and (stress := structure.get("stress_ev_per_angstrom3")) is not None:
            stress_origins[structure.get("stress_source") or "unknown"] += 1
            for stats, value in zip(tensor, stress, strict=True):
                stats.add(-value / units.GPa)
        if interface is not None:
            values.update(
                interface.frame(
                    np.asarray(structure["positions_angstrom"]),
                    cell,
                    step,
                    time,
                    reset=break_before or reset_interface,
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
            end_sampling_block()
        else:
            correlation.add(value)
            if physical_lags is not None:
                physical_lags.add(time, value)
            if uncertainty is not None:
                uncertainty.add(value)
        if first is None:
            first = step
        calculation_modes[modes_by_segment[row["segment"]]] += 1
        last, previous_step, previous_time = step, step, time
        n += 1
        time_observations += int(time is not None)
        reset_interface = False
        force_frames += row["has_forces"]
    if not n:
        if excluded:
            raise ValueError("analysis window contains no frames meeting the SCF evidence policy")
        raise ValueError("analysis window contains no frames")
    finish_block(block)
    mixed_potential, mixed_extended = len(potential_origins) > 1, len(extended_origins) > 1
    mixed_energy_observables = set()
    if mixed_potential:
        mixed_energy_observables.update(("potential_ev", "nve_total_ev", "velocity_total_ev"))
    if mixed_extended:
        mixed_energy_observables.add("extended_conserved_ev")
    mixed_observable = request.observable in mixed_energy_observables
    mixed_velocity = velocity_observable and len(velocity_origins) > 1
    sampling_interval = (
        None if nonuniform or mixed_observable or mixed_velocity else uniform_interval
    )
    sampling = correlation.result(sampling_interval)
    if mixed_observable:
        sampling["reason"] = "mixed_energy_definitions"
    elif mixed_velocity:
        sampling["reason"] = "mixed_velocity_sources"
    if physical_lags is not None:
        sampling["physical_lag_correlation"] = (
            dict(status="unknown", reason=sampling["reason"])
            if mixed_observable or mixed_velocity
            else physical_lags.report()
        )
    if uncertainty is not None:
        sampling["uncertainty"] = uncertainty.report(
            sampling_interval,
            not velocity_observable or len(velocity_origins) == 1,
        )
    temperature = moments["temperature_k"]
    mean_offset = (
        temperature.mean - request.target_temperature_k
        if temperature.n and request.target_temperature_k
        else None
    )
    limit = request.max_abs_drift_ev_per_atom_ps
    temp_limit = request.temperature_tolerance_k
    pressure = moments["reported_thermodynamic_pressure_gpa"]
    density = moments["mass_density_g_cm3"]
    known_non_md = bool({"single_point", "ionic_steps", "mixed"} & calculation_modes.keys())
    if known_non_md:
        drift_applicability = "source_contains_non_md_or_mixed_calculation_modes"
    elif request.ensemble == "NVE" and variable_cell:
        drift_applicability = "fixed_cell_nve_energy_drift_requires_constant_cell"
    elif drift_key is None:
        drift_applicability = "conserved_energy_definition_not_declared"
    else:
        drift_applicability = "conditional_on_declared_dynamics_and_energy_definition"

    def within(stats, target, tolerance):
        if (
            stats.n == n
            and target is not None
            and tolerance is not None
            and not excluded
            and not gaps
            and not nonuniform
            and uniform_interval is not None
            and not known_non_md
        ):
            return abs(stats.mean - target) <= tolerance
        return None

    if variable_cell is None and first == metadata["first_step"] and last == metadata["last_step"]:
        variable_cell = metadata["variable_cell"]
    return dict(
        schema_version=PROFILE,
        units=OBSERVABLE_UNITS,
        scientific_qualification="not_evaluated",
        settings=request.model_dump(mode="json"),
        source_segments=metadata["segments"],
        frames=n,
        excluded_scf_frames=excluded,
        first_step=first,
        last_step=last,
        discontinuities=gaps,
        irregular_or_incomplete_time_grid=nonuniform or time_observations < n,
        variable_cell=variable_cell,
        scf_status_counts=dict(scf),
        force_frames=force_frames,
        velocity_origins=dict(velocity_origins),
        pressure_tensor=dict(
            unit="GPa",
            convention="compression_positive_negative_Cauchy_stress",
            order=["xx", "yy", "zz", "yz", "xz", "xy"],
            source_counts=dict(stress_origins),
            components=[item.report() for item in tensor],
        )
        if tensor is not None
        else None,
        observables={
            key: (
                dict(
                    observations=stats.n,
                    mean=None,
                    sample_sd=None,
                    status="mixed_energy_definitions",
                )
                if key in mixed_energy_observables
                else stats.report()
            )
            for key, stats in moments.items()
        },
        energy_basis_counts=dict(
            potential=dict(potential_origins), extended=dict(extended_origins)
        ),
        ensemble_health=dict(
            dynamics_context=context.model_dump(mode="json") if context is not None else None,
            dynamics_evidence="caller_declared" if context is not None else "not_supplied",
            kinetic_dof_basis=(
                "active_cartesian_minus_declared_constraints_and_com"
                if accounted_dof is not None
                else "caller_declared"
                if dof is not None
                else None
            ),
            window_mean_weighting="equal_per_saved_frame",
            source_calculation_mode_counts=dict(calculation_modes),
            temperature_target_applicable=request.ensemble in {"NVT", "NPT"},
            mean_temperature_offset_k=mean_offset,
            temperature_within_limit=(
                within(temperature, request.target_temperature_k, temp_limit)
                if request.ensemble in {"NVT", "NPT"}
                else None
            ),
            drift_energy=drift_key,
            drift_applicability=drift_applicability,
            worst_block_drift_ev_per_atom_ps=drift,
            fitted_drift_blocks=drift_blocks,
            drift_within_limit=(
                abs(drift) <= limit
                if drift is not None
                and limit is not None
                and drift_blocks == 1
                and gaps == 0
                and not excluded
                and time_observations == n
                and moments[drift_key].n == n
                and drift_key not in mixed_energy_observables
                and drift_applicability == "conditional_on_declared_dynamics_and_energy_definition"
                and (drift_key != "velocity_total_ev" or len(velocity_origins) == 1)
                else None
            ),
            pressure_equilibration="not_evaluated",
            velocity_temperature_mean_within_limit=(
                within(moments["velocity_temperature_k"], request.target_temperature_k, temp_limit)
                if request.ensemble in {"NVT", "NPT"}
                else None
            ),
            pressure_mean_within_limit=within(
                pressure, request.target_pressure_gpa, request.pressure_tolerance_gpa
            ),
            density_mean_within_limit=within(
                density, request.target_density_g_cm3, request.density_tolerance_g_cm3
            ),
            kinetic_degrees_of_freedom=dof,
            frozen_atoms=frozen.tolist(),
            velocity_temperature_basis="cartesian_lab_velocities_with_declared_dof"
            if dof is not None
            else None,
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
