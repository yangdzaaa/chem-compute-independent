"""Velocity evidence and block VACF / velocity power density for AIMD."""

import json
import math
from collections import Counter, deque
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from ase import units
from ase.data import atomic_masses, atomic_numbers
from ase.geometry import minkowski_reduce
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import periodogram

from .aimd_models import VibrationOptions
from .aimd_sampling_interface import _distances, _images, _indices
from .aimd_trajectory import trajectory_metadata, trajectory_snapshot


def _interval_displacement(left, right, pbc, bound, affine, check_cell):
    old_cell, new_cell = left[3], right[3]
    changed = not np.array_equal(old_cell, new_cell)
    if changed and not affine and not np.allclose(old_cell, new_cell, atol=1e-8, rtol=0):
        return None, "variable_cell_requires_affine_correction"
    cell = (old_cell + new_cell) * 0.5 if affine and changed else old_cell
    shortest, valid, basis = check_cell(tuple(cell.flat))
    if not valid:
        return None, "singular_or_ill_conditioned_interval_cell"
    if 2 * bound >= shortest:
        return None, "displacement_bound_does_not_guarantee_unique_image"
    if affine and changed:
        if not all(check_cell(tuple(edge.flat))[1] for edge in (old_cell, new_cell)):
            return None, "singular_or_ill_conditioned_interval_cell"
        old_fractional = np.linalg.solve(old_cell.T, left[2].T).T
        new_fractional = np.linalg.solve(new_cell.T, right[2].T).T
        raw = (new_fractional - old_fractional) @ cell
    else:
        raw = right[2] - left[2]
    needs_image = np.linalg.norm(raw, axis=1) > bound
    if np.any(needs_image):
        if not any(pbc):
            return None, "observed_step_exceeds_displacement_bound"
        displacement, lengths = _images(raw[needs_image], basis, pbc)
        if np.any(lengths > bound):
            return None, "observed_step_exceeds_displacement_bound"
        raw[needs_image] = displacement
    return raw, None


def _cell_checks(pbc):
    @lru_cache(maxsize=8)
    def check_cell(components):
        cell = np.reshape(components, (3, 3))
        if np.linalg.det(cell) <= 1e-8 or np.linalg.cond(cell) > 1e6:
            return math.inf, False, None
        if not any(pbc):
            return math.inf, True, cell
        reduced, _ = minkowski_reduce(cell, pbc=pbc)
        return min(np.linalg.norm(reduced[np.asarray(pbc)], axis=1)), True, reduced

    return check_cell


def _spectral_groups(request, indices, symbols, pbc):
    if request.grouping == "all":
        return [], None
    if request.grouping == "interface_layer":
        surface = _indices(request.interface_surface_atoms, symbols)
        if np.intersect1d(indices, surface).size:
            raise ValueError("interface surface atoms must be excluded from active velocity atoms")

        def memberships(frame):
            return np.fromiter(
                (
                    int(min(distances) > request.interface_layer_cutoff_angstrom)
                    for _, distances in _distances(
                        np.asarray(frame["positions_angstrom"]),
                        frame["cell_angstrom"],
                        pbc,
                        indices,
                        surface,
                    )
                ),
                dtype=np.int16,
                count=len(indices),
            )

        return ["interface", "outside", "crossing"], memberships
    if request.grouping == "element":
        labels = sorted({symbols[index] for index in indices})
        membership = np.array([labels.index(symbols[index]) for index in indices])
        return labels, lambda _: membership

    labels = sorted(request.molecule_groups)
    membership = np.full(len(indices), -1)
    active = {atom: index for index, atom in enumerate(indices)}
    for group, label in enumerate(labels):
        atoms = _indices(request.molecule_groups[label], symbols)
        if not label.strip() or len(label) > 80 or not len(atoms):
            raise ValueError("molecule groups require bounded names and nonempty atom sets")
        for atom in atoms:
            if atom not in active:
                continue
            offset = active[atom]
            if membership[offset] != -1:
                raise ValueError("molecule groups overlap on an active atom")
            membership[offset] = group
    if np.any(membership < 0):
        raise ValueError("molecule groups must cover every active velocity atom")
    return labels, lambda _: membership


def _velocities(rows, options, indices, pbc, excluded, memberships):
    stencil = deque(maxlen=3)
    previous_slope = None
    block = 0
    reported = options.velocity_source == "reported"
    previous_origin = None

    check_cell = _cell_checks(pbc)

    for row in rows:
        time = row["time_fs"]
        allowed = row["scf"] == "converged" or (
            row["scf"] == "unknown" and not options.converged_only
        )
        if row["gap_before"] or time is None or not allowed:
            stencil.clear()
            previous_slope = None
            block += 1
        if time is None or not allowed:
            excluded["missing_time" if time is None else "scf_policy"] += 1
            continue
        frame = json.loads(row["structure"])
        row_ref = (row["step"], time, row["segment"], row["native_step"])
        if reported:
            velocity = frame.get("velocities_angstrom_per_fs")
            if velocity is None:
                excluded["missing_reported_velocity"] += 1
                block += 1
                continue
            origin = frame.get("velocity_source") or "unspecified_reported"
            if previous_origin is not None and origin != previous_origin:
                excluded["reported_origin_boundaries"] += 1
                block += 1
            previous_origin = origin
            yield (
                row_ref,
                np.asarray(velocity)[indices],
                block,
                [row_ref],
                origin,
                memberships(frame) if memberships else None,
            )
            continue
        stencil.append(
            (
                row["step"],
                time,
                np.asarray(frame["positions_angstrom"])[indices],
                np.asarray(frame["cell_angstrom"]),
                row_ref,
                memberships(frame) if memberships else None,
            )
        )
        if len(stencil) < 2:
            continue
        left, right = stencil[-2], stencil[-1]
        displacement, reason = _interval_displacement(
            left,
            right,
            pbc,
            options.displacement_bound_angstrom,
            options.coordinate_frame == "remove_cell_affine",
            check_cell,
        )
        if reason:
            excluded[reason] += 1
            stencil.clear()
            stencil.append(right)
            previous_slope = None
            block += 1
            continue
        slope = displacement / (right[1] - left[1])
        if previous_slope is not None:
            before = stencil[0]
            dt_left, dt_right = left[1] - before[1], right[1] - left[1]
            segments = {point[4][2] for point in stencil}
            tolerance = max(max(dt_left, dt_right) * 1e-5, 4 * math.ulp(right[1]))
            if len(segments) > 1 and abs(dt_left - dt_right) > tolerance:
                excluded["restart_cadence_boundary_derivatives"] += 1
                block += 1
                previous_slope = slope
                continue
            velocity = (dt_right * previous_slope + dt_left * slope) / (dt_left + dt_right)
            yield (
                left[4],
                velocity,
                block,
                [point[4] for point in stencil],
                "centered_coordinates",
                left[5],
            )
        previous_slope = slope


class _SpectralUncertainty:
    """Online covariance of the power density and the full-band power."""

    def __init__(self, bins):
        self.mean = np.zeros(bins)
        self.m2 = np.zeros(bins)
        self.cross = np.zeros(bins)
        self.power = self.power_m2 = 0.0

    def add(self, spectrum, width, count):
        power = float(spectrum.sum() * width)
        delta = spectrum - self.mean
        delta_power = power - self.power
        self.mean += delta / count
        self.power += delta_power / count
        self.m2 += delta * (spectrum - self.mean)
        self.cross += delta * (power - self.power)
        self.power_m2 += delta_power * (power - self.power)

    def standard_error(self, count):
        if count < 3 or self.power <= 0:
            return None
        density = self.mean / self.power
        residual_m2 = self.m2 - 2 * density * self.cross + density**2 * self.power_m2
        return np.sqrt(np.maximum(residual_m2, 0) / (count * (count - 1))) / self.power


class _SpectralBlocks:
    def __init__(self, options, atom_count, labels, group_page=None):
        self.options = options
        self.dt = options.sampling_interval_fs
        n = options.block_frames
        if self.dt is not None and n * atom_count > 1_000_000:
            raise ValueError("spectral block exceeds one million atom samples")
        self.pending = []
        self.pending_groups = []
        self.labels = labels
        self.group_page = group_page
        self.group_indices = range(len(labels))
        if group_page is not None:
            offset, limit = group_page
            self.group_indices = self.group_indices[offset : offset + limit]
        self.group_psd = np.zeros((len(self.group_indices), n // 2 + 1))
        self.group_counts = np.zeros(len(self.group_indices), dtype=np.int64)
        self.previous_time = self.previous_block = None
        self.spectra = self.correlation = self.frequencies = None
        self.blocks = self.discarded = self.breaks = 0
        self.block_sources = []
        self.first_ref = None
        self.uncertainty = (
            _SpectralUncertainty(n // 2 + 1) if options.spectral_uncertainty else None
        )

    def add(self, time, block, velocity, groups, ref=None, origin=None):
        if self.dt is None:
            return
        if 8 * math.ulp(time) > self.dt:
            raise ValueError(
                "absolute time resolution is insufficient for the spectral interval; rebase times"
            )
        tolerance = max(1e-5 * self.dt, 4 * math.ulp(time))
        if self.previous_time is not None and (
            block != self.previous_block or abs(time - self.previous_time - self.dt) > tolerance
        ):
            self.discarded += len(self.pending)
            self.pending.clear()
            self.pending_groups.clear()
            self.breaks += 1
        self.previous_time, self.previous_block = time, block
        if not self.pending:
            self.first_ref = ref
        self.pending.append(velocity)
        if groups is not None:
            self.pending_groups.append(groups)
        if len(self.pending) != self.options.block_frames:
            return
        array = np.asarray(self.pending)
        self.pending.clear()
        if self.options.remove_mean:
            array -= array.mean(axis=0)
        n = len(array)
        freq, psd = periodogram(
            array, fs=1000 / self.dt, window=self.options.window, detrend=False, axis=0
        )
        fft_size = next_fast_len(2 * n - 1, real=True)
        power = np.abs(rfft(array, n=fft_size, axis=0)) ** 2
        vacf = irfft(power.sum(axis=(1, 2)), n=fft_size)[:n] / np.arange(n, 0, -1)
        spectrum = psd.sum(axis=(1, 2))
        if self.uncertainty is not None:
            self.uncertainty.add(spectrum, float(freq[1]), self.blocks + 1)
        if self.labels:
            assignments = self.pending_groups[0]
            if self.options.grouping == "interface_layer":
                moved = np.any(np.asarray(self.pending_groups) != assignments, axis=0)
                assignments = np.where(moved, 2, assignments)
            self.pending_groups.clear()
            per_atom = psd.sum(axis=2)
            for local, group in enumerate(self.group_indices):
                matches = assignments == group
                count = np.count_nonzero(matches)
                if count:
                    self.group_psd[local] += per_atom[:, matches].sum(axis=1)
                    self.group_counts[local] += count
        if self.blocks:
            self.spectra += spectrum
            self.correlation += vacf
        else:
            self.frequencies, self.spectra, self.correlation = freq, spectrum, vacf
        offset = self.options.spectral_block_offset
        if offset <= self.blocks < offset + self.options.spectral_block_limit:
            first_step, first_time, first_segment, _ = self.first_ref
            last_step, last_time, last_segment, _ = ref
            self.block_sources.append(
                dict(
                    index=self.blocks,
                    first_step=first_step,
                    last_step=last_step,
                    first_time_fs=first_time,
                    last_time_fs=last_time,
                    first_segment=first_segment,
                    last_segment=last_segment,
                    velocity_origin=origin,
                )
            )
        self.blocks += 1

    def result(
        self, bin_page: tuple[int, int] | None = None, *, group_page: tuple[int, int] | None = None
    ) -> JsonDict:
        result: JsonDict = dict(
            status="sampling_interval_required"
            if self.dt is None
            else "insufficient_uniform_blocks",
            complete_blocks=self.blocks,
            discarded_velocity_samples=self.discarded + len(self.pending),
            continuity_or_cadence_breaks=self.breaks,
            block_page=dict(
                count=self.blocks,
                offset=self.options.spectral_block_offset,
                items=self.block_sources,
                next_offset=self.options.spectral_block_offset + self.options.spectral_block_limit
                if self.options.spectral_block_limit
                and self.options.spectral_block_offset + self.options.spectral_block_limit
                < self.blocks
                else None,
            ),
        )
        if self.uncertainty is not None:
            result["uncertainty"] = dict(
                status="insufficient_complete_blocks" if self.blocks < 3 else "zero_power",
                method="delta_method_for_ratio_of_mean_block_power_to_mean_total_power",
                complete_blocks=self.blocks,
                density_standard_error_per_thz=None,
            )
        if not self.blocks:
            return result
        if (
            self.frequencies is None
            or self.spectra is None
            or self.correlation is None
            or self.dt is None
        ):
            raise ValueError("incomplete velocity spectrum accumulator")
        df = float(self.frequencies[1])
        integral = float(self.spectra.sum() * df)
        maximum = self.options.analysis_max_frequency_thz
        end = np.searchsorted(self.frequencies, maximum, side="right") if maximum else None

        def page(items: Any, bounds: tuple[int, int] | None, convert: Callable[[Any], Any]) -> Any:
            if bounds is None:
                return convert(items)
            offset, limit = bounds
            return dict(
                items=convert(items[offset : offset + limit]),
                count=len(items),
                offset=offset,
                next_offset=offset + limit if offset + limit < len(items) else None,
            )

        def bins(values: NDArray[np.float64], scale: float = 1) -> Any:
            return page(values, bin_page, lambda array: (array / scale).tolist())

        if self.uncertainty is not None:
            error = self.uncertainty.standard_error(self.blocks)
            if error is not None:
                result["uncertainty"].update(
                    status="conditional_on_independent_stationary_block_spectra",
                    density_standard_error_per_thz=bins(error[:end]),
                )

        def group_result(index: int) -> JsonDict:
            local = self.group_indices.index(index)
            power = self.group_psd[local]
            return dict(
                label=self.labels[index],
                atom_blocks=int(self.group_counts[local]),
                fraction_of_total_power=float(power.sum() * df / integral)
                if integral > 0
                else None,
                density_per_thz=bins(power[:end], integral) if integral > 0 else None,
            )

        def group_results(indices: range) -> list[JsonDict]:
            return [group_result(index) for index in indices]

        return result | dict(
            status="ok" if integral > 0 else "zero_power",
            sampled_interval_fs=self.dt,
            nyquist_thz=500 / self.dt,
            frequency_bin_width_thz=df,
            unnormalized_power_integral=integral / self.blocks,
            power_integral_unit="amu*(angstrom/fs)^2"
            if self.options.mass_weighted
            else "(angstrom/fs)^2",
            vibrational_density_unit="1/THz",
            analysis_max_frequency_thz=maximum,
            aliasing_status="not_evaluated_from_sampled_velocities",
            fraction_of_power_in_frequency_window=float(self.spectra[:end].sum() * df / integral)
            if integral > 0
            else None,
            frequencies_thz=page(self.frequencies[:end], bin_page, np.ndarray.tolist),
            density_per_thz=bins(self.spectra[:end], integral) if integral > 0 else None,
            lags_fs=page(
                np.arange(self.options.block_frames) * self.dt, bin_page, np.ndarray.tolist
            ),
            normalized_vacf=bins(self.correlation, self.correlation[0])
            if self.correlation[0] > 0
            else None,
            groups=page(range(len(self.labels)), group_page or self.group_page, group_results)
            if self.labels
            else [],
        )


def analyze_aimd_vibrations(
    store_path: str | Path,
    options: dict,
    *,
    check_source=None,
    bin_page=None,
    group_page=None,
    capture_spectrum=False,
):
    """Read independent reported or derived velocity evidence from one source snapshot."""
    request = VibrationOptions.model_validate(options)
    with trajectory_snapshot(store_path, check_source=check_source) as connection:
        meta = trajectory_metadata(connection, extent=False)
        symbols = meta["symbols"]
        if not symbols:
            raise ValueError("trajectory has no committed frames")
        atoms = _indices(
            request.atoms if request.atoms is not None else range(len(symbols)), symbols
        )
        frozen = _indices(request.frozen_atoms, symbols)
        indices = atoms[~np.isin(atoms, frozen)]
        if not len(indices) or len(indices) > 2048:
            raise ValueError("request between 1 and 2048 active velocity atoms")
        if request.sample_limit * len(indices) > 2048:
            raise ValueError("velocity preview exceeds 2048 atom samples")
        selected = set(indices.tolist())
        for index, mass in request.mass_overrides_amu.items():
            if index not in selected or mass <= 0:
                raise ValueError("mass override requires an active atom and positive mass")
        masses = np.array(
            [
                request.mass_overrides_amu.get(i, atomic_masses[atomic_numbers[symbols[i]]])
                for i in indices
            ]
        )
        dof = request.kinetic_degrees_of_freedom
        if dof is not None and dof > 3 * len(indices):
            raise ValueError("kinetic degrees of freedom exceed 3N active")
        weights = np.sqrt(masses[:, None]) if request.mass_weighted else 1
        labels, memberships = _spectral_groups(request, indices, symbols, meta["pbc"])
        rows = connection.execute(
            "SELECT step, time_fs, segment, native_step, structure, scf, gap_before FROM frames "
            "WHERE step BETWEEN ? AND ? ORDER BY step",
            request.sql_args(),
        )
        excluded, samples, segments_seen, origins = Counter(), [], set(), Counter()
        # Reports keep all group spectra. Ordinary page reads allocate only requested groups.
        blocks = _SpectralBlocks(
            request, len(indices), labels, None if capture_spectrum else group_page
        )
        count, energy_sum = 0, 0.0
        for ref, velocity, block, refs, source, groups in _velocities(
            rows, request, indices, meta["pbc"], excluded, memberships
        ):
            step, time, _, _ = ref
            count += 1
            origins[source or "unspecified_reported"] += 1
            segments_seen.update(ref[2] for ref in refs)
            kinetic = float(np.dot(masses, np.square(velocity).sum(axis=1)) / (2 * units.fs**2))
            energy_sum += kinetic
            blocks.add(time, block, velocity * weights, groups, ref, source)
            if request.sample_offset < count <= request.sample_offset + request.sample_limit:
                samples.append(
                    dict(
                        step=step,
                        time_fs=time,
                        velocities_angstrom_per_fs=velocity.tolist(),
                        velocity_source=source,
                        spectral_groups=[labels[group] for group in groups]
                        if groups is not None
                        else None,
                        source_frames=[
                            dict(step=s, time_fs=t, segment=g, native_step=n) for s, t, g, n in refs
                        ],
                    )
                )
        return dict(
            schema_version="chem.compute.md.aimd-vibrations.v3",
            scientific_qualification="not_evaluated",
            velocity_source=request.velocity_source,
            coordinate_frame=request.coordinate_frame,
            atom_indices=indices.tolist(),
            masses_amu=masses.tolist(),
            velocity_sample_count=count,
            kinetic_degrees_of_freedom=dof,
            mean_kinetic_energy_ev=energy_sum / count if count else None,
            kinetic_temperature_k=2 * energy_sum / (count * dof * units.kB)
            if count and dof
            else None,
            window=request.window,
            grouping=request.grouping,
            mean_removed=request.remove_mean,
            mass_weighted=request.mass_weighted,
            scipy_version=scipy.__version__,
            excluded=dict(excluded),
            velocity_sample_origins=dict(origins),
            sample_page=dict(
                offset=request.sample_offset,
                count=count,
                limit=request.sample_limit,
                next_offset=request.sample_offset + request.sample_limit
                if request.sample_limit and request.sample_offset + request.sample_limit < count
                else None,
            ),
            samples=samples,
            source_segments=[meta["segments"][index] for index in sorted(segments_seen)],
            spectrum=blocks.result(bin_page, group_page=group_page),
            **({"complete_spectrum": blocks.result()} if capture_spectrum else {}),
        )
