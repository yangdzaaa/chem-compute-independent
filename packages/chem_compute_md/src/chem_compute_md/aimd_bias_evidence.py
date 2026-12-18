"""Join explicit bias observations to committed AIMD steps and geometries."""

import csv
import hashlib
import io
import json
import math
from contextlib import ExitStack
from itertools import pairwise

import numpy as np
from ase import units
from scipy.integrate import cumulative_trapezoid

from .aimd_models import BlueMoon, Umbrella
from .aimd_sampling_events import pair_geometry
from .aimd_trajectory import _fingerprint, trajectory_metadata, trajectory_snapshot
from .trajectory_sources import _colvar_segment

_HEADER = ["step", "time_fs", "cv"]
_MAX_ROWS = 4096
_MAX_BYTES = 1024 * 1024
_ENERGY_FACTORS = {
    "kJ/mol": 1.0,
    "eV": units.mol / units.kJ,
    "hartree": units.Hartree * units.mol / units.kJ,
}


def _read_bias(path, digest, method, window):
    with path.open("rb") as stream:
        contents = stream.read(_MAX_BYTES + 1)
    if len(contents) > _MAX_BYTES or hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError("bias evidence hash or byte budget mismatch")
    columns = {
        "blue_moon": ["lambda", "metric_weight", "metric_correction"],
        "umbrella": ["bias"],
        "well_tempered_metadynamics": ["bias", "offset_ct"],
    }[method.kind]
    reader = csv.reader(io.StringIO(contents.decode("utf-8")))
    if next(reader, None) != _HEADER + columns:
        raise ValueError("bias CSV columns do not match the declared method")
    previous_step, previous_time = -math.inf, -math.inf
    for row_number, row in enumerate(reader, 1):
        if row_number > _MAX_ROWS or len(row) != 3 + len(columns):
            raise ValueError("bias evidence has a malformed row or exceeds 4096 rows")
        step, values = int(row[0]), tuple(map(float, row[1:]))
        if any(not math.isfinite(value) for value in values):
            raise ValueError("bias evidence contains nonfinite values")
        if step <= previous_step or values[0] <= previous_time:
            raise ValueError("bias steps and physical times must increase strictly")
        previous_step, previous_time = step, values[0]
        if window[0] <= step <= window[1]:
            yield step, values


def _read_colvar(path, digest, colvar, window):
    stamp = _fingerprint(path)
    if stamp[2] > _MAX_BYTES:
        raise ValueError("bias evidence hash or byte budget mismatch")
    columns = ["time", colvar.cv_field, colvar.rbias_field]
    rows, observed_hash = _colvar_segment({"time_unit": colvar.time_unit}, path, columns)
    if observed_hash != digest or _fingerprint(path) != stamp:
        raise ValueError("COLVAR hash mismatch or source changed during read")
    if len(rows) > _MAX_ROWS:
        raise ValueError("bias evidence exceeds 4096 rows")
    for ordinal, (time_ps, cv, rbias) in enumerate(rows):
        step = colvar.first_step + ordinal * colvar.step_interval
        time_fs = float(time_ps) * 1000 + colvar.time_offset_fs
        if step > 2**63 - 1 or not math.isfinite(time_fs):
            raise ValueError("COLVAR time or derived step exceeds the supported range")
        if window[0] <= step <= window[1]:
            yield step, (time_fs, float(cv), float(rbias))


def _observation(connection, metadata, options, step, values):
    time, cv, *terms = values
    geometry = ", structure" if options.distance_atoms is not None else ""
    frame = connection.execute(
        f"SELECT time_fs, scf, segment, gap_before{geometry} FROM frames WHERE step=?",
        (step,),
    ).fetchone()
    if frame is None or frame["time_fs"] is None or abs(frame["time_fs"] - time) > 0.001:
        raise ValueError(f"bias evidence step/time is not aligned at step {step}")
    if frame["scf"] != "converged" and (options.converged_only or frame["scf"] != "unknown"):
        raise ValueError(f"bias evidence lacks usable SCF at step {step}")
    if frame["gap_before"]:
        raise ValueError(f"bias evidence starts at a trajectory discontinuity at step {step}")
    if options.distance_atoms is not None:
        first, second = options.distance_atoms
        if (
            first == second
            or min(first, second) < 0
            or max(first, second) >= len(metadata["symbols"])
        ):
            raise ValueError("bias distance atom indices must be distinct and present")
        if options.cv_unit not in {"angstrom", "nm"}:
            raise ValueError("geometry distance checking requires angstrom or nm")
        distance, _ = pair_geometry(
            json.loads(frame["structure"]), (first, second), metadata["pbc"]
        )
        if options.cv_unit == "nm":
            distance *= 0.1
        if abs(distance - cv) > options.distance_tolerance:
            raise ValueError(f"bias distance disagrees with geometry at step {step}")
    return terms, frame["segment"]


def aimd_bias_evidence(store, path, digest, options, *, check_source, colvar=None):
    """Audit supplied bias terms and emit inputs accepted by the existing PMF tool."""
    with trajectory_snapshot(store, check_source=check_source, recheck_sources=True) as connection:
        return _bias_statistics(
            connection, trajectory_metadata(connection, extent=False), path, digest, options, colvar=colvar
        )


def _bias_statistics(connection, metadata, path, digest, options, *, colvar=None):
    method = options.method
    factor = _ENERGY_FACTORS[options.energy_unit]
    rows = []
    observed_segments = set()
    previous_step = None
    window = options.sql_args()
    observations = (
        _read_colvar(path, digest, colvar, window)
        if colvar is not None else _read_bias(path, digest, method, window)
    )
    for step, values in observations:
        terms, segment = _observation(connection, metadata, options, step, values)
        observed_segments.add(segment)
        if (
            previous_step is not None
            and connection.execute(
                "SELECT 1 FROM frames WHERE step>? AND step<=? AND "
                "(gap_before OR scf NOT IN ('converged', 'unknown') OR (? AND scf!='converged')) LIMIT 1",
                (previous_step, step, options.converged_only),
            ).fetchone()
            is not None
        ):
            raise ValueError(f"bias evidence spans missing or rejected frames before step {step}")
        previous_step = step
        time, cv, *_ = values
        if isinstance(method, BlueMoon):
            multiplier, weight, correction = terms
            if weight <= 0 or abs(cv - method.target) > method.target_tolerance:
                raise ValueError(f"Blue Moon target or metric weight is invalid at step {step}")
            rows.append(
                (time, cv, weight, factor * (method.multiplier_to_gradient_sign * multiplier + correction))
            )
        elif isinstance(method, Umbrella):
            delta = cv - method.center
            if method.period is not None:
                delta = math.remainder(delta, method.period)
            expected = 0.5 * method.k_kj_mol_per_cv2 * delta**2
            if abs(expected - terms[0] * factor) > method.bias_tolerance_kj_mol:
                raise ValueError(
                    f"umbrella bias disagrees with the declared harmonic window at step {step}"
                )
            rows.append((time, cv))
        elif colvar is None:
            bias, offset = terms
            rows.append((time, cv, (bias - offset) * factor))
        else:
            rows.append((time, cv, terms[0] * factor))
    if len(rows) < 2:
        raise ValueError("bias evidence requires at least two aligned observations")
    if not np.isfinite(rows).all():
        raise ValueError("converted bias evidence is nonfinite")
    times = np.asarray([row[0] for row in rows])
    intervals = np.diff(times)
    if not np.allclose(intervals, intervals[0], rtol=1e-5, atol=1e-10):
        raise ValueError(
            "bias evidence requires uniform observation cadence for equal-frame weighting"
        )
    result = dict(
        evidence_kind="plumed_colvar_rbias" if colvar is not None else "caller_normalized_bias_terms",
        evidence_layer=(
            "constraint_mean_force"
            if isinstance(method, BlueMoon)
            else "harmonic_bias_window"
            if isinstance(method, Umbrella)
            else "well_tempered_bias"
        ),
        path=str(path),
        sha256=digest,
        observations=len(rows),
        cv_unit=options.cv_unit,
        method_ref=options.method_ref,
        method=method.model_dump(mode="json"),
        source_energy_unit=options.energy_unit,
        geometry_validation="minimum_image_distance" if options.distance_atoms else "not_requested",
        scf_policy="converged_only" if options.converged_only else "exclude_failed",
        temperature_k=options.temperature_k,
        applicability="alignment_checked_stationarity_and_sampling_not_evaluated",
        observed_time_fs=[rows[0][0], rows[-1][0]],
        interval_fs=float(intervals[0]),
        source_segments=metadata["segments"],
        observed_segment_indices=sorted(observed_segments),
        atom_order_sha256=_digest([metadata["symbols"], metadata["pbc"]]),
    )
    if colvar is not None:
        result["colvar"] = colvar.model_dump(mode="json")
    if isinstance(method, BlueMoon):
        data = np.asarray(rows)
        weight = data[:, 2] / data[:, 2].max()
        weighted_gradient = float(np.average(data[:, 3], weights=weight))
        block_count = min(4, len(data))
        block_means = []
        if block_count >= 2:
            for block in np.array_split(data, block_count):
                block_weight = block[:, 2] / data[:, 2].max()
                block_means.append(float(np.average(block[:, 3], weights=block_weight)))
        block_error = (
            float(np.std(block_means, ddof=1) / np.sqrt(len(block_means)))
            if len(block_means) >= 2
            else None
        )
        return result | dict(
            weighted_gradient=weighted_gradient,
            gradient_unit=f"kJ/mol/{options.cv_unit}",
            metric_weight_ess=float(weight.sum() ** 2 / (weight @ weight)),
            calculation="sum(weight*(signed_lambda+metric_correction))/sum(weight)",
            gradient_uncertainty=dict(
                method="contiguous_block_standard_error",
                block_count=len(block_means),
                standard_error=block_error,
                status="correlation_not_estimated" if block_error is not None else "insufficient_blocks",
            ),
        )
    if isinstance(method, Umbrella):
        return result | dict(
            wham_window=dict(
                samples=[row[1] for row in rows],
                center=method.center,
                k=method.k_kj_mol_per_cv2,
                temperature_k=options.temperature_k,
                cv_unit=options.cv_unit,
            )
        )
    return result | dict(
        metadynamics=dict(
            samples=[row[1] for row in rows],
            rbias_kj_mol=[row[2] for row in rows],
        )
    )


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _window_identity(options):
    return (
        options.cv_unit,
        options.temperature_k,
        options.method_ref,
        options.distance_atoms,
        options.method.multiplier_to_gradient_sign,
        options.converged_only,
    )


def integrate_blue_moon(windows, *, check_source):
    """Integrate metric-corrected gradients in one declared coordinate."""
    if len(windows) < 2 or any(not isinstance(item[3].method, BlueMoon) for item in windows):
        raise ValueError("integration requires at least two Blue Moon windows")
    targets = [item[3].method.target for item in windows]
    if any(first >= second for first, second in pairwise(targets)):
        raise ValueError("Blue Moon targets must be supplied in strictly increasing order")
    if len({item[2] for item in windows}) != len(windows):
        raise ValueError("Blue Moon windows require distinct observation receipts")
    sampling = _window_identity(windows[0][3])
    if any(_window_identity(item[3]) != sampling for item in windows[1:]):
        raise ValueError(
            "Blue Moon windows require a common coordinate, temperature, method, multiplier sign and SCF policy"
        )
    profile = []
    atom_order = None
    snapshots = {}
    with ExitStack() as stack:
        for store, path, digest, options in windows:
            if store not in snapshots:
                connection = stack.enter_context(
                    trajectory_snapshot(store, check_source=check_source, recheck_sources=True)
                )
                snapshots[store] = connection, trajectory_metadata(connection, extent=False)
            connection, metadata = snapshots[store]
            result = _bias_statistics(connection, metadata, path, digest, options)
            if atom_order is not None and atom_order != result["atom_order_sha256"]:
                raise ValueError("Blue Moon windows disagree on atom order or periodicity")
            atom_order = result["atom_order_sha256"]
            observed = set(result["observed_segment_indices"])
            sources = [
                (segment["index"], segment["source"], segment["artifacts"])
                for segment in result["source_segments"]
                if segment["index"] in observed
            ]
            profile.append(dict(
                target=options.method.target,
                gradient=result["weighted_gradient"],
                gradient_uncertainty=result["gradient_uncertainty"],
                metric_weight_ess=result["metric_weight_ess"],
                observations=result["observations"],
                observed_time_fs=result["observed_time_fs"],
                observation_sha256=digest,
                evidence_sha256=_digest([digest, options.model_dump(mode="json"), sources]),
                source_segment_count=len(sources),
            ))
    gradients = np.asarray([window["gradient"] for window in profile], dtype=float)
    relative = cumulative_trapezoid(gradients, targets, initial=0)
    if not np.isfinite(relative).all():
        raise ValueError("integrated Blue Moon profile is nonfinite")
    gradient_errors = [
        window["gradient_uncertainty"]["standard_error"] for window in profile
    ]
    if all(error is not None and np.isfinite(error) for error in gradient_errors):
        # Treat independent window block estimates as the available uncertainty
        # evidence.  Trapezoid intervals then contribute in quadrature, while
        # retaining the measured window SEM instead of inventing a correlation
        # model between separate constrained simulations.
        errors = np.asarray(gradient_errors, dtype=float)
        increment_errors = np.abs(np.diff(targets)) * np.sqrt(
            errors[:-1] ** 2 + errors[1:] ** 2
        ) / 2
        relative_error = np.concatenate(
            ([0.0], np.sqrt(np.cumsum(increment_errors**2)))
        )
        uncertainty_status = (
            "window_gradient_block_error_propagated_independent_intervals"
        )
    else:
        relative_error = np.full(len(profile), np.nan)
        uncertainty_status = (
            "window_gradient_block_error_only_sampling_and_quadrature_not_estimated"
        )
    return dict(
        schema_version="chem.compute.md.blue-moon-profile.v1",
        cv_unit=sampling[0],
        gradient_unit=f"kJ/mol/{sampling[0]}",
        gradient_definition="constraint_multiplier_with_metric_correction",
        ordinary_mean_force_comparison="not_provided",
        temperature_k=sampling[1],
        method_ref=sampling[2],
        coordinate_atom_indices=sampling[3],
        multiplier_to_gradient_sign=sampling[4],
        scf_policy="converged_only" if sampling[5] else "exclude_failed",
        atom_order_sha256=atom_order,
        quadrature="piecewise_linear_trapezoid",
        uncertainty_status=uncertainty_status,
        windows=[
            window
            | dict(
                relative_free_energy_kj_mol=float(value),
                relative_free_energy_uncertainty_kj_mol=(
                    float(error) if np.isfinite(error) else None
                ),
            )
            for window, value, error in zip(profile, relative, relative_error, strict=True)
        ],
    )
