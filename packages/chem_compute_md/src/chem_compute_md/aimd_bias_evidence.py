"""Join explicit bias observations to committed AIMD steps and geometries."""

import csv
import hashlib
import io
import json
import math

import numpy as np
from ase import units

from .aimd_models import BlueMoon, Umbrella
from .aimd_sampling_events import pair_geometry
from .aimd_trajectory import trajectory_metadata, trajectory_snapshot

_HEADER = ["step", "time_fs", "cv"]
_MAX_ROWS = 4096
_ENERGY_FACTORS = {
    "kJ/mol": 1.0,
    "eV": units.mol / units.kJ,
    "hartree": units.Hartree * units.mol / units.kJ,
}


def _read_bias(path, digest, method, window):
    with path.open("rb") as stream:
        contents = stream.read(1024 * 1024 + 1)
    if len(contents) > 1024 * 1024 or hashlib.sha256(contents).hexdigest() != digest:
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


def _observation(connection, metadata, options, step, values):
    time, cv, *terms = values
    frame = connection.execute(
        "SELECT time_fs, scf, segment, native_step, source_frame, structure FROM frames WHERE step=?",
        (step,),
    ).fetchone()
    if frame is None or frame["time_fs"] is None or abs(frame["time_fs"] - time) > 0.001:
        raise ValueError(f"bias evidence step/time is not aligned at step {step}")
    if frame["scf"] != "converged" and (options.converged_only or frame["scf"] != "unknown"):
        raise ValueError(f"bias evidence lacks usable SCF at step {step}")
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
    return terms


def aimd_bias_evidence(store, path, digest, options, *, check_source):
    """Audit supplied bias terms and emit inputs accepted by the existing PMF tool."""
    method = options.method
    factor = _ENERGY_FACTORS[options.energy_unit]
    rows = []
    with trajectory_snapshot(store, check_source=check_source, recheck_sources=True) as connection:
        metadata = trajectory_metadata(connection, extent=False)
        previous_step = None
        for step, values in _read_bias(path, digest, method, options.sql_args()):
            terms = _observation(connection, metadata, options, step, values)
            if (
                previous_step is not None
                and connection.execute(
                    "SELECT 1 FROM frames WHERE step>? AND step<=? AND "
                    "(gap_before OR scf NOT IN ('converged', 'unknown') OR (? AND scf!='converged')) LIMIT 1",
                    (previous_step, step, options.converged_only),
                ).fetchone()
                is not None
            ):
                raise ValueError(
                    f"bias evidence spans missing or rejected frames before step {step}"
                )
            previous_step = step
            time, cv, *_ = values
            if isinstance(method, BlueMoon):
                multiplier, weight, correction = terms
                if weight <= 0 or abs(cv - method.target) > method.target_tolerance:
                    raise ValueError(f"Blue Moon target or metric weight is invalid at step {step}")
                rows.append(
                    (
                        time,
                        cv,
                        weight,
                        factor * (method.multiplier_to_gradient_sign * multiplier + correction),
                    )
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
            else:
                bias, offset = terms
                rows.append((time, cv, (bias - offset) * factor))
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
        evidence_kind="caller_normalized_bias_terms",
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
    )
    if isinstance(method, BlueMoon):
        data = np.asarray(rows)
        weight = data[:, 2] / data[:, 2].max()
        return result | dict(
            weighted_gradient=float(np.average(data[:, 3], weights=weight)),
            gradient_unit=f"kJ/mol/{options.cv_unit}",
            metric_weight_ess=float(weight.sum() ** 2 / (weight @ weight)),
            calculation="sum(weight*(signed_lambda+metric_correction))/sum(weight)",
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
