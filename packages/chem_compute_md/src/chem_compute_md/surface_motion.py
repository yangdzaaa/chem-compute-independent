"""Track the periodic normal coordinate of the instantaneous reference layer."""

import numpy as np


def observe_motion(state, xyz, z, normal, height, time):
    # z is the MIC distance from the already reconstructed reference plane.
    projection = np.einsum("fi,fi->f", xyz, normal)
    fraction = ((projection - z) / height) % 1
    previous = state.get("last_fraction")
    intervals = np.diff(fraction, prepend=fraction[0] if previous is None else previous)
    intervals -= np.rint(intervals)
    displacement = state.get("last_nm", 0.0) + np.cumsum(intervals * height)
    time = np.asarray(time, dtype=float)
    dt = np.diff(time, prepend=state.get("last_time", time[0]))
    left = np.r_[state.get("last_nm", 0.0), displacement[:-1]]
    state.update(
        frames=state.get("frames", 0) + len(time),
        first_time=state.get("first_time", float(time[0])),
        last_time=float(time[-1]),
        first_fraction=state.get("first_fraction", float(fraction[0])),
        last_fraction=float(fraction[-1]),
        last_nm=float(displacement[-1]),
        minimum_nm=min(state.get("minimum_nm", 0.0), float(displacement.min())),
        maximum_nm=max(state.get("maximum_nm", 0.0), float(displacement.max())),
        elapsed_integral=state.get("elapsed_integral", 0.0) + float(dt @ left),
        elapsed_squared=state.get("elapsed_squared", 0.0) + float(dt @ (left**2)),
        near_half_period=state.get("near_half_period", 0)
        + int(np.count_nonzero(abs(intervals) >= 0.45)),
        largest_step_fraction=max(
            state.get("largest_step_fraction", 0.0), float(abs(intervals).max())
        ),
    )


def report_motion(state):
    duration = state["last_time"] - state["first_time"]
    return dict(
        frames=state["frames"],
        time_range_ps=[state["first_time"], state["last_time"]],
        wrapped_fraction_endpoints=[state["first_fraction"], state["last_fraction"]],
        candidate_nonaffine_displacement_nm=state["last_nm"],
        displacement_range_nm=[state["minimum_nm"], state["maximum_nm"]],
        time_mean_displacement_nm=state["elapsed_integral"] / duration if duration else None,
        time_rms_displacement_nm=np.sqrt(state["elapsed_squared"] / duration) if duration else None,
        near_half_period_intervals=state["near_half_period"],
        largest_step_fraction=state["largest_step_fraction"],
        definition="Minimum-image change of plane fractional height times endpoint cell height. "
        "Elapsed moments use left-held observations. Wrapped sampling can hide crossings.",
    )
