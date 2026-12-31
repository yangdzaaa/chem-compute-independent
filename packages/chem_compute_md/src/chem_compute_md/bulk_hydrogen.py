"""Feed bounded native trajectories into the same hydrogen observations as XDR."""

from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict

from .hbond_dynamics import validate_bonds
from .joint_blocks import sampled_geometry_digest
from .stream_residence import observe_hydrogen, read_event_page, report_hydrogen
from .time_statistics import tick_indices


def bounded_hydrogen(
    *,
    times_ps: Any,
    xyz_nm: Any,
    boxes_nm: Any,
    stride: int,
    _step_lags_ps: Any,
    hbonds: JsonDict,
    residence_events: JsonDict | None = None,
    residence_event_page: JsonDict | None = None,
    residence_horizon_ps: float | None = None,
) -> JsonDict:
    from .interface import _vectors

    times = np.asarray(times_ps, dtype=np.float64)
    if stride != 1 or len(times) < 2:
        raise ValueError("native hydrogen requires stride=1 and two or more retained frames")
    tick = float(_step_lags_ps[1])
    tick_indices(times, float(times[0]), tick, tick)
    x = np.asarray(xyz_nm, dtype=np.float64)
    cell = np.asarray(boxes_nm, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(cell).all() or np.any(np.linalg.det(cell) <= 0):
        raise ValueError("native hydrogen requires finite periodic frames")
    validate_bonds(hbonds)
    triples = hbonds["triples"]
    if len(times) * len(triples) * max(1, hbonds.get("dynamics_max_lag_frames", 0)) > 100_000_000:
        raise ValueError("native hydrogen exceeds 100 million origin comparisons")
    if residence_horizon_ps is not None and not 0 < residence_horizon_ps < np.inf:
        raise ValueError("need positive residence horizon in ps")

    def indices(values: list[int]) -> list[int]:
        if (
            len(values) != 3
            or len(set(values)) != 3
            or any(type(i) is not int or not 0 <= i < x.shape[1] for i in values)
        ):
            raise ValueError("invalid D-H-A atom indices")
        return values

    options = dict(hbonds=hbonds, sampling_tick_ps=tick, residence_events=residence_events)
    if residence_events is not None and (
        set(residence_events) != {"kind", "index"}
        or residence_events["kind"] != "hydrogen"
        or not 0 <= residence_events["index"] < len(triples)
    ):
        raise ValueError("select one observed hydrogen triple")
    if residence_event_page is not None and (
        residence_events is None
        or residence_event_page["offset"] < 0
        or not 1 <= residence_event_page["limit"] <= 128
    ):
        raise ValueError("invalid hydrogen residence_event_page or missing residence_events")
    state: JsonDict = {}
    # The reader is bounded, but intermediate masks and contact graphs need not span the run.
    chunk = min(4096, max(1, 2_000_000 // len(triples)))
    for i in range(0, len(times), chunk):
        sl = slice(i, i + chunk)
        observe_hydrogen(state, options, x[sl], cell[sl], times[sl], _vectors, indices)
    result: JsonDict = dict(
        detail="hydrogen",
        frames=len(times),
        sampling_tick_ps=tick,
        observed_duration_ps=float(times[-1] - times[0]),
        observed_time_range_ps=[float(times[0]), float(times[-1])],
        sampled_geometry_sha256=sampled_geometry_digest("", x, cell),
        limitations="Supplied D-H-A triples on the declared saved-frame grid. Transitions between frames unresolved. Bounded full read (5 million atom positions before discard); no streaming resume or independence qualification.",
        scientific_qualification_passed=False,
    )
    report_hydrogen(state, options, result, residence_horizon_ps)
    if residence_event_page is not None and residence_events is not None:
        key = ",".join(map(str, triples[residence_events["index"]]))
        result["residence_event_page"] = read_event_page(
            state["hydrogen"][key], residence_events, **residence_event_page
        )
    return result
