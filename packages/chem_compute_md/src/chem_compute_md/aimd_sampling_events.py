"""Track observed periodic pair crossings within contiguous AIMD blocks."""

import json
from bisect import bisect_left

import numpy as np
from ase.geometry import find_mic


def pair_geometry(structure, atoms, pbc):
    first, second = atoms
    positions = np.asarray(structure["positions_angstrom"])
    cell = np.asarray(structure["cell_angstrom"])
    raw = positions[second] - positions[first]
    vector, distance = find_mic(raw, cell, pbc)
    shift = np.rint(np.linalg.solve(cell.T, vector - raw)).astype(int)
    return float(distance), shift.tolist()


def collect_pair_events(rows, event, symbols, pbc, converged_only):
    if max(event.atoms) >= len(symbols):
        raise ValueError("event atom index is outside the trajectory")
    inside = None
    previous_step = previous_time = None
    events = []
    block = 0
    for row in rows:
        time = row["time_fs"]
        unavailable = (
            time is None
            or row["scf"] not in {"unknown", "converged"}
            or (converged_only and row["scf"] != "converged")
        )
        if row["gap_before"] or unavailable:
            inside = None
            previous_step = previous_time = None
            block += 1
        if unavailable:
            continue
        distance, image = pair_geometry(json.loads(row["structure"]), event.atoms, pbc)
        state = (
            True
            if distance <= event.enter_angstrom
            else False
            if distance >= event.leave_angstrom
            else inside
        )
        if inside is not None and state != inside:
            direction = "enter" if state else "leave"
            if event.direction in {direction, "both"}:
                events.append(
                    dict(
                        step=row["step"],
                        time_fs=time,
                        previous_step=previous_step,
                        previous_time_fs=previous_time,
                        direction=direction,
                        block=block,
                        atom_indices=list(event.atoms),
                        atom_symbols=[symbols[i] for i in event.atoms],
                        distance_angstrom=distance,
                        second_atom_image_shift=image,
                    )
                )
                if len(events) > 4096:
                    raise ValueError("pair event window exceeds 4096 crossings; narrow the window")
        inside, previous_step, previous_time = state, row["step"], time
    return events


def event_at(events, times, time, block, before, after):
    # Bound search to the configured window, then use the nearest available event.
    lo = bisect_left(times, time - after)
    hi = bisect_left(times, time + before + 1e-10)
    return min(
        (event for event in events[lo:hi] if event["block"] == block),
        key=lambda event: (abs(event["time_fs"] - time), event["step"]),
        default=None,
    )
