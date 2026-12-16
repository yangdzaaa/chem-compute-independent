"""Track observed periodic pair crossings within contiguous AIMD blocks."""

import json
import math
from bisect import bisect_left, bisect_right

import numpy as np
from ase.geometry import find_mic

from .aimd_sampling_interface import InterfaceAnalysis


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


def time_in_window(time, event_time, before, after):
    delta = time - event_time
    tolerance = 2 * max(math.ulp(time), math.ulp(event_time), math.ulp(before), math.ulp(after))
    return -before - tolerance <= delta <= after + tolerance


def event_at(events, times, time, block, before, after):
    # Bound search to the configured window, then use the nearest available event.
    lo_edge, hi_edge = time - after, time + before
    padding = 4 * max(math.ulp(time), math.ulp(lo_edge), math.ulp(hi_edge))
    lo = bisect_left(times, lo_edge - padding)
    hi = bisect_right(times, hi_edge + padding)
    return min(
        (
            event
            for event in events[lo:hi]
            if event["block"] == block and time_in_window(time, event["time_fs"], before, after)
        ),
        key=lambda event: (abs(event["time_fs"] - time), event["step"]),
        default=None,
    )


def _contact_geometry(structure, event, pbc):
    a, b, c = event.atoms
    pairs = [(a, b), (a, c)] if event.kind == "coadsorption" else [(b, a), (b, c)]
    distances, images = zip(*(pair_geometry(structure, pair, pbc) for pair in pairs), strict=True)
    if event.kind == "coadsorption":
        return (
            max(distances),
            True,
            dict(pair_atoms=pairs, distances_angstrom=distances, images=images),
        )

    xyz = np.asarray(structure["positions_angstrom"])
    cell = np.asarray(structure["cell_angstrom"])
    donor, acceptor = xyz[[a, c]] - xyz[b] + np.asarray(images) @ cell
    distance = float(np.linalg.norm(donor - acceptor))
    denominator = distances[0] * distances[1]
    angle = (
        float(np.degrees(np.arccos(np.clip(np.dot(donor, acceptor) / denominator, -1, 1))))
        if denominator > 0
        else 0.0
    )
    return (
        distance,
        angle >= event.minimum_dha_angle_deg,
        dict(
            pair_atoms=pairs,
            images=images,
            donor_acceptor_distance_angstrom=distance,
            donor_hydrogen_acceptor_angle_deg=angle,
        ),
    )


def collect_interface_events(rows, event, interface, symbols, pbc, converged_only):
    if event.atoms is not None and max(event.atoms) >= len(symbols):
        raise ValueError("event atom index is outside the trajectory")
    if event.kind == "hydrogen_bond" and symbols[event.atoms[1]] != "H":
        raise ValueError("hydrogen bond center must be hydrogen")
    transfer = event.kind == "proton_transfer"
    tracker = (
        InterfaceAnalysis(
            interface.model_copy(
                update={
                    "event_limit": 10000,
                    "transfer_confirmation_frames": event.persistence_frames,
                }
            ),
            symbols,
            pbc,
        )
        if transfer
        else None
    )
    events = []
    recent = {}
    last_emitted = {}
    block = count = 0
    outside = None
    start = None
    for row in rows:
        time = row["time_fs"]
        unavailable = (
            time is None
            or row["scf"] not in {"unknown", "converged"}
            or (converged_only and row["scf"] != "converged")
        )
        if row["gap_before"] or unavailable:
            if tracker:
                tracker.finish_block()
            recent.clear()
            start = outside = None
            count = 0
            block += 1
        if unavailable:
            continue
        source = dict(
            step=row["step"], time_fs=time, segment=row["segment"], native_step=row["native_step"]
        )
        structure = json.loads(row["structure"])
        candidates = []
        if tracker:
            # Keep the source of each last confirmed donor and pending acceptor alive.
            recent[row["step"]] = source
            tracker.frame(
                np.asarray(structure["positions_angstrom"]),
                structure["cell_angstrom"],
                row["step"],
                time,
            )
            for candidate in tracker.transfers:
                atoms = [
                    candidate[key]
                    for key in ("donor_oxygen_atom", "hydrogen_atom", "acceptor_oxygen_atom")
                ]
                pair_atoms = [(atoms[1], atoms[0]), (atoms[1], atoms[2])]
                candidates.append(
                    (
                        atoms[1],
                        atoms,
                        recent[candidate["last_donor_step"]],
                        recent[candidate["first_acceptor_step"]],
                        dict(
                            pair_atoms=pair_atoms,
                            images=[pair_geometry(structure, pair, pbc)[1] for pair in pair_atoms],
                        ),
                    )
                )
            tracker.transfers.clear()
            kept = {step for record in tracker.protons.values() for step in (record[1], record[3])}
            recent = {step: origin for step, origin in recent.items() if step in kept}
        else:
            distance, geometry_ok, geometry = _contact_geometry(structure, event, pbc)
            if not geometry_ok or distance >= event.leave_angstrom:
                outside, start, count = source, None, 0
            elif outside is not None and distance <= event.enter_angstrom:
                start = start or source
                count += 1
                if count == event.persistence_frames:
                    candidates.append((None, event.atoms, outside, start, geometry))
                    outside = None
            else:
                start, count = None, 0
        for key, atoms, left, entry, geometry in candidates:
            if key in last_emitted and time - last_emitted[key] < event.minimum_event_separation_fs:
                continue
            last_emitted[key] = time
            events.append(
                dict(
                    step=row["step"],
                    time_fs=time,
                    block=block,
                    kind=event.kind,
                    atom_indices=list(atoms),
                    atom_symbols=[symbols[index] for index in atoms],
                    before_source=left,
                    entry_source=entry,
                    confirmation_source=source,
                    **geometry,
                )
            )
            if len(events) > 4096:
                raise ValueError(
                    "interface event window exceeds 4096 confirmations; narrow the window"
                )
    return events
