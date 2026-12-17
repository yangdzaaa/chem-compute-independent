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


def _event_source(row):
    return {key: row[key] for key in ("step", "time_fs", "segment", "native_step", "source_frame")}


def collect_pair_events(rows, event, symbols, pbc, converged_only):
    if max(event.atoms) >= len(symbols):
        raise ValueError("event atom index is outside the trajectory")
    inside = None
    previous_step = previous_time = None
    last_row = None
    entry = None
    pending_count = 0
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
            last_row = None
            entry = None
            pending_count = 0
            block += 1
        if unavailable:
            continue
        distance, image = pair_geometry(json.loads(row["structure"]), event.atoms, pbc)
        state = (
            True
            if distance <= event.enter_angstrom
            else False
            if distance >= event.leave_angstrom
            else None
        )
        if inside is None:
            inside = state
        elif state is None or state == inside:
            entry = None
            pending_count = 0
        else:
            source = _event_source(row)
            if entry is None:
                entry = source
                before_step, before_time = previous_step, previous_time
            pending_count += 1
            previous_step, previous_time = row["step"], time
            if (
                pending_count < event.persistence_frames
                or time - entry["time_fs"] < event.persistence_fs
            ):
                continue
            inside = state
            direction = "enter" if state else "leave"
            if event.direction in {direction, "both"}:
                events.append(
                    dict(
                        step=row["step"],
                        time_fs=time,
                        previous_step=before_step,
                        previous_time_fs=before_time,
                        direction=direction,
                        block=block,
                        atom_indices=list(event.atoms),
                        atom_symbols=[symbols[i] for i in event.atoms],
                        before_source=_event_source(last_row),
                        entry_source=entry,
                        confirmation_source=source,
                        persistence_frames=pending_count,
                        persistence_fs=time - entry["time_fs"],
                        distance_angstrom=distance,
                        second_atom_image_shift=image,
                    )
                )
                if len(events) > 4096:
                    raise ValueError("pair event window exceeds 4096 crossings; narrow the window")
            entry = None
            pending_count = 0
        previous_step, previous_time = row["step"], time
        last_row = row
    return events


def time_in_window(time, event_time, before, after):
    delta = time - event_time
    tolerance = 2 * max(math.ulp(time), math.ulp(event_time), math.ulp(before), math.ulp(after))
    return -before - tolerance <= delta <= after + tolerance


def event_at(events, times, time, block, before, after):
    # Blocks and their timestamps increase in traversal order.
    lo = bisect_left(events, block, key=lambda event: event["block"])
    hi = bisect_right(events, block, lo=lo, key=lambda event: event["block"])
    index = bisect_left(times, time, lo, hi)
    candidates = []
    if index < hi:
        candidates.append(events[index])
    if index > lo:
        first_at_time = bisect_left(times, times[index - 1], lo, index)
        candidates.append(events[first_at_time])
    return min(
        (event for event in candidates if time_in_window(time, event["time_fs"], before, after)),
        key=lambda event: (abs(event["time_fs"] - time), event["step"]),
        default=None,
    )


def attach_interface_witnesses(primary, observations, settings):
    indexed = [(events, [item["time_fs"] for item in events]) for events in observations]
    result = []
    for event in primary:
        time = event["time_fs"]
        atoms = set(event["atom_indices"])
        witnesses = []
        for events, times in indexed:
            padding = 4 * max(math.ulp(time), math.ulp(settings.lookback_fs))
            lower = bisect_left(times, time - settings.lookback_fs - padding)
            upper = bisect_right(times, time + padding)
            for witness in reversed(events[lower:upper]):
                if (
                    witness["block"] == event["block"]
                    and len(atoms.intersection(witness["atom_indices"]))
                    >= settings.minimum_shared_atoms
                    and time_in_window(witness["time_fs"], time, settings.lookback_fs, 0)
                ):
                    witnesses.append(witness)
                    break
            else:
                break
        if len(witnesses) == len(indexed):
            result.append(event | {"witnesses": witnesses})
    return result


def _contact_geometry(structure, event, pbc):
    if event.kind in {"dissociation", "multicenter_binding"}:
        pairs = event.coordination_pairs
        if pairs is None:
            mobile, *sites = event.atoms
            pairs = [(mobile, site) for site in sites]
        distances, images = zip(
            *(pair_geometry(structure, pair, pbc) for pair in pairs), strict=True
        )
        return (
            min(distances) if event.kind == "dissociation" else max(distances),
            True,
            dict(pair_atoms=pairs, distances_angstrom=distances, images=images),
        )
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


def collect_interface_events(rows, conditions, interface, symbols, pbc, converged_only):
    trackers = [_InterfaceEvents(condition, interface, symbols, pbc) for condition in conditions]
    block = 0
    for row in rows:
        time = row["time_fs"]
        unavailable = (
            time is None
            or row["scf"] not in {"unknown", "converged"}
            or (converged_only and row["scf"] != "converged")
        )
        if row["gap_before"] or unavailable:
            for tracker in trackers:
                tracker.reset()
            block += 1
        if unavailable:
            continue
        source = {
            key: row[key] for key in ("step", "time_fs", "segment", "native_step", "source_frame")
        }
        structure = json.loads(row["structure"])
        for tracker in trackers:
            tracker.frame(source, structure, block)
    return [tracker.events for tracker in trackers]


class _InterfaceEvents:
    def __init__(self, event, interface, symbols, pbc):
        self.atoms = event.atoms or tuple(
            dict.fromkeys(atom for pair in event.coordination_pairs or () for atom in pair)
        )
        if self.atoms and max(self.atoms) >= len(symbols):
            raise ValueError("event atom index is outside the trajectory")
        if event.kind == "hydrogen_bond" and symbols[event.atoms[1]] != "H":
            raise ValueError("hydrogen bond center must be hydrogen")
        self.event = event
        self.symbols = symbols
        self.pbc = pbc
        self.transfer = (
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
            if event.kind == "proton_transfer"
            else None
        )
        self.events = []
        self.reset()

    def reset(self):
        if self.transfer is not None:
            self.transfer.finish_block()
        self.recent = {}
        self.last_emitted = {}
        self.start = self.outside = None
        self.count = 0

    def frame(self, source, structure, block):
        event = self.event
        time = source["time_fs"]
        candidates = (
            self._transfers(source, structure)
            if self.transfer is not None
            else self._contact(source, structure)
        )
        for key, atoms, left, entry, geometry in candidates:
            if (
                key in self.last_emitted
                and time - self.last_emitted[key] < event.minimum_event_separation_fs
            ):
                continue
            self.last_emitted[key] = time
            self.events.append(
                dict(
                    step=source["step"],
                    time_fs=time,
                    block=block,
                    kind=event.kind,
                    atom_indices=list(atoms),
                    atom_symbols=[self.symbols[index] for index in atoms],
                    before_source=left,
                    entry_source=entry,
                    confirmation_source=source,
                    **geometry,
                )
            )
            if len(self.events) > 4096:
                raise ValueError(
                    "interface event window exceeds 4096 confirmations; narrow the window"
                )

    def _contact(self, source, structure):
        event = self.event
        distance, geometry_ok, geometry = _contact_geometry(structure, event, self.pbc)
        if event.kind == "dissociation":
            reset, observation = distance <= event.enter_angstrom, distance >= event.leave_angstrom
        else:
            reset = not geometry_ok or distance >= event.leave_angstrom
            observation = geometry_ok and distance <= event.enter_angstrom
        if reset:
            self.outside, self.start, self.count = source, None, 0
        elif self.outside is not None and observation:
            self.start = self.start or source
            self.count += 1
            if self.count == event.persistence_frames:
                yield None, self.atoms, self.outside, self.start, geometry
                self.outside = None
        else:
            self.start, self.count = None, 0

    def _transfers(self, source, structure):
        tracker = self.transfer
        # Hold the source of each confirmed donor and pending acceptor.
        step = source["step"]
        self.recent[step] = source
        tracker.frame(
            np.asarray(structure["positions_angstrom"]),
            structure["cell_angstrom"],
            step,
            source["time_fs"],
        )
        for candidate in tracker.transfers:
            atoms = [
                candidate[key]
                for key in ("donor_oxygen_atom", "hydrogen_atom", "acceptor_oxygen_atom")
            ]
            pairs = [(atoms[1], atoms[0]), (atoms[1], atoms[2])]
            yield (
                atoms[1],
                atoms,
                self.recent[candidate["last_donor_step"]],
                self.recent[candidate["first_acceptor_step"]],
                dict(
                    pair_atoms=pairs,
                    images=[pair_geometry(structure, pair, self.pbc)[1] for pair in pairs],
                ),
            )
        tracker.transfers.clear()
        kept = {step for record in tracker.protons.values() for step in (record[1], record[3])}
        self.recent = {step: origin for step, origin in self.recent.items() if step in kept}
