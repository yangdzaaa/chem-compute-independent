"""Resumable observed spells and their time-weighted state populations."""

from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray

from chem_compute_md.double_layer import _bins, condition_values, water_cosines
from chem_compute_md.hbond_dynamics import bond_present, geometry, network_counts
from chem_compute_md.time_statistics import survival_from_follow_up

COS_EDGES = np.linspace(-1, 1, 5)
MAX_RECORDED_EVENTS = 4096


def _observe(
    trace: JsonDict,
    labels: Iterable[list[str | None]],
    times: NDArray[np.float64],
    cosine: NDArray[np.float64] | None = None,
    *,
    resolution: bool = False,
) -> None:
    """Carry the last observed state and close spells only at observed transitions."""
    rows = trace.setdefault("rows", {})
    previous = trace.get("last")
    recorded_index = trace.get("record_index")
    if recorded_index is not None:
        trace.setdefault("first_time", float(times[0]))
    for i, (time, current) in enumerate(zip(times, labels, strict=True)):
        time = float(time)
        values = None if cosine is None else cosine[i].tolist()
        if previous is None:
            starts: list[float | None] = [None] * len(current)
            entry_gaps: Any = [0.0] * len(current) if resolution else None
        else:
            interval = time - previous["time"]
            starts = previous["starts"]
            entry_gaps = previous.get("entry_gaps")
            for j, key in enumerate(previous["labels"]):
                if key is not None:
                    row = rows[key]
                    row["time"] += interval
                    if cosine is not None:
                        value = previous["values"][j]
                        row["cosine"] += value * interval
                        bin_index = min(int((value + 1) * 2), 3)
                        row["histogram"][bin_index] += interval
                    observed_start = starts[j]
                    if key != current[j] and observed_start is not None:
                        span = time - observed_start
                        duration = str(span)
                        exits = row["exits"]
                        exits[duration] = exits.get(duration, 0) + 1
                        if resolution:
                            bounds = row.setdefault("duration_bounds_ps", [0.0, 0.0])
                            bounds[0] += previous["time"] - observed_start
                            bounds[1] += span + entry_gaps[j]
                    if j == recorded_index and key != current[j]:
                        events = trace.setdefault("events", [])
                        if len(events) < MAX_RECORDED_EVENTS:
                            events.append([starts[j], time, key])
                        else:
                            trace["unrecorded"] = trace.get("unrecorded", 0) + 1
                if key != current[j]:
                    starts[j] = time if current[j] is not None else None
                    if resolution:
                        entry_gaps[j] = interval if current[j] is not None else 0.0
        for key in current:
            if key is None:
                continue
            if key not in rows:
                rows[key] = dict(time=0.0, cosine=0.0, histogram=[0.0] * 4, left=0, exits={})
            if previous is None:
                rows[key]["left"] += 1
        previous = dict(time=time, labels=current, starts=starts, values=values)
        if resolution:
            previous["entry_gaps"] = entry_gaps
    trace["last"] = previous
    if sum(len(row["exits"]) for row in rows.values()) > 100_000:
        raise ValueError("residence state exceeds 100,000 distinct completed durations")


def read_event_page(trace: JsonDict, selection: JsonDict, offset: int, limit: int) -> JsonDict:
    """Return observed transitions; an ongoing spell is a view, never a committed exit."""
    index = trace["record_index"]
    last = trace["last"]
    closed = trace.get("events", [])
    ongoing = last["labels"][index] is not None
    records = []
    for number in range(offset, min(offset + limit, len(closed) + int(ongoing))):
        right_censored = number == len(closed)
        start, end, label = (
            (last["starts"][index], last["time"], last["labels"][index])
            if right_censored
            else closed[number]
        )
        observed_start = trace["first_time"] if start is None else start
        records.append(
            dict(
                observed_start_ps=observed_start,
                observed_end_ps=end,
                observed_span_ps=end - observed_start,
                left_censored=start is None,
                right_censored=right_censored,
            )
        )
        if selection["kind"] == "species":
            layer, coordination, bonded = map(int, label.split(","))
            records[-1].update(layer=layer, coordination=coordination, hydrogen_bonded=bool(bonded))
    next_index = offset + len(records)
    return dict(
        selection=selection,
        events=records,
        next_offset=next_index if records and next_index < len(closed) + int(ongoing) else None,
        omitted_closed_events=trace.get("unrecorded", 0),
        status="event_limit_exceeded" if trace.get("unrecorded") else "ok",
    )


def _report(
    trace: JsonDict, horizon: float | None = None, *, retain_follow_up: bool = False
) -> Iterator[tuple[str, JsonDict, JsonDict]]:
    last = trace["last"]
    right: dict[str, list[float | None]] = {}
    for key, start in zip(last["labels"], last["starts"], strict=True):
        if key is not None:
            right.setdefault(key, []).append(None if start is None else last["time"] - start)
    for key, row in trace["rows"].items():
        current = right.get(key, [])
        exits = [float(value) for value in row["exits"]]
        counts = list(row["exits"].values())
        follow_up = [duration for duration in current if duration is not None]
        result = dict(
            site_time_ps=row["time"],
            left_censored=row["left"],
            right_censored=len(current),
            residence_survival=survival_from_follow_up(exits, follow_up, counts),
        )
        if retain_follow_up:
            result["entry_follow_up"] = dict(exit_ps=exits, counts=counts, censored_ps=follow_up)
        if horizon is not None:
            result["residence_at_horizon"] = survival_from_follow_up(
                exits, follow_up, counts, horizon_ps=horizon
            )
        if "entry_gaps" in last:
            complete = sum(counts)
            result.update(_resolved_dwell(complete, exits, counts, row.get("duration_bounds_ps")))
        yield key, row, result


def _resolved_dwell(
    complete: int = 0,
    durations: Iterable[float] = (),
    counts: Iterable[int] = (),
    bounds: Any = None,
) -> JsonDict:
    return dict(
        mean_complete_residence_ps=sum(t * n for t, n in zip(durations, counts, strict=True))
        / complete
        if complete
        else None,
        mean_complete_residence_bounds_ps=[value / complete for value in bounds]
        if complete
        else None,
    )


def _empty_residence(resolution: bool = False, horizon: float | None = None) -> JsonDict:
    return dict(
        site_time_ps=0.0,
        left_censored=0,
        right_censored=0,
        residence_survival=survival_from_follow_up([], []),
        **(_resolved_dwell() if resolution else {}),
        **(
            {"residence_at_horizon": survival_from_follow_up([], [], horizon_ps=horizon)}
            if horizon is not None
            else {}
        ),
    )


def observe_joint_residence(trace, occupied, times, *, resolution=False):
    labels = [
        [str(layer) if value else None for layer, value in enumerate(frame)] for frame in occupied
    ]
    _observe(trace, labels, times, resolution=resolution)


def report_joint_residence(trace, layers, horizon=None):
    entries = {int(key): result for key, _, result in _report(trace, horizon)}
    resolution = "entry_gaps" in trace["last"]
    return [entries.get(layer) or _empty_residence(resolution, horizon) for layer in range(layers)]


def _membership_changes(
    exchange: JsonDict,
    membership: NDArray[np.bool_],
    times: NDArray[np.float64],
    last: JsonDict | None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    if last is not None:
        prior = np.asarray([label is not None for label in last["labels"]], dtype=bool)
        membership = np.vstack([prior, membership])
        times = np.r_[last["time"], times]
    before, after = membership[:-1], membership[1:]
    entries, exits = ~before & after, before & ~after
    exchange["intervals"] = exchange.get("intervals", 0) + len(before)
    exchange["entries"] = exchange.get("entries", 0) + int(np.count_nonzero(entries))
    exchange["exits"] = exchange.get("exits", 0) + int(np.count_nonzero(exits))
    exchange["turnover_intervals"] = exchange.get("turnover_intervals", 0) + int(
        np.count_nonzero(entries.any(axis=1) & exits.any(axis=1))
    )
    return times, before, entries, exits


def _observe_shell_exchange(exchange, membership, times, composition, last):
    times, before, _, _ = _membership_changes(exchange, membership, times, last)
    exposure = np.diff(times)
    counts = before @ composition
    exchange["CN_atom_time_ps"] = (
        np.asarray(exchange.get("CN_atom_time_ps", [0, 0])) + exposure @ counts
    ).tolist()
    exchange["joint_CN_time_ps"] = exchange.get("joint_CN_time_ps", 0.0) + float(
        exposure @ (counts > 0).all(axis=1)
    )


def observe_shell(state, options, x, cell, times, vectors):
    from chem_compute_md.solvent_shell import shell_membership

    membership = shell_membership(
        options["shell"], x, cell, options["_shell_groups"], options["surface"], vectors
    )
    trace = state.setdefault("shell", {})
    carbon, nitrogen = set(options["carbon"]), set(options["nitrogen"])
    composition = np.array(
        [
            [len(carbon.intersection(group)), len(nitrogen.intersection(group))]
            for group in options["_shell_groups"]
        ]
    )
    _observe_shell_exchange(
        trace.setdefault("exchange", {}), membership, times, composition, trace.get("last")
    )
    requested = options.get("residence_events")
    if requested and requested["kind"] == "shell":
        trace["record_index"] = requested["index"]
    observe_joint_residence(trace, membership, times, resolution=True)


def _observe_bond_lags(
    state: JsonDict, present: NDArray[np.bool_], times: NDArray[np.float64], tick: float, limit: int
) -> None:
    """Accumulate each pair when its endpoint first arrives."""
    origin = state.setdefault("origin_ps", float(times[0]))
    new_ticks = np.rint((times - origin) / tick).astype(np.int64)
    history = state.get("ticks", [])
    ticks = np.r_[np.asarray(history, dtype=np.int64), new_ticks]
    masks = np.r_[np.asarray(state.get("mask", []), dtype=bool), present]
    absent = np.cumsum(~masks)
    ends = np.arange(len(history), len(ticks))
    totals = np.asarray(state.get("counts", np.zeros((3, limit + 1), dtype=np.int64)))
    for lag in range(limit + 1):
        targets = ticks[ends] - lag
        starts = np.searchsorted(ticks, targets)
        occupied = (ticks[starts] == targets) & masks[starts]
        totals[:, lag] += [
            np.count_nonzero(occupied),
            np.count_nonzero(occupied & (absent[starts] == absent[ends])),
            np.count_nonzero(occupied & masks[ends]),
        ]
    keep = ticks >= ticks[-1] - limit + 1
    state.update(counts=totals.tolist(), ticks=ticks[keep].tolist(), mask=masks[keep].tolist())


def _bond_lags(state: JsonDict, tick: float) -> JsonDict:
    origins, continuous, intermittent = state["counts"]
    return dict(
        lag_ps=(np.arange(len(origins)) * tick).tolist(),
        occupied_origins=origins,
        continuous_survival=[
            a / b if b else None for a, b in zip(continuous, origins, strict=True)
        ],
        intermittent_correlation=[
            a / b if b else None for a, b in zip(intermittent, origins, strict=True)
        ],
        definition="Exact observed endpoints; continuous requires every intervening saved observation",
    )


def observe_hydrogen(
    state: JsonDict,
    options: JsonDict,
    x: NDArray[np.float64],
    cell: NDArray[np.float64],
    times: NDArray[np.float64],
    vectors: Callable[..., Any],
    indices: Callable[[list[int]], list[int]],
) -> dict[tuple[int, ...], NDArray[np.bool_]]:
    contacts: dict[tuple[int, ...], NDArray[np.bool_]] = {}
    hbonds = options.get("hbonds")
    if hbonds:
        traces = state.setdefault("hydrogen", {})
        requested = options.get("residence_events")
        for i, triple in enumerate(hbonds["triples"]):
            donor, hydrogen, acceptor = indices(triple)
            present = bond_present(x, cell, triple, hbonds, vectors)
            edge = tuple(sorted((donor, acceptor)))
            contacts[edge] = contacts.get(edge, False) | present
            key = f"{donor},{hydrogen},{acceptor}"
            trace = traces.setdefault(key, {})
            if requested == {"kind": "hydrogen", "index": i}:
                trace["record_index"] = 0
            _observe(
                trace, [["on" if value else None] for value in present], times, resolution=True
            )
            if "dynamics_max_lag_frames" in hbonds:
                _observe_bond_lags(
                    trace.setdefault("lags", {}),
                    present,
                    times,
                    options["sampling_tick_ps"],
                    hbonds["dynamics_max_lag_frames"],
                )
        network = state.setdefault("hydrogen_network", {})
        counts = network_counts(contacts, len(times))
        weighted = np.diff(times) @ counts[:-1]
        totals = counts.sum(axis=0)
        if network:
            weighted += np.asarray(network["weighted"])
            weighted += (times[0] - network["last_time"]) * np.asarray(network["last"])
            totals += np.asarray(network["sum"])
        network.update(
            weighted=weighted.tolist(),
            sum=totals.tolist(),
            last=counts[-1].tolist(),
            last_time=float(times[-1]),
        )
    return contacts


def observe_solvent(state, options, x, cell, z, edges, normal, times, vectors, indices):
    contacts = observe_hydrogen(state, options, x, cell, times, vectors, indices)
    if options.get("species"):
        traces = state.setdefault("species", {})
        requested = options.get("residence_events")
        for i, spec in enumerate(options["species"]):
            sites = indices(spec["sites"])
            layers = _bins(z[:, sites], edges)
            coords, bonded = condition_values(
                spec["condition"], x, cell, sites, contacts, indices, vectors
            )
            cosine = water_cosines(x, cell, normal, sites, spec["tips"], indices, vectors)
            labels = [
                [
                    f"{layer},{coord},{int(bond)}" if 0 <= layer < len(edges) - 1 else None
                    for layer, coord, bond in zip(layer_row, coord_row, bond_row, strict=True)
                ]
                for layer_row, coord_row, bond_row in zip(layers, coords, bonded, strict=True)
            ]
            trace = traces.setdefault(spec["name"], {})
            if requested and requested["kind"] == "species" and requested["index"] == i:
                trace["record_index"] = requested["site_index"]
            _observe(trace, labels, times, np.clip(cosine, -1, 1))


def report_hydrogen(
    state: JsonDict, options: JsonDict, result: JsonDict, horizon: float | None = None
) -> None:
    if "hydrogen" in state:
        bonds = []
        for triple in options["hbonds"]["triples"]:
            key = ",".join(map(str, triple))
            trace = state["hydrogen"][key]
            retain = result.get("detail") == "hydrogen"
            rows = _report(trace, horizon, retain_follow_up=retain)
            row = next((entry for _, _, entry in rows), None)
            if row is None:
                row = _empty_residence(resolution=True, horizon=horizon)
                if retain:
                    row["entry_follow_up"] = dict(exit_ps=[], counts=[], censored_ps=[])
            if retain:
                result.setdefault("hydrogen_entry_follow_up", {})[key] = row.pop("entry_follow_up")
            row["triple"] = triple
            duration = result["observed_duration_ps"]
            row["time_occupancy"] = row["site_time_ps"] / duration if duration else None
            if "lags" in trace:
                row["lag_correlations"] = _bond_lags(trace["lags"], options["sampling_tick_ps"])
            bonds.append(row)
        result["hydrogen_residence"] = bonds
        network = state["hydrogen_network"]
        mean_edges, mean_largest = np.asarray(network["sum"]) / result["frames"]
        result["hydrogen_network"] = dict(
            mean_edges=float(mean_edges),
            mean_largest_component=float(mean_largest),
            geometry=geometry(options["hbonds"]),
            definition="Undirected donor-acceptor atom graph over supplied triples; excludes isolated atoms",
        )
        duration = result["observed_duration_ps"]
        if duration:
            elapsed_edges, elapsed_largest = np.asarray(network["weighted"]) / duration
            result["hydrogen_network"]["elapsed"] = dict(
                mean_edges=float(elapsed_edges),
                mean_largest_component=float(elapsed_largest),
                observed_duration_ps=duration,
            )


def report_solvent(state, options, result, horizon=None):
    if "shell" in state:
        groups = options["_shell_groups"]
        trace = state["shell"]
        residence = report_joint_residence(trace, len(groups), horizon)
        for group, row in zip(groups, residence, strict=True):
            row["atom_indices"] = group
        duration = result["observed_duration_ps"]
        exchange = trace["exchange"]
        result["shell_residence"] = dict(
            **options["shell"],
            residence=residence,
            observed_duration_ps=duration,
            elapsed_mean_coordination=sum(row["site_time_ps"] for row in residence) / duration
            if duration
            else None,
            observed_exchange=dict(
                **exchange,
                mean_CN_atom_counts=[v / duration for v in exchange["CN_atom_time_ps"]]
                if duration
                else None,
                joint_CN_time_fraction=exchange["joint_CN_time_ps"] / duration
                if duration
                else None,
                definition=(
                    "Whole-molecule changes between saved observations. Turnover intervals "
                    "contain both an exit and an entry. Exposure holds the preceding state "
                    "and ends at the last complete frame."
                ),
            ),
        )
    report_hydrogen(state, options, result, horizon)
    if "species" not in state:
        return
    result["conditioned_species"] = []
    for spec in options["species"]:
        layers = [[] for _ in range(len(result["edges_nm"]) - 1)]
        trace = state["species"][spec["name"]]
        for key, observations, row in _report(trace, horizon):
            layer, coord, bonded = map(int, key.split(","))
            time = row["site_time_ps"]
            row.update(
                coordination=coord,
                hydrogen_bonded=bool(bonded),
                mean_cos_normal=observations["cosine"] / time if time else None,
                orientation_probability=(np.asarray(observations["histogram"]) / time).tolist()
                if time
                else None,
            )
            layers[layer].append(row)
        for rows in layers:
            rows.sort(key=lambda row: (row["coordination"], row["hydrogen_bonded"]))
            total = sum(row["site_time_ps"] for row in rows)
            for row in rows:
                row["layer_site_time_fraction"] = row["site_time_ps"] / total if total else None
        result["conditioned_species"].append(
            dict(
                name=spec["name"],
                sites=spec["sites"],
                layers=layers,
                orientation_cos_edges=COS_EDGES.tolist(),
                neighbor_indices=spec["condition"]["neighbors"],
                cutoff_nm=spec["condition"]["cutoff_nm"],
            )
        )


def summarize_replica_horizon(runs, horizon):
    """Use a replica as the uncertainty unit on a shared observation horizon."""
    from scipy.stats import t

    def measure(rows):
        observations = [
            row["residence_at_horizon"] if row is not None else {"restricted_mean_ps": None}
            for row in rows
        ]
        seeds = [run["seed"] for run in runs]
        missing = [
            seed
            for seed, row in zip(seeds, observations, strict=True)
            if row["restricted_mean_ps"] is None
        ]
        details = dict(
            contributing_replicas=len(seeds) - len(missing), insufficient_follow_up_seeds=missing
        )
        if missing:
            return details | dict(
                status="insufficient_common_follow_up",
                mean_ps=None,
                ci95_ps=None,
                survival_mean=None,
                survival_ci95=None,
            )
        stats = np.asarray(
            [[row["restricted_mean_ps"], row["survival_at_horizon"]] for row in observations]
        )
        means = stats.mean(axis=0)
        intervals = [None, None]
        status = "no_observed_exits"
        if any(row["exits_observed"] for row in observations):
            err = stats.std(axis=0, ddof=1) * (t.ppf(0.975, len(rows) - 1) / np.sqrt(len(rows)))
            intervals = np.clip(
                np.column_stack((means - err, means + err)), 0, [[horizon], [1]]
            ).tolist()
            status = "descriptive"
        return details | dict(
            status=status,
            mean_ps=float(means[0]),
            ci95_ps=intervals[0],
            survival_mean=float(means[1]),
            survival_ci95=intervals[1],
        )

    output = dict(
        horizon_ps=horizon,
        method="Equal weight per declared independent seed. Descriptive Student t intervals across seeds at the common horizon; independent within-seed censoring assumption.",
    )
    if "joint_residence" in runs[0].get("joint_elapsed", {}):
        output["joint"] = [
            dict(layer_index=i, **measure(rows))
            for i, rows in enumerate(
                zip(*(run["joint_elapsed"]["joint_residence"] for run in runs), strict=True)
            )
        ]
    if "hydrogen_residence" in runs[0]:
        output["hydrogen"] = [
            dict(triple=rows[0]["triple"], **measure(rows))
            for rows in zip(*(run["hydrogen_residence"] for run in runs), strict=True)
        ]
    if "shell_residence" in runs[0]:
        output["shell"] = [
            dict(atom_indices=rows[0]["atom_indices"], **measure(rows))
            for rows in zip(*(run["shell_residence"]["residence"] for run in runs), strict=True)
        ]
    if "conditioned_species" in runs[0]:
        output["species"] = []
        for replicas in zip(*(run["conditioned_species"] for run in runs), strict=True):
            layers = []
            for rows in zip(*(spec["layers"] for spec in replicas), strict=True):
                maps = [
                    {(row["coordination"], row["hydrogen_bonded"]): row for row in per_seed}
                    for per_seed in rows
                ]
                keys = sorted(set().union(*maps))
                layers.append(
                    [
                        dict(
                            coordination=key[0],
                            hydrogen_bonded=key[1],
                            **measure([entry.get(key) for entry in maps]),
                        )
                        for key in keys
                    ]
                )
            output["species"].append(dict(name=replicas[0]["name"], layers=layers))
    return output


def _initial_neighbors(trace, inside, neighbors, grid, entries, exits, offset):
    """Follow the same markers across sparse tiles, even after a completely dry tile."""
    if "last" not in trace:
        atoms = neighbors[inside[0]]
        trace["initial_neighbors"] = dict(
            start_ps=float(grid[0]),
            count=len(atoms),
            members=[
                dict(atom_index=int(atom), first_exit=None, first_return=None, exits=0, returns=0)
                for atom in atoms[:128]
            ],
            omitted=max(0, len(atoms) - 128),
            scope="First retained frame, neighbor list order. Initial spells are left censored; "
            "present_at_end marks right censoring of the final spell. Transitions are bracketed "
            "by observations. No observed exit does not prove continuous residence between frames.",
        )
    cohort = trace.get("initial_neighbors")
    if cohort is None:  # Never restart the cohort at a legacy checkpoint boundary.
        return
    cohort["end_ps"] = float(grid[-1])
    positions = {int(atom): j for j, atom in enumerate(neighbors)}
    for row in cohort["members"]:
        j = positions.get(row["atom_index"])
        if j is None:  # Already absent, no observations inside in this tile.
            continue
        row["present_at_end"] = bool(inside[-1, j])
        for changes, count, first in (
            (exits, "exits", "first_exit"),
            (entries, "returns", "first_return"),
        ):
            hits = np.flatnonzero(changes[:, j])
            row[count] += len(hits)
            if len(hits) and row[first] is None:
                i = int(hits[0])
                row[first] = dict(
                    before_frame=offset + i, after_frame=offset + i + 1,
                    before_ps=float(grid[i]), after_ps=float(grid[i + 1]),
                )


def observe_rdf_exchange(
    trace: JsonDict,
    inside: NDArray[np.bool_],
    times: NDArray[np.float64],
    neighbors: NDArray[np.int64],
) -> None:
    """Columns follow the ordered neighbor list, never a nearest-distance ranking."""
    # Most solvent sites never enter a small shell. Align the active columns
    # from the previous tile with just the sites touched during this tile.
    touched = inside.any(axis=0)
    previous = np.asarray(trace.get("columns", []), dtype=np.intp)
    touched[previous] = True
    columns = np.flatnonzero(touched)
    inside = inside[:, columns]
    neighbors = neighbors[columns]
    fields = {"labels": None, "starts": None, "entry_gaps": 0.0}
    if "last" in trace:
        positions = np.searchsorted(columns, previous)
        last = trace["last"]
        for key, default in fields.items():
            values = [default] * len(columns)
            for i, j in enumerate(positions):
                values[j] = last[key][i]
            last[key] = values

    counts = trace.setdefault("exchange", {})
    offset = counts.get("intervals", 0)
    grid, _, entries, exits = _membership_changes(counts, inside, times, trace.get("last"))
    _initial_neighbors(trace, inside, neighbors, grid, entries, exits, offset)
    leaving = np.flatnonzero(exits.any(axis=1))
    if len(leaving):
        i = int(leaving[-1])
        atoms = neighbors[exits[i]]
        counts["last_exit"] = dict(
            before_frame=offset + i, after_frame=offset + i + 1,
            before_ps=float(grid[i]), after_ps=float(grid[i + 1]),
            leaving_atoms=atoms[:128].tolist(), omitted=max(0, len(atoms) - 128),
        )
    if counts["turnover_intervals"] and "first_turnover" not in counts:
        i = int(np.flatnonzero(entries.any(axis=1) & exits.any(axis=1))[0])
        counts["first_turnover"] = dict(
            before_frame=offset + i,
            after_frame=offset + i + 1,
            before_ps=float(grid[i]),
            after_ps=float(grid[i + 1]),
            example_entering_atom=int(neighbors[entries[i]].min()),
            example_leaving_atom=int(neighbors[exits[i]].min()),
        )
    # Use one state label so the residence estimator combines observed spells,
    # while retaining each atom's start and censoring separately.
    labels = (["inside" if flag else None for flag in row] for row in inside)
    _observe(trace, labels, times, resolution=True)
    live = np.flatnonzero(inside[-1])
    trace["columns"] = columns[live].tolist()
    for key in fields:
        trace["last"][key] = [trace["last"][key][i] for i in live]


def report_rdf_exchange(trace: JsonDict) -> JsonDict:
    stats = next((result for _, _, result in _report(trace)), None)
    if stats is None:
        stats = _empty_residence(resolution=True)
    return dict(
        **trace["exchange"],
        initial_neighbors=trace.get("initial_neighbors"),
        **stats,
        complete_spells=stats["residence_survival"]["exits_observed"],
        scope="Observed atom entries and exits, not continuous pathways. Turnover intervals have both. First/last spells can be censored. Left-held exposure; atoms and spells may be correlated.",
    )


class LayerResidence:
    """Fixed-grid retained origins with exits checked at the original cadence."""

    def __init__(self, state: JsonDict, limit: int, split: int, sites: int, stride: int) -> None:
        if type(limit) is not int or not 1 <= limit <= 1024 or limit * sites > 500_000:
            raise ValueError(
                "residence_lag_frames requires 1-1024 lags and at most 500000 lag-site pairs"
            )
        self.limit = limit
        self.split = split
        self.stride = stride
        self.raw = state.get("raw", 0)
        self.last_out = np.asarray(state.get("last_out", np.full(sites, -1)), dtype=np.int64)
        self.counts = np.asarray(state.get("counts", np.zeros((2, 3, limit + 1))), dtype=np.int64)
        self.keep = np.asarray(state.get("keep", np.zeros((2, limit + 1))), dtype=np.int64)
        size = min(limit, (self.raw + stride - 1) // stride)
        self.tail = (
            np.unpackbits(
                np.frombuffer(bytes.fromhex(state.get("tail", "")), dtype=np.uint8),
                count=size * sites,
            )
            .reshape(size, sites)
            .astype(bool)
        )
        self.times: list[float] = list(state.get("times", []))
        self.steps: list[int] = list(state.get("steps", []))
        self.last_time = state.get("last_time")
        self.end_ps = state.get("end_ps")
        self.max_gap = state.get("max_gap", 0.0)
        self.endpoint_gap = state.get("endpoint_gap", 0.0)
        self.work = 0

    def observe(
        self, inside: NDArray[np.bool_], time: NDArray[np.float64], steps: NDArray[np.int64]
    ) -> None:
        indices = np.arange((-self.raw) % self.stride, len(time), self.stride)
        self.work += (len(time) + len(indices) * (1 + self.limit) + len(self.tail)) * len(
            self.last_out
        )
        if self.work > 100_000_000:
            raise ValueError(
                "residence_lag_frames exceeds 100 million site and lag operations per read; reduce the lag or selected sites, or resume shorter segments"
            )
        rows = np.arange(self.raw, self.raw + len(time))
        absent = np.where(inside, -1, rows[:, None])
        absent[0] = np.maximum(absent[0], self.last_out)
        np.maximum.accumulate(absent, axis=0, out=absent)
        self.last_out = absent[-1].copy()
        gap = np.diff(time, prepend=self.last_time if self.last_time is not None else time[0])
        if len(indices):
            self.endpoint_gap = max(self.max_gap, float(gap[: indices[-1] + 1].max()))
        self.max_gap = max(self.max_gap, float(gap.max()))
        self.last_time = float(time[-1])
        self.raw += len(time)
        if not len(indices):
            return
        self.end_ps = float(time[indices[-1]])
        kept = inside[indices]
        prior = len(self.tail)
        joined = np.concatenate([self.tail, kept])
        last = absent[indices]
        endpoints = rows[indices]
        take = min(self.limit + 1 - len(self.times), len(indices))
        dest = slice(len(self.times), len(self.times) + take)
        self.times.extend(time[indices[:take]].tolist())
        self.steps.extend(steps[indices[:take]].tolist())
        for i, group in enumerate((slice(None, self.split), slice(self.split, None))):
            self.keep[i, dest] = (last[:take, group] < 0).sum(axis=1)
            for lag in range(min(self.limit + 1, len(joined))):
                # Admit only newly read endpoints. For continuous occupancy
                # the most recent absence must precede the retained origin.
                skip = max(0, lag - prior)
                origins = joined[prior + skip - lag : len(joined) - lag, group]
                self.counts[i, :, lag] += [
                    np.count_nonzero(origins),
                    np.count_nonzero(
                        last[skip:, group] < (endpoints[skip:, None] - lag * self.stride)
                    ),
                    np.count_nonzero(origins & kept[skip:, group]),
                ]
        self.tail = joined[-self.limit :].copy()

    def snapshot(self) -> JsonDict:
        return dict(
            raw=self.raw,
            last_out=self.last_out.tolist(),
            counts=self.counts.tolist(),
            keep=self.keep.tolist(),
            tail=np.packbits(self.tail).tobytes().hex(),
            times=self.times,
            steps=self.steps,
            last_time=self.last_time,
            end_ps=self.end_ps,
            max_gap=self.max_gap,
            endpoint_gap=self.endpoint_gap,
        )

    def report(self, clock: JsonDict | None) -> JsonDict:
        from .online import analysis_times

        lags = (
            analysis_times(
                np.asarray(self.steps, dtype=np.int64) - self.steps[0], clock, relative=True
            )
            if clock
            else np.asarray(self.times) - self.times[0]
        )
        result: JsonDict = dict(
            origin_lags_ps=lags.tolist(),
            requested_lag_frames=self.limit,
            retained_stride=self.stride,
            consumed_after_discard=self.raw,
            observed_frames=(self.raw - 1) // self.stride * self.stride + 1,
            time_range_ps=[self.times[0], self.end_ps],
            maximum_observed_gap_ps=self.endpoint_gap,
            definition="All retained observations including pending blocks. Origins inside outer edges, observed endpoints only. Continuous checks every intervening recorded frame; intermittent allows observed exits and returns. First-origin series capped at reported lags. Not an MSD or independent samples.",
        )
        for i, key in enumerate(("C", "N")):
            n, a, b = self.counts[i, :, : len(lags)].tolist()
            first = self.keep[i, : len(lags)]
            result[key] = dict(
                occupied_origins=n,
                continuous_pairs=a,
                intermittent_pairs=b,
                continuous_survival=(first / first[0]).tolist() if first[0] else None,
                survival_all_origins=[
                    k / count if count else None for k, count in zip(a, n, strict=True)
                ],
                intermittent_all_origins=[
                    k / count if count else None for k, count in zip(b, n, strict=True)
                ],
            )
        return result
