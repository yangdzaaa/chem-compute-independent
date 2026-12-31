"""Residence-time measures and independent-replica statistics."""

import math
from collections import Counter
from dataclasses import dataclass
from itertools import islice, product
from statistics import stdev

from scipy.stats import t

from .lattice_kmc_model import Compiled, Model

MAX_OBSERVABLE_CELLS = 250_000


@dataclass(frozen=True)
class PairGroup:
    kind: str
    orientation: str
    left_type: str
    right_type: str
    directed_count: int
    cells: list[tuple[str, str]]
    start: int


@dataclass(frozen=True)
class Layout:
    site_types: list[str]
    coverage: list[tuple[str, str]]
    coverage_index: dict[tuple[str, str], int]
    pair_groups: list[PairGroup]
    pair_index: dict[tuple[str, str, str, str, str, str], int]
    size: int

    @classmethod
    def build(cls, model: Model, compiled: Compiled):
        site_types = [site.site_type for site in compiled.sites]
        coverage = [
            (kind, state)
            for kind in sorted(model.site_types)
            for state in sorted(model.site_types[kind])
        ]
        groups = Counter(
            (kind, orientation, site_types[left], site_types[right])
            for edge, directed in zip(compiled.edges, compiled.directed_edges, strict=True)
            for orientation, left, right in _observed_edges(edge, directed)
            for kind in (edge[2],)
        )
        pair_groups = []
        pair_index = {}
        start = len(coverage)
        for (kind, orientation, left, right), count in sorted(groups.items()):
            states_a, states_b = sorted(model.site_types[left]), sorted(model.site_types[right])
            if start + len(states_a) * len(states_b) > MAX_OBSERVABLE_CELLS:
                raise ValueError("lattice_observable_cell_limit_exceeded")
            cells = list(product(states_a, states_b))
            pair_groups.append(PairGroup(kind, orientation, left, right, count, cells, start))
            for index, (state_a, state_b) in enumerate(cells, start=start):
                pair_index[kind, orientation, left, right, state_a, state_b] = index
            start += len(cells)
        if start > MAX_OBSERVABLE_CELLS:
            raise ValueError("lattice_observable_cell_limit_exceeded")
        return cls(
            site_types,
            coverage,
            dict(zip(coverage, range(len(coverage)), strict=True)),
            pair_groups,
            pair_index,
            start,
        )


def _observed_edges(edge, directed):
    a, b, _ = edge
    return (("along", a, b),) if directed else (("both", a, b), ("both", b, a))


class Residence:
    def __init__(self, layout: Layout, compiled: Compiled, state: list[str]):
        self.layout = layout
        self.compiled = compiled
        self.state = state
        self.counts = Counter(self.site_index(site) for site in range(len(state)))
        for edge in range(len(compiled.edges)):
            self.counts.update(self.edge_indices(edge))

    def site_index(self, site: int) -> int:
        return self.layout.coverage_index[self.layout.site_types[site], self.state[site]]

    def edge_indices(self, edge: int) -> tuple[int, ...]:
        endpoints = self.compiled.edges[edge]
        kind = endpoints[2]
        types, state = self.layout.site_types, self.state
        index = self.layout.pair_index
        return tuple(
            index[kind, orientation, types[a], types[b], state[a], state[b]]
            for orientation, a, b in _observed_edges(endpoints, self.compiled.directed_edges[edge])
        )

    def update(self, sites: tuple[int, ...], states: tuple[str, ...]) -> None:
        changes = [
            (site, state)
            for site, state in zip(sites, states, strict=True)
            if state != self.state[site]
        ]
        edges = {edge for site, _ in changes for edge in self.compiled.incident_edges[site]}
        for site, _ in changes:
            self.counts[self.site_index(site)] -= 1
        for edge in edges:
            self.counts.subtract(self.edge_indices(edge))
        for site, state in changes:
            self.state[site] = state
            self.counts[self.site_index(site)] += 1
        for edge in edges:
            self.counts.update(self.edge_indices(edge))

    def accumulate(self, window: list[float], seconds: float) -> None:
        if not seconds:
            return
        for index, count in self.counts.items():
            if count:
                value = window[index] + seconds * count
                if not math.isfinite(value):
                    raise ValueError("lattice_residence_time_overflow")
                window[index] = value


def window_durations(equilibration_s: float, start: float, end: float) -> tuple[float, float]:
    return min(end, equilibration_s) - min(start, equilibration_s), (
        max(end, equilibration_s) - max(start, equilibration_s)
    )


def _probability(integral, count, seconds):
    return integral / seconds / count


def window_values(layout, compiled, seconds, residence, events):
    if not seconds:
        return None
    coverage = [
        _probability(residence[index], compiled.site_counts[site_type], seconds)
        for index, (site_type, _) in enumerate(layout.coverage)
    ]
    pairs = []
    for group in layout.pair_groups:
        left_counts, right_counts = Counter(), Counter()
        probabilities = []
        for index, (a, b) in enumerate(group.cells, start=group.start):
            probability = _probability(residence[index], group.directed_count, seconds)
            probabilities.append(probability)
            left_counts[a] += probability
            right_counts[b] += probability
        pairs.extend(
            (p, left_counts[a], right_counts[b])
            for p, (a, b) in zip(probabilities, group.cells, strict=True)
        )
    changes = Counter()
    production = Counter()
    consumption = Counter()
    fluxes = []
    for index, rate in enumerate(compiled.rates):
        forward, reverse = events[index * 2 : index * 2 + 2]
        net = forward - reverse
        for name, value in rate.reservoir_change.items():
            produced, consumed = (forward, reverse) if value > 0 else (reverse, forward)
            production[name] += produced * abs(value)
            consumption[name] += consumed * abs(value)
            changes[name] += net * value
        fluxes.append((forward, reverse, forward / seconds, reverse / seconds, net / seconds))
    try:
        reservoir_fluxes = {name: value / seconds for name, value in sorted(changes.items())}
        gross_fluxes = tuple(
            {name: directional[name] / seconds for name in reservoir_fluxes}
            for directional in (production, consumption)
        )
    except OverflowError as exc:
        raise ValueError("lattice_flux_out_of_range") from exc
    if not all(math.isfinite(value) for row in fluxes for value in row[2:]) or any(
        not math.isfinite(value)
        for table in (reservoir_fluxes, *gross_fluxes)
        for value in table.values()
    ):
        raise ValueError("lattice_flux_out_of_range")
    return coverage, pairs, fluxes, reservoir_fluxes, gross_fluxes


def _summary(mean: float, error: float | None, critical: float | None) -> dict:
    interval = None
    if error and critical is not None:
        lower, upper = mean - critical * error, mean + critical * error
        if math.isfinite(lower) and math.isfinite(upper) and lower < upper:
            interval = [lower, upper]
    return {"mean": mean, "standard_error": error, "ci95": interval}


def _estimate(values: list[float], critical: float | None) -> dict:
    scale = max(map(abs, values))
    relative = [value / scale for value in values] if scale else values
    mean = (math.fsum(relative) / len(relative)) * scale
    error = (stdev(relative) / math.sqrt(len(relative))) * scale if critical is not None else None
    return _summary(mean, error, critical)


def _correlation(values, critical):
    count = len(values)
    if count == 1:
        joint, left, right = values[0]
        return _summary(joint - left * right, None, None)
    joint, left, right = map(math.fsum, zip(*values, strict=True))
    within_replica_products = math.fsum(a * b for _, a, b in values)

    # Products from independent trajectories estimate the product of the two
    # marginal means without correlating the two estimates from one short window.
    def connected(n, p, a, b, same_replica):
        return p / n - (a * b - same_replica) / (n * (n - 1))

    mean = connected(count, joint, left, right, within_replica_products)
    error = None
    if count >= 3:
        leave_one_out = [
            connected(count - 1, joint - p, left - a, right - b, within_replica_products - a * b)
            for p, a, b in values
        ]
        error = stdev(leave_one_out) * (count - 1) / math.sqrt(count)
    return _summary(mean, error, critical)


def aggregate_window(
    model, compiled, layout, duration, replicas, row_limit=None, *, row_offset=0, comparison_products=(),
):
    count = len(replicas)
    result = {"duration_s": duration, "replica_count": count}
    if not count:
        return result
    critical = float(t.ppf(0.975, count - 1)) if count > 1 else None
    coverage, pairs, fluxes, reservoir, gross = zip(*replicas, strict=True)
    stop = row_offset + row_limit if row_limit is not None else None
    if row_limit is not None:
        result["row_counts"] = {
            "coverage": len(layout.coverage),
            "pairs": len(pairs[0]),
            "event_fluxes": len(model.rules),
            "reservoir_fluxes": len(reservoir[0]),
        }
    result["coverage"] = [
        {"site_type": site_type, "state": state, **_estimate(list(values), critical)}
        for (site_type, state), values in islice(
            zip(layout.coverage, zip(*coverage, strict=True), strict=True), row_offset, stop
        )
    ]
    result["pairs"] = [
        {
            "edge_kind": group.kind,
            "edge_orientation": group.orientation,
            "left_type": group.left_type,
            "right_type": group.right_type,
            "left_state": a,
            "right_state": b,
            "directed_edge_count": group.directed_count,
            "probability": _estimate([row[index][0] for row in pairs], critical),
            "connected_correlation": _correlation([row[index] for row in pairs], critical),
        }
        for group, index, (a, b) in islice(
            (
                (group, index, cell)
                for group in layout.pair_groups
                for index, cell in enumerate(group.cells, start=group.start - len(layout.coverage))
            ),
            row_offset,
            stop,
        )
    ]
    result["event_fluxes"] = [
        {
            "rule_id": rule.id,
            "event_sampling": "observed"
            if any(row[index][0] or row[index][1] for row in fluxes)
            else "zero_events",
            **{
                field: _estimate(list(values), critical)
                for field, values in zip(
                    (
                        "forward_events",
                        "reverse_events",
                        "forward_events_per_s",
                        "reverse_events_per_s",
                        "net_events_per_s",
                    ),
                    zip(*(row[index] for row in fluxes), strict=True),
                    strict=True,
                )
            },
        }
        for index, rule in islice(enumerate(model.rules), row_offset, stop)
    ]
    names = list(islice(reservoir[0], row_offset, stop))
    if row_limit is not None and comparison_products:
        # Keep the requested page first. The spatial reducer also needs off-page
        # products, including their block errors. Never invent an unmapped flux.
        shown = set(names)
        names.extend(name for name in comparison_products if name in reservoir[0] and name not in shown)
    result["reservoir_fluxes"] = [
        {
            "reservoir": name,
            "molecules_per_s": _estimate([row[name] for row in reservoir], critical),
            "produced_molecules_per_s": _estimate([row[0][name] for row in gross], critical),
            "consumed_molecules_per_s": _estimate([row[1][name] for row in gross], critical),
            "tof_per_site_s": _estimate(
                [row[name] / compiled.tof_site_count for row in reservoir], critical
            ),
        }
        for name in names
    ]
    return result
