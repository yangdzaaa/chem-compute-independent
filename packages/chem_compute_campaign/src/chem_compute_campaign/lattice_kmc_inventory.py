"""Finite cell reservoirs for the integrated-hazard spatial direct method."""

import math
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Literal

from pydantic import Field
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .kinetic_handoff import Input, Name

TRACE_LIMIT = 256
HAZARD_METHOD = "piecewise_polynomial_integrated_propensity.v1"


@dataclass(frozen=True)
class Channel:
    start: int
    stop: int
    changes: dict[str, int]
    powers: dict[str, int]


def inventory_schedule(model, compiled):
    used = set()
    for rate in compiled.rates:
        used.update(rate.reservoir_change)
        for powers in rate.provenance.get("reservoir_activity_exponents", {}).values():
            used.update(powers)
    unknown = model.inventory.keys() - used
    if unknown:
        raise ValueError(f"lattice_inventory_unknown_reservoir:{','.join(sorted(unknown))}")
    boundaries = set()
    for name, spec in model.inventory.items():
        if spec.refill_stages:
            ends = [stage.end_time_s for stage in spec.refill_stages]
            if ends != sorted(set(ends)) or ends[-1] != model.end_time_s:
                raise ValueError(f"lattice_inventory_refill_end_times_must_cover_trajectory:{name}")
            boundaries.update(ends[:-1])
    return tuple(sorted(boundaries))


def _channels(compiled, reservoirs):
    stop = 0
    for rule_index, rate in enumerate(compiled.rates):
        start = stop
        while stop < len(compiled.instances) and compiled.instances[stop].rule_index == rule_index:
            stop += 1
        for sign, direction in ((1, "forward"), (-1, "reverse")):
            changes = {
                name: sign * value for name, value in rate.reservoir_change.items()
                if name in reservoirs
            }
            powers = rate.provenance.get("reservoir_activity_exponents", {}).get(direction)
            if powers is None:
                powers = {name: -value for name, value in changes.items() if value < 0}
            yield Channel(start, stop, changes, {
                name: power for name, power in powers.items() if name in reservoirs
            })


@lru_cache(maxsize=16)
def _quadrature(degree):
    points, weights = roots_legendre((degree + 2) // 2)
    return tuple(zip((points + 1) / 2, weights / 2, strict=True))


class Reservoirs:
    def __init__(self, specs, amounts, compiled):
        self.specs = specs
        self.amounts = amounts
        self.channels = tuple(_channels(compiled, specs))
        self.stage_ends = {
            name: tuple(stage.end_time_s for stage in spec.refill_stages[:-1])
            for name, spec in specs.items()
        }

    def phase(self, anchor, trees):
        feed = {
            name: spec.refill_stages[bisect_right(self.stage_ends[name], anchor)].refill_rate_per_s
            if spec.refill_stages else spec.refill_rate_per_s
            for name, spec in self.specs.items()
        }
        return Hazard(self, feed, trees)


class Hazard:
    """One occupancy and protocol phase, with elapsed time measured from its anchor."""

    def __init__(self, reservoirs, feed, trees):
        self.reservoirs = reservoirs
        self.feed = feed
        self.channels = []
        self.breakpoints = set()
        self.degree = 0
        for index, channel in enumerate(reservoirs.channels):
            coefficient = trees[index % 2].range_total(channel.start, channel.stop)
            if not coefficient:
                continue
            opening, closing = self._gate(channel)
            if opening >= closing:
                continue
            self.channels.append((index, coefficient, opening, closing))
            self.breakpoints.update((opening, closing))
            degree = 0
            for name, power in channel.powers.items():
                cap = reservoirs.specs[name].capacity
                if feed[name] and (cap is None or reservoirs.amounts[name] < cap):
                    degree += power
                    if cap is not None:
                        self.breakpoints.add((cap - reservoirs.amounts[name]) / feed[name])
            self.degree = max(degree, self.degree)
        self.breakpoints = tuple(sorted(time for time in self.breakpoints if 0 < time < math.inf))

    def _gate(self, channel):
        opening, closing = 0.0, math.inf
        for name, power in channel.powers.items():
            amount = self.reservoirs.amounts[name]
            if amount < power:
                feed = self.feed[name]
                cap = self.reservoirs.specs[name].capacity
                if not feed or (cap is not None and cap < power):
                    return math.inf, math.inf
                opening = max(opening, (power - amount) / feed)
        for name, delta in channel.changes.items():
            cap = self.reservoirs.specs[name].capacity
            if delta > 0 and cap is not None:
                space = cap - self.reservoirs.amounts[name] - delta
                if space < 0:
                    return math.inf, math.inf
                if self.feed[name]:
                    closing = min(closing, space / self.feed[name])
        return opening, closing

    def amount(self, name, elapsed):
        cap = self.reservoirs.specs[name].capacity
        added = self.feed[name] * elapsed
        value = self.reservoirs.amounts[name] + added
        return value if cap is None else min(value, cap)

    def amounts(self, elapsed):
        return {name: self.amount(name, elapsed) for name in self.reservoirs.specs}

    def factor(self, index, elapsed):
        powers = self.reservoirs.channels[index].powers
        try:
            value = math.prod(
                (max(power, self.amount(name, elapsed))
                 / self.reservoirs.specs[name].amount_per_activity) ** power
                for name, power in powers.items()
            )
        except OverflowError as exc:
            raise ValueError("lattice_inventory_activity_out_of_range") from exc
        if not 0 < value < math.inf:
            raise ValueError("lattice_inventory_activity_out_of_range")
        return value

    def rates(self, elapsed, rule=None):
        return [
            (index, coefficient * self.factor(index, elapsed))
            for index, coefficient, opening, closing in self.channels
            if opening <= elapsed < closing and (rule is None or index // 2 == rule)
        ]

    def total(self, elapsed, rule=None):
        total = math.fsum(rate for _, rate in self.rates(elapsed, rule))
        if not math.isfinite(total):
            raise ValueError("total_lattice_propensity_overflow")
        return total

    def _smooth_integral(self, start, end, rule):
        width = end - start
        if not width:
            return 0.
        if not self.degree:
            return width * self.total(start, rule)
        if self.degree <= 30:
            return width * math.fsum(
                weight * self.total(start + point * width, rule)
                for point, weight in _quadrature(self.degree)
            )
        value, error = quad(lambda time: self.total(time, rule), start, end,
                            epsabs=0, epsrel=1e-10)
        if not math.isfinite(value) or error > value * 1e-8:
            raise ValueError("lattice_inventory_hazard_integration_failed")
        return value

    def pieces(self, start, end):
        return pairwise((start, *(x for x in self.breakpoints if start < x < end), end))

    def integral(self, start, end, rule=None):
        if end <= start:
            return 0.
        return math.fsum(
            self._smooth_integral(left, right, rule) for left, right in self.pieces(start, end)
        )

    def event_elapsed(self, hazard, end):
        for left, right in self.pieces(0, end):
            if not self.degree:
                rate = self.total(left)
                if rate and hazard < rate * (right - left):
                    return left + hazard / rate
                hazard -= rate * (right - left)
                continue
            full = self._smooth_integral(left, right, None)
            if hazard < full:
                return brentq(
                    lambda time, start, target: self._smooth_integral(start, time, None) - target,
                    left, right, args=(left, hazard), xtol=math.ulp(0.0), maxiter=256,
                )
            hazard -= full
        return math.inf

    def choose(self, elapsed, uniform, trees):
        rates = [(index, rate) for index, rate in self.rates(elapsed) if rate]
        if not rates:
            raise ValueError("lattice_inventory_event_outside_active_interval")
        threshold = uniform * math.fsum(rate for _, rate in rates)
        selected = rates[-1]
        for candidate in rates[:-1]:
            if threshold < candidate[1]:
                selected = candidate
                break
            threshold -= candidate[1]
        index, rate = selected
        channel = self.reservoirs.channels[index]
        tree = trees[index % 2]
        node = tree.choose_range(channel.start, channel.stop, min(
            threshold / rate, math.nextafter(1., 0.)
        ))
        return tree.compiled.instances[node - tree.base], index, tree.sums[node]

    def terminal_zero_elapsed(self, elapsed):
        if any(opening > elapsed for _, _, opening, _ in self.channels):
            return None
        if any(closing > elapsed for _, _, _, closing in self.channels):
            return None
        return max((closing for _, _, _, closing in self.channels), default=0.)


class _AvailableEvent(Input):
    rule_id: Name
    direction: Literal["forward", "reverse"]
    total_propensity_s_inv: float = Field(gt=0)


class _InventoryEvent(Input):
    index: int
    time_s: float = Field(gt=0)
    rule_id: Name
    direction: Literal["forward", "reverse"]
    sites: list[Name] = Field(min_length=1, max_length=3)
    before: dict[Name, float]
    after: dict[Name, float]
    net_exchange: dict[Name, int]
    cumulative_exchange: dict[Name, int]
    rate_per_assignment_s_inv: float = Field(gt=0)
    available_events: list[_AvailableEvent] = Field(min_length=1)


def validate_inventory_history(record, model, compiled, sampling, site_indices):
    """Bind the bounded reservoir trace to actual channels and window counts.

    Surface-only moves do not appear here. Beyond TRACE_LIMIT only the total
    event counts and terminal reservoir balance can be checked.
    """
    error = "invalid_lattice_checkpoint_inventory_event"
    rules = {rule.id: i for i, rule in enumerate(model.rules)}
    expected = sum(
        row[2 * i] + row[2 * i + 1]
        for i, rate in enumerate(compiled.rates)
        if rate.reservoir_change.keys() & model.inventory.keys()
        for row in record.counts[:2]
    )
    if record.inventory_event_count != expected:
        raise ValueError(error)
    cumulative = dict.fromkeys(model.inventory, 0)
    previous = {name: spec.initial_amount for name, spec in model.inventory.items()}
    seen = {}
    last = 0.0
    for index, raw in enumerate(record.inventory_events):
        try:
            event = _InventoryEvent.model_validate(raw)
            rule = rules[event.rule_id]
            sites = tuple(site_indices[site] for site in event.sites)
        except (ValueError, KeyError) as exc:
            raise ValueError(error) from exc
        sign = 1 if event.direction == "forward" else -1
        changes = {
            name: sign * delta
            for name, delta in compiled.rates[rule].reservoir_change.items()
            if name in model.inventory
        }
        if (
            event.index != index or not last < event.time_s <= record.last_event_time_s
            or not changes or event.net_exchange != changes
            or event.before.keys() != model.inventory.keys() or event.after.keys() != model.inventory.keys()
            or not any(
                compiled.instances[i].rule_index == rule and compiled.instances[i].sites == sites
                for i in compiled.incident_instances[sites[0]]
            )
        ):
            raise ValueError(error)
        column = 2 * rule + int(sign == -1)
        for window in sampling.count_rows(event.time_s):
            key = (window, column)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > record.counts[window][column]:
                raise ValueError(error)
        available = {
            (row.rule_id, row.direction): row.total_propensity_s_inv
            for row in event.available_events
        }
        total = available.get((event.rule_id, event.direction), 0)
        if (
            len(available) != len(event.available_events)
            or any(name not in rules for name, _ in available)
            or (total < event.rate_per_assignment_s_inv and not math.isclose(
                total, event.rate_per_assignment_s_inv, rel_tol=1e-12
            ))
        ):
            raise ValueError(error)
        for name, spec in model.inventory.items():
            before, after = event.before[name], event.after[name]
            delta = changes.get(name, 0)
            cumulative[name] += delta
            cap = spec.capacity if spec.capacity is not None else math.inf
            # Refill is nonnegative. If no feed was declared, consecutive
            # reservoir events must share exactly the previous inventory.
            if (
                not previous[name] <= before <= cap or not 0 <= after <= cap
                or (not spec.refill_stages and not spec.refill_rate_per_s and previous[name] != before)
                or not math.isclose(before + delta, after, rel_tol=0, abs_tol=math.ulp(before))
            ):
                raise ValueError(error)
        if cumulative != event.cumulative_exchange:
            raise ValueError(error)
        last, previous = event.time_s, event.after


def closed_inventory_trace(model, compiled, record, metadata, name, source_ref):
    """Project the exact subset represented by the existing closed unit-exchange audit."""
    spec = model.inventory[name]
    channels = tuple(_channels(compiled, model.inventory))
    rules = [
        index for index, rate in enumerate(compiled.rates)
        if name in rate.reservoir_change or name in channels[2 * index].powers
        or name in channels[2 * index + 1].powers
    ]
    unknown = {"status": "unknown", "can_promote_to_success": False}
    if (
        spec.refill_rate_per_s or any(stage.refill_rate_per_s for stage in spec.refill_stages)
        or len(rules) != 1 or not spec.initial_amount.is_integer()
        or model.thermodynamics is not None
        or (model.network and model.network.potential_protocol is not None)
    ):
        return {**unknown, "reason": "closed_unit_exchange_requires_fixed_rates_and_no_feed"}
    rule_index, = rules
    rate = compiled.rates[rule_index]
    change = rate.reservoir_change.get(name)
    consume_index = 2 * rule_index + int(change == 1)
    release_index = consume_index ^ 1
    if abs(change or 0) != 1 or (
        channels[consume_index].powers != {name: 1} or channels[release_index].powers
    ) or not (rate.forward and rate.reverse):
        return {**unknown, "reason": "closed_unit_exchange_cannot_represent_coupled_propensity"}
    rule_id = model.rules[rule_index].id
    consumes_forward = consume_index % 2 == 0
    count = sum(row[2 * rule_index] + row[2 * rule_index + 1] for row in record.counts[:2])
    evidence = [
        {
            "index": index,
            "time_s": event["time_s"],
            "direction": "consume" if (event["direction"] == "forward") == consumes_forward else "release",
            "before_count": int(event["before"][name]),
            "after_count": int(event["after"][name]),
            "rate_per_assignment_s_inv": event["rate_per_assignment_s_inv"],
        }
        for index, event in enumerate(
            event for event in record.inventory_events if event["rule_id"] == rule_id
        )
    ]
    if not record.time_s:
        return {**unknown, "reason": "no_physical_observation_time"}
    return {
        "status": "ready" if len(evidence) == count else "unknown",
        "trace": {
            "basis": "closed_unit_exchange",
            "source_ref": source_ref,
            "evidence_kind": "producer_trace",
            "reservoir": name,
            "amount_per_activity": spec.amount_per_activity,
            "initial_count": int(spec.initial_amount),
            "end_time_s": record.time_s,
            "final_count": int(metadata["inventory"][name]),
            "event_count": count,
            "events_complete": len(evidence) == count,
            "consume_unit_activity_rate_s_inv": rate.forward if consumes_forward else rate.reverse,
            "release_rate_s_inv": rate.reverse if consumes_forward else rate.forward,
            "events": evidence,
        },
        "can_promote_to_success": False,
    }
