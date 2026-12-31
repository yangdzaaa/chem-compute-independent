"""Rejection-free spatial continuous-time Monte Carlo with resumable replicas."""

import math
from bisect import bisect_right
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from itertools import pairwise
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, PrivateAttr

from .kinetic_handoff import Input
from .lattice_kmc_backends import input_receipt, probe_backends
from .lattice_kmc_diagnostics import (
    DiagnosticHistory,
    Diagnostics,
    competition_report,
    coordination_report,
    diagnostic_digest,
    local_flux_report,
    prepare_diagnostics,
    record_event,
    validate_history,
)
from .lattice_kmc_interactions import compile_interactions, corrected_rate
from .lattice_kmc_inventory import (
    HAZARD_METHOD,
    TRACE_LIMIT,
    Reservoirs,
    closed_inventory_trace,
    inventory_schedule,
    validate_inventory_history,
)
from .lattice_kmc_model import (
    Model,
    PeriodicLattice,
    Positive,
    Seconds,
    Seed,
    canonical_json,
    compile_model,
    digest,
)
from .lattice_kmc_native import (
    NATIVE_CONTRACT,
    NativeCheckpoint,
    NativeEventPage,
    run_native_lattice,
)
from .lattice_kmc_observables import (
    Layout,
    Residence,
    aggregate_window,
    window_values,
)
from .lattice_kmc_products import ProductSelectivity, selectivity_report
from .lattice_kmc_protocol import compile_staged_rates
from .lattice_kmc_rate_study import RateStudy, RateStudyCheckpoint, run_rate_study
from .lattice_kmc_sampling import (
    ReviewTolerance,
    Sampling,
    block_errors,
    compare_windows,
    exposure_report,
)
from .lattice_kmc_size import SizeCheckpoint, SizeStudy, run_size_study

CHECKPOINT_VERSION = "chem.compute.lattice-kmc-checkpoint.v4"
INVENTORY_CHECKPOINT_VERSION = "chem.compute.lattice-kmc-checkpoint.v5"
RESULT_VERSION = "chem.compute.lattice-kmc-result.v1"
SOLVER = "direct-ssa.binary-sum-tree.v1"
WINDOWS = ("equilibration", "production")
Count = Annotated[int, Field(ge=0)]


class InventoryEventPage(Input):
    seed: Seed
    offset: Count = 0
    limit: Annotated[int, Field(ge=1, le=TRACE_LIMIT)] = 32


class Options(Input):
    # Internal reducer projection; never changes simulation, options schema or receipt.
    _comparison_products: tuple[str, ...] = PrivateAttr(default=())
    _bootstrap_exposure: bool = PrivateAttr(default=False)
    event_budget: Annotated[int, Field(ge=1, le=10_000_000)]
    stop_time_s: Positive | None = None
    rate_update: Literal["local", "full"] = "local"
    detail: Literal["compact", "summary", "replicas"] = "summary"
    row_limit: Annotated[int, Field(ge=1, le=256)] = 24
    row_offset: Annotated[int, Field(ge=0, le=1_000_000)] = 0
    include_checkpoint: bool = False
    sampling_tolerance: ReviewTolerance | None = None
    size_study: SizeStudy | None = None
    selectivity: ProductSelectivity | None = None
    diagnostics: Diagnostics | None = None
    rate_study: RateStudy | None = None
    backend_probe: bool = False
    backend: Literal["internal", "kmos", "kmcos"] = Field(
        default="internal",
        description="Native kmos/kmcos cross-checks are limited to small finite cells.",
    )
    native_event_page: NativeEventPage | None = None
    inventory_event_page: InventoryEventPage | None = None
    inventory_audit: str | None = None


class ReplicaCheckpoint(Input):
    seed: Seed
    time_s: Seconds
    last_event_time_s: Seconds
    pending_hazard: Positive | None
    state: list[str]
    residence: list[list[Seconds]] = Field(min_length=2, max_length=66)
    counts: list[list[Count]] = Field(min_length=2, max_length=66)
    exposure: list[list[Seconds]] = Field(min_length=2, max_length=66)
    first_hits: list[list[Seconds | None]] = Field(min_length=2, max_length=66)
    event_count: Count
    inventory_event_count: Count = 0
    rng_state: str
    rng_increment: str
    diagnostics: DiagnosticHistory | None = None
    inventory: dict[str, float] = Field(default_factory=dict)
    inventory_time_s: Seconds = 0.0
    inventory_feed: dict[str, Seconds] = Field(default_factory=dict)
    inventory_cumulative_exchange: dict[str, int] = Field(default_factory=dict)
    inventory_events: list[dict] = Field(default_factory=list, max_length=TRACE_LIMIT)


class Checkpoint(Input):
    contract_version: Literal[CHECKPOINT_VERSION, INVENTORY_CHECKPOINT_VERSION]
    solver: Literal[SOLVER]
    input_sha256: str
    replicas: list[ReplicaCheckpoint]
    payload_sha256: str


def lattice_kmc_schema() -> dict:
    """Serialisable schemas for the model, run options and checkpoint."""
    return {
        "document": Model.model_json_schema(),
        "options": Options.model_json_schema(),
        "checkpoint": Checkpoint.model_json_schema(),
        "size_checkpoint": SizeCheckpoint.model_json_schema(),
        "rate_study_checkpoint": RateStudyCheckpoint.model_json_schema(),
        "native_checkpoint": NativeCheckpoint.model_json_schema(),
        "result_contract_version": RESULT_VERSION,
        "native_result_contract_version": NATIVE_CONTRACT,
        "backend_capabilities": probe_backends(),
    }


class _PropensityTree:
    """Fixed reduction order, so a local update yields the full rebuild's sums."""

    def __init__(self, compiled, state, update, interactions=None, rates=None, *, direction=None):
        self.compiled = compiled
        self.state = state
        self.update = update
        self.interactions = interactions
        self.rates = compiled.rates if rates is None else rates
        self.direction = direction
        self.base = 1 << (len(compiled.instances) - 1).bit_length()
        self.sums = [0.0] * (2 * self.base)
        self.evaluations = 0
        self.rebuild()

    def forward(self, instance):
        return all(
            self.state[site] == state
            for site, state in zip(instance.sites, instance.before, strict=True)
        )

    def evaluate(self, index):
        self.evaluations += 1
        instance = self.compiled.instances[index]
        rate = self.rates[instance.rule_index]
        forward = self.forward(instance)
        if self.direction is not None and forward != self.direction:
            return 0.0
        if not forward and not all(
            self.state[site] == state
            for site, state in zip(instance.sites, instance.after, strict=True)
        ):
            return 0.0
        base = rate.forward if forward else rate.reverse
        if base and self.interactions is not None:
            correction = self.interactions.corrections[index]
            if correction is not None:
                factor = correction.forward_factor if forward else correction.reverse_factor
                base = corrected_rate(base, factor, correction.delta(self.state))
        return base

    @property
    def total(self):
        total = self.sums[1]
        if not math.isfinite(total):
            raise ValueError("total_lattice_propensity_overflow")
        return total

    def rebuild(self):
        for index in range(len(self.compiled.instances)):
            self.sums[self.base + index] = self.evaluate(index)
        for parent in range(self.base - 1, 0, -1):
            self.sums[parent] = self.sums[parent * 2] + self.sums[parent * 2 + 1]

    def refresh(self, sites):
        if self.update == "full":
            self.rebuild()
            return
        indices = {event for site in sites for event in self.compiled.incident_instances[site]}
        if self.interactions is not None:
            for site in sites:
                indices.update(self.interactions.dependent_events.get(site, ()))
        nodes = set()
        for index in indices:
            node = self.base + index
            value = self.evaluate(index)
            if value == self.sums[node]:
                continue
            self.sums[node] = value
            if node > 1:
                nodes.add(node // 2)
        while nodes:
            parents = set()
            for node in nodes:
                value = self.sums[node * 2] + self.sums[node * 2 + 1]
                if value != self.sums[node]:
                    self.sums[node] = value
                    if node > 1:
                        parents.add(node // 2)
            nodes = parents

    def _range_nodes(self, start, stop):
        start += self.base
        stop += self.base
        head, tail = [], []
        while start < stop:
            if start & 1:
                head.append(start)
                start += 1
            if stop & 1:
                stop -= 1
                tail.append(stop)
            start //= 2
            stop //= 2
        return (*head, *reversed(tail))

    def range_total(self, start, stop):
        """Propensity of all embeddings for one contiguous event rule."""
        return math.fsum(self.sums[node] for node in self._range_nodes(start, stop))

    def choose_range(self, start, stop, uniform):
        nodes = [node for node in self._range_nodes(start, stop) if self.sums[node]]
        threshold = uniform * math.fsum(self.sums[node] for node in nodes)
        for node in nodes[:-1]:
            if threshold < self.sums[node]:
                return self._choose_leaf(node, threshold)
            threshold -= self.sums[node]
        return self._choose_leaf(nodes[-1], threshold)

    def choose(self, uniform):
        return self.compiled.instances[self._choose_leaf(1, uniform * self.total) - self.base]

    def _choose_leaf(self, node, threshold):
        while node < self.base:
            threshold = min(threshold, math.nextafter(self.sums[node], 0))
            node *= 2
            left = self.sums[node]
            if threshold >= left:
                node += 1
                threshold -= left
        return node


def _bit_generator(seed, record):
    generator = np.random.PCG64(seed)
    if record is not None:
        values = {}
        for key, value in (("state", record.rng_state), ("inc", record.rng_increment)):
            if len(value) != 32 or any(char not in "0123456789abcdef" for char in value):
                raise ValueError("invalid_lattice_checkpoint_rng")
            values[key] = int(value, 16)
        if values["inc"] != generator.state["state"]["inc"]:
            raise ValueError("invalid_lattice_checkpoint_rng")
        generator.state = {
            "bit_generator": "PCG64",
            "state": values,
            "has_uint32": 0,
            "uinteger": 0,
        }
    return generator


def _initial_record(seed, initial, compiled, layout, sampling, tracked):
    bits = _bit_generator(seed, None).state["state"]
    return ReplicaCheckpoint(
        seed=seed,
        time_s=0.0,
        last_event_time_s=0.0,
        pending_hazard=None,
        state=initial.copy(),
        residence=[[0.0] * layout.size for _ in range(sampling.row_count)],
        counts=[[0] * (2 * len(compiled.rates)) for _ in range(sampling.row_count)],
        exposure=[[0.0] * len(tracked) for _ in range(sampling.row_count)],
        first_hits=[[None] * len(tracked) for _ in range(sampling.row_count)],
        event_count=0,
        inventory_event_count=0,
        rng_state=format(bits["state"], "032x"),
        rng_increment=format(bits["inc"], "032x"),
        inventory={},
        inventory_cumulative_exchange={},
    )


def _load_checkpoint(
    value, fingerprint, model, initial, compiled, layout, sampling, tracked, boundaries
):
    version = INVENTORY_CHECKPOINT_VERSION if model.inventory else CHECKPOINT_VERSION
    if isinstance(value, dict) and value.get("contract_version") != version:
        raise ValueError(
            "lattice_checkpoint_version_mismatch_rerun_original_document_without_checkpoint"
        )
    checkpoint = Checkpoint.model_validate(value)
    if checkpoint.payload_sha256 != digest(_checkpoint_payload(checkpoint)):
        raise ValueError("lattice_checkpoint_integrity_mismatch")
    if checkpoint.input_sha256 != fingerprint:
        raise ValueError("lattice_checkpoint_model_mismatch")
    if [record.seed for record in checkpoint.replicas] != model.seeds:
        raise ValueError("lattice_checkpoint_replica_mismatch")
    groups = [(group.start, len(group.cells), group.directed_count) for group in layout.pair_groups]
    coverage_cells = Counter(kind for kind, _ in layout.coverage)
    start = 0
    for site_type, count in compiled.site_counts.items():
        cells = coverage_cells[site_type]
        groups.append((start, cells, count))
        start += cells
    site_indices = {site.id: i for i, site in enumerate(compiled.sites)} if model.inventory else {}
    for record in checkpoint.replicas:
        if not record.last_event_time_s <= record.time_s <= model.end_time_s:
            raise ValueError("invalid_lattice_checkpoint_time")
        if not (
            len(record.state) == len(compiled.sites)
            and all(
                state in model.site_types[site.site_type]
                for state, site in zip(record.state, compiled.sites, strict=True)
            )
            and len(record.residence)
            == len(record.counts)
            == len(record.exposure)
            == len(record.first_hits)
            == sampling.row_count
            and all(len(row) == len(tracked) for row in record.exposure)
            and all(len(row) == len(tracked) for row in record.first_hits)
            and all(len(row) == layout.size for row in record.residence)
            and all(len(row) == 2 * len(compiled.rates) for row in record.counts)
            and record.event_count == sum(map(sum, record.counts[:2]))
            and (
                sampling.row_count == 2
                or all(
                    sum(block[i] for block in record.counts[2:]) == count
                    for i, count in enumerate(record.counts[1])
                )
            )
        ):
            raise ValueError("invalid_lattice_checkpoint_observables")
        anchor = _anchor(boundaries, record.time_s, record.last_event_time_s)
        _check_inventory_checkpoint(record, model, compiled, anchor, sampling, site_indices)
        _check_checkpoint_history(record, model, initial, compiled, sampling, groups, anchor)
        for index, (start_s, end_s) in enumerate(sampling.windows()):
            counts = record.counts[index]
            last_in_window = record.event_count and start_s <= record.last_event_time_s < end_s
            if last_in_window and not any(counts):
                raise ValueError("lattice_checkpoint_last_event_missing")
            # With one event the tracked rule's first hit is the stored clock
            # itself, including in a block nested in the production window.
            single_last = last_in_window and sum(counts) == 1
            for column, (rule, _, _) in enumerate(tracked):
                time = record.first_hits[index][column]
                occurred = bool(counts[2 * rule] or counts[2 * rule + 1])
                if occurred != (time is not None) or (
                    time is not None
                    and (
                        not (start_s <= time < end_s and 0 < time <= record.last_event_time_s)
                        or (single_last and time != record.last_event_time_s)
                    )
                ):
                    raise ValueError("lattice_checkpoint_first_hit_mismatch")
        if sampling.boundaries:
            for total, *blocks in zip(record.first_hits[1], *record.first_hits[2:], strict=True):
                if total != min((value for value in blocks if value is not None), default=None):
                    raise ValueError("lattice_checkpoint_first_hit_block_partition_mismatch")
    return checkpoint.replicas


def _checkpoint_payload(checkpoint):
    payload = checkpoint.model_dump(exclude={"payload_sha256"})
    for record in payload["replicas"]:
        if record["diagnostics"] is None:
            record.pop("diagnostics")
        if checkpoint.contract_version == CHECKPOINT_VERSION:
            record.pop("inventory_event_count", None)
            record.pop("inventory_cumulative_exchange", None)
            if not record["inventory_feed"]:
                record.pop("inventory_feed")
    return payload


def _save_checkpoint(records, fingerprint):
    version = INVENTORY_CHECKPOINT_VERSION if records[0].inventory else CHECKPOINT_VERSION
    payload = _checkpoint_payload(
        Checkpoint(
            contract_version=version,
            solver=SOLVER,
            input_sha256=fingerprint,
            replicas=records,
            payload_sha256="",
        )
    )
    return {**payload, "payload_sha256": digest(payload)}


def _check_checkpoint_history(record, model, initial, compiled, sampling, groups, anchor):
    if not record.event_count and (record.last_event_time_s != 0 or record.state != initial):
        raise ValueError("invalid_lattice_checkpoint_initial_history")
    if record.event_count and not 0 < record.last_event_time_s < sampling.end:
        raise ValueError("invalid_lattice_checkpoint_time")
    if record.event_count:
        inventory = Counter(
            (site.site_type, state) for site, state in zip(compiled.sites, initial, strict=True)
        )
        final = Counter(
            (site.site_type, state)
            for site, state in zip(compiled.sites, record.state, strict=True)
        )
        # Check every disjoint sampling window, not just the endpoint. An
        # impossible early deficit can cancel in the total production count.
        windows = [record.counts[0], *record.counts[2:]] if sampling.boundaries else record.counts
        for row in windows:
            for index, rule in enumerate(model.rules):
                net = row[2 * index] - row[2 * index + 1]
                if net:
                    for role in rule.roles:
                        inventory[role.site_type, role.before] -= net
                        inventory[role.site_type, role.after] += net
            if any(count < 0 for count in inventory.values()):
                raise ValueError("lattice_checkpoint_state_inventory_mismatch")
        if inventory != final:
            raise ValueError("lattice_checkpoint_state_inventory_mismatch")
    if record.last_event_time_s < sampling.equilibration and any(record.counts[1]):
        raise ValueError("lattice_checkpoint_counts_ahead_of_clock")
    for start, counts in zip(sampling.boundaries[:-1], record.counts[2:], strict=True):
        if start > record.last_event_time_s and any(counts):
            raise ValueError("lattice_checkpoint_counts_ahead_of_clock")
    durations = dict(sampling.spans(0.0, anchor))
    for index, row in enumerate(record.residence):
        for start, size, denominator in groups:
            actual = math.fsum(value / denominator for value in row[start : start + size])
            if not math.isclose(actual, durations.get(index, 0.0), rel_tol=1e-7):
                raise ValueError("lattice_checkpoint_residence_time_mismatch")
        if not durations.get(index, 0.0) and any(record.exposure[index]):
            raise ValueError("lattice_checkpoint_exposure_time_mismatch")
    if sampling.boundaries:
        for table, diagnostic in ((record.residence, "residence"), (record.exposure, "exposure")):
            for total, *blocks in zip(table[1], *table[2:], strict=True):
                if not math.isclose(
                    total, math.fsum(blocks), rel_tol=1e-7, abs_tol=math.ulp(0.0) * 66
                ):
                    raise ValueError(f"lattice_checkpoint_{diagnostic}_block_partition_mismatch")


def _accumulate_exposure(row, rates, duration):
    for index, rate in enumerate(rates):
        row[index] += rate * duration
        if not math.isfinite(row[index]):
            raise ValueError("lattice_compensator_out_of_range")


def _inventory_window_report(model, compiled, records, row_index):
    values = []
    for record in records:
        counts = record.counts[row_index]
        net = Counter()
        for rule_index, rate in enumerate(compiled.rates):
            change = counts[2 * rule_index] - counts[2 * rule_index + 1]
            for name, stoichiometry in rate.reservoir_change.items():
                net[name] += change * stoichiometry
        values.append(dict(sorted(net.items())))
    names = sorted(model.inventory)
    mean = {
        name: math.fsum(row.get(name, 0) / len(values) for row in values)
        for name in names
    }
    return {
        "basis": "accepted_reservoir_changing_events",
        "unit": "particles_per_simulated_cell",
        "reservoirs": names,
        "per_replica_net_exchange": values,
        "mean_net_exchange": mean,
        "deterministic_feed_reported_separately": True,
    }


def _anchor(boundaries, time, last_event):
    stage = bisect_right(boundaries, time)
    return max(last_event, boundaries[stage - 1]) if stage else last_event


def _check_inventory_checkpoint(record, model, compiled, anchor, sampling, site_indices):
    if not model.inventory:
        if (
            record.inventory or record.inventory_feed or record.inventory_events
            or record.inventory_time_s or record.inventory_event_count
            or record.inventory_cumulative_exchange
        ):
            raise ValueError("invalid_lattice_checkpoint_inventory")
        return
    if (
        record.inventory.keys() != model.inventory.keys()
        or record.inventory_feed.keys() != model.inventory.keys()
        or record.inventory_cumulative_exchange.keys() != model.inventory.keys()
        or record.inventory_time_s != anchor
        or record.inventory_event_count > record.event_count
        or len(record.inventory_events) != min(record.inventory_event_count, TRACE_LIMIT)
        or any(not 0 <= amount <= (model.inventory[name].capacity or math.inf)
               for name, amount in record.inventory.items())
    ):
        raise ValueError("invalid_lattice_checkpoint_inventory")
    validate_inventory_history(record, model, compiled, sampling, site_indices)
    balance = _inventory_balance(
        record, model, compiled, record.inventory, record.inventory_feed
    )
    if any(
        record.inventory_cumulative_exchange[name] != row["net_event_change"]
        for name, row in balance.items()
    ):
        raise ValueError("invalid_lattice_checkpoint_inventory_cumulative_exchange")


def _inventory_balance(record, model, compiled, amounts, supplied):
    changes = Counter()
    for index, rate in enumerate(compiled.rates):
        net = sum(row[2 * index] - row[2 * index + 1] for row in record.counts[:2])
        for name, delta in rate.reservoir_change.items():
            changes[name] += net * delta
    rows = {}
    for name, spec in model.inventory.items():
        delta = changes[name]
        residual = math.fsum((amounts[name], -spec.initial_amount, -supplied[name], -delta))
        scale = max(amounts[name], spec.initial_amount, supplied[name], abs(delta))
        if not math.isfinite(residual) or abs(residual) > 1e-9 * scale:
            raise ValueError(f"lattice_inventory_balance_mismatch:{name}")
        rows[name] = {
            "initial_amount": spec.initial_amount, "final_amount": amounts[name],
            "source": spec.source, "amount_per_activity": spec.amount_per_activity,
            "integrated_feed_amount": supplied[name], "net_event_change": delta,
            "balance_residual": residual,
        }
    return rows


def _inventory_event(
    record, model, compiled, phase, index, time, elapsed, instance, direction, coefficient,
    account_feed,
):
    before = phase.amounts(elapsed)
    after = before.copy()
    channel = phase.reservoirs.channels[direction]
    for name, delta in channel.changes.items():
        cap = model.inventory[name].capacity
        amount = before[name] + delta
        if amount < -math.ulp(before[name]) or (
            cap is not None and amount > cap + math.ulp(cap)
        ):
            raise ValueError(f"lattice_inventory_event_outside_bounds:{name}")
        after[name] = max(0., amount) if cap is None else min(cap, max(0., amount))
    if channel.changes and index < TRACE_LIMIT:
        next_cumulative = record.inventory_cumulative_exchange.copy()
        for name, delta in channel.changes.items():
            next_cumulative[name] += delta
        available = [
            {
                "rule_id": model.rules[column // 2].id,
                "direction": "reverse" if column % 2 else "forward",
                "total_propensity_s_inv": rate,
            }
            for column, rate in phase.rates(elapsed) if rate
        ]
        record.inventory_events.append({
            "index": index,
            "time_s": time,
            "rule_id": model.rules[instance.rule_index].id,
            "direction": "reverse" if direction % 2 else "forward",
            "sites": [compiled.sites[site].id for site in instance.sites],
            "before": before,
            "after": after,
            "net_exchange": channel.changes.copy(),
            "cumulative_exchange": next_cumulative,
            "rate_per_assignment_s_inv": (
                coefficient * phase.factor(direction, elapsed)
            ),
            "available_events": available,
        })
    if channel.changes:
        for name, delta in channel.changes.items():
            record.inventory_cumulative_exchange[name] += delta
        record.inventory_event_count += 1
    account_feed(before, time)
    record.inventory.update(after)


def _advance(
    model, compiled, layout, sampling, interactions, tracked, options, record, horizon,
    diagnostics, protocol, boundaries,
):
    generator = np.random.Generator(_bit_generator(record.seed, record))
    residence = Residence(layout, compiled, record.state)
    anchor = _anchor(boundaries, record.time_s, record.last_event_time_s)
    stage = bisect_right(boundaries, record.time_s)
    rates = protocol.rates[protocol.stage_at(anchor)] if protocol else compiled.rates
    trees = tuple(
        _PropensityTree(
            compiled, record.state, options.rate_update, interactions, rates, direction=direction,
        )
        for direction in ((True, False) if model.inventory else (None,))
    )
    propensities = trees[0]
    reservoirs = None
    if model.inventory:
        if not record.inventory:
            record.inventory = {name: spec.initial_amount for name, spec in model.inventory.items()}
            record.inventory_feed = dict.fromkeys(model.inventory, 0.)
            record.inventory_cumulative_exchange = dict.fromkeys(model.inventory, 0)
        elif not record.inventory_cumulative_exchange:
            record.inventory_cumulative_exchange = {
                name: record.inventory[name]
                - model.inventory[name].initial_amount
                - record.inventory_feed.get(name, 0.0)
                for name in model.inventory
            }
        reservoirs = Reservoirs(model.inventory, record.inventory, compiled)
    phase = reservoirs.phase(anchor, trees) if reservoirs else None
    start_total = phase.total(record.time_s - anchor) if phase else propensities.total
    phase_can_evolve = bool(phase.channels) if phase else bool(start_total)
    if horizon < record.time_s:
        raise ValueError("stop_time_precedes_lattice_checkpoint")
    if not phase_can_evolve and record.pending_hazard is not None:
        raise ValueError("lattice_checkpoint_hazard_in_absorbing_state")
    if phase_can_evolve and record.time_s > anchor and record.pending_hazard is None:
        raise ValueError("lattice_checkpoint_missing_pending_hazard")
    used = 0
    tracked_columns = {rule: column for column, (rule, _, _) in enumerate(tracked)}

    def tracked_rates():
        return [propensities.range_total(start, stop) for _, start, stop in tracked] if not phase else None

    def observe_row(end, index, duration, residence_row, exposure_row, rates):
        residence.accumulate(residence_row, duration)
        if rates is not None:
            _accumulate_exposure(exposure_row, rates, duration)
        elif duration and tracked:
            lower, upper = sample_windows[index]
            integrals = (
                phase.integral(max(anchor, lower) - anchor, min(end, upper) - anchor, rule)
                for rule, _, _ in tracked
            )
            _accumulate_exposure(exposure_row, integrals, 1.)

    def close_residence(end):
        rates = tracked_rates()
        for index, duration in sampling.spans(anchor, end):
            observe_row(end, index, duration, record.residence[index], record.exposure[index], rates)

    def account_feed(before, end):
        for name, amount in before.items():
            record.inventory_feed[name] += amount - record.inventory[name]
        record.inventory.update(before)
        record.inventory_time_s = end

    sample_windows = sampling.windows()
    while record.time_s < horizon:
        boundary = boundaries[stage] if stage < len(boundaries) else math.inf
        phase_end = min(boundary, model.end_time_s)
        active = phase.channels if phase else propensities.total
        if active and record.pending_hazard is None:
            hazard = 0.0
            while not hazard:
                hazard = -math.log1p(-generator.random())
            record.pending_hazard = hazard
        if not active:
            elapsed = math.inf
        elif phase:
            elapsed = phase.event_elapsed(record.pending_hazard, phase_end - anchor)
        else:
            elapsed = record.pending_hazard / active
        event_time = anchor + elapsed
        if event_time <= anchor:
            raise ValueError("lattice_clock_precision_exhausted")
        if event_time < record.time_s:
            raise ValueError("lattice_checkpoint_skipped_pending_event")
        if boundary <= horizon and event_time >= boundary:
            close_residence(boundary)
            if phase:
                account_feed(phase.amounts(boundary - anchor), boundary)
            record.time_s = anchor = boundary
            # Survival to a deterministic switch leaves a unit exponential
            # residual hazard. Redraw only at a physical switch, never a stop.
            record.pending_hazard = None
            stage += 1
            new_rates = protocol.rates[protocol.stage_at(anchor)] if protocol else rates
            if new_rates is not rates:
                for tree in trees:
                    tree.rates = new_rates
                    tree.rebuild()
                rates = new_rates
            if reservoirs:
                phase = reservoirs.phase(anchor, trees)
            continue
        if event_time >= horizon:
            record.time_s = horizon
            break
        if used == options.event_budget:
            break
        uniform = generator.random()
        close_residence(event_time)
        if phase:
            instance, direction, coefficient = phase.choose(elapsed, uniform, trees)
            forward = direction % 2 == 0
            event_index = record.inventory_event_count
            _inventory_event(
                record, model, compiled, phase, event_index, event_time, elapsed,
                instance, direction, coefficient, account_feed,
            )
        else:
            instance = propensities.choose(uniform)
            forward = propensities.forward(instance)
        tracked_column = tracked_columns.get(instance.rule_index)
        rows = sampling.count_rows(event_time)
        if record.diagnostics is not None:
            record_event(
                record.diagnostics,
                rows,
                event_time,
                instance,
                forward,
                record.state,
                compiled,
                diagnostics,
            )
        for index in rows:
            record.counts[index][2 * instance.rule_index + int(not forward)] += 1
            if tracked_column is not None and record.first_hits[index][tracked_column] is None:
                record.first_hits[index][tracked_column] = event_time
        residence.update(instance.sites, instance.after if forward else instance.before)
        for tree in trees:
            tree.refresh(instance.changed_sites)
        record.time_s = record.last_event_time_s = anchor = event_time
        record.pending_hazard = None
        used += 1
        if reservoirs:
            phase = reservoirs.phase(anchor, trees)
    record.event_count += used
    bits = generator.bit_generator.state["state"]
    record.rng_state = format(bits["state"], "032x")
    record.rng_increment = format(bits["inc"], "032x")
    elapsed = record.time_s - anchor
    total = phase.total(elapsed) if phase else propensities.total
    absorbed_at = None
    if phase and stage == len(boundaries):
        terminal_zero = phase.terminal_zero_elapsed(elapsed)
        if terminal_zero is not None:
            absorbed_at = anchor + terminal_zero
    elif not phase and not total:
        absorbed_at = (
            protocol.terminal_zero_start(compiled, record.state, record.time_s, record.last_event_time_s)
            if protocol else record.last_event_time_s
        )
    values = [None] * sampling.row_count
    exposure = [row.copy() for row in record.exposure]
    open_spans = dict(sampling.spans(anchor, record.time_s))
    observation_rates = tracked_rates()
    for index, duration in sampling.spans(0.0, record.time_s):
        integrated = record.residence[index].copy()
        observe_row(record.time_s, index, open_spans.get(index, 0.), integrated,
                    exposure[index], observation_rates)
        values[index] = window_values(layout, compiled, duration, integrated, record.counts[index])
    inventory_metadata = {}
    if phase:
        amounts = phase.amounts(elapsed)
        feed = {
            name: record.inventory_feed[name] + (amounts[name] - amount)
            for name, amount in record.inventory.items()
        }
        inventory_metadata = {
            "inventory": amounts,
            "inventory_balance": _inventory_balance(record, model, compiled, amounts, feed),
            "inventory_cumulative_exchange": record.inventory_cumulative_exchange.copy(),
            "inventory_event_count": record.inventory_event_count,
            "inventory_trace_count": len(record.inventory_events),
            "inventory_trace_truncated": record.inventory_event_count > len(record.inventory_events),
            **({"inventory_events": record.inventory_events} if options.detail == "replicas" else {}),
        }
    return (
        values,
        exposure,
        {
            "seed": record.seed,
            "trajectory_time_s": record.time_s,
            "events_total": record.event_count,
            "events_this_call": used,
            "propensity_evaluations_this_call": sum(tree.evaluations for tree in trees),
            "starting_total_propensity_s_inv": start_total,
            "final_total_propensity_s_inv": total,
            "absorbed_at_s": absorbed_at,
            **inventory_metadata,
            "stop_reason": (
                "event_budget"
                if record.time_s < horizon
                else "end_time"
                if horizon == model.end_time_s
                else "stop_time"
            ),
        },
    )


@lru_cache(maxsize=2)
def _prepare(canonical_document):
    model = Model.model_validate_json(canonical_document)
    compiled = compile_model(model)
    layout = Layout.build(model, compiled)
    sampling = Sampling.build(model)
    counts = Counter(instance.rule_index for instance in compiled.instances)
    tracked = []
    start = 0
    tracked_ids = set(model.track_exposure)
    for index, rule in enumerate(model.rules):
        stop = start + counts[index]
        if rule.id in tracked_ids:
            tracked.append((index, start, stop))
        start = stop
    interactions = compile_interactions(model, compiled)
    protocol = compile_staged_rates(model, compiled.rates, interactions)
    return compiled, layout, sampling, interactions, tracked, counts, protocol


def run_lattice_kmc(document: dict, *, options: dict, checkpoint: dict | None = None) -> dict:
    """Run a bounded segment from scratch or from a JSON-roundtripped checkpoint.

    Event budgets apply independently on each call to each trajectory. The absolute
    equilibration and production windows live in the model; endpoint events at the
    stop time belong to the next segment, if any. Partial windows are visible in
    replica detail, while ensemble statistics require complete prescribed windows.
    """
    model = Model.model_validate(document)
    controls = Options.model_validate(options)
    if controls.row_offset and controls.detail != "compact":
        raise ValueError("lattice_row_offset_requires_compact_detail")
    if controls.inventory_event_page or controls.inventory_audit:
        if not model.inventory:
            raise ValueError("lattice_inventory_detail_requires_finite_inventory")
        if controls.size_study or controls.rate_study:
            raise ValueError("lattice_inventory_detail_requires_single_model_run")
        if controls.inventory_event_page and controls.inventory_event_page.seed not in model.seeds:
            raise ValueError("lattice_inventory_event_page_unknown_seed")
        if controls.inventory_audit and controls.inventory_audit not in model.inventory:
            raise ValueError("lattice_inventory_audit_unknown_reservoir")
    if controls.backend != "internal":
        return run_native_lattice(model, controls, checkpoint)
    if controls.native_event_page is not None:
        raise ValueError("lattice_native_event_page_requires_native_backend")
    if controls.rate_study is not None:
        return run_rate_study(model, controls, checkpoint, _run_single)
    if controls.size_study is not None:
        return run_size_study(model, controls, checkpoint, _run_single, _compact)
    return _run_single(model, controls, checkpoint)


def _run_single(
    model, controls, checkpoint, *, coverage_probe=None, exposure_probe=None, advance=True
):
    horizon = controls.stop_time_s if controls.stop_time_s is not None else model.end_time_s
    if horizon > model.end_time_s:
        raise ValueError("stop_time_exceeds_lattice_end_time")
    normalized = model.model_dump(mode="json")
    diagnostic_options = controls.diagnostics
    # A rate-study child returns only its probe and checkpoint. Avoid expanding
    # all sibling networks and probing optional backends for an unused receipt.
    if coverage_probe is None:
        backend_capabilities = probe_backends() if controls.backend_probe else None
        receipt = input_receipt(
            normalized, controls.model_dump(mode="json"),
            backend_capabilities=backend_capabilities,
        )
        fingerprint = receipt["model_input_sha256"]
    if coverage_probe is not None or diagnostic_options is not None:
        fingerprint = diagnostic_digest(model, diagnostic_options)
    if len(set(model.seeds)) != len(model.seeds):
        raise ValueError("replica_seeds_must_be_unique")
    normalized["seeds"] = [0]
    overrides = {}
    if isinstance(model.lattice, PeriodicLattice) and all(
        site.initial in model.site_types.get(site.site_type, ()) for site in model.lattice.basis
    ):
        # Seeds and initial overrides do not change the compiled topology.
        overrides = model.lattice.initial_overrides
        normalized["lattice"]["initial_overrides"] = {}
    compiled, layout, sampling, interactions, tracked, instances_by_rule, protocol = _prepare(
        canonical_json(normalized)
    )
    refill_boundaries = inventory_schedule(model, compiled) if model.inventory else ()
    boundaries = tuple(sorted(set(refill_boundaries).union(protocol.boundaries if protocol else ())))
    if (
        len(model.seeds)
        * sampling.row_count
        * (layout.size + 2 * len(compiled.rates) + 2 * len(tracked))
        > 4_000_000
    ):
        raise ValueError("lattice_replica_observation_storage_limit_exceeded")
    initial = []
    unmatched = set(overrides)
    for site in compiled.sites:
        state = site.initial
        if site.id in overrides:
            state = overrides[site.id]
            if state not in model.site_types[site.site_type]:
                raise ValueError(f"undeclared_lattice_site_type_or_state:{site.id}")
            unmatched.remove(site.id)
        initial.append(state)
    if unmatched:
        raise ValueError("unknown_initial_override_site")
    definition = controls.selectivity
    prepared_diagnostics = prepare_diagnostics(model, compiled, diagnostic_options)
    if diagnostic_options and diagnostic_options.coordination:
        coordination_report(diagnostic_options.coordination, model, compiled, layout)
    if definition is not None:
        reservoirs = {name for rate in compiled.rates for name in rate.reservoir_change}
        unknown = definition.products.keys() - reservoirs
        if unknown:
            raise ValueError(f"lattice_selectivity_unknown_reservoirs:{','.join(sorted(unknown))}")
    if controls.sampling_tolerance is not None and not sampling.boundaries:
        raise ValueError("lattice_sampling_tolerance_requires_production_blocks")
    driven_production = protocol and any(
        boundary > model.equilibration_s for boundary in protocol.boundaries
    )
    if driven_production and controls.sampling_tolerance is not None:
        raise ValueError("lattice_steady_sampling_tolerance_requires_constant_production_potential")
    driven_inventory = any(
        spec.refill_rate_per_s or any(
            stage.end_time_s > model.equilibration_s and stage.refill_rate_per_s
            for stage in spec.refill_stages
        )
        for spec in model.inventory.values()
    )
    if driven_inventory and controls.sampling_tolerance is not None:
        raise ValueError("lattice_steady_sampling_tolerance_requires_no_production_refill")
    row_limit = controls.row_limit if controls.detail == "compact" else None
    row_offset = controls.row_offset
    page = slice(row_offset, row_offset + row_limit) if row_limit is not None else slice(None)
    records = (
        [
            _initial_record(seed, initial, compiled, layout, sampling, tracked)
            for seed in model.seeds
        ]
        if checkpoint is None
        else _load_checkpoint(
            checkpoint, fingerprint, model, initial, compiled, layout, sampling, tracked, boundaries
        )
    )
    if diagnostic_options is not None:
        for record in records:
            if checkpoint is None:
                record.diagnostics = DiagnosticHistory(
                    first=[None] * sampling.row_count,
                    local_matches=[
                        [0] * len(diagnostic_options.local_flux) for _ in range(sampling.row_count)
                    ],
                )
            else:
                validate_history(
                    record.diagnostics, record, sampling, diagnostic_options, prepared_diagnostics
                )
    elif any(record.diagnostics is not None for record in records):
        raise ValueError("lattice_diagnostic_checkpoint_requires_original_options")
    observations = [
        _advance(
            model,
            compiled,
            layout,
            sampling,
            interactions,
            tracked,
            controls,
            record,
            horizon if advance else record.time_s,
            prepared_diagnostics,
            protocol,
            boundaries,
        )
        for record in records
    ]

    def exposure_data(record, observation, index):
        _, exposure, metadata = observation
        return (
            exposure[index],
            record.counts[index],
            record.first_hits[index],
            record.time_s,
            metadata["absorbed_at_s"],
        )

    complete = all(record.time_s == model.end_time_s for record in records)
    if coverage_probe is not None:
        probe = {
            "status": "complete" if complete else "partial",
            "completed_replicas": sum(record.time_s == model.end_time_s for record in records),
            "events_this_call": sum(
                metadata["events_this_call"] for _, _, metadata in observations
            ),
            "checkpoint": _save_checkpoint(records, fingerprint),
        }
        if complete:
            column = layout.coverage_index[coverage_probe]
            probe["coverage_probe_samples"] = [
                values[1][0][column] for values, _, _ in observations
            ]
            if exposure_probe is not None:
                column = next(
                    index
                    for index, (rule, _, _) in enumerate(tracked)
                    if model.rules[rule].id == exposure_probe
                )
                probe["coverage_probe_exposure_status"] = (
                    "exposed"
                    if any(exposure[1][column] for _, exposure, _ in observations)
                    else "zero_exposure"
                )
        return probe
    metadata_rows = [metadata for _, _, metadata in observations]
    required_durations = [duration for _, duration in sampling.spans(0.0, model.end_time_s)][:2]
    windows = {}
    for index, (window, duration, end) in enumerate(
        zip(WINDOWS, required_durations, (model.equilibration_s, model.end_time_s), strict=True)
    ):
        eligible = [
            values[index]
            for record, (values, _, _) in zip(records, observations, strict=True)
            if duration and record.time_s >= end
        ]
        # Event-budget stops depend on the trajectory. Finalising just the faster
        # replicas would condition the ensemble on their elapsed physical time.
        usable = eligible if len(eligible) == len(records) else []
        windows[window] = aggregate_window(
            model, compiled, layout, duration, usable, row_limit, row_offset=row_offset,
            comparison_products=controls._comparison_products if window == "production" else (),
        )
        start = 0.0 if index == 0 else model.equilibration_s
        windows[window].update(start_s=start, end_s=end)
        if definition is not None:
            windows[window]["selectivity"] = (
                selectivity_report(definition, usable)
                if usable
                else {"status": "incomplete" if duration else "not_requested"}
            )
        if tracked and usable:
            retain = controls._bootstrap_exposure and window == "production"
            windows[window]["event_exposure"] = exposure_report(
                model,
                tracked,
                [
                    exposure_data(record, observation, index)
                    for record, observation in zip(records, observations, strict=True)
                ],
                start,
                end,
                None if retain else row_limit,
                row_offset=0 if retain else row_offset,
            )
            if row_limit is not None:
                windows[window]["row_counts"]["event_exposure"] = len(tracked)
        windows[window]["completed_replica_count"] = len(eligible)
        if model.inventory:
            windows[window]["inventory_exchange"] = _inventory_window_report(
                model, compiled, records, index
            )
        windows[window]["absorbed_at_window_start_count"] = sum(
            metadata["absorbed_at_s"] is not None and metadata["absorbed_at_s"] <= start
            for _, _, metadata in observations
            if duration
        )
        windows[window]["sampling_status"] = (
            "not_requested" if not duration else "sampled" if usable else "incomplete"
        )
        if duration and diagnostic_options and diagnostic_options.competition:
            windows[window]["competition"] = competition_report(
                diagnostic_options.competition,
                records,
                metadata_rows,
                sampling,
                index,
                compiled,
                prepared_diagnostics,
                details=controls.detail == "replicas",
                protocol=protocol,
            )
        if usable and diagnostic_options and diagnostic_options.local_flux:
            block_durations = (
                tuple(
                    (block, end_s - start_s)
                    for block, (start_s, end_s) in enumerate(pairwise(sampling.boundaries), 2)
                )
                if index == 1
                else ()
            )
            windows[window]["local_flux"] = local_flux_report(
                prepared_diagnostics,
                records,
                compiled,
                layout,
                [values for values, _, _ in observations],
                index,
                duration,
                block_durations,
                windows[window].get("selectivity"),
                details=controls.detail == "replicas",
            )
            if row_limit is not None:
                rows = windows[window]["local_flux"]
                windows[window]["row_counts"]["local_flux"] = len(rows)
                windows[window]["local_flux"] = rows[page]
        if usable and diagnostic_options and diagnostic_options.coordination:
            rows = coordination_report(
                diagnostic_options.coordination, model, compiled, layout, usable
            )
            windows[window]["coordination"] = rows
            if row_limit is not None:
                windows[window]["row_counts"]["coordination"] = len(rows)
                windows[window]["coordination"] = rows[page]
    if sampling.boundaries:
        windows["production"]["block_sampling"] = {
            "status": "complete" if complete else "incomplete",
            "boundaries_s": list(sampling.boundaries),
            "method": "non-overlapping time-block means; conditional on weak inter-block correlation",
        }
        if complete:
            block_errors(
                windows["production"],
                [values[2:] for values, _, _ in observations],
                compiled,
                definition,
                row_offset=row_offset,
            )
        if controls.sampling_tolerance is not None:
            review = {"status": "incomplete"}
            if complete:
                first = aggregate_window(
                    model,
                    compiled,
                    layout,
                    sampling.boundaries[1] - sampling.boundaries[0],
                    [values[2] for values, _, _ in observations],
                )
                last = aggregate_window(
                    model,
                    compiled,
                    layout,
                    sampling.boundaries[-1] - sampling.boundaries[-2],
                    [values[-1] for values, _, _ in observations],
                )
                if definition is not None and controls.sampling_tolerance.selectivity is not None:
                    # Ratios of pooled fluxes, not averages of per-seed fractions.
                    for block, position in ((first, 2), (last, -1)):
                        block["selectivity"] = selectivity_report(
                            definition, [values[position] for values, _, _ in observations]
                        )
                review = compare_windows(first, last, controls.sampling_tolerance)
            windows["production"]["block_sampling"]["first_last_comparison"] = review
    summary = {
        "contract_version": RESULT_VERSION,
        "status": "complete" if complete else "partial",
        "scientific_qualification": "not_evaluated",
        "input_sha256": fingerprint,
        "solver": SOLVER,
        "source_mode": "native_execution",
        "rng": "numpy.PCG64",
        "numpy_version": np.__version__,
        "rate_update": controls.rate_update,
        "chemical_balance": compiled.chemistry_report.copy(),
        "lattice": {
            "source": model.lattice.source,
            "mode": model.lattice.mode,
            "site_count": len(compiled.sites),
            "edge_count": len(compiled.edges),
            "site_counts": compiled.site_counts.copy(),
            "directed_edge_count": sum(compiled.directed_edges),
            "event_instances": len(compiled.instances),
        },
        "normalization": {
            "time_unit": "s",
            "rate_unit": "s^-1 per matching assignment",
            "coverage": "residence-time fraction of sites of the same type",
            "pair": "residence-time fraction by edge kind and endpoint type, along declared directions or both ways on unoriented edges",
            "correlation": "P(a,b) - P_left(a) P_right(b), with edge-endpoint marginals",
            "correlation_uncertainty": "independent-replica marginal products and delete-one jackknife (three or more replicas)",
            "reservoir_sign": "positive into reservoir",
            "reservoir_gross_flux": "positive production and consumption counts per second in either reaction direction",
            "tof_site_count": compiled.tof_site_count,
            "tof_site_types": model.tof_site_types or sorted(compiled.site_counts),
            "window_endpoint_convention": "[start, end)",
        },
        "rates": [
            {
                "rule_id": rule.id,
                "pathway": rule.pathway,
                "instance_count": instances_by_rule[index],
                "forward_s_inv": rate.forward,
                "reverse_s_inv": rate.reverse,
                "orientation": rule.orientation,
                "motif": rule.motif,
                "reservoir_change_forward": rate.reservoir_change.copy(),
                "provenance": deepcopy(rate.provenance),
            }
            for index, (rule, rate) in enumerate(zip(model.rules, compiled.rates, strict=True))
        ],
        "windows": windows,
        "replicas": [metadata for _, _, metadata in observations],
        "input_receipt": receipt,
    }
    if backend_capabilities is not None:
        summary["backend_capabilities"] = backend_capabilities
    if model.inventory:
        summary["inventory_model"] = {
            "hazard_method": HAZARD_METHOD,
            "amount_basis": "amount per simulated cell",
            "refill_rate_basis": "amount per simulated cell per s",
            "refill_boundaries_s": refill_boundaries,
            "production_refill": bool(driven_inventory),
            "trace_limit_per_replica": TRACE_LIMIT,
            "reservoirs": {name: spec.model_dump(mode="json") for name, spec in model.inventory.items()},
        }
    if controls.inventory_event_page:
        request = controls.inventory_event_page
        record = next(record for record in records if record.seed == request.seed)
        stop = min(request.offset + request.limit, len(record.inventory_events))
        summary["inventory_event_page"] = {
            "seed": record.seed,
            "offset": request.offset,
            "events": record.inventory_events[request.offset:stop],
            "next_offset": stop if stop < len(record.inventory_events) else None,
            "total_events": record.inventory_event_count,
            "retained_events": len(record.inventory_events),
            "trace_truncated": record.inventory_event_count > len(record.inventory_events),
            "cumulative_exchange": record.inventory_cumulative_exchange.copy(),
        }
    if controls.inventory_audit:
        from .bridge_inventory import audit_inventory_trace

        for record, metadata in zip(records, metadata_rows, strict=True):
            audit = closed_inventory_trace(
                model, compiled, record, metadata, controls.inventory_audit,
                f"lattice-kmc:{fingerprint}:seed:{record.seed}",
            )
            if "trace" in audit:
                audit["result"] = audit_inventory_trace(audit["trace"])
            metadata["inventory_audit"] = audit
    if protocol:
        summary["potential_protocol"] = protocol.report(
            model, range(len(model.rules))[page],
            HAZARD_METHOD if model.inventory else "piecewise_constant_exponential_at_deterministic_switches",
        )
    if interactions is not None:
        summary["local_detailed_balance"] = deepcopy(interactions.report)
        if protocol:
            summary["local_detailed_balance"]["scope"] = "initial_stage"
        if model.inventory:
            summary["local_detailed_balance"]["finite_reservoir_reference"] = "unit_activity"
    if model.network is not None:
        summary["open_network"] = {
            "input_sha256": digest(model.network.document.model_dump(mode="json")),
            "site_type_pools": model.network.site_type_pools,
            "upstream_pool_capacities": model.network.document.pools,
            "lattice_site_counts_by_pool": dict(
                sorted(
                    (
                        pool,
                        sum(
                            compiled.site_counts[kind]
                            for kind, mapped in model.network.site_type_pools.items()
                            if mapped == pool
                        ),
                    )
                    for pool in model.network.document.pools
                )
            ),
        }
    if controls.detail == "replicas":
        for record, observation in zip(records, observations, strict=True):
            values, _, metadata = observation
            metadata["site_state"] = dict(
                zip((site.id for site in compiled.sites), record.state, strict=True)
            )
            durations = dict(sampling.spans(0.0, record.time_s))
            metadata["windows"] = {
                window: aggregate_window(
                    model,
                    compiled,
                    layout,
                    durations[index],
                    [values[index]] if values[index] is not None else [],
                )
                for index, window in enumerate(WINDOWS)
            }
            if definition is not None:
                for index, window in enumerate(WINDOWS):
                    if values[index] is not None:
                        metadata["windows"][window]["selectivity"] = selectivity_report(
                            definition, [values[index]]
                        )
            if tracked:
                for index, window in enumerate(WINDOWS):
                    start, end = sampling.windows()[index]
                    if start < end:
                        metadata["windows"][window]["event_exposure"] = exposure_report(
                            model, tracked, [exposure_data(record, observation, index)], start, end
                        )
            if sampling.boundaries:
                metadata["production_blocks"] = [
                    dict(
                        start_s=start,
                        end_s=end,
                        **aggregate_window(
                            model,
                            compiled,
                            layout,
                            durations.get(index, 0.0),
                            [values[index]] if values[index] is not None else [],
                        ),
                    )
                    for index, (start, end) in enumerate(pairwise(sampling.boundaries), start=2)
                ]
                if tracked:
                    for index, block in enumerate(metadata["production_blocks"], 2):
                        block["event_exposure"] = exposure_report(
                            model,
                            tracked,
                            [exposure_data(record, observation, index)],
                            block["start_s"],
                            block["end_s"],
                        )
                if definition is not None:
                    for index, block in enumerate(metadata["production_blocks"], 2):
                        if values[index] is not None:
                            block["selectivity"] = selectivity_report(definition, [values[index]])
                if diagnostic_options and diagnostic_options.competition:
                    for index, block in enumerate(metadata["production_blocks"], 2):
                        block["competition"] = competition_report(
                            diagnostic_options.competition,
                            [record],
                            [metadata],
                            sampling,
                            index,
                            details=True,
                            compiled=compiled,
                            prepared=prepared_diagnostics,
                            protocol=protocol,
                        )
    if controls.detail == "compact":
        _compact(
            summary,
            controls.row_limit,
            row_offset=controls.row_offset,
        )
    if controls.include_checkpoint or not complete:
        summary["checkpoint"] = _save_checkpoint(records, fingerprint)
    return summary


def _compact(summary, row_limit, *, truncate_windows=False, row_offset=0):
    page = slice(row_offset, row_offset + row_limit)
    summary["row_offset"] = row_offset
    summary["row_limit"] = row_limit
    summary["rate_row_count"] = len(summary["rates"])
    summary["rates"] = summary["rates"][page]
    if "local_detailed_balance" in summary:
        report = summary["local_detailed_balance"]
        report["rule_row_count"] = len(report["rules"])
        report["rules"] = report["rules"][page]
    if truncate_windows:
        if "potential_protocol" in summary:
            for stage in summary["potential_protocol"]["stages"]:
                stage["rates"] = stage["rates"][page]
        for window in summary["windows"].values():
            tables = ("coverage", "pairs", "event_fluxes", "reservoir_fluxes")
            if "coverage" in window:
                tables = (
                    *tables,
                    *(
                        name
                        for name in ("event_exposure", "local_flux", "coordination")
                        if name in window
                    ),
                )
                window["row_counts"] = {table: len(window[table]) for table in tables}
                for table in tables:
                    window[table] = window[table][page]
