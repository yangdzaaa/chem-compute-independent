"""Directional competing events and local configurations at executed reactions."""

import math
from collections import Counter
from typing import Literal

from pydantic import Field
from scipy.stats import t

from .kinetic_handoff import Input, Name
from .lattice_kmc_model import Seconds, digest
from .lattice_kmc_observables import _estimate
from .lattice_kmc_sampling import _binomial_interval, _combine_block_errors

Direction = Literal["forward", "reverse"]


class EventChannel(Input):
    rule_id: Name
    direction: Direction


class Competition(Input):
    channels: dict[Name, EventChannel] = Field(min_length=2, max_length=16)
    origin: Literal["trajectory", "window"] = "trajectory"


class NeighborState(Input):
    site_type: Name
    state: Name
    edge_kind: Name


class LocalFlux(Input):
    channel: EventChannel
    neighbor: NeighborState


class Diagnostics(Input):
    competition: Competition | None = None
    local_flux: list[LocalFlux] = Field(default_factory=list, max_length=16)


class Hit(Input):
    time_s: Seconds
    channel_index: int


class DiagnosticHistory(Input):
    first: list[Hit | None]
    local_matches: list[list[int]]


def diagnostic_digest(model, options):
    normalized = model.model_dump(mode="json")
    return digest(
        normalized
        if options is None
        else {
            "model": normalized,
            "diagnostics": options.model_dump(mode="json"),
        }
    )


def local_flux_report(
    options,
    records,
    compiled,
    layout,
    observations,
    index,
    duration,
    blocks=(),
    selectivity=None,
    *,
    details=False,
):
    if not duration:
        return []
    channels = {name: rule for rule, name in enumerate(options[2])}
    resolved_products = _resolved_product_fluxes(selectivity, observations, index)
    reports = []
    for column, entry in enumerate(options[3]):
        rule = channels[entry.channel.rule_id]
        direction = int(entry.channel.direction == "reverse")
        event_column = 2 * rule + direction
        matched = sum(record.diagnostics.local_matches[index][column] for record in records)
        total = sum(record.counts[index][event_column] for record in records)
        rate = matched / len(records) / duration
        exchange = {
            name: (-1 if direction else 1) * n * rate
            for name, n in compiled.rates[rule].reservoir_change.items()
        }
        row = {
            **entry.model_dump(),
            "matched_events": matched,
            "directional_events": total,
            "matched_events_per_s": rate,
            "fraction_of_directional_events": matched / total if total else None,
            "matched_reservoir_exchange_molecules_per_s": exchange,
        }
        if selectivity is not None:
            row["selectivity_product_flux_contributions"] = []
            for product in selectivity["products"]:
                name = product["reservoir"]
                contribution = exchange.get(name, 0.0)
                if selectivity["basis"] == "gross_production":
                    contribution = max(0.0, contribution)
                product_flux = product["mean_flux_molecules_per_s"]
                ratio = contribution / product_flux if name in resolved_products else None
                row["selectivity_product_flux_contributions"].append(
                    {
                        "reservoir": name,
                        "matched_flux_molecules_per_s": contribution,
                        "fraction_of_product_flux": ratio
                        if ratio is not None and math.isfinite(ratio)
                        else None,
                    }
                )
        if blocks:
            coverage_column = layout.coverage_index[entry.neighbor.site_type, entry.neighbor.state]
            samples = [
                [
                    (
                        values[block][0][coverage_column],
                        record.diagnostics.local_matches[block][column] / seconds,
                    )
                    for block, seconds in blocks
                ]
                for record, values in zip(records, observations, strict=True)
            ]
            row["production_block_correlation"] = _within_replica_block_correlation(samples)
            row["coverage_blocks"] = _combine_block_errors(
                [[x for x, _ in case] for case in samples]
            )
            row["matched_flux_blocks"] = _combine_block_errors(
                [[y for _, y in case] for case in samples]
            )
            if details:
                row["replica_blocks"] = [
                    {
                        "seed": record.seed,
                        "matched_events": [
                            record.diagnostics.local_matches[block][column] for block, _ in blocks
                        ],
                        "neighbor_state_coverage": [coverage for coverage, _ in case],
                    }
                    for record, case in zip(records, samples, strict=True)
                ]
        reports.append(row)
    return reports


def _resolved_product_fluxes(selectivity, observations, index):
    if selectivity is None or selectivity["status"] != "defined" or len(observations) < 2:
        return set()
    gross = selectivity["basis"] == "gross_production"
    critical = float(t.isf(0.025, len(observations) - 1))
    resolved = set()
    for product in selectivity["products"]:
        paired = product["paired_flux_uncertainty"]
        if paired is None or paired["status"] != "bounded":
            continue
        name = product["reservoir"]
        fluxes = [(rows[index][4][0] if gross else rows[index][3])[name] for rows in observations]
        scale = max(map(abs, fluxes))
        if scale:
            estimate = _estimate([value / scale for value in fluxes], critical)
            if estimate["mean"] > critical * estimate["standard_error"]:
                resolved.add(name)
    return resolved


def _within_replica_block_correlation(samples):
    centered = []
    for case in samples:
        coverage, flux = zip(*case, strict=True)
        mean_coverage = math.fsum(coverage) / len(case)
        mean_flux = math.fsum(flux) / len(case)
        centered.extend((x - mean_coverage, y - mean_flux) for x, y in case)
    scale = max(abs(y) for _, y in centered)
    correlation = None
    if scale:
        numerator = math.fsum(x * (y / scale) for x, y in centered)
        denominator = math.hypot(*(x for x, _ in centered)) * math.hypot(
            *(y / scale for _, y in centered)
        )
        correlation = numerator / denominator if denominator else None
    return {
        "coefficient": min(1.0, max(-1.0, correlation)) if correlation is not None else None,
        "status": "descriptive" if correlation is not None else "zero_variance",
        "paired_block_count": len(centered),
        "method": "center coverage and matched-event flux within each replica, then correlate paired time blocks",
    }


def prepare_diagnostics(model, compiled, options):
    if options is None:
        return {}, {}, [], []
    rules = {rule.id: index for index, rule in enumerate(model.rules)}
    channels = {}
    for index, (_, channel) in enumerate(
        sorted(options.competition.channels.items()) if options.competition else ()
    ):
        key = rules.get(channel.rule_id), channel.direction == "forward"
        if key[0] is None or key in channels:
            raise ValueError("lattice_competition_requires_distinct_declared_channels")
        channels[key] = index
    local = {}
    for index, entry in enumerate(options.local_flux):
        channel, neighbor = entry.channel, entry.neighbor
        rule_index = rules.get(channel.rule_id)
        if rule_index is None or neighbor.state not in model.site_types.get(neighbor.site_type, ()):
            raise ValueError("lattice_local_flux_requires_declared_rule_and_neighbor_state")
        if not any(kind == neighbor.edge_kind for _, _, kind in compiled.edges):
            raise ValueError("lattice_local_flux_requires_declared_edge_kind")
        local.setdefault((rule_index, channel.direction == "forward"), []).append((index, neighbor))
    return channels, local, list(rules), options.local_flux


def record_event(history, rows, event_time, instance, forward, state, compiled, prepared):
    channels, local, _, _ = prepared
    key = instance.rule_index, forward
    if key in channels:
        for row in rows:
            if history.first[row] is None:
                history.first[row] = Hit(time_s=event_time, channel_index=channels[key])
    for index, predicate in local.get(key, ()):
        edge_ids = {edge for site in instance.sites for edge in compiled.incident_edges[site]}
        matching = any(
            kind == predicate.edge_kind
            and outside not in instance.sites
            and compiled.sites[outside].site_type == predicate.site_type
            and state[outside] == predicate.state
            for edge in edge_ids
            for a, b, kind in (compiled.edges[edge],)
            for outside in (a, b)
        )
        if matching:
            for row in rows:
                history.local_matches[row][index] += 1


def validate_history(history, record, sampling, options, prepared):
    if (
        history is None
        or len(history.first) != sampling.row_count
        or len(history.local_matches) != sampling.row_count
    ):
        raise ValueError("lattice_diagnostic_checkpoint_shape_mismatch")
    channels, local, _, _ = prepared
    reverse = {value: key for key, value in channels.items()}
    for index, (start, end) in enumerate(sampling.windows()):
        hit = history.first[index]
        counts = record.counts[index]
        occurred = sum(counts[2 * rule + int(not forward)] for rule, forward in channels)
        if bool(occurred) != (hit is not None):
            raise ValueError("lattice_competition_checkpoint_hit_mismatch")
        if hit is not None:
            time, channel = hit.time_s, hit.channel_index
            if (
                channel not in reverse
                or not start <= time < end
                or time > record.last_event_time_s
                or not counts[2 * reverse[channel][0] + int(not reverse[channel][1])]
            ):
                raise ValueError("lattice_competition_checkpoint_hit_mismatch")
        row = history.local_matches[index]
        if len(row) != len(options.local_flux) or any(
            not 0 <= row[column] <= counts[2 * rule + int(not direction)]
            for (rule, direction), entries in local.items()
            for column, _ in entries
        ):
            raise ValueError("lattice_local_flux_checkpoint_count_mismatch")
    if sampling.boundaries and (
        history.first[1] != _earliest(history.first[2:])
        or any(
            total != sum(parts)
            for total, *parts in zip(
                history.local_matches[1], *history.local_matches[2:], strict=True
            )
        )
    ):
        raise ValueError("lattice_diagnostic_checkpoint_block_mismatch")


def _earliest(hits):
    return min((hit for hit in hits if hit is not None), key=lambda hit: hit.time_s, default=None)


def competition_report(
    definition, records, metadata, sampling, index, compiled, prepared, *, details=False
):
    start, end = sampling.windows()[index]
    observations = []
    for record, meta in zip(records, metadata, strict=True):
        history = record.diagnostics.first
        prior = ()
        if definition.origin == "trajectory":
            if index == 1:
                prior = (history[0],)
            elif index > 1:
                prior = (history[0], *history[2:index])
        earlier = _earliest(prior)
        hit = history[index]
        absorbed = meta["absorbed_at_s"]
        observation = {"seed": record.seed}
        if earlier is not None:
            observation.update(
                status="prior_hit", channel_index=earlier.channel_index, time_s=earlier.time_s
            )
        elif hit is not None:
            observation.update(
                status="hit",
                channel_index=hit.channel_index,
                time_s=hit.time_s,
                wait_s=hit.time_s - start,
            )
        elif absorbed is not None and absorbed <= end:
            observation.update(status="absorbed_without_hit", time_s=absorbed)
        else:
            observation.update(
                status="right_censored" if record.time_s >= end else "incomplete",
                observed_s=max(0.0, min(record.time_s, end) - start),
            )
        observations.append(observation)
    counts = Counter(row["status"] for row in observations)
    complete = all(record.time_s >= end for record in records)
    unknown_at_start = 0
    if definition.origin == "trajectory":
        unknown_at_start = sum(
            record.time_s < start and observation["status"] == "incomplete"
            for record, observation in zip(records, observations, strict=True)
        )
    risk = None if unknown_at_start else len(records) - counts["prior_hit"]
    result = {
        "origin": definition.origin,
        "start_s": start,
        "end_s": end,
        "status": "complete" if complete else "incomplete",
        "replica_count": len(records),
        "risk_set_at_start": risk,
        "risk_set_unknown_replica_count": unknown_at_start,
        "outcomes": dict(counts),
        "channels": [
            dict(id=name, **channel.model_dump())
            for name, channel in sorted(definition.channels.items())
        ],
    }
    for (rule, forward), column in prepared[0].items():
        channel = result["channels"][column]
        base = compiled.rates[rule].forward if forward else compiled.rates[rule].reverse
        channel["rate_status"] = "enabled" if base else "zero_directional_rate"
        if complete and risk:
            times = [
                row["wait_s"]
                for row in observations
                if row["status"] == "hit" and row["channel_index"] == column
            ]
            channel["cumulative_incidence"] = []
            for fraction in (0.25, 0.5, 0.75, 1.0):
                elapsed = (end - start) * fraction
                hits = len(times) if fraction == 1 else sum(time < elapsed for time in times)
                channel["cumulative_incidence"].append(
                    {
                        "elapsed_s": elapsed,
                        "hits": hits,
                        "probability": hits / risk,
                        "ci95": list(_binomial_interval(hits, risk)) if risk > 1 and base else None,
                    }
                )
    if details:
        result["replicas"] = observations
    return result
