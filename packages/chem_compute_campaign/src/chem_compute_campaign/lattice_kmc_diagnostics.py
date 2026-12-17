"""Directional competing events and local configurations at executed reactions."""

import math
from collections import Counter
from statistics import stdev
from typing import Annotated, Literal

from pydantic import Field
from scipy.stats import t

from .kinetic_handoff import Input, Name
from .lattice_kmc_model import Seconds, digest
from .lattice_kmc_observables import _correlation, _estimate
from .lattice_kmc_sampling import _binomial_interval, _combine_block_errors

Direction = Literal["forward", "reverse"]


class EventChannel(Input):
    rule_id: Name
    direction: Direction


class Competition(Input):
    channels: dict[
        Name, EventChannel | Annotated[list[EventChannel], Field(min_length=1, max_length=16)]
    ] = Field(min_length=2, max_length=16)
    origin: Literal["trajectory", "window"] = "trajectory"
    condition_on_nonabsorbed_start: bool = False


class NeighborState(Input):
    site_type: Name
    state: Name
    edge_kind: Name


class LocalFlux(Input):
    channel: EventChannel
    neighbor: NeighborState


class Coordination(Input):
    central_site_type: Name
    central_state: Name
    neighbor: NeighborState
    orientation: Literal["undirected", "outgoing", "incoming"]


class Diagnostics(Input):
    competition: Competition | None = None
    local_flux: list[LocalFlux] = Field(default_factory=list, max_length=16)
    coordination: list[Coordination] = Field(default_factory=list, max_length=16)


class Hit(Input):
    time_s: Seconds
    channel_index: int


class DiagnosticHistory(Input):
    first: list[Hit | None]
    local_matches: list[list[int]]


def diagnostic_digest(model, options):
    normalized = model.model_dump(mode="json")
    if options is None:
        return digest(normalized)
    diagnostics = options.model_dump(
        mode="json", exclude={"competition": {"condition_on_nonabsorbed_start"}}
    )
    return digest({"model": normalized, "diagnostics": diagnostics})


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
        changed_types = options[4][rule]
        row["active_site_contributions"] = [
            {
                "site_type": kind,
                "changed_sites_per_event": n,
                "site_count": compiled.site_counts[kind],
                "allocated_events_per_site_s": rate
                * (n / changed_types.total())
                / compiled.site_counts[kind],
            }
            for kind, n in changed_types.items()
        ]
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
        return {}, {}, [], [], []
    rules = {rule.id: index for index, rule in enumerate(model.rules)}
    channels = {}
    for index, (_, group) in enumerate(
        sorted(options.competition.channels.items()) if options.competition else ()
    ):
        for channel in group if isinstance(group, list) else [group]:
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
    changed_types = [
        Counter(role.site_type for role in rule.roles if role.before != role.after)
        for rule in model.rules
    ]
    return channels, local, list(rules), options.local_flux, changed_types


def record_event(history, rows, event_time, instance, forward, state, compiled, prepared):
    channels, local, *_ = prepared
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
    channels, local, *_ = prepared
    columns = {}
    for (rule, forward), cause in channels.items():
        columns.setdefault(cause, []).append(2 * rule + int(not forward))
    for index, (start, end) in enumerate(sampling.windows()):
        hit = history.first[index]
        counts = record.counts[index]
        occurred = sum(counts[2 * rule + int(not forward)] for rule, forward in channels)
        if bool(occurred) != (hit is not None):
            raise ValueError("lattice_competition_checkpoint_hit_mismatch")
        if hit is not None:
            time, channel = hit.time_s, hit.channel_index
            if (
                channel not in columns
                or not start <= time < end
                or time > record.last_event_time_s
                or not any(counts[column] for column in columns[channel])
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


def _incidence(elapsed, hits, risk, enabled):
    return dict(
        elapsed_s=elapsed,
        hits=hits,
        probability=hits / risk,
        ci95=list(_binomial_interval(hits, risk)) if risk > 1 and enabled else None,
    )


def competition_report(
    definition, records, metadata, sampling, index, compiled, prepared, *,
    details=False, protocol=None,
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
    conditional_risk = None
    if definition.condition_on_nonabsorbed_start:
        already_absorbed = sum(
            row["status"] == "absorbed_without_hit" and row["time_s"] <= start
            for row in observations
        )
        unresolved_start = sum(
            record.time_s < start and row["status"] == "incomplete"
            for record, row in zip(records, observations, strict=True)
        )
        if not unresolved_start:
            conditional_risk = len(records) - counts["prior_hit"] - already_absorbed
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
            dict(id=name, paths=[path.model_dump() for path in group])
            if isinstance(group, list)
            else dict(id=name, **group.model_dump(), paths=[group.model_dump()])
            for name, group in sorted(definition.channels.items())
        ],
    }
    if any("inventory" in meta for meta in metadata):
        result["rate_status_basis"] = "directional_rate_coefficient_before_inventory_and_occupancy_gates"
    if definition.condition_on_nonabsorbed_start:
        result["nonabsorbed_start"] = dict(
            excluded_prior_absorptions=already_absorbed,
            unresolved_replicas=unresolved_start,
            risk_set_at_start=conditional_risk,
        )
    first_in_window = Counter(
        row.diagnostics.first[index].channel_index
        for row in records
        if row.diagnostics.first[index] is not None
    )
    for (rule, forward), column in prepared[0].items():
        path = next(
            path
            for path in result["channels"][column]["paths"]
            if path["rule_id"] == prepared[2][rule]
            and path["direction"] == ("forward" if forward else "reverse")
        )
        base = compiled.rates[rule].forward if forward else compiled.rates[rule].reverse
        enabled = protocol.direction_enabled(start, end, rule, forward) if protocol else bool(base)
        path["rate_status"] = "enabled" if enabled else "zero_directional_rate"
        path["observed_events"] = sum(
            row.counts[index][2 * rule + int(not forward)] for row in records
        )
        path["events_per_replica_s"] = (
            path["observed_events"] / len(records) / (end - start) if complete else None
        )
    for column, channel in enumerate(result["channels"]):
        enabled = any(path["rate_status"] == "enabled" for path in channel["paths"])
        channel["rate_status"] = "enabled" if enabled else "zero_directional_rate"
        channel["observed_events"] = sum(path["observed_events"] for path in channel["paths"])
        channel["first_in_window_events"] = first_in_window[column]
        channel["events_after_first_in_window"] = (
            channel["observed_events"] - first_in_window[column]
        )
        if complete and risk:
            times = [
                row["wait_s"]
                for row in observations
                if row["status"] == "hit" and row["channel_index"] == column
            ]
            channel["cumulative_incidence"] = []
            if conditional_risk:
                channel["cumulative_incidence_given_nonabsorbed_start"] = []
            for fraction in (0.25, 0.5, 0.75, 1.0):
                elapsed = (end - start) * fraction
                hits = len(times) if fraction == 1 else sum(time < elapsed for time in times)
                channel["cumulative_incidence"].append(_incidence(elapsed, hits, risk, enabled))
                if conditional_risk:
                    channel["cumulative_incidence_given_nonabsorbed_start"].append(
                        _incidence(elapsed, hits, conditional_risk, enabled)
                    )
    if details:
        result["replicas"] = observations
    return result


def coordination_report(definitions, model, compiled, layout, windows=()):
    """Use the pair and single-site residence integrals for conditional mean degree."""
    groups = {(g.kind, g.orientation, g.left_type, g.right_type): g for g in layout.pair_groups}
    reports = []
    for spec in definitions:
        neighbor = spec.neighbor
        central = spec.central_site_type, spec.central_state
        partner = neighbor.site_type, neighbor.state
        if any(state not in model.site_types.get(kind, ()) for kind, state in (central, partner)):
            raise ValueError("lattice_coordination_requires_declared_site_types_and_states")
        left, right = (partner, central) if spec.orientation == "incoming" else (central, partner)
        direction = "both" if spec.orientation == "undirected" else "along"
        group_key = neighbor.edge_kind, direction, left[0], right[0]
        group = groups.get(group_key)
        if not windows:
            continue
        occupied = [
            row[0][layout.coverage_index[central]] * compiled.site_counts[central[0]]
            for row in windows
        ]
        contacts = [0.0] * len(windows)
        correlation = None
        if group is not None:
            index = layout.pair_index[(*group_key, left[1], right[1])] - len(layout.coverage)
            contacts = [row[1][index][0] * group.directed_count for row in windows]
            critical = float(t.isf(0.025, len(windows) - 1)) if len(windows) > 1 else None
            correlation = _correlation([row[1][index] for row in windows], critical)
        exposure = math.fsum(occupied)
        estimate = math.fsum(contacts) / exposure if exposure else None
        error = None
        if len(windows) > 1 and all(exposure > value for value in occupied):
            total = math.fsum(contacts)
            leave_one = [
                (total - a) / (exposure - b) for a, b in zip(contacts, occupied, strict=True)
            ]
            error = stdev(leave_one) * (len(windows) - 1) / math.sqrt(len(windows))
        reports.append(
            {
                **spec.model_dump(),
                "status": "no_central_exposure"
                if not exposure
                else "no_matching_edges"
                if group is None
                else "sampled",
                "central_occupied_sites_mean": exposure / len(windows),
                "mean_neighbors_per_occupied_central_site": estimate,
                "standard_error": error,
                "connected_correlation": correlation,
            }
        )
    return reports
