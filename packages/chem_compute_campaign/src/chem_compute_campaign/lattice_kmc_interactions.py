"""Pair Hamiltonian and local detailed balance on explicit lattice embeddings."""

import math
from dataclasses import dataclass

from scipy.constants import Boltzmann, elementary_charge

from .lattice_kmc_model import Compiled, Model


def _pair_key(kind, type_a, state_a, type_b, state_b):
    return (kind, *sorted(((type_a, state_a), (type_b, state_b))))


@dataclass(frozen=True)
class Correction:
    constant: float
    neighbors: tuple[tuple[int, dict[str, float]], ...]
    forward_factor: float
    reverse_factor: float

    def delta(self, state):
        return math.fsum(
            [self.constant, *(energies[state[site]] for site, energies in self.neighbors)]
        )


@dataclass(frozen=True)
class Interactions:
    corrections: list[Correction | None]
    dependent_events: dict[int, list[int]]
    report: dict


def corrected_rate(base: float, factor: float, delta: float) -> float:
    if not base or not factor or not delta:
        return base
    try:
        rate = math.exp(math.log(base) + factor * delta)
    except OverflowError as exc:
        raise ValueError("lattice_local_rate_out_of_range") from exc
    if not 0 < rate < math.inf:
        raise ValueError("lattice_local_rate_out_of_range")
    return rate


def _pair_energies(model, compiled, thermodynamics):
    kinds = {kind for _, _, kind in compiled.edges}
    geometries = {
        (kind, *sorted((compiled.sites[a].site_type, compiled.sites[b].site_type)))
        for a, b, kind in compiled.edges
    }
    energies = {}
    for term in thermodynamics.pair_energies:
        kind = term.edge_kind
        a, b = term.endpoints
        if kind not in kinds or (kind, *sorted((a.site_type, b.site_type))) not in geometries:
            raise ValueError(
                f"local_interaction_has_no_matching_edge:{kind}:{a.site_type}:{b.site_type}"
            )
        for endpoint in (a, b):
            if endpoint.state not in model.site_types[endpoint.site_type]:
                raise ValueError(
                    f"undeclared_local_interaction_state:{endpoint.site_type}:{endpoint.state}"
                )
        key = _pair_key(kind, a.site_type, a.state, b.site_type, b.state)
        if key in energies:
            raise ValueError(f"duplicate_local_interaction:{kind}:{a.state}:{b.state}")
        energies[key] = term.energy_ev
    return energies


def _embedding_delta(model, compiled, instance, energies, interaction_kinds, split, kbt):
    # Only edges touching a changed slot contribute. A shared neighbor retains
    # one occupation for all its edges, and an edge between changed slots counts once.
    before = dict(zip(instance.sites, instance.before, strict=True))
    after = dict(zip(instance.sites, instance.after, strict=True))
    incident = {
        edge
        for site in instance.sites
        if before[site] != after[site]
        for edge in compiled.incident_edges[site]
    }
    constant_terms = []
    adjacent = {}
    for edge in sorted(incident):
        a, b, kind = compiled.edges[edge]
        if kind not in interaction_kinds:
            continue
        if a not in before:
            a, b = b, a
        type_a, type_b = compiled.sites[a].site_type, compiled.sites[b].site_type

        def energy(state_a, state_b, kind=kind, type_a=type_a, type_b=type_b):
            return energies.get(_pair_key(kind, type_a, state_a, type_b, state_b), 0.0)

        if b in before:
            constant_terms.append(energy(after[a], after[b]) - energy(before[a], before[b]))
        else:
            terms = adjacent.setdefault(b, {state: [] for state in model.site_types[type_b]})
            for state, values in terms.items():
                values.append(energy(after[a], state) - energy(before[a], state))
    constant = math.fsum(constant_terms)
    neighbors = []
    for site, terms in sorted(adjacent.items()):
        values = {state: math.fsum(deltas) for state, deltas in terms.items()}
        if min(values.values()) == max(values.values()):
            constant = math.fsum((constant, next(iter(values.values()))))
        else:
            neighbors.append((site, values))
    if not (constant or neighbors):
        return None
    return Correction(constant, tuple(neighbors), -split / kbt, (1 - split) / kbt)


def _cycle_balance(model, rates):
    """Kolmogorov test on the declared single-site multigraph, not sampled counts."""
    if model.network or model.inventory or any(rate.reservoir_change for rate in rates):
        return dict(status="not_assessed", reason="reservoir_or_open_network")
    if model.thermodynamics.pair_energies or any(len(rule.roles) != 1 for rule in model.rules):
        return dict(status="not_assessed", reason="requires_independent_single_site_rules")
    if any(not rate.forward or not rate.reverse for rate in rates):
        return dict(status="not_assessed", reason="requires_positive_reversible_rates")

    # Tree paths set log population differences. Each non-tree channel closes
    # one independent cycle, including parallel channels with distinct IDs.
    graph = {}
    for rule, rate in zip(model.rules, rates, strict=True):
        role = rule.roles[0]
        a, b = (role.site_type, role.before), (role.site_type, role.after)
        ratio = math.log(rate.forward) - math.log(rate.reverse)
        graph.setdefault(a, []).append((b, rule.id, 1, ratio))
        graph.setdefault(b, []).append((a, rule.id, -1, -ratio))

    potential, parent, seen = {}, {}, set()
    count, worst = 0, None
    for root in graph:
        if root in potential:
            continue
        potential[root] = 0.0
        queue = [root]
        for a in queue:
            for b, key, sign, delta in graph[a]:
                if key in seen:
                    continue
                seen.add(key)
                if b not in potential:
                    parent[b] = (a, key, sign)
                    potential[b] = potential[a] + delta
                    queue.append(b)
                    continue
                count += 1
                residual = math.fsum((potential[a], delta, -potential[b]))
                if worst is None or abs(residual) > abs(worst[0]):
                    worst = residual, a, b, key, sign

    result = dict(scope="declared_single_site_rates_assuming_no_external_drive",
                  independent_cycles=count, status="no_cycles")
    if worst is None:
        return result

    def path(node):
        edges = []
        while node in parent:
            node, key, sign = parent[node]
            edges.append((key, sign))
        return edges

    residual, a, b, key, sign = worst
    left, right = path(a), path(b)
    while left and right and left[-1] == right[-1]:
        left.pop()
        right.pop()
    cycle = [*reversed(left), (key, sign), *((k, -s) for k, s in right)]
    return dict(result,
                status="consistent" if abs(residual) <= model.thermodynamics.log_ratio_tolerance
                else "inconsistent",
                max_abs_log_residual=abs(residual), signed_log_residual=residual,
                cycle_length=len(cycle), truncated=len(cycle) > 32,
                worst_cycle=[dict(rule_id=k, direction="forward" if s == 1 else "reverse")
                             for k, s in cycle[:32]])


def compile_interactions(model: Model, compiled: Compiled) -> Interactions | None:
    thermo = model.thermodynamics
    if thermo is None:
        if any(rule.local_balance is not None for rule in model.rules):
            raise ValueError("local_balance_requires_thermodynamics")
        return None
    kbt = Boltzmann / elementary_charge * thermo.temperature_k
    if not kbt or not math.isfinite(1 / kbt):
        raise ValueError("lattice_thermal_energy_out_of_range")
    if model.network is not None:
        step = model.network.document.steps[0]
        if (step.temperature_k, step.reference_state) != (
            thermo.temperature_k,
            thermo.reference_state,
        ):
            raise ValueError("local_interaction_open_network_context_mismatch")
    energies = _pair_energies(model, compiled, thermo)
    interaction_kinds = {key[0] for key in energies}
    grand_energies = thermo.equilibrium_state_grand_energies_ev
    if grand_energies is not None and (
        grand_energies.keys() != model.site_types.keys()
        or any(
            grand_energies[kind].keys() != set(states) for kind, states in model.site_types.items()
        )
    ):
        raise ValueError("lattice_equilibrium_requires_all_site_state_grand_energies")
    splits = []
    rows = []
    for rule, rate in zip(model.rules, compiled.rates, strict=True):
        declaration = rule.local_balance
        splits.append(declaration.barrier_split if declaration else 0.5)
        row = {"rule_id": rule.id, "status": "undeclared", "barrier_split": splits[-1]}
        if grand_energies is not None:
            if declaration is None:
                raise ValueError(f"lattice_equilibrium_requires_local_balance:{rule.id}")
            change = math.fsum(
                grand_energies[role.site_type][role.after]
                - grand_energies[role.site_type][role.before]
                for role in rule.roles
            )
            equilibrium_residual = (change - declaration.delta_omega_ev) / kbt
            if (
                not math.isfinite(equilibrium_residual)
                or abs(equilibrium_residual) > thermo.log_ratio_tolerance
            ):
                raise ValueError(f"lattice_equilibrium_state_potential_mismatch:{rule.id}")
            row["equilibrium_log_residual"] = equilibrium_residual
        if not (rate.forward and rate.reverse):
            if declaration is not None:
                raise ValueError(f"local_balance_requires_two_positive_rates:{rule.id}")
            row["status"] = "irreversible_or_disabled"
        elif declaration is not None:
            residual = math.fsum(
                (math.log(rate.forward), -math.log(rate.reverse), declaration.delta_omega_ev / kbt)
            )
            if not math.isfinite(residual) or abs(residual) > thermo.log_ratio_tolerance:
                raise ValueError(f"local_detailed_balance_mismatch:{rule.id}:{residual}")
            row.update(
                status="checked",
                base_log_residual=residual,
                delta_omega_ev=declaration.delta_omega_ev,
                source=declaration.source,
            )
        rows.append(row)

    corrections = []
    dependents = {}
    for index, instance in enumerate(compiled.instances):
        rule_index = instance.rule_index
        correction = None
        try:
            if energies:
                correction = _embedding_delta(
                    model, compiled, instance, energies, interaction_kinds, splits[rule_index], kbt
                )
            low = high = 0.0
            if correction is not None:
                low = math.fsum(
                    [
                        correction.constant,
                        *(min(values.values()) for _, values in correction.neighbors),
                    ]
                )
                high = math.fsum(
                    [
                        correction.constant,
                        *(max(values.values()) for _, values in correction.neighbors),
                    ]
                )
                for neighbor, _ in correction.neighbors:
                    dependents.setdefault(neighbor, []).append(index)
                rate = compiled.rates[rule_index]
                for delta in (low, high):
                    corrected_rate(rate.forward, correction.forward_factor, delta)
                    corrected_rate(rate.reverse, correction.reverse_factor, delta)
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                f"local_interaction_out_of_range:{model.rules[rule_index].id}"
            ) from exc
        row = rows[rule_index]
        old_low, old_high = row.get("pair_delta_bounds_ev", (low, high))
        row["pair_delta_bounds_ev"] = [min(low, old_low), max(high, old_high)]
        corrections.append(correction)
    residuals = [abs(row["base_log_residual"]) for row in rows if row["status"] == "checked"]
    return Interactions(
        corrections,
        dependents,
        {
            "status": "checked"
            if len(residuals) == len(rows)
            else "partial"
            if residuals
            else "unchecked",
            "temperature_k": thermo.temperature_k,
            "reference_state": thermo.reference_state,
            "source": thermo.source,
            "pair_term_count": len(energies),
            "log_ratio_tolerance": thermo.log_ratio_tolerance,
            "max_abs_log_residual": max(residuals, default=None),
            "rules": rows,
            "cycle_balance": _cycle_balance(model, compiled.rates),
            "equilibrium_state_function": "checked" if grand_energies is not None else "undeclared",
        },
    )
