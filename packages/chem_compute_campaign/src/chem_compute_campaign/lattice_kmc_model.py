"""Compile explicit lattice geometry and local chemistry into reaction instances."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import product
from typing import Annotated, Literal

from pydantic import Field

from .kinetic_handoff import Input, Name
from .open_kinetics import OpenNetwork, _compile

INPUT_VERSION = "chem.compute.lattice-kmc-input.v1"
MAX_SITES = 100_000
MAX_EDGES = 500_000
MAX_INSTANCES = 1_000_000
Seconds = Annotated[float, Field(ge=0)]
Positive = Annotated[float, Field(gt=0)]
Seed = Annotated[int, Field(ge=0, le=2**53 - 1)]


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


class Site(Input):
    id: Name
    site_type: Name
    initial: Name


class Edge(Input):
    sites: list[Name] = Field(min_length=2, max_length=2)
    kind: Name = "nearest"
    directed: bool = False


class ExplicitLattice(Input):
    mode: Literal["explicit"]
    source: Name
    sites: list[Site] = Field(min_length=1, max_length=MAX_SITES)
    edges: list[Edge] = Field(default_factory=list, max_length=MAX_EDGES)


class Bond(Input):
    basis: list[Name] = Field(min_length=2, max_length=2)
    offset: list[int] = Field(min_length=1, max_length=3)
    kind: Name = "nearest"
    directed: bool = False


class PeriodicLattice(Input):
    mode: Literal["periodic"]
    source: Name
    shape: list[Annotated[int, Field(gt=0)]] = Field(min_length=1, max_length=3)
    periodic: list[bool] = Field(min_length=1, max_length=3)
    basis: list[Site] = Field(min_length=1)
    bonds: list[Bond] = Field(default_factory=list, max_length=MAX_EDGES)
    initial_overrides: dict[Name, Name] = Field(default_factory=dict)


class Role(Input):
    site_type: Name
    before: Name
    after: Name


class PairEndpoint(Input):
    site_type: Name
    state: Name


class PairEnergy(Input):
    edge_kind: Name
    endpoints: list[PairEndpoint] = Field(min_length=2, max_length=2)
    energy_ev: float


class Thermodynamics(Input):
    temperature_k: Positive
    reference_state: Name
    source: Name
    pair_energies: list[PairEnergy] = Field(default_factory=list)
    log_ratio_tolerance: Positive = 1e-8


class LocalBalance(Input):
    delta_omega_ev: float
    barrier_split: Annotated[float, Field(ge=0, le=1)] = 0.5
    source: Name


class SuppliedRate(Input):
    mode: Literal["supplied"]
    forward_s_inv: Seconds
    reverse_s_inv: Seconds
    unit: Literal["s^-1"]
    source: Name
    evidence_kind: Literal["synthetic", "replay", "supplied"]
    reservoir_change: dict[Name, int] = Field(default_factory=dict)


class NetworkRate(Input):
    mode: Literal["open_network"]
    ts: Name
    factor_per_assignment: Positive
    mapping_source: Name


class Rule(Input):
    id: Name
    roles: list[Role] = Field(min_length=1, max_length=2)
    edge_kind: Name | None = None
    orientation: Literal["either", "along", "against"] = "either"
    rate: Annotated[SuppliedRate | NetworkRate, Field(discriminator="mode")]
    local_balance: LocalBalance | None = None


class NetworkBinding(Input):
    document: OpenNetwork
    source: Name
    evidence_kind: Literal["synthetic", "replay", "supplied"]
    site_type_pools: dict[Name, Name] = Field(min_length=1)


class Model(Input):
    contract_version: Literal[INPUT_VERSION] = INPUT_VERSION
    lattice: Annotated[ExplicitLattice | PeriodicLattice, Field(discriminator="mode")]
    site_types: dict[Name, list[Name]] = Field(min_length=1)
    rules: list[Rule] = Field(min_length=1)
    network: NetworkBinding | None = None
    thermodynamics: Thermodynamics | None = None
    tof_site_types: list[Name] | None = None
    seeds: list[Seed] = Field(min_length=1, max_length=128)
    equilibration_s: Seconds
    end_time_s: Positive
    production_blocks: Annotated[int, Field(ge=2, le=64)] | None = None


@dataclass(frozen=True)
class Instance:
    rule_index: int
    sites: tuple[int, ...]
    before: tuple[str, ...]
    after: tuple[str, ...]


@dataclass(frozen=True)
class Rate:
    forward: float
    reverse: float
    reservoir_change: dict[str, int]
    provenance: dict


@dataclass(frozen=True)
class Compiled:
    sites: list[Site]
    edges: list[tuple[int, int, str]]
    directed_edges: list[bool]
    instances: list[Instance]
    rates: list[Rate]
    incident_instances: list[list[int]]
    incident_edges: list[list[int]]
    site_counts: dict[str, int]
    tof_site_count: int


def _periodic_sites(lattice: PeriodicLattice) -> tuple[list[Site], list[Edge]]:
    shape = lattice.shape
    if len(shape) != len(lattice.periodic):
        raise ValueError("periodic_axes_dimension_mismatch")
    if math.prod(shape) * len(lattice.basis) > MAX_SITES:
        raise ValueError("lattice_site_limit_exceeded")
    basis_ids = {site.id for site in lattice.basis}
    if len(basis_ids) != len(lattice.basis):
        raise ValueError("duplicate_basis_id")
    for bond in lattice.bonds:
        if len(bond.offset) != len(shape) or not set(bond.basis) <= basis_ids:
            raise ValueError("invalid_periodic_bond")

    def site_id(cell, member):
        return f"{','.join(map(str, cell))}:{member}"

    sites, edges = [], []
    for cell in product(*(range(size) for size in shape)):
        for member in lattice.basis:
            label = site_id(cell, member.id)
            initial = lattice.initial_overrides.get(label, member.initial)
            sites.append(Site(id=label, site_type=member.site_type, initial=initial))
        for bond in lattice.bonds:
            target = []
            for coord, shift, size, periodic in zip(
                cell, bond.offset, shape, lattice.periodic, strict=True
            ):
                neighbor = coord + shift
                if not periodic and not 0 <= neighbor < size:
                    break
                target.append(neighbor % size)
            else:
                if len(edges) == MAX_EDGES:
                    raise ValueError("lattice_edge_limit_exceeded")
                left, right = bond.basis
                edges.append(
                    Edge(
                        sites=[site_id(cell, left), site_id(target, right)],
                        kind=bond.kind,
                        directed=bond.directed,
                    )
                )
    if lattice.initial_overrides.keys() - {site.id for site in sites}:
        raise ValueError("unknown_initial_override_site")
    return sites, edges


def _lattice(model: Model) -> tuple[list[Site], list[tuple[int, int, str, bool]]]:
    lattice = model.lattice
    if isinstance(lattice, ExplicitLattice):
        sites, edges = lattice.sites, lattice.edges
    else:
        sites, edges = _periodic_sites(lattice)
    site_indices = {site.id: index for index, site in enumerate(sites)}
    if len(site_indices) != len(sites):
        raise ValueError("duplicate_lattice_site_id")
    for site in sites:
        if site.initial not in model.site_types.get(site.site_type, ()):
            raise ValueError(f"undeclared_lattice_site_type_or_state:{site.id}")
    seen = set()
    indexed = []
    for edge in edges:
        a, b = edge.sites
        if a == b:
            raise ValueError(f"self_edge_or_periodic_image_alias:{a}")
        if a not in site_indices or b not in site_indices:
            raise ValueError(f"unknown_edge_endpoint:{a}:{b}")
        directed_endpoints = (site_indices[a], site_indices[b])
        unordered_endpoints = tuple(sorted(directed_endpoints))
        if unordered_endpoints in seen:
            raise ValueError(f"duplicate_edge_or_periodic_image_alias:{a}:{b}")
        seen.add(unordered_endpoints)
        endpoints = directed_endpoints if edge.directed else unordered_endpoints
        indexed.append((*endpoints, edge.kind, edge.directed))
    return sites, sorted(indexed)


def _fold_activity(base, factor, stoichiometry, activities, step):
    terms = [
        (activities[name], count) for name, count in stoichiometry.items() if name in activities
    ]
    if not base or any(not activity for activity, _ in terms):
        return 0.0
    try:
        folded = base * factor * math.prod(activity**count for activity, count in terms)
    except OverflowError:
        folded = math.inf
    if not 0 < folded < math.inf:
        try:
            folded = math.exp(
                math.fsum(
                    [
                        math.log(base),
                        math.log(factor),
                        *(count * math.log(activity) for activity, count in terms),
                    ]
                )
            )
        except OverflowError as exc:
            raise ValueError(f"effective_rate_out_of_range:{step}") from exc
        if not folded:
            raise ValueError(f"effective_rate_out_of_range:{step}")
    return folded


def _rates(model: Model) -> list[Rate]:
    binding = model.network
    activities, upstream = {}, {}
    if binding is not None:
        if binding.site_type_pools.keys() != model.site_types.keys():
            raise ValueError("incomplete_network_site_type_pool_mapping")
        if set(binding.site_type_pools.values()) - binding.document.pools.keys():
            raise ValueError("unknown_network_site_pool")
        for site_type, states in model.site_types.items():
            pool = binding.site_type_pools[site_type]
            for state in states:
                species = binding.document.species.get(state)
                if species is None or species.sites != {pool: 1}:
                    raise ValueError(
                        f"network_state_requires_one_slot_in_mapped_pool:{site_type}:{state}"
                    )
        _, activities, _, _, rows = _compile(binding.document)
        upstream = {row["ts"]: row for row in rows}
    elif any(isinstance(rule.rate, NetworkRate) for rule in model.rules):
        raise ValueError("open_network_document_required")

    rates = []
    for rule in model.rules:
        rate = rule.rate
        if isinstance(rate, SuppliedRate):
            changes = {k: v for k, v in rate.reservoir_change.items() if v}
            if binding is not None and changes.keys() - activities.keys():
                raise ValueError(f"unknown_network_reservoir:{rule.id}")
            rates.append(Rate(rate.forward_s_inv, rate.reverse_s_inv, changes, rate.model_dump()))
            continue
        if rate.ts not in upstream:
            raise ValueError(f"unknown_open_network_transition_state:{rate.ts}")
        row = upstream[rate.ts]
        for side, states in (
            ("reactants", Counter(role.before for role in rule.roles)),
            ("products", Counter(role.after for role in rule.roles)),
        ):
            expected = {name: n for name, n in row[side].items() if name not in activities}
            if states != expected:
                raise ValueError(f"open_network_surface_stoichiometry_mismatch:{rule.id}:{side}")
        change = {
            n: row["products"].get(n, 0) - row["reactants"].get(n, 0)
            for n in sorted(activities)
            if row["products"].get(n, 0) != row["reactants"].get(n, 0)
        }
        kf = _fold_activity(
            row["forward_s_inv"], rate.factor_per_assignment, row["reactants"], activities, rate.ts
        )
        kr = _fold_activity(
            row["reverse_s_inv"], rate.factor_per_assignment, row["products"], activities, rate.ts
        )
        provenance = {
            **rate.model_dump(),
            "source": binding.source,
            "evidence_kind": binding.evidence_kind,
            "upstream_rate": row,
            "reservoir_activities": {
                n: activities[n]
                for n in sorted(row["reactants"].keys() | row["products"].keys())
                if n in activities
            },
        }
        rates.append(Rate(kf, kr, change, provenance))
    if (
        upstream
        and {r.rate.ts for r in model.rules if isinstance(r.rate, NetworkRate)} != upstream.keys()
    ):
        raise ValueError("open_network_transition_state_missing_spatial_mapping")
    return rates


def _instances(model, site_types, site_groups, edge_groups, rates):
    instances = []
    seen = {}
    for index, (rule, rate) in enumerate(zip(model.rules, rates, strict=True)):
        arity = len(rule.roles)
        if (arity == 1) != (rule.edge_kind is None):
            raise ValueError(f"edge_kind_required_for_two_roles_only:{rule.id}")
        if arity == 1 and rule.orientation != "either":
            raise ValueError(f"orientation_requires_edge:{rule.id}")
        for role in rule.roles:
            if {role.before, role.after} - set(model.site_types.get(role.site_type, ())):
                raise ValueError(f"undeclared_role_state_or_site_type:{rule.id}:{role.site_type}")
        before = tuple(role.before for role in rule.roles)
        after = tuple(role.after for role in rule.roles)
        if before == after:
            raise ValueError(f"unchanged_lattice_event:{rule.id}")
        allowed_types = tuple(role.site_type for role in rule.roles)
        if arity == 1:
            assignments = ((site,) for site in site_groups.get(allowed_types[0], ()))
        else:
            matches = edge_groups.get(rule.edge_kind, ())
            if rule.orientation != "either" and any(not directed for _, _, directed in matches):
                raise ValueError(f"oriented_rule_requires_directed_edge_kind:{rule.id}")
            assignments = (
                order
                for a, b, _ in matches
                for order in _edge_orders(a, b, rule.orientation)
                if (site_types[order[0]], site_types[order[1]]) == allowed_types
            )
        start = len(instances)
        changes = tuple(sorted(rate.reservoir_change.items()))
        for assignment in assignments:
            slots = tuple(sorted(zip(assignment, before, after, strict=True)))
            flipped = tuple((i, right, left) for i, left, right in slots)
            key = (slots, changes)
            reverse_key = (flipped, tuple((name, -n) for name, n in changes))
            if key in seen or reverse_key in seen:
                owner = seen[key] if key in seen else seen[reverse_key]
                if owner != index:
                    raise ValueError(
                        f"duplicate_lattice_transition:{model.rules[owner].id}:{rule.id}"
                    )
                split = rule.local_balance.barrier_split if rule.local_balance else 0.5
                if key not in seen and (rate.forward != rate.reverse or split != 0.5):
                    raise ValueError(
                        f"asymmetric_rates_on_unoriented_reverse_assignments:{rule.id}"
                    )
                continue
            if len(instances) == MAX_INSTANCES:
                raise ValueError("lattice_event_instance_limit_exceeded")
            seen[key] = index
            instances.append(Instance(index, assignment, before, after))
        if len(instances) == start:
            raise ValueError(f"no_matching_lattice_sites_or_edges:{rule.id}")
    return instances


def _edge_orders(a: int, b: int, orientation: str):
    if orientation == "along":
        return ((a, b),)
    if orientation == "against":
        return ((b, a),)
    return ((a, b), (b, a))


def compile_model(model: Model) -> Compiled:
    if model.equilibration_s >= model.end_time_s:
        raise ValueError("equilibration_must_end_before_production_end")
    if len(set(model.seeds)) != len(model.seeds):
        raise ValueError("replica_seeds_must_be_unique")
    if len({rule.id for rule in model.rules}) != len(model.rules):
        raise ValueError("duplicate_lattice_rule_id")
    for kind, states in model.site_types.items():
        if not states or len(set(states)) != len(states):
            raise ValueError(f"site_type_requires_unique_states:{kind}")
    sites, indexed = _lattice(model)
    edges = [(a, b, kind) for a, b, kind, _ in indexed]
    directed_edges = [directed for _, _, _, directed in indexed]
    site_types = [site.site_type for site in sites]
    site_groups: dict[str, list[int]] = {}
    for index, kind in enumerate(site_types):
        site_groups.setdefault(kind, []).append(index)
    if site_groups.keys() != model.site_types.keys():
        raise ValueError("declared_site_type_absent_from_lattice")
    tof_types = model.tof_site_types if model.tof_site_types is not None else sorted(site_groups)
    if (
        not tof_types
        or len(set(tof_types)) != len(tof_types)
        or set(tof_types) - site_groups.keys()
    ):
        raise ValueError("invalid_tof_site_types")
    edge_groups: dict[str, list[tuple[int, int, bool]]] = {}
    incident_edges: list[list[int]] = [[] for _ in sites]
    for index, (a, b, kind, directed) in enumerate(indexed):
        edge_groups.setdefault(kind, []).append((a, b, directed))
        incident_edges[a].append(index)
        incident_edges[b].append(index)
    rates = _rates(model)
    instances = _instances(model, site_types, site_groups, edge_groups, rates)
    incident_instances: list[list[int]] = [[] for _ in sites]
    for index, instance in enumerate(instances):
        for site in instance.sites:
            incident_instances[site].append(index)
    counts = {kind: len(site_groups[kind]) for kind in sorted(site_groups)}
    return Compiled(
        sites,
        edges,
        directed_edges,
        instances,
        rates,
        incident_instances,
        incident_edges,
        counts,
        sum(counts[kind] for kind in tof_types),
    )
