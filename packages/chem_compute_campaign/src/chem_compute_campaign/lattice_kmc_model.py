"""Compile explicit lattice geometry and local chemistry into reaction instances."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import product
from typing import Annotated, Literal

from pydantic import Field, model_serializer, model_validator

from .kinetic_conditions import Conditions, PotentialResponse, condition, potential_response
from .kinetic_handoff import Input, Name
from .open_kinetics import OpenNetwork, _compile, _species_inventory

INPUT_VERSION = "chem.compute.lattice-kmc-input.v1"
MAX_SITES = 100_000
MAX_EDGES = 500_000
MAX_INSTANCES = 1_000_000
MAX_MOTIF_CANDIDATES = 8 * MAX_INSTANCES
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
    equilibrium_state_grand_energies_ev: dict[Name, dict[Name, float]] | None = Field(
        default=None,
        description="Grand energies by site type and state at the declared reservoir conditions.",
    )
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
    pathway: Name | None = Field(
        default=None,
        description="Distinct physical pathway when multiple rules share one transition.",
    )
    roles: list[Role] = Field(min_length=1, max_length=3)
    edge_kind: Name | None = None
    motif: Literal["open_chain", "triangle"] | None = Field(
        default=None,
        description="Three-role geometry. The second role is central in an open chain.",
    )
    orientation: Literal["either", "along", "against"] = "either"
    rate: Annotated[SuppliedRate | NetworkRate, Field(discriminator="mode")]
    local_balance: LocalBalance | None = None


class LatticePotentialStage(Input):
    end_time_s: Positive
    potential_v: float
    ph: float | None = Field(
        default=None, description="CHE only. Omit to use network.che.ph for this stage."
    )
    reservoir_activities: dict[Name, Annotated[float, Field(ge=0)]] = Field(
        default_factory=dict,
        description="Absolute dimensionless activities for this stage; omitted reservoirs use the reference.",
    )

    @model_serializer(mode="wrap")
    def serialize_stage(self, handler):
        # Do not change existing grid checkpoint identities.
        data = handler(self)
        if self.ph is None:
            data.pop("ph", None)
        return data


class LatticePotentialProtocol(Input):
    stages: list[LatticePotentialStage] = Field(min_length=2, max_length=32)
    evidence: Name


class NetworkBinding(Input):
    document: OpenNetwork
    source: Name
    evidence_kind: Literal["synthetic", "replay", "supplied"]
    site_type_pools: dict[Name, Name] = Field(min_length=1)
    che: Conditions | None = Field(
        default=None,
        description="Linear CHE shifts on unshifted MKM energies (eV), exclusive of a grand-energy grid.",
    )
    potential_response: PotentialResponse | None = Field(
        default=None, description="Grand-energy grid on the unshifted open network."
    )
    potential_protocol: LatticePotentialProtocol | None = Field(
        default=None,
        description="Piecewise-constant potential on one trajectory, with absolute end times in s.",
    )

    @model_validator(mode="after")
    def check_electrochemical_inputs(self):
        if self.che and self.potential_response:
            raise ValueError("potential_energy_grid_cannot_reapply_CHE")
        if self.potential_protocol:
            for stage in self.potential_protocol.stages:
                if not self.che and stage.ph is not None:
                    raise ValueError("lattice_potential_protocol_ph_requires_CHE")
                if self.che and stage.reservoir_activities.keys() & {self.che.electron, self.che.proton}:
                    raise ValueError("lattice_CHE_reservoir_activity_override")
        return self

    @model_serializer(mode="wrap")
    def serialize_protocol(self, handler):
        data = handler(self)
        if self.che is None:
            data.pop("che", None)
        if self.potential_protocol is None:
            data.pop("potential_protocol", None)
        return data


class Composition(Input):
    formula: str
    charge: int


class Chemistry(Input):
    source: Name
    surface: dict[Name, Composition]
    reservoirs: dict[Name, Composition]


class RefillStage(Input):
    end_time_s: Positive
    refill_rate_per_s: float = Field(ge=0)


class InventorySpec(Input):
    initial_amount: float = Field(ge=0)
    capacity: Positive | None = None
    refill_rate_per_s: float = Field(ge=0, default=0.0)
    amount_per_activity: Positive = Field(
        default=1.0, description="Amount per simulated cell for one unit of dimensionless activity.",
    )
    refill_stages: list[RefillStage] = Field(
        default_factory=list, max_length=32,
        description="Absolute end times in s. If supplied, stages replace the constant refill rate.",
    )
    source: Name

    @model_validator(mode="after")
    def validate_capacity(self):
        if self.capacity is not None and self.initial_amount > self.capacity:
            raise ValueError("lattice_inventory_initial_exceeds_capacity")
        if self.refill_stages and self.refill_rate_per_s:
            raise ValueError("lattice_inventory_refill_stages_replace_constant")
        return self


class Model(Input):
    contract_version: Literal[INPUT_VERSION] = INPUT_VERSION
    lattice: Annotated[ExplicitLattice | PeriodicLattice, Field(discriminator="mode")]
    site_types: dict[Name, list[Name]] = Field(min_length=1)
    rules: list[Rule] = Field(min_length=1)
    network: NetworkBinding | None = None
    thermodynamics: Thermodynamics | None = None
    chemistry: Chemistry | None = None
    inventory: dict[Name, InventorySpec] = Field(default_factory=dict)
    tof_site_types: list[Name] | None = None
    seeds: list[Seed] = Field(min_length=1, max_length=128)
    equilibration_s: Seconds
    end_time_s: Positive
    production_blocks: Annotated[int, Field(ge=2, le=64)] | None = None
    track_exposure: list[Name] = Field(
        default_factory=list,
        max_length=64,
        description="Rule IDs for integration of combined forward and reverse propensity.",
    )


@dataclass(frozen=True, slots=True)
class Instance:
    rule_index: int
    sites: tuple[int, ...]
    before: tuple[str, ...]
    after: tuple[str, ...]
    changed_sites: tuple[int, ...]


@dataclass(frozen=True, slots=True)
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
    chemistry_report: dict


def _periodic_sites(lattice: PeriodicLattice, *, track_offsets: bool):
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

    sites, edges, offsets = [], [], []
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
                if track_offsets:
                    offsets.append(tuple(bond.offset))
    if lattice.initial_overrides.keys() - {site.id for site in sites}:
        raise ValueError("unknown_initial_override_site")
    return sites, edges, offsets


def _lattice(model: Model):
    lattice = model.lattice
    if isinstance(lattice, ExplicitLattice):
        sites, edges = lattice.sites, lattice.edges
        offsets = []
    else:
        sites, edges, offsets = _periodic_sites(
            lattice, track_offsets=any(rule.motif == "triangle" for rule in model.rules)
        )
    site_indices = {site.id: index for index, site in enumerate(sites)}
    if len(site_indices) != len(sites):
        raise ValueError("duplicate_lattice_site_id")
    for site in sites:
        if site.initial not in model.site_types.get(site.site_type, ()):
            raise ValueError(f"undeclared_lattice_site_type_or_state:{site.id}")
    seen = set()
    indexed = []
    periodic_offsets = {}
    for index, edge in enumerate(edges):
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
        if offsets:
            a_index, b_index = directed_endpoints
            periodic_offsets[a_index, b_index] = offsets[index]
            periodic_offsets[b_index, a_index] = tuple(-shift for shift in offsets[index])
    return sites, sorted(indexed), periodic_offsets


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
    potential_context = None
    che_context = None
    che_shifts = {}
    protected = set()
    if binding is not None:
        if any(step.coverage_barrier is not None for step in binding.document.steps):
            raise ValueError("coverage_dependent_barrier_requires_explicit_spatial_interactions")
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
        network = binding.document
        if binding.che is not None:
            protected = {binding.che.electron, binding.che.proton}
            if protected & model.inventory.keys():
                raise ValueError("lattice_CHE_reservoir_cannot_use_finite_inventory")
            che = binding.che.model_dump(mode="json")
            request, evidence = condition({**network.model_dump(mode="json"), "che": che})
            network = OpenNetwork.model_validate(request)
            che_shifts = evidence["shifts"]
            che_context = {
                "input_sha256": digest(che),
                "evaluated_network_sha256": digest(network.model_dump(mode="json")),
                **{key: evidence[key] for key in (
                    "model", "temperature_k", "potential_v", "ph", "potential_reference_v",
                    "ph_reference", "reference_ref", "convention", "constant_potential_verified",
                )},
            }
        elif binding.potential_response is not None:
            grid = binding.potential_response.model_dump(mode="json")
            request, evidence = potential_response(
                {**network.model_dump(mode="json"), "potential_response": grid}
            )
            network = OpenNetwork.model_validate(request)
            potential_context = {
                "input_sha256": digest(grid),
                "evaluated_network_sha256": digest(network.model_dump(mode="json")),
                "model": evidence["model"], "potential_v": evidence["potential_v"],
                "potential_scale": evidence["potential_scale"],
                "interpolation_bracket_v": evidence["interpolation_bracket_v"],
                "constant_potential_verified": evidence["constant_potential_verified"],
            }
        _, activities, _, _, rows = _compile(network)
        upstream = {row["ts"]: row for row in rows}
    elif any(isinstance(rule.rate, NetworkRate) for rule in model.rules):
        raise ValueError("open_network_document_required")

    rates = []
    for rule in model.rules:
        rate = rule.rate
        if isinstance(rate, SuppliedRate):
            changes = {k: v for k, v in rate.reservoir_change.items() if v}
            if changes.keys() & protected:
                raise ValueError(f"lattice_CHE_exchange_requires_mapped_rates:{rule.id}")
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
        external_activities = {
            name: value for name, value in activities.items() if name not in model.inventory
        }
        kf = _fold_activity(
            row["forward_s_inv"], rate.factor_per_assignment, row["reactants"],
            external_activities, rate.ts,
        )
        kr = _fold_activity(
            row["reverse_s_inv"], rate.factor_per_assignment, row["products"],
            external_activities, rate.ts,
        )
        provenance = {
            **rate.model_dump(),
            "source": binding.source,
            "evidence_kind": binding.evidence_kind,
            "upstream_rate": row,
            "rate_basis": "upstream_standard_state_times_reservoir_activity_powers_and_assignment_factor",
            "reservoir_activity_exponents": {
                direction: {name: count for name, count in row[side].items() if name in activities}
                for direction, side in (("forward", "reactants"), ("reverse", "products"))
            },
            "reservoir_activities": {
                n: external_activities.get(n, 1.0)
                for n in sorted(row["reactants"].keys() | row["products"].keys())
                if n in activities
            },
        }
        finite = model.inventory.keys() & (row["reactants"].keys() | row["products"].keys())
        if finite:
            provenance["rate_basis"] = "unit_finite_activity_times_external_activities_and_assignment_factor"
            provenance["replaced_reference_activities"] = {n: activities[n] for n in sorted(finite)}
        if potential_context is not None:
            # Local balance is recorded per rule, not per potential.
            provenance["potential_response"] = potential_context.copy()
        if che_context is not None:
            provenance["che"] = {
                **che_context,
                "transfer_coefficient": binding.che.transfer_coefficients.get(rate.ts),
                **che_shifts.get(rate.ts, {}),
            }
        rates.append(Rate(kf, kr, change, provenance))
    if (
        upstream
        and {r.rate.ts for r in model.rules if isinstance(r.rate, NetworkRate)} != upstream.keys()
    ):
        raise ValueError("open_network_transition_state_missing_spatial_mapping")
    return rates


def _chemical_balance(model, rates):
    declaration = model.chemistry
    network = model.network
    if declaration is None and network is None:
        return {"status": "unchecked", "reason": "composition_not_declared"}
    surface_names = {state for states in model.site_types.values() for state in states}
    reservoir_names = {name for rate in rates for name in rate.reservoir_change}
    if declaration is not None:
        if (
            declaration.surface.keys() != surface_names
            or declaration.reservoirs.keys() != reservoir_names
        ):
            raise ValueError("lattice_chemistry_requires_all_surface_states_and_reservoirs")
        surface, reservoirs = declaration.surface, declaration.reservoirs
        source = declaration.source
    else:
        surface = {name: network.document.species[name] for name in surface_names}
        reservoirs = {name: network.document.species[name] for name in reservoir_names}
        source = network.source

    solids = {name: _species_inventory(name, row, surface=True) for name, row in surface.items()}
    gases = {name: _species_inventory(name, row, surface=False) for name, row in reservoirs.items()}
    if declaration is not None and network is not None:
        for observed, is_surface in ((solids, True), (gases, False)):
            if any(
                counts != _species_inventory(name, network.document.species[name], surface=is_surface)
                for name, counts in observed.items()
            ):
                raise ValueError("lattice_chemistry_open_network_composition_mismatch")
    for rule, rate in zip(model.rules, rates, strict=True):
        balance = Counter()
        for role in rule.roles:
            balance.update(solids[role.after])
            balance.subtract(solids[role.before])
        for name, count in rate.reservoir_change.items():
            balance.update({key: value * count for key, value in gases[name].items()})
        invalid = ",".join(sorted(key for key, amount in balance.items() if amount))
        if invalid:
            raise ValueError(f"lattice_atom_or_charge_balance_failure:{rule.id}:{invalid}")
    return {"status": "checked", "source": source, "rule_count": len(model.rules)}


def _instances(model, site_types, site_groups, edge_groups, rates, offsets):
    instances = []
    seen = {}
    labeled = {}
    first_labeled = {}
    for index, (rule, rate) in enumerate(zip(model.rules, rates, strict=True)):
        arity = len(rule.roles)
        if (arity == 1) != (rule.edge_kind is None):
            raise ValueError(f"edge_kind_required_for_multi_site_rule:{rule.id}")
        if (arity == 3) != (rule.motif is not None):
            raise ValueError(f"motif_required_for_three_roles_only:{rule.id}")
        if arity == 1 and rule.orientation != "either":
            raise ValueError(f"orientation_requires_edge:{rule.id}")
        if arity == 3 and rule.motif == "triangle" and rule.orientation != "either":
            raise ValueError(f"triangle_requires_unoriented_roles:{rule.id}")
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
            orders = (
                order for a, b, _ in matches for order in _edge_orders(a, b, rule.orientation)
            )
            if arity == 3:
                orders = _three_site_orders(orders, matches, rule.motif, offsets)
            assignments = (
                order
                for order in orders
                if tuple(site_types[site] for site in order) == allowed_types
            )
        start = len(instances)
        changes = tuple(sorted(rate.reservoir_change.items()))
        for assignment in assignments:
            slots = tuple(sorted(zip(assignment, before, after, strict=True)))
            flipped = tuple((i, right, left) for i, left, right in slots)
            key = (slots, changes)
            reverse_key = (flipped, tuple((name, -n) for name, n in changes))
            assigned = seen
            if rule.pathway is not None:
                owner = seen.get(key, seen.get(reverse_key))
                if owner is not None:
                    raise ValueError(
                        f"duplicate_lattice_transition:{model.rules[owner].id}:{rule.id}"
                    )
                first_labeled.setdefault(min(key, reverse_key), index)
                assigned = labeled
                key, reverse_key = (key, rule.pathway), (reverse_key, rule.pathway)
            else:
                owner = first_labeled.get(min(key, reverse_key)) if first_labeled else None
                if owner is not None:
                    raise ValueError(
                        f"duplicate_lattice_transition:{model.rules[owner].id}:{rule.id}"
                    )
            if key in assigned or reverse_key in assigned:
                owner = assigned[key] if key in assigned else assigned[reverse_key]
                if owner != index:
                    raise ValueError(
                        f"duplicate_lattice_transition:{model.rules[owner].id}:{rule.id}"
                    )
                split = rule.local_balance.barrier_split if rule.local_balance else 0.5
                if key not in assigned and (rate.forward != rate.reverse or split != 0.5):
                    raise ValueError(
                        f"asymmetric_rates_on_unoriented_reverse_assignments:{rule.id}"
                    )
                continue
            if len(instances) == MAX_INSTANCES:
                raise ValueError("lattice_event_instance_limit_exceeded")
            assigned[key] = index
            changed = tuple(
                site
                for site, left, right in zip(assignment, before, after, strict=True)
                if left != right
            )
            instances.append(Instance(index, assignment, before, after, changed))
        if len(instances) == start:
            raise ValueError(f"no_matching_lattice_sites_or_edges:{rule.id}")
    return instances


def _edge_orders(a: int, b: int, orientation: str):
    if orientation == "along":
        return ((a, b),)
    if orientation == "against":
        return ((b, a),)
    return ((a, b), (b, a))


def _three_site_orders(orders, matches, motif, offsets):
    neighbors = {}
    incoming = Counter()
    for a, b in orders:
        neighbors.setdefault(a, []).append(b)
        incoming[b] += 1
    if sum(incoming[node] * len(links) for node, links in neighbors.items()) > MAX_MOTIF_CANDIDATES:
        raise ValueError("lattice_three_site_motif_candidate_limit_exceeded")
    links = {(min(a, b), max(a, b)) for a, b, _ in matches}
    triangle = motif == "triangle"
    for a, adjacent in neighbors.items():
        for center in adjacent:
            for b in neighbors.get(center, ()):
                if a == b or ((min(a, b), max(a, b)) in links) != triangle:
                    continue
                if (
                    triangle
                    and offsets
                    and any(
                        x + y + z
                        for x, y, z in zip(
                            offsets[a, center], offsets[center, b], offsets[b, a], strict=True
                        )
                    )
                ):
                    continue  # The loop closes only after folding periodic images.
                yield (a, center, b)


def compile_model(model: Model) -> Compiled:
    if model.equilibration_s >= model.end_time_s:
        raise ValueError("equilibration_must_end_before_production_end")
    if len(set(model.seeds)) != len(model.seeds):
        raise ValueError("replica_seeds_must_be_unique")
    if len({rule.id for rule in model.rules}) != len(model.rules):
        raise ValueError("duplicate_lattice_rule_id")
    if len(set(model.track_exposure)) != len(model.track_exposure) or (
        set(model.track_exposure) - {rule.id for rule in model.rules}
    ):
        raise ValueError("lattice_track_exposure_requires_unique_rule_ids")
    for kind, states in model.site_types.items():
        if not states or len(set(states)) != len(states):
            raise ValueError(f"site_type_requires_unique_states:{kind}")
    sites, indexed, offsets = _lattice(model)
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
    instances = _instances(model, site_types, site_groups, edge_groups, rates, offsets)
    chemistry_report = _chemical_balance(model, rates)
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
        chemistry_report,
    )
