"""Finite-reservoir references for independent site populations."""

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import Field
from scipy.constants import Avogadro, Boltzmann, elementary_charge

from .bridge_inventory import audit_inventory_trace
from .kinetic_handoff import Input, Name, propagate_closed_network
from .lattice_kmc import run_lattice_kmc
from .lattice_kmc_model import RefillStage, digest
from .lattice_kmc_products import paired_ratio_evidence
from .open_kinetics import net_product_selectivity


class ProductBarrierCovariance(Input):
    steps: list[Name] = Field(min_length=2, max_length=2)
    covariance_ev2: list[Annotated[list[float], Field(min_length=2, max_length=2)]] = Field(
        min_length=2, max_length=2
    )
    source_ref: Name


class SweepCondition(Input):
    grid_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    index: Annotated[int, Field(ge=0)]


class FilmComponent(Input):
    """One finite reservoir coupled to one explicitly typed surface population."""

    reservoir: Name
    adsorption_step: Name
    site_type: Name
    site_count: Annotated[int, Field(ge=1, le=64)]


class RefillProtocol(Input):
    source_ref: Name
    stages: list[RefillStage] = Field(min_length=1, max_length=32)


class FiniteFilm(Input):
    reservoir: Name | None = None
    adsorption_step: Name | None = None
    product_steps: list[Name] = Field(default_factory=list, max_length=2)
    site_count: Annotated[int, Field(ge=1, le=64)]
    seeds: list[Annotated[int, Field(ge=0, le=2**32 - 1)]] = Field(min_length=2, max_length=64)
    max_omitted_exchange_probability: Annotated[float, Field(ge=0, lt=1)]
    site_equivalence_ref: Name
    trace_seeds: list[int] = Field(default_factory=list, max_length=4)
    product_barrier_covariance: ProductBarrierCovariance | None = None
    require_paired_bulk_activity: bool = False
    exchange_model: Literal["closed", "immigration_death"] = "closed"
    volume_nm3: Annotated[float, Field(gt=0)] | None = None
    volume_source_ref: Name | None = None
    event_budget: Annotated[int, Field(ge=1, le=4096)] = 4096
    stop_time_s: Annotated[float, Field(gt=0)] | None = None
    checkpoint: dict | None = None
    refill_protocols: dict[Name, RefillProtocol] | None = Field(default=None, min_length=1)
    sweep_condition: SweepCondition | None = None
    components: list[FilmComponent] | None = Field(
        default=None,
        min_length=2,
        max_length=8,
        description=(
            "Explicit reservoir/site populations for multi-component finite films. "
            "Each component is independently inventory-audited."
        ),
    )


def _integer_inventory(value):
    if (
        not math.isfinite(value)
        or not 0 <= value <= 10**9
        or not math.isclose(value, round(value), rel_tol=0, abs_tol=1e-8)
    ):
        raise ValueError("finite_film_requires_integer_particle_and_site_counts")
    return round(value)


def _closed_cell(prediction, cfg):
    film = prediction.get("film_boundary") or {}
    if (
        prediction.get("type") != "open_mass_action"
        or set(film) != {cfg.reservoir}
        or prediction.get("lateral_interactions")
        or prediction.get("potential_response")
    ):
        raise ValueError("finite_film_requires_fixed_open_network_with_one_finite_reservoir")
    rates = {row["ts"]: row for row in prediction["rates"]}
    requested = [cfg.adsorption_step, *cfg.product_steps]
    if set(rates) != set(requested) or len(set(requested)) != len(requested):
        raise ValueError("finite_film_requires_complete_adsorption_and_product_network")
    if any(
        row["reference_state"] != "solution-1M" or row.get("coverage_barrier")
        for row in rates.values()
    ):
        raise ValueError("finite_film_requires_fixed_solution_1M_rates")
    ads = rates[cfg.adsorption_step]
    species = prediction["species"]
    surface = {key for key, row in species.items() if row["sites"]}
    if (
        len(surface) != 2
        or len(prediction["pools"]) != 1
        or list(prediction["pools"].values()) != [1.0]
        or not all(list(species[key]["sites"].values()) == [1] for key in surface)
        or ads["products"] not in [{key: 1} for key in surface]
    ):
        raise ValueError("finite_film_requires_single_site_unit_adsorption")
    occupied = next(iter(ads["products"]))
    vacant = next(iter(surface - {occupied}))
    if ads["reactants"] != {vacant: 1, cfg.reservoir: 1}:
        raise ValueError("finite_film_requires_single_site_unit_adsorption")
    activities = prediction["reservoir_activities"]
    product_rates = {}
    for key in cfg.product_steps:
        row = rates[key]
        products = row["products"].keys() - {vacant}
        product = next(iter(products), None)
        if (
            row["reactants"] != {occupied: 1}
            or len(products) != 1
            or row["products"] != {vacant: 1, product: 1}
            or product == cfg.reservoir
            or activities.get(product) != 0
            or product in product_rates
        ):
            raise ValueError("finite_film_requires_distinct_zero_activity_product_sinks")
        product_rates[product] = row["forward_s_inv"]
    layer = film[cfg.reservoir]
    capacity = cfg.site_count * layer["amount_per_site_per_activity"]
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError("finite_film_invalid_cell_capacity")
    if (cfg.volume_nm3 is None) != (cfg.volume_source_ref is None):
        raise ValueError("finite_film_requires_volume_and_source_together")
    if cfg.volume_nm3 is not None and not math.isclose(
        capacity, cfg.volume_nm3 * 1e-24 * Avogadro, rel_tol=1e-8
    ):
        raise ValueError("finite_film_volume_disagrees_with_ideal_1M_capacity")
    count = _integer_inventory(capacity * layer["initial_activity"])
    covered = _integer_inventory(cfg.site_count * prediction["initial"][occupied])
    horizon = prediction["time_s"]
    return ads, product_rates, capacity, count, covered, layer, horizon


def _component_cell(prediction, cfg):
    """Validate and normalize an explicit multi-reservoir film declaration."""
    components = cfg.components
    film = prediction.get("film_boundary") or {}
    reservoirs = {component.reservoir for component in components}
    site_types = {component.site_type for component in components}
    if (
        prediction.get("type") != "open_mass_action"
        or set(film) != reservoirs
        or prediction.get("lateral_interactions")
        or prediction.get("potential_response")
    ):
        raise ValueError("finite_film_components_require_fixed_open_network")
    if len(reservoirs) != len(components) or len(site_types) != len(components):
        raise ValueError("finite_film_components_require_unique_reservoirs_and_site_types")
    if any(value.startswith("film-bulk:") for value in site_types):
        raise ValueError("finite_film_reserved_bulk_rule_prefix")
    if sum(component.site_count for component in components) != cfg.site_count:
        raise ValueError("finite_film_component_site_counts_must_sum_to_site_count")
    rates = {row["ts"]: row for row in prediction["rates"]}
    if any(identifier.startswith("film-bulk:") for identifier in rates):
        raise ValueError("finite_film_reserved_bulk_rule_prefix")
    requested = [component.adsorption_step for component in components] + cfg.product_steps
    if len(set(requested)) != len(requested) or set(requested) != rates.keys():
        raise ValueError("finite_film_requires_complete_adsorption_and_product_network")
    if any(
        row["reference_state"] != "solution-1M" or row.get("coverage_barrier")
        for row in rates.values()
    ):
        raise ValueError("finite_film_requires_fixed_solution_1M_rates")
    species = prediction["species"]
    if not prediction["pools"] or any(value <= 0 for value in prediction["pools"].values()):
        raise ValueError("finite_film_components_require_positive_site_pools")
    if site_types != prediction["pools"].keys():
        raise ValueError("finite_film_components_require_declared_site_pools")
    reference_sites = cfg.site_count / math.fsum(prediction["pools"].values())
    if any(
        not math.isclose(item.site_count / reference_sites, prediction["pools"][item.site_type],
                         rel_tol=1e-10)
        for item in components
    ):
        raise ValueError("finite_film_component_site_counts_disagree_with_MKM_pool_basis")
    activities = prediction["reservoir_activities"]
    _check_refill(cfg, reservoirs, prediction["time_s"])
    normalized = []
    seen_surface = set()
    temperatures = set()
    for component in components:
        row = rates[component.adsorption_step]
        if (set(row["reactants"]) | set(row["products"])) - set(species):
            raise ValueError("finite_film_component_unknown_species")
        reactant_surface = [
            name for name, amount in row["reactants"].items() if species[name]["sites"] and amount == 1
        ]
        product_surface = [
            name for name, amount in row["products"].items() if species[name]["sites"] and amount == 1
        ]
        if (
            row["reactants"].get(component.reservoir) != 1
            or len(reactant_surface) != 1
            or len(product_surface) != 1
            or set(row["reactants"]) != {reactant_surface[0], component.reservoir}
            or set(row["products"]) != {product_surface[0]}
            or species[reactant_surface[0]]["sites"] != {component.site_type: 1}
            or species[product_surface[0]]["sites"] != {component.site_type: 1}
            or reactant_surface[0] in seen_surface
            or product_surface[0] in seen_surface
        ):
            raise ValueError("finite_film_component_requires_unit_site_adsorption")
        seen_surface.update((reactant_surface[0], product_surface[0]))
        layer = film[component.reservoir]
        capacity = reference_sites * layer["amount_per_site_per_activity"]
        if not math.isfinite(capacity) or capacity <= 0:
            raise ValueError("finite_film_invalid_cell_capacity")
        count = _integer_inventory(capacity * layer["initial_activity"])
        covered = _integer_inventory(
            reference_sites * prediction["initial"][product_surface[0]]
        )
        vacant_count = _integer_inventory(reference_sites * prediction["initial"][reactant_surface[0]])
        if covered + vacant_count != component.site_count:
            raise ValueError("finite_film_component_initial_site_balance_failure")
        temperatures.add(row["temperature_k"])
        normalized.append(
            dict(
                reservoir=component.reservoir,
                adsorption_step=component.adsorption_step,
                site_type=component.site_type,
                site_count=component.site_count,
                vacant=reactant_surface[0],
                occupied=product_surface[0],
                layer=layer,
                capacity=capacity,
                initial_count=count,
                covered=covered,
            )
        )
    if seen_surface != prediction["initial"].keys():
        raise ValueError("finite_film_components_require_all_surface_species")
    temperatures.update(rates[key]["temperature_k"] for key in cfg.product_steps)
    if len(temperatures) != 1:
        raise ValueError("finite_film_components_require_common_temperature")
    product_rates = {}
    product_steps = {}
    product_component = {}
    for key in cfg.product_steps:
        row = rates[key]
        matches = [item for item in normalized if row["reactants"] == {item["occupied"]: 1}]
        products = row["products"].keys() - {item["vacant"] for item in matches}
        product = next(iter(products), None)
        if (
            len(matches) != 1
            or len(products) != 1
            or row["products"] != {matches[0]["vacant"]: 1, product: 1}
            or product in reservoirs
            or activities.get(product) != 0
            or product in product_rates
        ):
            raise ValueError("finite_film_components_require_distinct_zero_activity_product_sinks")
        product_rates[product] = row["forward_s_inv"]
        product_steps[product] = key
        product_component[product] = matches[0]["site_type"]
    if reservoirs & {f"product:{product}" for product in product_rates}:
        raise ValueError("finite_film_reservoir_conflicts_with_product_counter")
    if (cfg.volume_nm3 is None) != (cfg.volume_source_ref is None):
        raise ValueError("finite_film_requires_volume_and_source_together")
    if cfg.volume_nm3 is not None:
        expected_capacity = cfg.volume_nm3 * 1e-24 * Avogadro
        if any(
            not math.isclose(item["capacity"], expected_capacity, rel_tol=1e-8)
            for item in normalized
        ):
            raise ValueError("finite_film_components_volume_disagrees_with_ideal_1M_capacity")
    return dict(
        components=normalized,
        products=product_rates,
        product_steps=product_steps,
        product_component=product_component,
        rates=rates,
        reference_sites=reference_sites,
        horizon=prediction["time_s"],
        temperature_k=next(iter(temperatures)),
    )


def _check_refill(cfg, reservoirs, horizon):
    if not cfg.refill_protocols:
        return
    if cfg.exchange_model != "immigration_death":
        raise ValueError("finite_film_refill_requires_open_exchange")
    if cfg.refill_protocols.keys() - reservoirs:
        raise ValueError("finite_film_refill_requires_mapped_reservoir")
    for protocol in cfg.refill_protocols.values():
        ends = [stage.end_time_s for stage in protocol.stages]
        if ends != sorted(set(ends)) or ends[-1] != horizon:
            raise ValueError("finite_film_refill_end_times_must_cover_MKM_horizon")


def _add_exchange_rules(
    rules, sites, site_types, reservoir, layer, capacity, *, prefix, refill, activity_scale
):
    exchange = layer["exchange_s_inv"]
    if not exchange:
        return
    feed = 0.0 if refill else exchange * capacity * layer["bulk_activity"]
    efflux = exchange * activity_scale
    if not math.isfinite(feed) or not math.isfinite(efflux):
        raise ValueError("finite_film_exchange_propensity_out_of_range")
    # A single auxiliary bit schedules exchange without changing catalytic occupancy.
    site_types[prefix] = ["0", "1"]
    sites.append({"id": prefix, "site_type": prefix, "initial": "0"})
    for direction, rate, change in (("feed", feed, 1), ("efflux", efflux, -1)):
        if rate:
            for before, after in (("0", "1"), ("1", "0")):
                rules.append(
                    dict(
                        id=f"{prefix}:{direction}:{before}",
                        pathway=direction,
                        roles=[dict(site_type=prefix, before=before, after=after)],
                        rate=dict(
                            mode="supplied",
                            forward_s_inv=rate,
                            reverse_s_inv=0.0,
                            unit="s^-1",
                            source=layer["evidence"],
                            evidence_kind="replay",
                            reservoir_change={reservoir: change},
                        ),
                    )
                )


def _component_model_document(cfg, params, source):
    components = params["components"]
    product_order = list(params["products"])
    product_names = {name: f"product:{name}" for name in product_order}
    sites = []
    site_types = {}
    inventory = {}
    rules = []
    protocols = cfg.refill_protocols or {}
    for population, item in enumerate(components):
        site_types[item["site_type"]] = [item["vacant"], item["occupied"]]
        sites.extend(
            {
                "id": f"site:{population}:{index}",
                "site_type": item["site_type"],
                "initial": item["occupied"] if index < item["covered"] else item["vacant"],
            }
            for index in range(item["site_count"])
        )
        reservoir = item["reservoir"]
        inventory[reservoir] = {
            "initial_amount": item["initial_count"],
            "source": item["layer"]["evidence"],
            "amount_per_activity": item["capacity"],
        }
        if protocol := protocols.get(reservoir):
            inventory[reservoir].update(
                refill_stages=[stage.model_dump() for stage in protocol.stages],
                source=protocol.source_ref,
            )
        rate = params["rates"][item["adsorption_step"]]
        rules.append(
            {
                "id": item["adsorption_step"],
                "roles": [
                    {"site_type": item["site_type"], "before": item["vacant"],
                     "after": item["occupied"]}
                ],
                "rate": {
                    "mode": "supplied",
                    "forward_s_inv": rate["forward_s_inv"],
                    "reverse_s_inv": rate["reverse_s_inv"],
                    "unit": "s^-1",
                    "source": "MKM:" + rate["ts"],
                    "evidence_kind": "replay",
                    "reservoir_change": {item["reservoir"]: -1},
                },
            }
        )
    for product, rate in params["products"].items():
        item = next(row for row in components if row["site_type"] == params["product_component"][product])
        rules.append(
            {
                "id": params["product_steps"][product],
                "roles": [{"site_type": item["site_type"], "before": item["occupied"],
                           "after": item["vacant"]}],
                "rate": {
                    "mode": "supplied",
                    "forward_s_inv": rate,
                    "reverse_s_inv": 0.0,
                    "unit": "s^-1",
                    "source": "MKM:" + params["product_steps"][product],
                    "evidence_kind": "replay",
                    "reservoir_change": {product_names[product]: 1},
                },
            }
        )
        inventory[product_names[product]] = {
            "initial_amount": 0,
            "refill_rate_per_s": 0,
            "source": "finite-film-product-counter",
        }
    if cfg.exchange_model == "immigration_death":
        for population, item in enumerate(components):
            _add_exchange_rules(
                rules, sites, site_types, item["reservoir"], item["layer"], item["capacity"],
                prefix=f"film-bulk:{population}", refill=item["reservoir"] in protocols,
                activity_scale=item["capacity"],
            )
    return {
        "lattice": {"mode": "explicit", "source": f"{source}; {cfg.site_equivalence_ref}", "sites": sites, "edges": []},
        "site_types": site_types,
        "tof_site_types": [item["site_type"] for item in components],
        "rules": rules,
        "inventory": inventory,
        "seeds": cfg.seeds,
        "equilibration_s": 0.0,
        "end_time_s": params["horizon"],
        "production_blocks": 4,
    }


def _refill_amount(protocol, end_time_s):
    start = 0.0
    terms = []
    for stage in protocol.stages:
        terms.append((min(stage.end_time_s, end_time_s) - start) * stage.refill_rate_per_s)
        if end_time_s <= stage.end_time_s:
            break
        start = stage.end_time_s
    return math.fsum(terms)


def _component_balance(row, params, protocols):
    fluxes = {
        event["rule_id"]: event
        for event in row["windows"]["production"].get("event_fluxes", [])
    }
    result = {}
    for index, item in enumerate(params["components"]):
        name = item["reservoir"]
        accounting = row["inventory_balance"][name]
        if (protocol := protocols.get(name)) is not None and not math.isclose(
            accounting["integrated_feed_amount"],
            _refill_amount(protocol, row["trajectory_time_s"]),
            rel_tol=1e-9, abs_tol=1e-12,
        ):
            raise ValueError(f"finite_film_refill_integral_mismatch:{name}")
        feed, efflux = (
            sum(
                fluxes[rule]["forward_events"]["mean"]
                for before in ("0", "1")
                if (rule := f"film-bulk:{index}:{direction}:{before}") in fluxes
            )
            for direction in ("feed", "efflux")
        )
        products = sum(
            row["inventory"][f"product:{product}"]
            for product, site in params["product_component"].items()
            if site == item["site_type"]
        )
        occupied = sum(
            row["site_state"][f"site:{index}:{slot}"] == item["occupied"]
            for slot in range(item["site_count"])
        )
        residual = math.fsum((
            accounting["final_amount"], occupied, products, -item["initial_count"],
            -item["covered"], -accounting["integrated_feed_amount"], -feed, efflux,
        ))
        scale = max(item["initial_count"] + item["covered"],
                    accounting["integrated_feed_amount"] + feed, 1.0)
        if abs(residual) > 1e-9 * scale:
            raise ValueError(f"finite_film_reference_particle_balance_failure:{name}")
        result[name] = dict(
            accounting,
            cumulative_feed_events=int(feed),
            cumulative_efflux_events=int(efflux),
            final_occupied_sites=occupied,
            cumulative_product_particles=products,
            total_particle_residual=residual,
        )
    return result


def _run_components(cfg, params, source):
    native = run_lattice_kmc(
        _component_model_document(cfg, params, source),
        options={"event_budget": cfg.event_budget, "detail": "replicas", "rate_update": "local",
                 "stop_time_s": cfg.stop_time_s},
        checkpoint=cfg.checkpoint,
    )
    product_order = list(params["products"])
    rows = []
    for row in native["replicas"]:
        product_counts = {
            product: _integer_inventory(row["inventory"][f"product:{product}"])
            for product in product_order
        }
        balance = _component_balance(row, params, cfg.refill_protocols or {})
        audit = {
            "status": "unknown"
            if row["inventory_trace_truncated"]
            else "verified",
            "basis": "native_inventory_balance",
            "reservoirs": row["inventory_balance"] | balance,
            "cumulative_balance_status": "verified",
            "event_count": row["inventory_event_count"],
            "retained_event_count": row["inventory_trace_count"],
            "trace_truncated": row["inventory_trace_truncated"],
        }
        rows.append(
            {
                "seed": row["seed"],
                "final_inventory": row["inventory"],
                "final_occupied_sites_by_type": {
                    item["site_type"]: balance[item["reservoir"]]["final_occupied_sites"]
                    for item in params["components"]
                },
                "product_counts": product_counts,
                "observation_time_s": row["trajectory_time_s"],
                "spatial_event_count": row["inventory_event_count"],
                "retained_spatial_event_count": row["inventory_trace_count"],
                "inventory_audit": audit,
                **(
                    {"inventory_events": row["inventory_events"]}
                    if row["seed"] in cfg.trace_seeds
                    else {}
                ),
            }
        )
    return native, rows


def _exchange_bound(cfg, parameters, upstream):
    _, _, capacity, count, covered, layer, horizon = parameters
    return _omitted_exchange(cfg, [(cfg.reservoir, capacity, count, covered, layer)], horizon, upstream)


def _omitted_exchange(cfg, reservoirs, horizon, upstream):
    def bound(bulk_activities):
        # Up to the first omitted exchange, efflux is bounded by the initial cell inventory.
        hazard = math.fsum(
            layer["exchange_s_inv"] * (capacity * activity + count + covered)
            for (_, capacity, count, covered, layer), activity
            in zip(reservoirs, bulk_activities, strict=True)
            if layer["exchange_s_inv"]
        )
        return -math.expm1(-hazard * horizon)

    point = bound([layer["bulk_activity"] for *_, layer in reservoirs])
    evidence = upstream.get("paired_leave_one_out") or {}
    fields = evidence.get("fields", [])
    required = [
        f"activity:{name}" if len(reservoirs) == 1 or layer["exchange_s_inv"] else None
        for name, _, _, _, layer in reservoirs
    ]
    estimates = []
    if any(required) and all(field is None or field in fields for field in required):
        columns = [fields.index(field) if field is not None else None for field in required]
        estimates = [
            bound([row[column] if column is not None else 0.0 for column in columns])
            for row in evidence["estimates"]
        ]
    if not estimates and cfg.require_paired_bulk_activity:
        raise ValueError("finite_film_requires_paired_bulk_activity_evidence")
    worst = max([point, *estimates])
    if worst > cfg.max_omitted_exchange_probability:
        raise ValueError("finite_film_bulk_exchange_probability_exceeds_tolerance")
    return dict(
        point_upper_bound=point,
        checked_upper_bound=worst,
        paired_activity_envelope=[min(estimates), max(estimates)] if estimates else None,
        omitted_seeds=evidence["omitted_seeds"] if estimates else None,
        paired_activity_status="observed_delete_one_envelope" if estimates else "not_available",
    )


def _product_ratio(cfg, products, temperature):
    if not products:
        if cfg.product_barrier_covariance:
            raise ValueError("finite_film_barrier_covariance_requires_two_ordered_product_steps")
        return None
    total = math.fsum(products.values())
    fractions = {key: rate / total for key, rate in products.items()}
    result = dict(values=fractions, condition="given_a_product_event_from_the_shared_precursor")
    if not (evidence := cfg.product_barrier_covariance):
        return dict(result, thermal_covariance_status="not_supplied")
    if evidence.steps != cfg.product_steps:
        raise ValueError("finite_film_barrier_covariance_requires_two_ordered_product_steps")
    covariance = np.asarray(evidence.covariance_ev2)
    scale = np.abs(covariance).max()
    if not np.array_equal(covariance, covariance.T) or (
        scale and np.linalg.eigvalsh(covariance / scale).min() < -1e-12
    ):
        raise ValueError("finite_film_product_barrier_covariance_must_be_symmetric_psd")
    left, right = fractions.values()
    thermal_ev = Boltzmann * temperature / elementary_charge
    contrast = max(0.0, float(np.array([1, -1]) @ covariance @ np.array([1, -1])))
    variance = (left * right / thermal_ev) ** 2 * contrast
    if not math.isfinite(variance):
        raise ValueError("finite_film_product_barrier_covariance_out_of_range")
    return dict(
        result,
        thermal_covariance_status="first_order_at_fixed_temperature",
        thermal_covariance_source_ref=evidence.source_ref,
        product_order=list(products),
        covariance=[[variance, -variance], [-variance, variance]],
    )


def _model_document(cfg, params, source):
    ads, products, capacity, initial, covered, layer, horizon = params
    product_order = list(products)
    product_names = {name: f"product:{name}" for name in product_order}
    sites = [
        {"id": f"site-{index}", "site_type": "A", "initial": "C" if index < covered else "*"}
        for index in range(cfg.site_count)
    ]
    inventory = {
        cfg.reservoir: {
            "initial_amount": initial,
            "source": layer["evidence"],
        },
        **{
            product_names[name]: {
                "initial_amount": 0,
                "refill_rate_per_s": 0,
                "source": "finite-film-product-counter",
            }
            for name in product_order
        },
    }
    rules = [
        {
            "id": cfg.adsorption_step,
            "roles": [{"site_type": "A", "before": "*", "after": "C"}],
            "rate": {
                "mode": "supplied",
                "forward_s_inv": ads["forward_s_inv"] / capacity,
                "reverse_s_inv": ads["reverse_s_inv"],
                "unit": "s^-1",
                "source": "MKM:" + ads["ts"],
                "evidence_kind": "replay",
                "reservoir_change": {cfg.reservoir: -1},
            },
        },
        *[
            {
                "id": step,
                "roles": [{"site_type": "A", "before": "C", "after": "*"}],
                "rate": {
                    "mode": "supplied",
                    "forward_s_inv": rate,
                    "reverse_s_inv": 0.0,
                    "unit": "s^-1",
                    "source": "MKM:" + step,
                    "evidence_kind": "replay",
                    "reservoir_change": {product_names[product]: 1},
                },
            }
            for step, (product, rate) in zip(product_order, products.items(), strict=True)
        ],
    ]
    site_types = {"A": ["*", "C"]}
    if cfg.exchange_model == "immigration_death" and layer["exchange_s_inv"]:
        if any(row["id"].startswith("film-bulk:") for row in rules):
            raise ValueError("finite_film_reserved_bulk_rule_prefix")
        _add_exchange_rules(
            rules, sites, site_types, cfg.reservoir, layer, capacity,
            prefix="film-bulk", refill=False, activity_scale=1.0,
        )
    return {
        "lattice": {
            "mode": "explicit",
            "source": f"{source}; {cfg.site_equivalence_ref}",
            "sites": sites,
            "edges": [],
        },
        "site_types": site_types,
        "tof_site_types": ["A"],
        "rules": rules,
        "inventory": inventory,
        "seeds": cfg.seeds,
        "equilibration_s": 0.0,
        "end_time_s": horizon,
        "production_blocks": 4,
    }


def _trace_from_native(cfg, params, row, source):
    ads, _, capacity, initial, _, layer, _ = params
    is_open = cfg.exchange_model == "immigration_death"
    feed = layer["exchange_s_inv"] * capacity * layer["bulk_activity"] if is_open else 0.0
    efflux = layer["exchange_s_inv"] if is_open else 0.0
    events = []
    for event in row["inventory_events"]:
        before = float(event["before"][cfg.reservoir])
        after = float(event["after"][cfg.reservoir])
        if after == before:
            continue
        rule = event["rule_id"]
        if rule.startswith("film-bulk:"):
            direction = rule.split(":")[1]
            rate = feed if direction == "feed" else efflux * before
        else:
            if rule != cfg.adsorption_step:
                raise ValueError("finite_film_unexpected_inventory_rule")
            direction = "consume" if event["direction"] == "forward" else "release"
            rate = (
                ads["forward_s_inv"] * (before / capacity)
                if direction == "consume"
                else ads["reverse_s_inv"]
            )
        events.append(
            dict(
                index=len(events),
                time_s=event["time_s"],
                direction=direction,
                before_count=before,
                after_count=after,
                rate_per_assignment_s_inv=rate,
            )
        )
    return dict(
        basis="immigration_death_unit_exchange" if is_open else "closed_unit_exchange",
        source_ref=f"{source}; seed={row['seed']}",
        evidence_kind="producer_trace",
        reservoir=cfg.reservoir,
        amount_per_activity=capacity,
        initial_count=initial,
        end_time_s=row["trajectory_time_s"],
        final_count=float(row["inventory"][cfg.reservoir]),
        event_count=len(events),
        events_complete=row["inventory_event_count"] == len(row["inventory_events"]),
        consume_unit_activity_rate_s_inv=ads["forward_s_inv"],
        release_rate_s_inv=ads["reverse_s_inv"],
        feed_rate_s_inv=feed,
        efflux_per_particle_s_inv=efflux,
        events=events,
    )


def _run(cfg, params, source):
    if cfg.checkpoint is not None and any(
        row.get("event_count", 0) + cfg.event_budget > 4096
        for row in cfg.checkpoint.get("replicas", [])
        if isinstance(row, dict) and type(row.get("event_count")) is int
    ):
        raise ValueError("finite_film_checkpoint_event_history_limit")
    native = run_lattice_kmc(
        _model_document(cfg, params, source),
        options={
            "event_budget": cfg.event_budget,
            "detail": "replicas",
            "rate_update": "full",
            "stop_time_s": cfg.stop_time_s,
        },
        checkpoint=cfg.checkpoint,
    )
    products = list(params[1])
    rows = []
    for row in native["replicas"]:
        trace = _trace_from_native(cfg, params, row, source)
        product_counts = {
            product: _integer_inventory(row["inventory"][f"product:{product}"])
            for product in products
        }
        occupied = sum(state == "C" for state in row["site_state"].values())
        audit = (
            audit_inventory_trace(trace)
            if trace["end_time_s"] > 0
            else {"status": "unknown", "reason": "zero_observed_duration"}
        )
        if audit["status"] == "verified":
            total = trace["final_count"] + occupied + sum(product_counts.values())
            expected = params[3] + params[4] + audit["feed_count"] - audit["efflux_count"]
            if total != expected:
                raise ValueError("finite_film_reference_particle_balance_failure")
        rows.append(
            {
                "seed": row["seed"],
                "final_count": trace["final_count"],
                "final_occupied_sites": occupied,
                "product_counts": product_counts,
                "observation_time_s": trace["end_time_s"],
                "spatial_event_count": row["inventory_event_count"],
                "retained_spatial_event_count": len(row["inventory_events"]),
                "inventory_audit": audit,
                **(
                    {"inventory_trace": trace, "spatial_events": trace["events"]}
                    if row["seed"] in cfg.trace_seeds
                    else {}
                ),
            }
        )
    return native, rows


def _reversible_endpoint(site_count, parameters, horizon):
    ads, _, capacity, count, occupied, _, _ = parameters
    total = count + occupied
    states = np.arange(min(total, site_count) + 1)
    birth = (
        ads["forward_s_inv"] * ((total - states[:-1]) / capacity) * (site_count - states[:-1])
    )
    death = ads["reverse_s_inv"] * states[1:]
    matrix = np.diag(birth, 1) + np.diag(death, -1)
    matrix -= np.diag(matrix.sum(axis=1))
    initial = np.zeros(len(states))
    initial[occupied] = 1
    probabilities, propagation = propagate_closed_network(matrix.T, horizon, initial)
    if min(probabilities) < -1e-10 or not math.isclose(
        float(probabilities.sum()), 1.0, abs_tol=1e-9
    ):
        raise ValueError("finite_film_endpoint_probability_closure_failed")
    return dict(
        basis="birth_death_matrix_exponential",
        propagation=propagation,
        occupied_site_probabilities=probabilities.tolist(),
        expected_occupied_sites=float(probabilities @ states),
        expected_reservoir_count=float(total - probabilities @ states),
    )


def _open_equilibrium(parameters):
    ads, products, capacity, _, _, layer, _ = parameters
    if products or not layer["exchange_s_inv"]:
        return None
    activity = layer["bulk_activity"]
    forward = ads["forward_s_inv"] * activity
    return dict(
        basis="reversible_poisson_inventory_binomial_site_occupancy",
        expected_reservoir_count=capacity * activity,
        expected_coverage=forward / (forward + ads["reverse_s_inv"]),
    )


def _selection(products, rows, scale, *, sites_per_reference=1.0):
    order = list(products)
    samples = np.asarray([[row["product_counts"][key] for key in order] for row in rows])
    flux = dict(zip(order, samples.mean(0) / scale, strict=True))
    selection = net_product_selectivity(flux, order, dict.fromkeys(order, 0.0))
    covariance = np.atleast_2d(np.cov(samples.T, ddof=1)) / len(rows) / scale**2
    # Keep the original per-catalytic-site basis. MKM amounts instead use
    # the reference population shared by all pools, which may be smaller.
    selection.update(
        normalization="per_catalytic_site",
        catalytic_sites_per_reference_site=sites_per_reference,
        flux_per_site_s=flux,
        sampling_covariance_per_site_s2=covariance.tolist(),
        flux_per_reference_site_s={k: value * sites_per_reference for k, value in flux.items()},
        sampling_covariance_per_reference_site_s2=(covariance * sites_per_reference**2).tolist(),
    )
    selection["product_order"] = order
    selection["conditional_ratio_evidence"] = (
        dict(zip(
            order,
            paired_ratio_evidence(samples.tolist(), [1.0] * len(order), selection["values"].values()),
            strict=True,
        ))
        if selection["values"] is not None
        else None
    )
    return selection


def _bulk_feed_evidence(cfg, components, upstream):
    coefficients = {
        item["reservoir"]: item["capacity"] * item["layer"]["exchange_s_inv"]
        for item in components
        if item["reservoir"] not in (cfg.refill_protocols or {}) and item["layer"]["exchange_s_inv"]
    }
    rates = {
        name: coefficients[name] * item["layer"]["bulk_activity"]
        for item in components if (name := item["reservoir"]) in coefficients
    }
    result = {
        "reservoir_order": list(coefficients),
        "feed_intensity_particles_per_s": rates,
        "covariance_particles2_per_s2": None,
        "status": "missing_paired_bulk_activity_covariance" if rates else "no_bulk_driven_feed",
    }
    evidence = upstream.get("paired_observations") or {}
    fields = evidence.get("covariance_fields", [])
    names = [f"activity:{name}" for name in coefficients]
    if names and evidence.get("covariance") is not None and all(name in fields for name in names):
        indices = [fields.index(name) for name in names]
        scale = np.asarray(list(coefficients.values()))
        covariance = np.asarray(evidence["covariance"])[np.ix_(indices, indices)]
        result.update(
            status="paired_activity_covariance_transformed_to_feed_intensity",
            upstream_sampling_status=upstream["status"],
            covariance_particles2_per_s2=(covariance * np.outer(scale, scale)).tolist(),
        )
    return result


def _component_reversible_references(cfg, params):
    references = {}
    for item in params["components"]:
        reservoir = item["reservoir"]
        if reservoir in (cfg.refill_protocols or {}) or item["site_type"] in (
            params["product_component"].values()
        ):
            continue
        horizon = params["horizon"]
        layer = item["layer"]
        local = (
            params["rates"][item["adsorption_step"]], None, item["capacity"],
            item["initial_count"], item["covered"], layer, horizon,
        )
        if cfg.exchange_model == "immigration_death" and layer["exchange_s_inv"]:
            references[reservoir] = _open_equilibrium(local)
        else:
            references[reservoir] = dict(
                _reversible_endpoint(item["site_count"], local, horizon), time_s=horizon
            )
    return references


def _solve_components(cfg, params, source, upstream, model_source):
    products = params["products"]
    is_open = cfg.exchange_model == "immigration_death"
    if is_open and cfg.require_paired_bulk_activity:
        raise ValueError("finite_film_paired_bulk_activity_requires_closed_omission_review")
    omission = None if is_open else _omitted_exchange(
        cfg,
        [(item["reservoir"], item["capacity"], item["initial_count"], item["covered"], item["layer"])
         for item in params["components"]],
        params["horizon"], upstream,
    )
    shared_precursor = len(set(params["product_component"].values())) <= 1
    if not shared_precursor and cfg.product_barrier_covariance is not None:
        raise ValueError("finite_film_conditional_barrier_covariance_requires_shared_precursor")
    ratio = _product_ratio(cfg, products, params["temperature_k"]) if shared_precursor else None
    native, rows = _run_components(cfg, params, model_source)
    selection = (
        _selection(
            products, rows, cfg.site_count * params["horizon"],
            sites_per_reference=cfg.site_count / params["reference_sites"],
        )
        if products and native["status"] == "complete" else None
    )
    return dict(
        status="ok" if native["status"] == "complete" else "partial",
        model=f"{cfg.exchange_model}_multi_component_finite_film_reference",
        solver=native["solver"],
        rate_update=native["rate_update"],
        solver_input_sha256=native["input_sha256"],
        solver_result_status=native["status"],
        **({"checkpoint": native["checkpoint"]} if native["status"] != "complete" else {}),
        source_ref=source,
        site_equivalence_ref=cfg.site_equivalence_ref,
        coupled_to_spatial_events=True,
        reference_state="solution-1M",
        temperature_k=params["temperature_k"],
        reference_sites_per_cell=params["reference_sites"],
        catalytic_sites_per_cell=cfg.site_count,
        amount_per_activity={
            item["reservoir"]: item["capacity"] for item in params["components"]
        },
        bulk_activity={
            item["reservoir"]: item["layer"]["bulk_activity"]
            for item in params["components"]
        },
        exchange_s_inv={
            item["reservoir"]: item["layer"]["exchange_s_inv"]
            if is_open
            else 0.0
            for item in params["components"]
        },
        rates_per_assignment_s_inv={
            "adsorption_at_unit_activity": {
                item["reservoir"]: params["rates"][item["adsorption_step"]]["forward_s_inv"]
                for item in params["components"]
            },
            "desorption": {
                item["reservoir"]: params["rates"][item["adsorption_step"]]["reverse_s_inv"]
                for item in params["components"]
            },
            "product_sinks": products,
        },
        components=[
            {
                "reservoir": item["reservoir"],
                "site_type": item["site_type"],
                "site_count": item["site_count"],
                "initial_count": item["initial_count"],
                "initial_occupied_sites": item["covered"],
                "occupied_state": item["occupied"],
            }
            for item in params["components"]
        ],
        product_steps=params["product_steps"],
        conditional_product_ratio=ratio,
        product_selectivity=selection,
        reversible_references=_component_reversible_references(cfg, params),
        omitted_exchange_evidence=omission,
        refill_protocols={
            name: protocol.model_dump() for name, protocol in (cfg.refill_protocols or {}).items()
        },
        inventory_hazard_method=native["inventory_model"]["hazard_method"],
        bulk_feed_evidence=_bulk_feed_evidence(cfg, params["components"], upstream)
        if is_open else None,
        volume={"value_nm3": cfg.volume_nm3, "source_ref": cfg.volume_source_ref}
        if cfg.volume_nm3 is not None else None,
        thermal_flux_uncertainty="not_propagated",
        upstream_sampling=dict(
            status=upstream.get("status", "not_supplied"),
            propagated_to_closed_spatial_rates=False,
        ),
        replicas=rows,
        scientific_qualification="not_evaluated",
        can_promote_to_success=False,
    )


def solve_finite_film(prediction, request, source, *, model_scope=None):
    cfg = FiniteFilm.model_validate(request)
    if (
        len(set(cfg.seeds)) != len(cfg.seeds)
        or len(set(cfg.trace_seeds)) != len(cfg.trace_seeds)
        or (set(cfg.trace_seeds) - set(cfg.seeds))
    ):
        raise ValueError("finite_film_requires_distinct_seeds_and_known_trace_seeds")
    condition = None
    if prediction.get("type") == "open_condition_sweep":
        selected = cfg.sweep_condition
        if selected is None or selected.grid_sha256 != prediction["grid_sha256"]:
            raise ValueError("finite_film_requires_matching_sweep_grid_and_condition")
        row = next(
            (row for row in prediction["conditions"] if row["index"] == selected.index), None
        )
        if (
            row is None
            or row["status"] != "evaluated"
            or row.get("prediction", {}).get("type") != "open_mass_action"
        ):
            raise ValueError("finite_film_requires_evaluated_full_sweep_condition")
        condition = {
            "grid_sha256": selected.grid_sha256,
            **{key: value for key, value in row.items() if key != "prediction"},
        }
        source = f"{source}; grid:{selected.grid_sha256}; condition:{selected.index}"
        prediction = row["prediction"]
    elif cfg.sweep_condition is not None:
        raise ValueError("finite_film_requires_matching_sweep_grid_and_condition")
    if (cfg.reservoir is None) != (cfg.adsorption_step is None):
        raise ValueError("finite_film_requires_reservoir_and_adsorption_step_together")
    if cfg.components is not None or cfg.refill_protocols is not None:
        if cfg.reservoir is not None and cfg.components is not None and not any(
            (item.reservoir, item.adsorption_step) == (cfg.reservoir, cfg.adsorption_step)
            for item in cfg.components
        ):
            raise ValueError("finite_film_legacy_fields_disagree_with_components")
        if cfg.components is None:
            if cfg.reservoir is None:
                raise ValueError("finite_film_requires_legacy_pair_or_components")
            _closed_cell(prediction, cfg)
            pool, = prediction["pools"]
            cfg = cfg.model_copy(update={"components": [FilmComponent(
                reservoir=cfg.reservoir, adsorption_step=cfg.adsorption_step,
                site_type=pool, site_count=cfg.site_count,
            )]})
        model_source = source
        if model_scope is not None:
            model_source = f"finite-film:{model_scope}"
            if condition is not None:
                model_source += f":{digest({'prediction': prediction, 'condition': condition})}"
        return dict(_solve_components(
            cfg,
            _component_cell(prediction, cfg),
            source,
            prediction.get("uncertainty", {}),
            model_source,
        ), sweep_condition=condition)
    if cfg.reservoir is None:
        raise ValueError("finite_film_requires_legacy_pair_or_components")
    params = _closed_cell(prediction, cfg)
    ads, products, capacity, initial, covered, _, horizon = params
    upstream = prediction.get("uncertainty", {})
    is_open = cfg.exchange_model == "immigration_death"
    omission = None if is_open else _exchange_bound(cfg, params, upstream)
    if is_open and cfg.require_paired_bulk_activity:
        raise ValueError("finite_film_paired_bulk_activity_requires_closed_omission_review")
    ratio = _product_ratio(cfg, products, ads["temperature_k"])
    native, rows = _run(cfg, params, source)
    selection = (
        _selection(products, rows, cfg.site_count * horizon)
        if products and native["status"] == "complete" else None
    )
    return dict(
        status="ok" if native["status"] == "complete" else "partial",
        model=f"{cfg.exchange_model}_independent_site_finite_film_reference",
        solver=native["solver"],
        rate_update=native["rate_update"],
        solver_input_sha256=native["input_sha256"],
        solver_result_status=native["status"],
        **({"checkpoint": native["checkpoint"]} if native["status"] != "complete" else {}),
        source_ref=source,
        sweep_condition=condition,
        site_equivalence_ref=cfg.site_equivalence_ref,
        coupled_to_spatial_events=True,
        reference_state=ads["reference_state"],
        temperature_k=ads["temperature_k"],
        amount_per_activity=capacity,
        bulk_activity=params[5]["bulk_activity"],
        exchange_s_inv=params[5]["exchange_s_inv"] if is_open else 0.0,
        rates_per_assignment_s_inv=dict(
            adsorption_at_unit_activity=ads["forward_s_inv"],
            desorption=ads["reverse_s_inv"],
            product_sinks=products,
        ),
        thermal_evidence=dict(
            neb_qualification_ids={
                row["ts"]: row["neb_evidence"]["qualification_id"]
                for row in prediction["rates"]
                if "neb_evidence" in row
            },
            molecular_analysis_id=prediction.get("molecular_thermal", {}).get("analysis_id"),
        ),
        site_count=cfg.site_count,
        initial_count=initial,
        initial_occupied_sites=covered,
        bulk_exchange_omitted_probability_upper_bound=omission["checked_upper_bound"]
        if omission
        else None,
        omitted_exchange_evidence=omission,
        conditional_product_ratio=ratio,
        reversible_exact_endpoint=_reversible_endpoint(cfg.site_count, params, horizon)
        if not products and (not is_open or not params[5]["exchange_s_inv"])
        else None,
        open_reversible_equilibrium=_open_equilibrium(params) if is_open else None,
        volume={"value_nm3": cfg.volume_nm3, "source_ref": cfg.volume_source_ref}
        if cfg.volume_nm3 is not None
        else None,
        thermal_flux_uncertainty="not_propagated",
        upstream_sampling=dict(
            status=upstream.get("status", "not_supplied"),
            propagated_to_closed_spatial_rates=False,
        ),
        replicas=rows,
        product_selectivity=selection,
        scientific_qualification="not_evaluated",
        can_promote_to_success=False,
    )
