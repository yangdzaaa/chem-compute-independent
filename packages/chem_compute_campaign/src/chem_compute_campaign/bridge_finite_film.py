"""Bounded finite-reservoir reference for independent equivalent sites."""

import math
from typing import Annotated

import numpy as np
from pydantic import Field
from scipy.constants import Boltzmann, elementary_charge
from scipy.linalg import expm

from .bridge_inventory import audit_inventory_trace
from .kinetic_handoff import Input, Name
from .lattice_kmc_products import paired_ratio_evidence
from .open_kinetics import net_product_selectivity


class ProductBarrierCovariance(Input):
    steps: list[Name] = Field(min_length=2, max_length=2)
    covariance_ev2: list[Annotated[list[float], Field(min_length=2, max_length=2)]] = Field(
        min_length=2, max_length=2
    )
    source_ref: Name


class FiniteFilm(Input):
    reservoir: Name
    adsorption_step: Name
    product_steps: list[Name] = Field(default_factory=list, max_length=2)
    site_count: Annotated[int, Field(ge=1, le=64)]
    seeds: list[Annotated[int, Field(ge=0, le=2**32 - 1)]] = Field(min_length=2, max_length=64)
    max_omitted_exchange_probability: Annotated[float, Field(ge=0, lt=1)]
    site_equivalence_ref: Name
    trace_seeds: list[int] = Field(default_factory=list, max_length=4)
    product_barrier_covariance: ProductBarrierCovariance | None = None
    require_paired_bulk_activity: bool = False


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
    count = _integer_inventory(capacity * layer["initial_activity"])
    covered = _integer_inventory(cfg.site_count * prediction["initial"][occupied])
    horizon = prediction["time_s"]
    return ads, product_rates, capacity, count, covered, layer, horizon


def _exchange_bound(cfg, parameters, upstream):
    _, _, capacity, count, covered, layer, horizon = parameters

    def bound(bulk_activity):
        # Up to the first omitted exchange, efflux is bounded by the initial cell inventory.
        hazard = layer["exchange_s_inv"] * (capacity * bulk_activity + count + covered)
        return -math.expm1(-hazard * horizon)

    point = bound(layer["bulk_activity"])
    evidence = upstream.get("paired_leave_one_out") or {}
    field = f"activity:{cfg.reservoir}"
    estimates = []
    if field in evidence.get("fields", []):
        column = evidence["fields"].index(field)
        estimates = [bound(row[column]) for row in evidence["estimates"]]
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


def _run(cfg, params, seed, horizon, source):
    ads, products, capacity, initial, covered, _, _ = params
    k_ads, k_des = ads["forward_s_inv"], ads["reverse_s_inv"]
    rng = np.random.default_rng(seed)
    count, occupancy, time = initial, covered, 0.0
    events = []
    spatial_events = []
    yields = dict.fromkeys(products, 0)
    trace_requested = seed in cfg.trace_seeds
    product_order = list(products)
    for event_index in range(20_000):
        consume = k_ads * (count / capacity)
        per_channel = [consume * (cfg.site_count - occupancy), k_des * occupancy]
        per_channel.extend(rate * occupancy for rate in products.values())
        cumulative = np.cumsum(per_channel)
        summed = cumulative[-1]
        if not math.isfinite(summed):
            raise ValueError("finite_film_nonfinite_propensity")
        if not summed:
            break
        event_time = time + rng.exponential() / summed
        if event_time > horizon:
            break
        if event_time <= time:
            raise ValueError("finite_film_event_clock_resolution_exhausted")
        time = float(event_time)
        draw = min(rng.random() * summed, np.nextafter(summed, 0.0))
        channel = int(np.searchsorted(cumulative, draw, side="right"))
        before_count, before_occupancy = count, occupancy
        if channel < 2:
            change = -1 if channel == 0 else 1
            events.append(
                dict(
                    index=len(events),
                    time_s=time,
                    direction="consume" if channel == 0 else "release",
                    before_count=count,
                    after_count=count + change,
                    rate_per_assignment_s_inv=consume if channel == 0 else k_des,
                )
            )
            count += change
            occupancy -= change
        else:
            yields[product_order[channel - 2]] += 1
            occupancy -= 1
        if trace_requested:
            spatial_events.append(
                dict(
                    index=event_index,
                    time_s=time,
                    event=("adsorption", "desorption")[channel] if channel < 2 else "product",
                    product=product_order[channel - 2] if channel >= 2 else None,
                    before_count=before_count,
                    after_count=count,
                    before_occupied_sites=before_occupancy,
                    after_occupied_sites=occupancy,
                    total_propensity_s_inv=float(summed),
                )
            )
    else:
        raise ValueError("finite_film_reference_event_budget_exhausted")
    if (
        count < 0
        or not 0 <= occupancy <= cfg.site_count
        or count + occupancy + sum(yields.values()) != initial + covered
    ):
        raise ValueError("finite_film_reference_particle_balance_failure")
    trace = dict(
        basis="closed_unit_exchange",
        source_ref=f"{source}; seed={seed}",
        evidence_kind="controlled",
        reservoir=cfg.reservoir,
        amount_per_activity=capacity,
        initial_count=initial,
        end_time_s=horizon,
        final_count=count,
        event_count=len(events),
        events_complete=True,
        consume_unit_activity_rate_s_inv=k_ads,
        release_rate_s_inv=k_des,
        events=events,
    )
    return dict(
        seed=seed,
        final_count=count,
        final_occupied_sites=occupancy,
        product_counts=yields,
        inventory_audit=audit_inventory_trace(trace),
        **({"inventory_trace": trace, "spatial_events": spatial_events} if trace_requested else {}),
    )


def _reversible_endpoint(cfg, parameters, horizon):
    ads, _, capacity, count, occupied, _, _ = parameters
    total = count + occupied
    states = np.arange(min(total, cfg.site_count) + 1)
    birth = (
        ads["forward_s_inv"] * ((total - states[:-1]) / capacity) * (cfg.site_count - states[:-1])
    )
    death = ads["reverse_s_inv"] * states[1:]
    matrix = np.diag(birth, 1) + np.diag(death, -1)
    matrix -= np.diag(matrix.sum(axis=1))
    scaled = horizon * matrix
    if not np.isfinite(scaled).all():
        raise ValueError("finite_film_nonfinite_endpoint_generator")
    probabilities = expm(scaled)[occupied]
    if min(probabilities) < -1e-10 or not math.isclose(
        float(probabilities.sum()), 1.0, abs_tol=1e-9
    ):
        raise ValueError("finite_film_endpoint_probability_closure_failed")
    return dict(
        basis="birth_death_matrix_exponential",
        occupied_site_probabilities=probabilities.tolist(),
        expected_occupied_sites=float(probabilities @ states),
        expected_reservoir_count=float(total - probabilities @ states),
    )


def solve_finite_film(prediction, request, source):
    cfg = FiniteFilm.model_validate(request)
    if (
        len(set(cfg.seeds)) != len(cfg.seeds)
        or len(set(cfg.trace_seeds)) != len(cfg.trace_seeds)
        or (set(cfg.trace_seeds) - set(cfg.seeds))
    ):
        raise ValueError("finite_film_requires_distinct_seeds_and_known_trace_seeds")
    params = _closed_cell(prediction, cfg)
    ads, products, capacity, initial, covered, _, horizon = params
    upstream = prediction.get("uncertainty", {})
    omission = _exchange_bound(cfg, params, upstream)
    ratio = _product_ratio(cfg, products, ads["temperature_k"])
    rows = [_run(cfg, params, seed, horizon, source) for seed in cfg.seeds]
    selection = None
    if products:
        samples = np.asarray([[row["product_counts"][key] for key in products] for row in rows])
        scale = cfg.site_count * horizon
        flux = dict(zip(products, samples.mean(0) / scale, strict=True))
        selection = net_product_selectivity(flux, list(products), dict.fromkeys(products, 0.0))
        selection["flux_per_site_s"] = flux
        selection["sampling_covariance_per_site_s2"] = (
            np.atleast_2d(np.cov(samples.T, ddof=1)) / len(rows) / scale**2
        ).tolist()
        selection["product_order"] = list(products)
        selection["conditional_ratio_evidence"] = (
            dict(
                zip(
                    products,
                    paired_ratio_evidence(
                        samples.tolist(), [1.0] * len(products), selection["values"].values()
                    ),
                    strict=True,
                )
            )
            if selection["values"] is not None
            else None
        )
    return dict(
        status="ok",
        model="closed_independent_site_finite_film_reference",
        source_ref=source,
        site_equivalence_ref=cfg.site_equivalence_ref,
        coupled_to_spatial_events=True,
        reference_state=ads["reference_state"],
        temperature_k=ads["temperature_k"],
        amount_per_activity=capacity,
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
        bulk_exchange_omitted_probability_upper_bound=omission["checked_upper_bound"],
        omitted_exchange_evidence=omission,
        conditional_product_ratio=ratio,
        reversible_exact_endpoint=_reversible_endpoint(cfg, params, horizon)
        if not products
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
