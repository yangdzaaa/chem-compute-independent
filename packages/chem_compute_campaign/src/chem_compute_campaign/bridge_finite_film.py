"""Bounded finite-reservoir reference for independent equivalent sites."""

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import Field
from scipy.constants import Avogadro, Boltzmann, elementary_charge
from scipy.linalg import expm

from .bridge_inventory import audit_inventory_trace
from .kinetic_handoff import Input, Name
from .lattice_kmc import run_lattice_kmc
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
    exchange_model: Literal["closed", "immigration_death"] = "closed"
    volume_nm3: Annotated[float, Field(gt=0)] | None = None
    volume_source_ref: Name | None = None
    event_budget: Annotated[int, Field(ge=1, le=4096)] = 4096
    checkpoint: dict | None = None
    sweep_condition: SweepCondition | None = None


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
        # One auxiliary state bit lets the existing solver schedule exchange
        # jumps without introducing a coverage-bearing catalytic site.
        if any(row["id"].startswith("film-bulk:") for row in rules):
            raise ValueError("finite_film_reserved_bulk_rule_prefix")
        site_types["film-bulk"] = ["0", "1"]
        sites.append({"id": "film-bulk", "site_type": "film-bulk", "initial": "0"})
        for direction, rate, change in (
            ("feed", layer["exchange_s_inv"] * capacity * layer["bulk_activity"], 1),
            ("efflux", layer["exchange_s_inv"], -1),
        ):
            if rate:
                for before, after in (("0", "1"), ("1", "0")):
                    rules.append(
                        dict(
                            id=f"film-bulk:{direction}:{before}",
                            pathway=direction,
                            roles=[dict(site_type="film-bulk", before=before, after=after)],
                            rate=dict(
                                mode="supplied",
                                forward_s_inv=rate,
                                reverse_s_inv=0.0,
                                unit="s^-1",
                                source=layer["evidence"],
                                evidence_kind="replay",
                                reservoir_change={cfg.reservoir: change},
                            ),
                        )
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
        before = _integer_inventory(event["before"][cfg.reservoir])
        after = _integer_inventory(event["after"][cfg.reservoir])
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
        final_count=_integer_inventory(row["inventory"][cfg.reservoir]),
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


def solve_finite_film(prediction, request, source):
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
    params = _closed_cell(prediction, cfg)
    ads, products, capacity, initial, covered, _, horizon = params
    upstream = prediction.get("uncertainty", {})
    is_open = cfg.exchange_model == "immigration_death"
    omission = None if is_open else _exchange_bound(cfg, params, upstream)
    if is_open and cfg.require_paired_bulk_activity:
        raise ValueError("finite_film_paired_bulk_activity_requires_closed_omission_review")
    ratio = _product_ratio(cfg, products, ads["temperature_k"])
    native, rows = _run(cfg, params, source)
    selection = None
    if products and native["status"] == "complete":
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
        reversible_exact_endpoint=_reversible_endpoint(cfg, params, horizon)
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
