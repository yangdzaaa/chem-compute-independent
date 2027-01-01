"""Conditional CHE kinetics and convergence diagnostics for open networks."""

import math
from bisect import bisect_left
from typing import Annotated, Any, Literal

import numpy as np
from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    che_ph_coefficients,
    electrochemical_reservoir_corrections,
    nernst_ev_per_ph,
)
from pydantic import BeforeValidator, Field, model_validator
from scipy.constants import Boltzmann, elementary_charge

from .kinetic_handoff import Input, Name
from .open_kinetics import (
    Amount,
    OpenNetworkContext,
    Reaction,
    _check_barrier_step,
    _integrated_balance,
    net_product_selectivity,
)


class Conditions(Input):
    potential_range_v: list[float] | None = Field(default=None, min_length=2, max_length=2)
    ph_range: list[float] | None = Field(default=None, min_length=2, max_length=2)
    model: Literal["linear_free_energy"]
    temperature_k: float = Field(gt=0)
    reference_ref: Name
    electron: Name
    proton: Name
    convention: ElectrochemicalReservoirConvention
    ph: float
    ph_reference: float
    potential_v: float
    potential_reference_v: float
    transfer_coefficients: dict[Name, Annotated[float, Field(ge=0, le=1)]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_ranges_and_references(self):
        for label, bounds, value in (
            ("potential", self.potential_range_v, self.potential_v),
            ("pH", self.ph_range, self.ph),
        ):
            if bounds is not None and (
                not all(math.isfinite(item) for item in bounds)
                or bounds[0] > bounds[1]
                or not bounds[0] <= value <= bounds[1]
            ):
                raise ValueError(f"{label}_range_requires_finite_ordered_bounds_containing_value")
        if not all(
            math.isfinite(value)
            for value in (
                self.temperature_k,
                self.ph,
                self.ph_reference,
                self.potential_v,
                self.potential_reference_v,
            )
        ):
            raise ValueError("CHE_requires_finite_condition_values")
        return self


class PotentialPoint(Input):
    potential_v: float
    surface_ev: dict[Name, float]
    transition_ev: dict[Name, float]
    evidence: Name


class PotentialResponse(Input):
    model: Literal["linear_grand_free_energy_interpolation"]
    potential_v: float
    reference_potential_v: float
    potential_scale: Name
    temperature_k: float = Field(gt=0)
    method_profile: Name
    reference_state: Name
    points: list[PotentialPoint] = Field(min_length=2, max_length=64)
    require_verified_constant_potential: bool = False

    @model_validator(mode="after")
    def validate_grid_values(self):
        values = [self.potential_v, self.reference_potential_v, self.temperature_k]
        values.extend(point.potential_v for point in self.points)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("potential_response_requires_finite_grid_values")
        potentials = [point.potential_v for point in self.points]
        if potentials != sorted(set(potentials)):
            raise ValueError("potential_response_grid_requires_strictly_increasing_potentials")
        if self.reference_potential_v not in potentials:
            raise ValueError("potential_response_reference_missing_from_grid")
        return self


def _reference_energy(species, name):
    # These energies are overwritten before OpenNetwork validates the request.
    value = species[name]["g_ev"]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid_reference_free_energy:{name}")
    return value


def _check_reference_barrier(step, species):
    """A shift must not turn an invalid standard-state saddle into an accepted one."""
    reactants, products = step["reactants"], step["products"]
    forward = step["forward_barrier_ev"]
    delta = math.fsum(
        (products.get(name, 0) - reactants.get(name, 0)) * species[name]["g_ev"]
        for name in reactants.keys() | products.keys()
    )
    if isinstance(forward, bool) or not math.isfinite(forward):
        raise ValueError(f"invalid_barrier_at_reference:{step['ts']}")
    if forward < 0 or forward < delta:
        raise ValueError(f"negative_directional_barrier_at_reference:{step['ts']}")


def _condition_request(data):
    # CHE reads TS IDs and charge-transfer barriers before model validation.
    # Report gaps across the whole pathway instead of stopping at KeyError('ts').
    if "che" in data:
        missing = [
            f"steps.{i}.{key}"
            for i, step in enumerate(data["steps"]) if isinstance(step, dict)
            for key, field in Reaction.model_fields.items()
            if field.is_required() and key not in step
            and not (key == "forward_barrier_ev" and "neb" in step)
        ]
        if missing:
            raise ValueError(
                "missing_CHE_step_evidence: " + ", ".join(missing)
                + "; supply activation free energy in eV relative to reactants at the same temperature "
                "and reference state, not reaction free energy"
            )
    # Both transforms inspect stoichiometry before the downstream OpenNetwork
    # validation. Use the same Name semantics here, including collision checks.
    steps = []
    for raw in data["steps"]:
        row = dict(raw)
        if isinstance(row["ts"], str):
            row["ts"] = row["ts"].strip()
        for side in ("reactants", "products"):
            row[side] = Input.distinct_kinetic_keys(row[side])
        steps.append(row)
    return dict(data, species=Input.distinct_kinetic_keys(data["species"]), steps=steps)


def potential_response(data):
    """Interpolate caller-supplied grand free energies at a declared potential."""
    request = _condition_request(data)
    cfg = PotentialResponse.model_validate(request.pop("potential_response"))
    if cfg.require_verified_constant_potential:
        raise ValueError("caller_potential_grid_has_no_verified_constant_potential_evidence")
    species = request["species"]
    steps = request["steps"]
    surface = {name for name, row in species.items() if row["sites"]}
    saddles = {row["ts"] for row in steps}
    if len(saddles) != len(steps) or any(
        row["charge"] == -1 and not row["formula"] and not row["sites"] for row in species.values()
    ):
        raise ValueError("grand_free_energy_requires_unique_saddles_and_implicit_electrons")
    for row in [*species.values(), *steps]:
        if (
            row["temperature_k"] != cfg.temperature_k
            or row["method_profile"] != cfg.method_profile
            or row["reference_state"] != cfg.reference_state
            or row["unit"] != "eV"
        ):
            raise ValueError("incompatible_potential_energy_context")
    potentials = [point.potential_v for point in cfg.points]
    if (
        potentials != sorted(set(potentials))
        or cfg.reference_potential_v not in potentials
        or not potentials[0] <= cfg.potential_v <= potentials[-1]
    ):
        raise ValueError("potential_outside_sampled_grid_or_reference_missing")
    if any(
        point.surface_ev.keys() != surface or point.transition_ev.keys() != saddles
        for point in cfg.points
    ):
        raise ValueError("incomplete_potential_energy_grid")

    def side_ev(side, values):
        return math.fsum(
            count * (values[name] if name in surface else species[name]["g_ev"])
            for name, count in side.items()
        )

    ref = cfg.points[potentials.index(cfg.reference_potential_v)]
    if any(
        not math.isclose(ref.surface_ev[key], _reference_energy(species, key), rel_tol=0, abs_tol=1e-9)
        for key in surface
    ) or any(
        not math.isclose(
            ref.transition_ev[step["ts"]] - side_ev(step["reactants"], ref.surface_ev),
            step["forward_barrier_ev"],
            rel_tol=0,
            abs_tol=1e-9,
        )
        for step in steps
    ):
        raise ValueError("potential_reference_energy_mismatch")
    for step in steps:
        _check_reference_barrier(step, species)
    upper = bisect_left(potentials, cfg.potential_v)
    lower = upper if potentials[upper] == cfg.potential_v else upper - 1
    bracket = (cfg.points[lower], cfg.points[upper])
    for point in cfg.points[lower : upper + 1]:
        for step in steps:
            saddle = point.transition_ev[step["ts"]]
            if any(
                saddle < side_ev(step[side], point.surface_ev) for side in ("reactants", "products")
            ):
                raise ValueError(f"negative_directional_barrier_in_potential_interval:{step['ts']}")

    def interpolate(field, key):
        return float(
            np.interp(cfg.potential_v, potentials, [getattr(p, field)[key] for p in cfg.points])
        )

    active = {key: interpolate("surface_ev", key) for key in surface}
    request["species"] = {
        key: dict(row, g_ev=active[key]) if key in active else row for key, row in species.items()
    }
    request["steps"] = [
        dict(
            step,
            forward_barrier_ev=interpolate("transition_ev", step["ts"])
            - side_ev(step["reactants"], active),
        )
        for step in steps
    ]
    return request, dict(
        cfg.model_dump(),
        unshifted=dict(
            sample_times_s=request.get("sample_times_s", []),
            species_g_ev={name: species[name]["g_ev"] for name in species if name in surface},
            forward_barriers_ev={step["ts"]: step["forward_barrier_ev"] for step in steps},
        ),
        interpolation_bracket_v=[point.potential_v for point in bracket],
        constant_potential_verified=False,
    )


def condition(data):
    request = _condition_request(data)
    cfg = Conditions.model_validate(request.pop("che"))
    for bounds, x in ((cfg.potential_range_v, cfg.potential_v), (cfg.ph_range, cfg.ph)):
        if bounds is not None and not bounds[0] <= x <= bounds[1]:
            raise ValueError("CHE_outside_declared_range")
    shifts = electrochemical_reservoir_corrections(
        convention=cfg.convention,
        electrons_consumed=1,
        protons_consumed=1,
        temperature_k=cfg.temperature_k,
        potential_v=cfg.potential_v,
        potential_reference_v=cfg.potential_reference_v,
        ph=cfg.ph,
        ph_reference=cfg.ph_reference,
    )
    species = dict(request["species"])
    for name, formula, charge, shift in (
        (cfg.electron, "", -1, shifts[0]),
        (cfg.proton, "H", 1, shifts[1]),
    ):
        row = species[name]
        if (
            row["temperature_k"] != cfg.temperature_k
            or row["formula"] != formula
            or row["charge"] != charge
            or row["sites"]
            or row.get("activity") != 1
        ):
            raise ValueError("CHE_requires_matched_unit_activity_reservoirs")
        species[name] = dict(row, g_ev=_reference_energy(species, name) - shift)
    nernst = nernst_ev_per_ph(cfg.temperature_k)
    corrections = {}
    steps = []
    for step in request["steps"]:
        ts = step["ts"]
        consumed = [
            step["reactants"].get(k, 0) - step["products"].get(k, 0)
            for k in (cfg.electron, cfg.proton)
        ]
        if any(consumed):
            if "neb" in step or ts not in cfg.transfer_coefficients:
                raise ValueError("explicit_non_NEB_charge_transfer_model_required")
            _check_reference_barrier(step, request["species"])
            target_ph, reference_ph = che_ph_coefficients(cfg.convention, *consumed)
            # Combine signed counts before scaling, including for the oxidation direction.
            delta = math.fsum((
                consumed[0] * (cfg.potential_v - cfg.potential_reference_v),
                nernst * (target_ph * cfg.ph + reference_ph * cfg.ph_reference),
            ))
            alpha = cfg.transfer_coefficients[ts]
            corrections[ts] = dict(
                electrons_consumed=consumed[0],
                protons_consumed=consumed[1],
                reaction_shift_ev=delta,
                forward_shift_ev=alpha * delta,
                reverse_shift_ev=(alpha - 1) * delta,
            )
            step = dict(step, forward_barrier_ev=step["forward_barrier_ev"] + alpha * delta)
        steps.append(step)
    if corrections.keys() != cfg.transfer_coefficients.keys():
        raise ValueError("unexpected_transfer_coefficient")
    return dict(request, species=species, steps=steps), dict(
        cfg.model_dump(), shifts=corrections, constant_potential_verified=False,
        unshifted=dict(
            sample_times_s=request.get("sample_times_s", []),
            species_g_ev={name: request["species"][name]["g_ev"] for name in (cfg.electron, cfg.proton)},
            forward_barriers_ev={
                step["ts"]: step["forward_barrier_ev"] for step in request["steps"] if step["ts"] in corrections
            },
        ),
    )


class ReservoirActivities(Input):
    activities: dict[Name, Amount] = Field(min_length=1, max_length=128)
    evidence: Name


def validate_reservoir_targets(network, controls):
    protected = {network.che.electron, network.che.proton} if network.che else set()
    for control in controls:
        if control is None:
            continue
        for name in control.activities:
            if name not in network.species or network.species[name].sites or name in protected:
                raise ValueError(f"activity_override_requires_non_CHE_reservoir:{name}")


def with_reservoir_activities(document, control):
    species = document["species"].copy()
    for name, activity in control.activities.items():
        species[name] = dict(
            species[name], activity=activity, pressure_bar=None,
            standard_pressure_bar=None, ideal_solution=None,
        )
    return dict(document, species=species)


class PotentialStage(Input):
    duration_s: float = Field(gt=0)
    potential_v: float | None = None
    ph: float | None = None
    reservoir: ReservoirActivities | None = None
    sample_times_s: list[Annotated[float, Field(ge=0)]] = Field(
        default_factory=list, max_length=100
    )

    @model_validator(mode="after")
    def validate_times(self):
        times = self.sample_times_s
        if times and (times != sorted(set(times)) or times[-1] > self.duration_s):
            raise ValueError("potential_stage_requires_ordered_sample_times_within_duration")
        return self


class PotentialProtocol(Input):
    stages: list[PotentialStage] = Field(min_length=2, max_length=64)
    evidence: Name
    selectivity_products: list[Name] = Field(default_factory=list, max_length=32)
    detail: Literal["full", "summary"] = "full"
    track_extents: bool = Field(
        default=False,
        description="Integrate signed net reaction extents per reference site, keyed by ts.",
    )


class ProtocolNetwork(OpenNetworkContext):
    potential_protocol: PotentialProtocol
    che: Conditions | None = None
    potential_response: PotentialResponse | None = None

    @model_validator(mode="after")
    def check_convention(self):
        stages = self.potential_protocol.stages
        products = self.potential_protocol.selectivity_products
        if len(set(products)) != len(products) or set(products) - set(self.species):
            raise ValueError("potential_protocol_products_must_be_declared_once")
        if any(self.species[name].sites for name in products):
            raise ValueError("potential_protocol_products_require_reservoir_species")
        if self.che is not None and self.potential_response is not None:
            raise ValueError("potential_protocol_requires_one_electrochemical_convention")
        if self.che is None and any(stage.ph is not None for stage in stages):
            raise ValueError("potential_protocol_ph_requires_CHE")
        if not (self.che or self.potential_response):
            if any(stage.potential_v is not None for stage in stages):
                raise ValueError("potential_protocol_requires_one_electrochemical_convention")
            if all(stage.reservoir is None for stage in stages):
                raise ValueError("protocol_requires_electrochemical_or_reservoir_conditions")
        validate_reservoir_targets(self, (stage.reservoir for stage in stages))
        return self


def _checked_closure(terms, reason):
    error = math.fsum(terms)
    if not math.isfinite(error) or abs(error) > 1e-11 + 1e-8 * math.fsum(map(abs, terms)):
        raise ValueError(reason)
    return error


def _check_extents(cfg, initial, prediction):
    """Reconstruct each species independently of the element/charge balance."""
    changes = {
        name: amount - initial[name] for name, amount in prediction["coverage"].items()
    }
    changes.update(prediction["yield_per_site"])
    terms = {name: [change] for name, change in changes.items()}
    for step in cfg.steps:
        extent = prediction["extent_per_site"][step.ts]
        for name in step.reactants.keys() | step.products.keys():
            coefficient = step.products.get(name, 0) - step.reactants.get(name, 0)
            terms[name].append(-coefficient * extent)
    for name, values in terms.items():
        _checked_closure(values, f"integrated_reaction_extent_balance_failure:{name}")


def integrated_product_selectivity(
    products: list[str], yields: dict[str, float], elapsed: float, durations: list[float],
    segment_resolutions: list[dict[str, float]],
) -> dict[str, Any]:
    """Use signed integrated molar yields, not averages of stage fractions or endpoint rates."""
    production = {name: yields[name] / elapsed for name in products}
    resolution = {
        name: math.fsum(
            duration / elapsed * floor[name]
            for duration, floor in zip(durations, segment_resolutions, strict=True)
        )
        for name in products
    }
    split: dict[str, Any] = net_product_selectivity(production, products, resolution)
    split["denominator_resolution_per_site_s"] = math.fsum(resolution.values())
    return split


def potential_protocol(data, solve):
    """Apply piecewise constant electrochemical or reservoir inputs with continuous state."""
    cfg = ProtocolNetwork.model_validate(data)
    protocol = cfg.potential_protocol
    request = cfg.model_dump(
        exclude={"che", "potential_response", "potential_protocol"}, exclude_none=True
    )
    convention = "che" if cfg.che else "potential_response" if cfg.potential_response else None
    condition_model = cfg.che or cfg.potential_response
    conditions = condition_model.model_dump(exclude_none=True) if condition_model else {}
    stages = []
    elapsed = 0.0
    for i, stage in enumerate(protocol.stages):
        end = elapsed + stage.duration_s
        if not math.isfinite(end) or end <= elapsed:
            raise ValueError(f"potential_protocol_duration_out_of_range:{i}")
        local = conditions.copy()
        if stage.potential_v is not None:
            local["potential_v"] = stage.potential_v
        if stage.ph is not None:
            local["ph"] = stage.ph
        document = (
            with_reservoir_activities(request, stage.reservoir)
            if stage.reservoir is not None
            else request.copy()
        )
        evidence = {}
        try:
            if convention:
                binding = condition if convention == "che" else potential_response
                document, electrochemical = binding(dict(document, **{convention: local}))
                evidence[convention] = electrochemical
        except (ValueError, ArithmeticError, KeyError) as exc:
            raise ValueError(f"potential_protocol_condition_failed:{i}:{exc}") from exc
        if stage.reservoir is not None:
            evidence["reservoir"] = stage.reservoir.model_dump()
        stages.append((document, evidence, elapsed, end))
        elapsed = end

    receipts = []
    initial = request["initial"]
    film = request.get("film_boundary")
    for i, (stage, prepared) in enumerate(zip(protocol.stages, stages, strict=True)):
        document, evidence, start, end = prepared
        document.update(
            initial=initial,
            time_s=stage.duration_s,
            sample_times_s=stage.sample_times_s,
        )
        if film:
            document["film_boundary"] = film
        try:
            if protocol.track_extents:
                result = solve(document, integrate_flux=True)
                result["extent_per_site"] = dict(
                    zip((step.ts for step in cfg.steps), result.pop("extent"), strict=True)
                )
                _check_extents(cfg, initial, result)
            else:
                result = solve(document)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"potential_protocol_integration_failed:{i}:{exc}") from exc
        initial = result["coverage"]
        if film:
            film = {
                name: dict(row, initial_activity=result["film_boundary"][name]["activity"])
                for name, row in film.items()
            }
        if protocol.detail == "summary":
            result = {
                key: result[key]
                for key in (
                    "initial", "coverage", "pool_totals", "yield_per_site", "steady_window",
                    "residual_s_inv", "residual_within_tolerance", "residual_resolution_s_inv",
                    "reservoir_activities", "reservoir_production_per_site_s",
                    "flux_resolution_per_site_s", "film_boundary", "integrated_balance_error",
                    "extent_per_site",
                )
                if key in result
            }
        receipts.append(dict(start_s=start, end_s=end, **evidence, prediction=result))
    result = dict(
        type="open_potential_protocol",
        kind="prediction",
        time_s=elapsed,
        segments=receipts,
        protocol_evidence=protocol.evidence,
        normalization="per_reference_site",
        condition_context={
            key: request["steps"][0][key]
            for key in ("temperature_k", "reference_state", "method_profile", "unit")
        },
        yield_per_site={
            name: math.fsum(segment["prediction"]["yield_per_site"][name] for segment in receipts)
            for name in receipts[0]["prediction"]["yield_per_site"]
        },
    )
    # Audit the actual endpoint and cumulative exchange. A sum of individual
    # segment errors would not catch a discontinuity in the state handoff.
    yields = result["yield_per_site"]
    endpoint = receipts[-1]["prediction"]["coverage"]
    result["integrated_balance_error"] = _integrated_balance(
        cfg,
        [*cfg.initial, *yields],
        [endpoint[name] for name in cfg.initial] + list(yields.values()),
        list(cfg.initial.values()) + [0.0] * len(yields),
    )
    if protocol.track_extents:
        result["extent_per_site"] = {
            step.ts: math.fsum(row["prediction"]["extent_per_site"][step.ts] for row in receipts)
            for step in cfg.steps
        }
        result["reaction_pathway"] = {
            "basis": "integrated_forward_minus_reverse_per_reference_site",
            "reference_steps": request["steps"],
            "lateral_interactions": request.get("lateral_interactions"),
        }
    products = protocol.selectivity_products
    if products:
        durations = [stage.duration_s for stage in protocol.stages]
        segment_resolutions = [
            segment["prediction"]["flux_resolution_per_site_s"] for segment in receipts
        ]
        result["selectivity"] = integrated_product_selectivity(
            products, result["yield_per_site"], elapsed, durations, segment_resolutions,
        )
        result["selectivity_basis"] = "cumulative_net_reservoir_production_over_protocol"
        for duration, segment, floor in zip(durations, receipts, segment_resolutions, strict=True):
            prediction = segment["prediction"]
            segment_production = {
                name: prediction["yield_per_site"][name] / duration for name in products
            }
            segment["selectivity"] = net_product_selectivity(
                segment_production, products, floor
            )
            segment["selectivity"]["denominator_resolution_per_site_s"] = math.fsum(
                floor[name] for name in products
            )
    if film:
        result["film_inventory"] = {}
        for name, source in cfg.film_boundary.items():
            last = receipts[-1]["prediction"]["film_boundary"][name]
            start_inventory = source.initial_activity * source.amount_per_site_per_activity
            final_inventory = last["inventory_per_site"]
            transfers = [
                row["prediction"]["film_boundary"][name]["integrated_bulk_influx_per_site"]
                for row in receipts
            ]
            surface_exchange = result["yield_per_site"][name]
            result["film_inventory"][name] = dict(
                initial_inventory_per_site=start_inventory,
                final_inventory_per_site=final_inventory,
                integrated_bulk_influx_per_site=math.fsum(transfers),
                reaction_exchange_per_site=surface_exchange,
                closure_error_per_site=_checked_closure(
                    [final_inventory, -start_inventory, *(-v for v in transfers),
                     *(-row["prediction"]["yield_per_site"][name] for row in receipts)],
                    f"integrated_film_inventory_balance_failure:{name}",
                ),
            )
    return result


class Review(Input):
    products: list[Name] = Field(default_factory=list)
    barrier_covariance_ev2: list[list[float]] | None = None
    initials: list[Annotated[dict[Name, float], BeforeValidator(Input.distinct_kinetic_keys)]] = Field(
        min_length=1
    )
    coverage_tolerance: float = Field(gt=0)
    film_activity_tolerance: float | None = Field(default=None, gt=0)
    product: Name | None = None
    step_ev: float | None = Field(default=None, gt=0)


def steady_review(data, solve):
    request = dict(data)
    request["initial"] = Input.distinct_kinetic_keys(request["initial"])
    request["species"] = Input.distinct_kinetic_keys(request["species"])
    cfg = Review.model_validate(request.pop("steady_review"))
    if bool(request.get("film_boundary")) != (cfg.film_activity_tolerance is not None):
        raise ValueError("film_activity_tolerance_required_only_for_film_review")
    if cfg.products and (len(set(cfg.products)) != len(cfg.products) or len(cfg.products) < 2):
        raise ValueError("distinct_products_required")
    selected = set(cfg.products) | ({cfg.product} if cfg.product else set())
    if any(name not in request["species"] or request["species"][name]["sites"] for name in selected):
        raise ValueError("steady_review_products_require_declared_reservoir_species")
    covariance = None
    if cfg.barrier_covariance_ev2 is not None:
        covariance = np.asarray(cfg.barrier_covariance_ev2)
        if (
            not cfg.product
            or cfg.product not in cfg.products
            or covariance.shape != (len(request["steps"]),) * 2
            or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-15)
            or np.linalg.eigvalsh(covariance).min() < -1e-15
        ):
            raise ValueError("matched_positive_semidefinite_covariance_required")
    if "md_analysis" in request or (cfg.product is None) != (cfg.step_ev is None):
        raise ValueError("fixed_reservoir_review_and_paired_control_arguments_required")
    starts = [request["initial"], *cfg.initials]
    if any(s in starts[:i] for i, s in enumerate(starts)):
        raise ValueError("distinct_initials_required")
    horizon = request["time_s"]
    times = sorted(set([*request.get("sample_times_s", []), horizon / 2, horizon]))

    def state_tolerance(key):
        return cfg.coverage_tolerance if key[0] == "surface" else cfg.film_activity_tolerance

    def assess(steps, *, linearize=False):
        results = [
            solve(dict(request, initial=s, sample_times_s=times, steps=steps), linearize=linearize)
            for s in starts
        ]

        def state(row):
            film = row.get("film_activities")
            if film is None:
                film = {k: v["activity"] for k, v in row.get("film_boundary", {}).items()}
            return {("surface", k): v for k, v in row["coverage"].items()} | {
                ("film", k): v for k, v in film.items()
            }

        for r in results:
            endpoint = state(r)
            if any(
                not h["residual_within_tolerance"]
                or any(abs(v - endpoint[k]) > state_tolerance(k) for k, v in state(h).items())
                for h in r["history"]
                if h["time_s"] >= horizon / 2
            ):
                return results, "unresolved"
        endpoints = list(map(state, results))
        for k in endpoints[0]:
            values = [row[k] for row in endpoints]
            if max(values) - min(values) > state_tolerance(k):
                return results, "distinct_stationary_candidates"
        return results, "consistent_sampled_endpoints"

    results, status = assess(request["steps"], linearize=True)
    linearizations = [r.pop("_steady_linearization") for r in results]
    projections = [row.pop("conservation_projection") for row in linearizations]
    conservation = [[row[name] for name in starts[0]] for row in projections]
    review = dict(
        status=status,
        uniqueness_proven=False,
        starts=[
            {k: r[k] for k in ("initial", "coverage", "residual_s_inv")} | {"stability": local}
            for r, local in zip(results, linearizations, strict=True)
        ],
        same_conservation_class=bool(
            np.allclose(conservation, conservation[0], atol=1e-11, rtol=1e-10)
        ),
    )
    if status == "unresolved":
        floor_above_target = any(
            h["residual_resolution_s_inv"] > r["residual_tolerance_s_inv"]
            for r in results
            for h in r["history"]
            if h["time_s"] >= horizon / 2
        )
        review["recovery"] = (
            "requested_steady_tolerance_below_flux_resolution"
            if floor_above_target
            else "extend_time_and_recheck_residual_and_coverage_drift"
        )

    def production(out):
        return np.asarray([out["reservoir_production_per_site_s"][k] for k in cfg.products])

    def resolved(out):
        return all(
            out["reservoir_production_per_site_s"][k] > out["flux_resolution_per_site_s"][k]
            for k in selected
        )

    def target_values(out: dict[str, Any]) -> dict[str, float]:
        return {k: out["reservoir_production_per_site_s"][k] for k in sorted(selected)}

    if cfg.product:
        # Persist what was actually solved, including signed rates when a log
        # derivative is undefined. Do not reconstruct samples from the DRC.
        review["control_probe"] = dict(
            parameter="paired_transition_state_shift_at_fixed_state_energies",
            product=cfg.product, step_ev=cfg.step_ev, products=cfg.products,
            baseline_net_per_site_s=target_values(results[0]),
            baseline_resolution_per_site_s={k: results[0]["flux_resolution_per_site_s"][k] for k in sorted(selected)},
            channels={},
        )

    if status == "consistent_sampled_endpoints" and not all(map(resolved, results)):
        # Log control requires positive production. Resolved consumption is
        # a different failure from numerical cancellation at equilibrium.
        consuming = any(
            out["reservoir_production_per_site_s"][k] < -out["flux_resolution_per_site_s"][k]
            for out in results for k in selected
        )
        review["control_unavailable"] = "negative_net_product" if consuming else "net_flux_below_resolution"
        return dict(results[0], steady_review=review)
    if status == "consistent_sampled_endpoints" and any(
        row["status"] == "locally_unstable" for row in linearizations
    ):
        review["control_unavailable"] = "locally_unstable_stationary_candidate"
        return dict(results[0], steady_review=review)

    if cfg.products and status == "consistent_sampled_endpoints":
        base = production(results[0])
        if min(base) < 0 or base.sum() <= 0:
            review["control_unavailable"] = "nonpositive_net_product"
            return dict(results[0], steady_review=review)
        review["selectivity"] = dict(zip(cfg.products, (base / base.sum()).tolist(), strict=True))
    if cfg.product and status == "consistent_sampled_endpoints":
        control = {}
        product_control = {name: {} for name in cfg.products}
        selectivity_control = {name: {} for name in cfg.products}
        gradients = []
        for i, step in enumerate(request["steps"]):
            reference = results[0]["rates"][i]
            probe = dict(
                forward_barrier_ev=reference["forward_barrier_ev"],
                reverse_barrier_ev=reference["reverse_barrier_ev"],
                connectivity_evidence=reference["connectivity_evidence"],
            )
            review["control_probe"]["channels"][step["ts"]] = probe
            try:
                _check_barrier_step(step["forward_barrier_ev"], cfg.step_ev, step["temperature_k"])
            except ValueError as exc:
                review["control_unavailable"] = str(exc)
                review["perturbation_failure"] = dict(ts=step["ts"], shift_ev=cfg.step_ev)
                return dict(results[0], steady_review=review)
            values = []
            samples = []
            for sign in (-1, 1):
                steps = list(request["steps"])
                steps[i] = dict(
                    step, forward_barrier_ev=step["forward_barrier_ev"] + sign * cfg.step_ev
                )
                try:
                    perturbed, check = assess(steps, linearize=True)
                except (ValueError, ArithmeticError) as exc:
                    review["control_unavailable"] = "invalid_barrier_perturbation"
                    review["perturbation_failure"] = dict(
                        ts=step["ts"],
                        shift_ev=sign * cfg.step_ev,
                        reason=str(exc),
                    )
                    return dict(results[0], steady_review=review)
                changed = perturbed[0]["rates"][i]
                probe["lowered" if sign < 0 else "raised"] = dict(
                    status=check, forward_barrier_ev=changed["forward_barrier_ev"],
                    reverse_barrier_ev=changed["reverse_barrier_ev"],
                    net_per_site_s=target_values(perturbed[0]),
                )
                rate = perturbed[0]["reservoir_production_per_site_s"][cfg.product]
                if check != "consistent_sampled_endpoints" or not all(map(resolved, perturbed)):
                    review["control_unavailable"] = (
                        "nonpositive_product_rate_or_unresolved_perturbation"
                    )
                    review["perturbation_failure"] = dict(
                        ts=step["ts"], shift_ev=sign * cfg.step_ev, status=check,
                    )
                    return dict(results[0], steady_review=review)
                if any(
                    row["_steady_linearization"]["status"] == "locally_unstable"
                    for row in perturbed
                ):
                    review["control_unavailable"] = "locally_unstable_barrier_perturbation"
                    review["perturbation_failure"] = dict(
                        ts=step["ts"], shift_ev=sign * cfg.step_ev
                    )
                    return dict(results[0], steady_review=review)
                values.append(math.log(rate))
                if cfg.products:
                    flow = production(perturbed[0])
                    if min(flow) < 0 or flow.sum() <= 0:
                        review["control_unavailable"] = "invalid_perturbed_products"
                        return dict(results[0], steady_review=review)
                    samples.append(np.concatenate((flow, flow / flow.sum())))
            if samples and covariance is not None:
                gradients.append((samples[1] - samples[0]) / (2 * cfg.step_ev))
            scale = Boltzmann * step["temperature_k"] / elementary_charge / (2 * cfg.step_ev)
            control[step["ts"]] = scale * (values[0] - values[1])
            if samples:
                for j, name in enumerate(cfg.products):
                    product_control[name][step["ts"]] = scale * (
                        math.log(samples[0][j]) - math.log(samples[1][j])
                    )
                for j, name in enumerate(cfg.products, len(cfg.products)):
                    selectivity_control[name][step["ts"]] = scale * (
                        math.log(samples[0][j]) - math.log(samples[1][j])
                    )
        review.update(product=cfg.product, step_ev=cfg.step_ev, degree_of_rate_control=control)
        if selectivity_control:
            review["degree_of_product_rate_control"] = product_control
            review["degree_of_selectivity_control"] = selectivity_control
        if gradients:
            jac = np.asarray(gradients).T
            propagated = jac @ covariance @ jac.T
            sigma = np.sqrt(np.maximum(0, np.diag(propagated)))
            # Preserve the signed sensitivities. Marginal sigmas alone cannot
            # recover correlated changes between two conditions.
            review["selectivity_gradient_per_ev"] = dict(
                zip(cfg.products, jac[len(cfg.products):].tolist(), strict=True)
            )
            review["barrier_order"] = list(control)
            review["uncertainty_method"] = "first_order_fixed_state_energies"
            review["production_selectivity_covariance"] = {
                "order": [
                    {"observable": observable, "product": name, "unit": unit}
                    for observable, unit in (
                        ("production", "per_reference_site_s"),
                        ("selectivity", "fraction"),
                    )
                    for name in cfg.products
                ],
                "matrix": ((propagated + propagated.T) / 2).tolist(),
            }
            for key, x in zip(
                ("production_sigma_per_site_s", "selectivity_sigma"),
                np.split(sigma, 2),
                strict=True,
            ):
                review[key] = dict(zip(cfg.products, x.tolist(), strict=True))
    return dict(results[0], steady_review=review)
