"""Conditional CHE kinetics and convergence diagnostics for open networks."""

import math
from bisect import bisect_left
from typing import Annotated, Literal

import numpy as np
from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    electrochemical_reservoir_corrections,
)
from pydantic import Field, model_validator
from scipy.constants import Boltzmann, elementary_charge

from .kinetic_handoff import Input, Name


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


def potential_response(data):
    """Interpolate caller-supplied grand free energies at a declared potential."""
    request = dict(data)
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
        not math.isclose(ref.surface_ev[key], species[key]["g_ev"], rel_tol=0, abs_tol=1e-9)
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
        interpolation_bracket_v=[point.potential_v for point in bracket],
        constant_potential_verified=False,
    )


def condition(data):
    request = dict(data)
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
        species[name] = dict(row, g_ev=row["g_ev"] - shift)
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
            delta = sum(x * y for x, y in zip(consumed, shifts, strict=True))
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
        cfg.model_dump(), shifts=corrections, constant_potential_verified=False
    )


class Review(Input):
    products: list[Name] = Field(default_factory=list)
    barrier_covariance_ev2: list[list[float]] | None = None
    initials: list[dict[Name, float]] = Field(min_length=1)
    coverage_tolerance: float = Field(gt=0)
    product: Name | None = None
    step_ev: float | None = Field(default=None, gt=0)


def steady_review(data, solve):
    request = dict(data)
    cfg = Review.model_validate(request.pop("steady_review"))
    if cfg.products and (len(set(cfg.products)) != len(cfg.products) or len(cfg.products) < 2):
        raise ValueError("distinct_products_required")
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

    def assess(steps, *, linearize=False):
        results = [
            solve(dict(request, initial=s, sample_times_s=times, steps=steps), linearize=linearize)
            for s in starts
        ]
        for r in results:
            if any(
                not h["residual_within_tolerance"]
                or max(abs(v - r["coverage"][k]) for k, v in h["coverage"].items())
                > cfg.coverage_tolerance
                for h in r["history"]
                if h["time_s"] >= horizon / 2
            ):
                return results, "unresolved"
        for k in starts[0]:
            values = [r["coverage"][k] for r in results]
            if max(values) - min(values) > cfg.coverage_tolerance:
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
            for k in set(cfg.products) | ({cfg.product} if cfg.product else set())
        )

    if status == "consistent_sampled_endpoints" and not all(map(resolved, results)):
        review["control_unavailable"] = "net_flux_below_resolution"
        return dict(results[0], steady_review=review)

    if cfg.products and status == "consistent_sampled_endpoints":
        base = production(results[0])
        if min(base) < 0 or base.sum() <= 0:
            review["control_unavailable"] = "nonpositive_net_product"
            return dict(results[0], steady_review=review)
        review["selectivity"] = dict(zip(cfg.products, (base / base.sum()).tolist(), strict=True))
    if cfg.product and status == "consistent_sampled_endpoints":
        control = {}
        gradients = []
        for i, step in enumerate(request["steps"]):
            values = []
            samples = []
            for sign in (-1, 1):
                steps = list(request["steps"])
                steps[i] = dict(
                    step, forward_barrier_ev=step["forward_barrier_ev"] + sign * cfg.step_ev
                )
                try:
                    perturbed, check = assess(steps)
                except (ValueError, ArithmeticError) as exc:
                    review["control_unavailable"] = "invalid_barrier_perturbation"
                    review["perturbation_failure"] = dict(
                        ts=step["ts"],
                        shift_ev=sign * cfg.step_ev,
                        reason=str(exc),
                    )
                    return dict(results[0], steady_review=review)
                rate = perturbed[0]["reservoir_production_per_site_s"][cfg.product]
                if check != "consistent_sampled_endpoints" or not all(map(resolved, perturbed)):
                    review["control_unavailable"] = (
                        "nonpositive_product_rate_or_unresolved_perturbation"
                    )
                    return dict(results[0], steady_review=review)
                values.append(math.log(rate))
                if covariance is not None:
                    flow = production(perturbed[0])
                    if min(flow) < 0 or flow.sum() <= 0:
                        review["control_unavailable"] = "invalid_perturbed_products"
                        return dict(results[0], steady_review=review)
                    samples.append(np.concatenate((flow, flow / flow.sum())))
            if samples:
                gradients.append((samples[1] - samples[0]) / (2 * cfg.step_ev))
            control[step["ts"]] = (
                Boltzmann
                * step["temperature_k"]
                / elementary_charge
                * (values[0] - values[1])
                / (2 * cfg.step_ev)
            )
        review.update(product=cfg.product, step_ev=cfg.step_ev, degree_of_rate_control=control)
        if gradients:
            jac = np.asarray(gradients).T
            sigma = np.sqrt(np.maximum(0, np.diag(jac @ covariance @ jac.T)))
            review["barrier_order"] = list(control)
            review["uncertainty_method"] = "first_order_fixed_state_energies"
            for key, x in zip(
                ("production_sigma_per_site_s", "selectivity_sigma"),
                np.split(sigma, 2),
                strict=True,
            ):
                review[key] = dict(zip(cfg.products, x.tolist(), strict=True))
    return dict(results[0], steady_review=review)
