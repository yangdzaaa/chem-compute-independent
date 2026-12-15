"""Conditional CHE kinetics and convergence diagnostics for open networks."""

import math
from typing import Annotated, Literal

from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    electrochemical_reservoir_corrections,
)
from pydantic import Field
from scipy.constants import Boltzmann, elementary_charge

from .kinetic_handoff import Input, Name


class Conditions(Input):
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


def condition(data):
    request = dict(data)
    cfg = Conditions.model_validate(request.pop("che"))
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
    initials: list[dict[Name, float]] = Field(min_length=1)
    coverage_tolerance: float = Field(gt=0)
    product: Name | None = None
    step_ev: float | None = Field(default=None, gt=0)


def steady_review(data, solve):
    request = dict(data)
    cfg = Review.model_validate(request.pop("steady_review"))
    if "md_analysis" in request or (cfg.product is None) != (cfg.step_ev is None):
        raise ValueError("fixed_reservoir_review_and_paired_control_arguments_required")
    starts = [request["initial"], *cfg.initials]
    if any(s in starts[:i] for i, s in enumerate(starts)):
        raise ValueError("distinct_initials_required")
    horizon = request["time_s"]
    times = sorted(set([*request.get("sample_times_s", []), horizon / 2, horizon]))

    def assess(steps):
        results = [
            solve(dict(request, initial=s, sample_times_s=times, steps=steps)) for s in starts
        ]
        for r in results:
            if any(
                h["residual_s_inv"] > r["residual_tolerance_s_inv"]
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

    results, status = assess(request["steps"])
    review = dict(
        status=status,
        uniqueness_proven=False,
        starts=[{k: r[k] for k in ("initial", "coverage", "residual_s_inv")} for r in results],
    )
    if status == "unresolved":
        review["recovery"] = "extend_time_and_recheck_residual_and_coverage_drift"
    if cfg.product and status == "consistent_sampled_endpoints":
        control = {}
        for i, step in enumerate(request["steps"]):
            values = []
            for sign in (-1, 1):
                steps = list(request["steps"])
                steps[i] = dict(
                    step, forward_barrier_ev=step["forward_barrier_ev"] + sign * cfg.step_ev
                )
                perturbed, check = assess(steps)
                rate = perturbed[0]["reservoir_production_per_site_s"][cfg.product]
                if check != "consistent_sampled_endpoints" or rate <= 0:
                    review["control_unavailable"] = (
                        "nonpositive_product_rate_or_unresolved_perturbation"
                    )
                    return dict(results[0], steady_review=review)
                values.append(math.log(rate))
            control[step["ts"]] = (
                Boltzmann
                * step["temperature_k"]
                / elementary_charge
                * (values[0] - values[1])
                / (2 * cfg.step_ev)
            )
        review.update(product=cfg.product, step_ev=cfg.step_ev, degree_of_rate_control=control)
    return dict(results[0], steady_review=review)
