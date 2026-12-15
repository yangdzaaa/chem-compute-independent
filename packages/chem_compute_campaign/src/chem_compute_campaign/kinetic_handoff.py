"""Closed, one-site isomerization networks from project_free_energy receipts."""

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.constants import Boltzmann, Planck, elementary_charge
from scipy.linalg import expm

Name = Annotated[str, Field(min_length=1)]


class Input(BaseModel):
    model_config = ConfigDict(
        strict=True, allow_inf_nan=False, str_strip_whitespace=True, extra="forbid"
    )


class State(Input):
    model_config = ConfigDict(extra="ignore")
    state_id: Name
    temperature_k: float
    unit: Literal["eV"]
    method_profile: Name
    delta_static_ev: float
    delta_frequency_ev: float
    delta_reference_ev: float
    delta_g_ev: float
    evidence: list[Name] = Field(min_length=1)
    net_formula: Name
    charge: int
    site: Name
    reference_state: Name
    reference_stoichiometry: dict[Name, float] = Field(min_length=1)
    reference_formulas: dict[Name, Name] = Field(default_factory=dict)
    imaginary_modes: int
    dissociated: bool = False
    excluded_from_target: bool = False


class Energy(Input):
    model_config = ConfigDict(extra="ignore")
    status: Literal["ok"]
    temperature_k: float = Field(gt=0)
    method_profile: Name
    unit: Literal["eV"]
    rows: list[State] = Field(min_length=3)
    state_checks: dict[str, dict[str, str]]


class Step(Input):
    reactant: Name
    product: Name
    ts: Name
    verified_endpoints: list[Name] = Field(min_length=2, max_length=2)
    connectivity_evidence: Name


class Network(Input):
    free_energy: Energy
    steps: list[Step] = Field(min_length=1)
    initial: dict[Name, Annotated[float, Field(ge=0, le=1)]] = Field(max_length=128)
    time_s: float = Field(gt=0)


def _checked_states(network):
    receipt = network.free_energy
    endpoints = {s for step in network.steps for s in (step.reactant, step.product)}
    saddles = {step.ts for step in network.steps}
    if len(saddles) != len(network.steps) or endpoints & saddles:
        raise ValueError("ambiguous_transition_state")
    states = {row.state_id: row for row in receipt.rows}
    if len(states) != len(receipt.rows) or states.keys() != endpoints | saddles:
        raise ValueError("inconsistent_network_states")
    if endpoints != network.initial.keys() or abs(sum(network.initial.values()) - 1) > 1e-12:
        raise ValueError("invalid_initial_site_balance")
    for step in network.steps:
        if step.reactant == step.product or set(step.verified_endpoints) != {
            step.reactant,
            step.product,
        }:
            raise ValueError("transition_state_connectivity_mismatch")
    fields = {
        "site",
        "net_formula",
        "charge",
        "reference_state",
        "reference_stoichiometry",
        "reference_formulas",
    }
    reference = receipt.rows[0].model_dump(include=fields)
    for name, row in states.items():
        checks = receipt.state_checks[name]
        if (
            checks.get("identity") != "graph_preserved"
            or checks.get("element_balance") != "balanced"
            or row.dissociated
            or row.excluded_from_target
            or row.imaginary_modes != int(name in saddles)
        ):
            raise ValueError(f"unqualified_stationary_point:{name}")
        if (
            row.method_profile != receipt.method_profile
            or row.temperature_k != receipt.temperature_k
            or row.model_dump(include=fields) != reference
        ):
            raise ValueError(f"incompatible_reference:{name}")
        if (
            abs(
                row.delta_static_ev
                + row.delta_frequency_ev
                + row.delta_reference_ev
                - row.delta_g_ev
            )
            > 1e-10
        ):
            raise ValueError(f"inconsistent_energy_components:{name}")
    return states, reference


def kinetic_transient(data):
    network = Network.model_validate(data)
    states, reference = _checked_states(network)
    energy = network.free_energy
    thermal = Boltzmann * energy.temperature_k
    index = {name: i for i, name in enumerate(network.initial)}
    generator = np.zeros((len(index), len(index)))
    rates = []
    for step in network.steps:
        a, b, ts = (states[s].delta_g_ev for s in (step.reactant, step.product, step.ts))
        if ts < max(a, b):
            raise ValueError(f"negative_free_energy_barrier:{step.ts}")
        i, j = index[step.reactant], index[step.product]
        forward, reverse = (
            thermal / Planck * math.exp(-barrier * elementary_charge / thermal)
            for barrier in (ts - a, ts - b)
        )
        if not 0 < min(forward, reverse) <= max(forward, reverse) < math.inf:
            raise ValueError("rate_out_of_range")
        generator[i, i] -= forward
        generator[j, i] += forward
        generator[j, j] -= reverse
        generator[i, j] += reverse
        rates.append(
            {
                **step.model_dump(),
                "reaction_ev": b - a,
                "forward_barrier_ev": ts - a,
                "reverse_barrier_ev": ts - b,
                "forward_s_inv": forward,
                "reverse_s_inv": reverse,
            }
        )
    with np.errstate(over="raise", invalid="raise"):
        theta = expm(generator * network.time_s) @ np.array(list(network.initial.values()))
    if not np.isfinite(theta).all() or theta.min() < -1e-12 or abs(theta.sum() - 1) > 1e-8:
        raise ValueError("numerical_site_balance_failure")
    coverage = dict(zip(index, theta.tolist(), strict=True))
    for rate in rates:
        rate["net_flux_per_site_s"] = (
            rate["forward_s_inv"] * coverage[rate["reactant"]]
            - rate["reverse_s_inv"] * coverage[rate["product"]]
        )
    return {
        "type": "closed_single_site_transient",
        "model": "Eyring transmission=1",
        "reference": reference,
        "temperature_k": energy.temperature_k,
        "method_profile": energy.method_profile,
        "evidence": {k: v.evidence for k, v in states.items()},
        "rates": rates,
        "initial": network.initial,
        "time_s": network.time_s,
        "coverage": coverage,
        "residual_s_inv": float(max(abs(generator @ theta))),
    }
