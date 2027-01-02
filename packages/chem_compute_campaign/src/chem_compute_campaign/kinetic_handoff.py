"""Closed, one-site isomerization networks from project_free_energy receipts."""

import math
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from itertools import pairwise
from typing import Annotated, Any, Literal

import numpy as np
from chem_compute_core.energy_evidence import energy_evidence_issue
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.constants import Boltzmann, Planck, elementary_charge
from scipy.linalg import expm

from .free_energy_checks import check_elements, check_energy_context, check_trajectory

Name = Annotated[str, Field(min_length=1)]


def integrate_samples(values, gaps):
    """Signed trapezoidal estimate over consecutive samples and supplied interval lengths."""
    return math.fsum((a * .5 + b * .5) * dt for (a, b), dt in zip(pairwise(values), gaps, strict=True))


class Input(BaseModel):
    model_config = ConfigDict(
        strict=True, allow_inf_nan=False, str_strip_whitespace=True, extra="forbid"
    )

    @field_validator(
        "initial", "pools", "species", "sites", "site_types", "reactants", "products",
        "coverage", "surface_coverages", "gas_mole_fractions", "gas_partial_pressures_bar",
        "net_gas_flux_per_site_s", "native_rates_s_inv", "reservoir_change", "inventory", "reservoir_activities",
        "activities", "electron_equivalents", "transfer_coefficients", "state_checks", "reference_stoichiometry",
        "reference_formulas", "film_boundary", "site_type_pools", "initial_overrides",
        "surface", "reservoirs",
        "surface_ev", "transition_ev", "species_g_ev", "forward_barriers_ev",
        "slope_ev_per_amount", "reference_amount_per_site",
        mode="before", check_fields=False,
    )
    @classmethod
    def distinct_kinetic_keys(cls, value):
        # Pydantic strips Name keys before constructing a dict. Detect a
        # collision before a population, count or activity can disappear.
        if not isinstance(value, dict) or not value:
            return value
        normalized = {
            (key.strip() if isinstance(key, str) else key): item for key, item in value.items()
        }
        if len(normalized) != len(value):
            raise ValueError("duplicate_normalized_kinetic_key")
        return normalized

    @field_validator(
        "interactions_ev_per_amount", "equilibrium_state_grand_energies_ev",
        mode="before", check_fields=False,
    )
    @classmethod
    def distinct_energy_matrix_keys(cls, value):
        if not isinstance(value, dict):
            return value
        return {
            name: cls.distinct_kinetic_keys(row)
            for name, row in cls.distinct_kinetic_keys(value).items()
        }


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
    trajectory: dict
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


class Observation(Input):
    source: Name
    temperature_k: float
    reference_state: Name
    method_profile: Name
    site: Name
    species_names: list[Name]
    source_version: Name | None = None
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class CatMap(Observation):
    engine: Literal["catmap"]
    descriptor: list[float] = Field(min_length=1)
    coverage_map: list[Annotated[list[list[float]], Field(min_length=2, max_length=2)]]


class Cantera(Observation):
    engine: Literal["cantera"]
    time_s: float
    coverages: list[float]
    initial: dict[Name, float]


class ClosedTiming(Input):
    time_s: float = Field(gt=0)
    sample_times_s: list[Annotated[float, Field(ge=0)]] = Field(default_factory=list, max_length=1000)


class Network(ClosedTiming):
    observations: list[CatMap | Cantera] = Field(default_factory=list)
    free_energy: Energy
    steps: list[Step] = Field(min_length=1)
    initial: dict[Name, Annotated[float, Field(ge=0, le=1)]] = Field(max_length=128)


def kinetics_backend_probe():
    """Report runtime checks separately from the supported execution and replay routes."""
    from .cantera_kinetics import cantera_capabilities

    backends = {}
    for name, distribution, comparison in (
        ("catmap", "python-catmap", "descriptor_coverage_point"),
        ("cantera", "cantera", "matched_transient_coverage"),
    ):
        found = find_spec(name) is not None
        try:
            installed_version = version(distribution)
        except PackageNotFoundError:
            installed_version = None
        backends[name] = dict(
            module_discovery="found" if found else "not_found",
            distribution_version=installed_version,
            import_status="not_tested",
            execution="native_local_optional" if name == "cantera" else "external",
            supported_evidence=comparison,
            evidence_entrypoint="chem_compute_campaign_plan_followups",
            evidence_schema="external_kinetics_replay",
        )
    backends["cantera"].update(
        cantera_capabilities(module_found=backends["cantera"]["module_discovery"] == "found")
    )
    backends["cantera"]["native_handoff_schemas"] = {
        "cantera_gas": {"cantera_schema": "gas"},
        "cantera_surface": {"cantera_schema": "surface"},
        "cantera_mapped": {"cantera_schema": "mapped"},
        "cantera_compare": {"cantera_schema": "compare"},
        "cantera_rate_plot": {"cantera_schema": "rate_plot"},
        "cantera_rate_sensitivity": {"cantera_schema": "rate_sensitivity"},
        "cantera_reaction_flux": {"cantera_schema": "reaction_flux"},
        "cantera_history_window": {"cantera_schema": "history_window"},
    }
    backends["catmap"]["data_handoff_schemas"] = {
        "catmap_export": {"catmap_schema": "export"},
        "catmap_readback": {"catmap_schema": "readback"},
    }
    backends["catmap"].update(
        runtime_status="external_replay_only",
        native_model_executed=False,
        condition_limits={
            "electrochemical_potential": "unsupported",
            "pH": "unsupported",
            "standard_state": "preserve_supplied_pressure_and_reference_descriptor",
            "dynamic_inventory": "unsupported",
            "potential_protocol": "unsupported",
            "coverage_interactions": "external_model_must_report_in_result",
            "non_equilibrium": "caller_supplied_signed_net_gas_flux",
            "selectivity": "derive_from_signed_net_gas_fluxes_only",
            "rate_reference": "default_si_or_opt_in_catmap_0.3.1_eyring_at_barrier_reference",
            "rate_control": "unavailable_in_data_replay",
        },
        recovery={
            "sequence": ["catmap_export", "run_reviewed_external_model", "catmap_readback"],
            "readback_requires": ["payload", "payload_sha256", "result"],
            "native_rate_mismatch": [
                "use_fresh_model_per_temperature", "match_directional_rate_constant_map_by_step_and_descriptor",
                "compare_with_same_standard_state_and_barriers",
            ],
            "potential_dependent_model": "use_internal_open_kinetics",
        },
    )
    return dict(
        type="kinetics_backend_probe",
        scope="current_mcp_python",
        backends=backends,
        scientific_qualification="not_assessed",
    )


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
        checks = receipt.state_checks.get(name, {})
        if (
            checks.get("identity") != "graph_preserved"
            or energy_evidence_issue(checks) is not None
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
        check_trajectory(row.trajectory, name)
        check_elements(name, row.net_formula, row.reference_formulas,
                       row.reference_stoichiometry, replay=True)
        total = math.fsum((row.delta_static_ev, row.delta_frequency_ev, row.delta_reference_ev))
        if abs(total - row.delta_g_ev) > 1e-10:
            raise ValueError(f"inconsistent_energy_components:{name}")
    return states, reference


def _compare(obs, network, coverage, generator):
    energy = network.free_energy
    if (
        obs.temperature_k != energy.temperature_k
        or obs.method_profile != energy.method_profile
        or obs.reference_state != energy.rows[0].reference_state
        or obs.site != energy.rows[0].site
        or len(obs.species_names) != len(coverage)
        or set(obs.species_names) != coverage.keys()
    ):
        raise ValueError("incompatible_coverage_context")
    result = obs.model_dump(exclude={"coverage_map", "coverages"}, exclude_none=True)
    result["evidence_kind"] = "caller_supplied_replay"
    if isinstance(obs, CatMap):
        matches = [values for point, values in obs.coverage_map if point == obs.descriptor]
        if len(matches) != 1:
            raise ValueError("unique_descriptor_required")
        if (
            len({tuple(point) for point, _ in obs.coverage_map}) != len(obs.coverage_map)
            or any(len(point) != len(obs.descriptor) for point, _ in obs.coverage_map)
        ):
            raise ValueError("inconsistent_catmap_descriptor_grid")
        for _, row in obs.coverage_map:
            _check_observed_site_balance(row, len(coverage))
        values = matches[0]
    else:
        if obs.time_s != network.time_s or obs.initial != network.initial:
            raise ValueError("transient_context_mismatch")
        values = obs.coverages
        _check_observed_site_balance(values, len(coverage))
    mapped = dict(zip(obs.species_names, values, strict=True))
    if isinstance(obs, Cantera):
        result["max_abs_difference"] = max(
            abs(mapped[key] - value) for key, value in coverage.items()
        )
    result["coverage"] = mapped
    result["residual_s_inv"] = float(
        max(abs(generator @ np.array([mapped[key] for key in coverage])))
    )
    return result


def _check_observed_site_balance(values, size):
    if len(values) != size or min(values) < 0 or max(values) > 1 or abs(math.fsum(values) - 1) > 1e-8:
        raise ValueError("invalid_observed_site_balance")


def eyring_pair(
    thermal: float, forward_barrier: float, reverse_barrier: float, *, planck_j_s: float = Planck,
) -> tuple[float, float]:
    """Eyring rates from thermal energy in J and barriers in eV."""
    if thermal <= 0 or not math.isfinite(thermal):
        raise ValueError("thermal_energy_out_of_range")
    if planck_j_s <= 0 or not math.isfinite(planck_j_s):
        raise ValueError("planck_constant_out_of_range")
    if min(forward_barrier, reverse_barrier) < 0:
        raise ValueError("negative_free_energy_barrier")
    forward, reverse = (
        thermal / planck_j_s * math.exp(-barrier * elementary_charge / thermal)
        for barrier in (forward_barrier, reverse_barrier)
    )
    if not (0 < forward < math.inf and 0 < reverse < math.inf):
        raise ValueError("rate_out_of_range")
    return forward, reverse


def kinetic_transient(data, *, read_mechanism=None):
    operations = {
        "cantera_gas",
        "cantera_surface",
        "cantera_mapped",
        "cantera_compare",
        "cantera_rate_plot",
        "cantera_rate_sensitivity",
        "cantera_reaction_flux",
        "cantera_history_window",
        "cantera_schema",
        "catmap_export",
        "catmap_readback",
        "catmap_schema",
    }
    if operations.intersection(data) and len(data) != 1:
        raise ValueError("external_kinetics_requires_one_handoff_operation")
    if "catmap_readback" in data:
        from .catmap_kinetics import catmap_readback

        return catmap_readback(data["catmap_readback"])
    if "catmap_export" in data:
        from .catmap_kinetics import catmap_export

        return catmap_export(data["catmap_export"])
    if "catmap_schema" in data:
        from .catmap_kinetics import catmap_schema

        return catmap_schema(data["catmap_schema"])
    if "cantera_schema" in data:
        from .cantera_kinetics import cantera_schema

        return cantera_schema(data["cantera_schema"])
    if "cantera_rate_sensitivity" in data:
        from .cantera_sensitivity import rate_sensitivity

        return rate_sensitivity(data["cantera_rate_sensitivity"], read_mechanism)
    if "cantera_reaction_flux" in data or "cantera_rate_plot" in data:
        from .cantera_archive import bind_prediction

        options, source = bind_prediction(next(iter(data.values())), read_mechanism, allow_gas="cantera_rate_plot" in data)
        if "cantera_reaction_flux" in data:
            from .cantera_flux import reaction_flux

            return reaction_flux(options, read_mechanism=read_mechanism) | source
        from .cantera_rate_plot import rate_plot

        return rate_plot(options, prediction_archive=source.get("prediction_archive")) | source
    if "cantera_history_window" in data:
        from .cantera_rate_plot import history_window

        return history_window(data["cantera_history_window"], read_mechanism)
    if "cantera_mapped" in data:
        from .cantera_kinetics import cantera_mapped_transient

        return cantera_mapped_transient(data["cantera_mapped"])
    if "cantera_compare" in data:
        from .cantera_kinetics import cantera_compare

        return cantera_compare(data["cantera_compare"])
    if "cantera_gas" in data:
        from .cantera_flux import gas_flux

        return gas_flux(data["cantera_gas"])
    if "cantera_surface" in data:
        from .cantera_kinetics import cantera_surface_transient

        return cantera_surface_transient(data["cantera_surface"], read_mechanism=read_mechanism)
    if isinstance(data, dict) and data.get("model") == "closed" and "periodic_state" in data:
        from .kinetic_channel import closed_hops

        return closed_hops(data)
    network = Network.model_validate(data)
    states, reference = _checked_states(network)
    # Energy and State intentionally retain only fields used by the solver.
    # Check the original receipt too, before extra metadata disappears.
    from .periodic_handoff import check_energy_flags, check_static_sources

    raw = data["free_energy"]
    if isinstance(raw, dict):
        check_energy_flags(raw)
        for row in raw["rows"]:
            if isinstance(row, dict):
                check_energy_flags(row)
                if "static_sources" in row:
                    check_static_sources(row)
        check_energy_context(row for row in raw["rows"] if isinstance(row, dict))
    energy = network.free_energy
    rates = []
    for step in network.steps:
        a, b, ts = (states[s].delta_g_ev for s in (step.reactant, step.product, step.ts))
        if ts < max(a, b):
            raise ValueError(f"negative_free_energy_barrier:{step.ts}")
        rates.append(
            {
                **step.model_dump(),
                "reaction_ev": b - a,
                "forward_barrier_ev": ts - a,
                "reverse_barrier_ev": ts - b,
            }
        )
    result, generator = solve_closed(network.initial, network, energy.temperature_k, rates)
    return dict(
        result, reference=reference, method_profile=energy.method_profile,
        evidence={k: v.evidence for k, v in states.items()},
        observations=[_compare(obs, network, result["coverage"], generator) for obs in network.observations],
    )


def solve_closed(
    initial: dict[str, float], timing: ClosedTiming, temperature_k: float, rates: list[dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray[Any, Any]]:
    """Same reversible generator for checked absolute TS energies and linked directional barriers."""
    time_s, times = timing.time_s, timing.sample_times_s
    if times and (times != sorted(set(times)) or times[-1] > time_s):
        raise ValueError("ordered_sample_times_within_horizon_required")
    index = {name: i for i, name in enumerate(initial)}
    generator = np.zeros((len(index), len(index)))
    for rate in rates:
        i, j = index[rate["reactant"]], index[rate["product"]]
        forward, reverse = eyring_pair(Boltzmann * temperature_k, rate["forward_barrier_ev"], rate["reverse_barrier_ev"])
        rate.update(forward_s_inv=forward, reverse_s_inv=reverse)
        generator[i, i] -= forward
        generator[j, i] += forward
        generator[j, j] -= reverse
        generator[i, j] += reverse
    x0 = np.array(list(initial.values()))

    def point(time: float) -> tuple[dict[str, Any], dict[str, Any]]:
        solver: dict[str, Any]
        if time == 0:
            theta, solver = x0, {}
        else:
            theta, solver = propagate_closed_network(generator, time, x0)
        if not np.isfinite(theta).all() or theta.min() < -1e-12 or abs(theta.sum() - 1) > 1e-8:
            raise ValueError("numerical_site_balance_failure")
        coverage = dict(zip(index, theta.tolist(), strict=True))
        flux = {
            r["ts"]: r["forward_s_inv"] * coverage[r["reactant"]] - r["reverse_s_inv"] * coverage[r["product"]]
            for r in rates
        }
        return dict(time_s=time, coverage=coverage, net_flux_per_site_s=flux,
                    residual_s_inv=float(max(abs(generator @ theta)))), solver

    endpoint, propagation = point(time_s)
    for rate in rates:
        rate["net_flux_per_site_s"] = endpoint["net_flux_per_site_s"][rate["ts"]]
    result: dict[str, Any] = dict(
        type="closed_single_site_transient", propagation=propagation, model="Eyring transmission=1",
        temperature_k=temperature_k, rates=rates, initial=initial, time_s=time_s,
        coverage=endpoint["coverage"], residual_s_inv=endpoint["residual_s_inv"],
    )
    if times:
        # Each requested time starts at the original population. Adding
        # intermediate observations cannot alter later points or the endpoint.
        result["history"] = [endpoint if t == time_s else point(t)[0] for t in times]
    return result, generator


def propagate_closed_network(
    generator: np.ndarray[Any, Any], time_s: float, initial: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
    """Propagate a column-conservative generator without squaring away probability mass.

    Evaluate the short-time transition with SciPy, then use the Markov semigroup
    law. Correct roundoff per starting state at every doubling. Renormalizing
    only the final mixture could change the weights of disconnected classes.
    """
    if not np.isfinite(generator).all() or not math.isfinite(time_s) or time_s <= 0:
        raise ValueError("invalid_closed_kinetic_generator_or_horizon")
    exit_rate = float(np.max(-np.diag(generator)))
    if len(generator) == 2 and exit_rate:
        # Exact two-state exponential. Avoid cancellation for a short pulse
        # and retain the rare equilibrium state for a strongly biased pair.
        forward, reverse = float(generator[1, 0]), float(generator[0, 1])
        total = forward + reverse
        decay = math.exp(-total * time_s)
        moved = -math.expm1(-total * time_s)
        up, down = forward / total * moved, reverse / total * moved
        transition = np.array([[decay + down, down], [up, decay + up]])
        squarings = 0
        method = "analytic_reversible_pair.v1"
    else:
        # Bound exit_rate * dt by one without forming an overflowing full-time product.
        squarings = max(0, math.ceil(math.log2(exit_rate) + math.log2(time_s))) if exit_rate else 0
        step = math.ldexp(time_s, -squarings)
        transition = expm(generator * step)
        method = "column_stochastic_expm.v1"
    max_defect = 0.0
    tolerance = 32 * np.finfo(float).eps * len(generator)
    for i in range(squarings + 1):
        if not np.isfinite(transition).all() or transition.min() < -tolerance:
            raise ValueError("invalid_closed_kinetic_transition_probability")
        np.maximum(transition, 0, out=transition)
        mass = transition.sum(axis=0)
        defect = float(np.max(np.abs(mass - 1)))
        if defect > tolerance:
            raise ValueError("closed_kinetic_transition_mass_failure")
        max_defect = max(max_defect, defect)
        transition /= mass
        if i < squarings:
            transition = transition @ transition
    population = transition @ initial
    return population, dict(
        method=method,
        squarings=squarings,
        max_column_defect_before_normalization=max_defect,
        residual_resolution_s_inv=float(np.max(np.spacing(np.abs(generator) @ population)))
        * len(generator),
    )
