"""Bind observations and paired energy changes to the campaign forward solver."""

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from inspect import getsource
from typing import TypedDict

import numpy as np
from scipy.constants import Boltzmann
from scipy.linalg import cholesky, solve_triangular

from . import kinetic_conditions, kinetic_handoff, open_kinetics
from .kinetic_conditions import condition, potential_response
from .kinetic_handoff import eyring_pair
from .kinetics_inference_inputs import TOF, Coverage, FitCondition, InferenceInput, Selectivity
from .open_kinetics import OpenNetwork, open_transient


def forward_source_sha256():
    return digest(
        {m.__name__: getsource(m) for m in (open_kinetics, kinetic_conditions, kinetic_handoff)}
    )


def digest(document: object, *, stream: bool = False) -> str:
    if not stream:
        encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode()).hexdigest()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)
    hasher = hashlib.sha256()
    for piece in encoder.iterencode(document):
        hasher.update(piece.encode())
    return hasher.hexdigest()


class CheckpointError(Exception):
    """Replay corruption invalidates the fit, not just one optimizer starting point."""


class PredictionError(ValueError):
    def __init__(self, condition_id, stage, message, *, observation_id=None, time_s=None):
        super().__init__(message)
        self.diagnostic = dict(
            condition_id=condition_id,
            stage=stage,
            observation_id=observation_id,
            time_s=time_s,
            message=message,
        )


@dataclass(frozen=True)
class PreparedCondition:
    specification: FitCondition
    network: dict
    che_evidence: dict | None
    potential_evidence: dict | None
    barrier_coefficients: np.ndarray
    solves: dict[float, tuple[float, ...]]
    forward_key: str
    error_factor: np.ndarray | None

    def whiten(self, standardized, selected=None):
        factor = self.error_factor
        if factor is None:
            return np.asarray(standardized)
        if selected is not None:
            rows = factor[selected, :]
            factor = cholesky(rows @ rows.T, lower=True)
        residuals = solve_triangular(factor, standardized, lower=True, check_finite=False)
        if not np.isfinite(residuals).all() or np.max(np.abs(residuals)) > 1e140:
            raise PredictionError(
                self.specification.id, "residual", "whitened_residual_out_of_range"
            )
        return residuals


def _error_factor(item):
    if item.observation_correlation is None:
        return None
    count = len(item.observations)
    matrix = np.asarray(item.observation_correlation)
    if (
        matrix.shape != (count, count)
        or not np.array_equal(matrix, matrix.T)
        or not np.all(matrix.diagonal() == 1.0)
        or np.any(np.abs(matrix) > 1.0)
    ):
        raise ValueError("observation_correlation_requires_symmetric_unit_diagonal_matrix")
    try:
        return cholesky(matrix, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("observation_correlation_requires_positive_definite_matrix") from exc


def _steady_times(start, end):
    return tuple(sorted({start, end, *(start + (end - start) * i / 8 for i in range(1, 8))}))


def _check_observation(row, network):
    time = row.time
    if time.end_s > network.time_s:
        raise ValueError("observation_after_network_horizon")
    if time.mode == "steady" and bool(network.film_boundary) != (
        time.film_activity_drift_tolerance is not None
    ):
        raise ValueError("film_activity_drift_tolerance_required_only_for_steady_film_observation")
    obs = row.observable
    if isinstance(obs, Coverage):
        if obs.species not in network.initial:
            raise ValueError("coverage_requires_one_surface_species")
        if obs.pool is not None and obs.pool not in network.species[obs.species].sites:
            raise ValueError("coverage_species_must_occupy_the_declared_pool")
        return
    products = obs.products if isinstance(obs, Selectivity) else [obs.product]
    if any(name not in network.species or network.species[name].sites for name in products):
        raise ValueError("flux_tof_or_selectivity_requires_reservoir_products")
    if (
        isinstance(obs, TOF)
        and obs.denominator.kind == "pool_capacity"
        and obs.denominator.pool not in network.pools
    ):
        raise ValueError("unknown_tof_denominator_pool")


def _condition_group_key(network, che, potential):
    # Normalize equivalent activity encodings and ignore evidence and observation metadata.
    species = {
        name: dict(
            formula=row.formula,
            charge=row.charge,
            sites=row.sites,
            g_ev=round(row.g_ev, 12),
            activity=row.reservoir(),
        )
        for name, row in network.species.items()
    }
    coverage_barriers = {
        step.ts: step.coverage_barrier.model_dump(exclude={"evidence"})
        for step in network.steps
        if step.coverage_barrier is not None
    }
    film = {
        name: row.model_dump(exclude={"evidence"})
        for name, row in (network.film_boundary or {}).items()
    }
    return digest(
        dict(
            pools=network.pools,
            initial=network.initial,
            temperature_k=network.steps[0].temperature_k,
            species=species,
            barriers={row.ts: round(row.forward_barrier_ev, 12) for row in network.steps},
            coverage_barriers=coverage_barriers,
            lateral_interactions=(
                network.lateral_interactions.model_dump(exclude={"evidence"})
                if network.lateral_interactions is not None
                else None
            ),
            film_boundary=film,
            ph=che.ph if che else None,
            grand_canonical_potential=(potential.potential_scale, potential.potential_v)
            if potential
            else None,
        )
    )


def _topology(network):
    return (
        set(network.pools),
        {name: (s.formula, s.charge, s.sites) for name, s in network.species.items()},
        {s.ts: (s.reactants, s.products) for s in network.steps},
        {s.reference_state for s in network.species.values()},
        {s.method_profile for s in network.species.values()},
    )


def _barrier_coefficients(network, parameters):
    bounds = np.asarray([(p.lower_ev, p.upper_ev) for p in parameters])
    coefficients = []
    for step in network.steps:
        delta = math.fsum(
            (step.products.get(name, 0) - step.reactants.get(name, 0)) * species.g_ev
            for name, species in network.species.items()
        )
        for direction, side, base in (
            ("forward", step.reactants, step.forward_barrier_ev),
            ("reverse", step.products, step.forward_barrier_ev - delta),
        ):
            row = np.asarray(
                [
                    p.temperature_factor(step.temperature_k) * float(step.ts in p.targets)
                    if p.kind == "transition_state_shift"
                    else -sum(side.get(name, 0) for name in p.targets)
                    for p in parameters
                ]
            )
            extrema = row[:, None] * bounds
            try:
                eyring_pair(
                    Boltzmann * step.temperature_k,
                    base + float(extrema.min(axis=1).sum()),
                    base + float(extrema.max(axis=1).sum()),
                )
            except (ValueError, OverflowError) as exc:
                raise ValueError(
                    f"unphysical_parameter_bounds:{step.ts}:{direction}:{exc}"
                ) from exc
            if direction == "forward":
                coefficients.append(row)
    return np.asarray(coefficients)


def prepare(specification: InferenceInput):
    parameters = specification.parameters
    if len({p.id for p in parameters}) != len(parameters):
        raise ValueError("parameter_ids_must_be_distinct")
    groups = {}
    physical_groups = {}
    prepared = {}
    topology = None
    for item in specification.conditions:
        if item.id in prepared or len({o.id for o in item.observations}) != len(item.observations):
            raise ValueError(f"duplicate_condition_or_observation_id:{item.id}")
        if groups.setdefault(item.group, item.partition) != item.partition:
            raise ValueError(f"group_crosses_training_and_holdout:{item.group}")
        document = item.network.model_dump(mode="json", exclude_none=True)
        # OpenNetwork arrays use dictionary order for numerical accumulation.
        document = json.loads(json.dumps(document, sort_keys=True))
        che_evidence = None
        potential_evidence = None
        try:
            factor = _error_factor(item)
            if item.che is not None:
                document, che_evidence = condition(dict(document, che=item.che.model_dump()))
            if item.potential_response is not None:
                document, potential_evidence = potential_response(
                    dict(document, potential_response=item.potential_response.model_dump())
                )
            network = OpenNetwork.model_validate(document)
            for parameter in parameters:
                names = (
                    {s.ts for s in network.steps}
                    if parameter.kind == "transition_state_shift"
                    else set(network.species)
                )
                if set(parameter.targets) - names:
                    raise ValueError(f"unknown_parameter_target:{parameter.id}")
            current = _topology(network)
            if topology is not None and current != topology:
                raise ValueError("conditions_require_matched_topology_and_standard_state")
            topology = current
            key = _condition_group_key(network, item.che, item.potential_response)
            if physical_groups.setdefault(key, item.group) != item.group:
                raise ValueError("identical_physical_conditions_require_the_same_group")
            coefficients = _barrier_coefficients(network, parameters)
        except (ValueError, ArithmeticError, KeyError) as exc:
            raise PredictionError(item.id, "prepare_condition", str(exc)) from exc

        solves: dict[float, set[float]] = {}
        for row in item.observations:
            try:
                _check_observation(row, network)
            except ValueError as exc:
                raise PredictionError(
                    item.id, "prepare_observation", str(exc), observation_id=row.id
                ) from exc
            end_times = solves.setdefault(row.time.end_s, set())
            start = row.time.start_s
            if row.time.mode == "steady":
                assert start is not None
                end_times.update(_steady_times(start, row.time.end_s))
            if row.time.mode == "window_mean" and start:
                solves.setdefault(start, set())
        forward_document = {
            k: v for k, v in document.items() if k not in {"time_s", "sample_times_s"}
        }
        if any(len(times) > 1000 for times in solves.values()):
            raise PredictionError(
                item.id, "prepare_condition", "too_many_steady_samples_for_one_endpoint"
            )
        prepared[item.id] = PreparedCondition(
            item,
            document,
            che_evidence,
            potential_evidence,
            coefficients,
            {t: tuple(sorted(s)) for t, s in sorted(solves.items())},
            digest(forward_document),
            factor,
        )
    return prepared


def _predict_row(row, outputs, network):
    when = row.time
    start, end = when.start_s, when.end_s
    result = outputs[end]
    obs = row.observable
    steady = None
    fractions = None
    if when.mode == "steady":
        assert start is not None and when.coverage_drift_tolerance_per_site is not None
        times = _steady_times(start, end)
        samples = [r for r in result["history"] if r["time_s"] in times]
        if len(samples) != len(times):
            raise ValueError("incomplete_steady_window_samples")
        residual = max(s["residual_s_inv"] for s in samples)
        numerical_resolution = max(s["residual_resolution_s_inv"] for s in samples)
        drift = max(
            max(s["coverage"][n] for s in samples) - min(s["coverage"][n] for s in samples)
            for n in result["coverage"]
        )
        film_tolerance = when.film_activity_drift_tolerance
        film_drift = None
        if film_tolerance is not None:
            film_drift = max(
                max(s["film_activities"][name] for s in samples)
                - min(s["film_activities"][name] for s in samples)
                for name in network["film_boundary"]
            )
        flux_tolerance = when.flux_drift_tolerance_per_site_s
        flux_drift = None
        if flux_tolerance is not None:
            names = obs.products if isinstance(obs, Selectivity) else [obs.product]
            flux_drift = max(
                max(s["production_per_site_s"][name] for s in samples)
                - min(s["production_per_site_s"][name] for s in samples)
                for name in names
            )
        steady = dict(
            status="within_tolerance"
            if max(residual, numerical_resolution) <= result["residual_tolerance_s_inv"]
            and drift <= when.coverage_drift_tolerance_per_site
            and (flux_tolerance is None or flux_drift <= flux_tolerance)
            and (film_tolerance is None or film_drift <= film_tolerance)
            else "unresolved",
            max_residual_s_inv=residual,
            max_residual_resolution_s_inv=numerical_resolution,
            max_coverage_drift_per_site=drift,
            residual_tolerance_s_inv=result["residual_tolerance_s_inv"],
            coverage_drift_tolerance_per_site=when.coverage_drift_tolerance_per_site,
            max_product_flux_drift_per_site_s=flux_drift,
            flux_drift_tolerance_per_site_s=flux_tolerance,
            times_s=list(times),
            uniqueness_assessed=False,
        )
        if film_tolerance is not None:
            steady.update(
                max_film_activity_drift=film_drift,
                film_activity_drift_tolerance=film_tolerance,
            )
    resolution = None
    if isinstance(obs, Coverage):
        value = result["coverage"][obs.species]
        if obs.pool is not None:
            value *= network["species"][obs.species]["sites"][obs.pool] / network["pools"][obs.pool]
        return value, resolution, steady, fractions

    products = obs.products if isinstance(obs, Selectivity) else [obs.product]
    fluxes = {}
    floors = {}
    for name in products:
        if when.mode == "window_mean":
            start_amount = outputs[start]["yield_per_site"][name] if start else 0.0
            end_amount = result["yield_per_site"][name]
            duration = end - (start or 0.0)
            fluxes[name] = (end_amount - start_amount) / duration
            # Cancellation screen for two BDF cumulative yields, not a bound on ODE error.
            floors[name] = (1e-12 + 1e-9 * (abs(end_amount) + abs(start_amount))) / duration
        else:
            fluxes[name] = result["reservoir_production_per_site_s"][name]
            floors[name] = result["flux_resolution_per_site_s"][name]
    value = fluxes[obs.product]
    resolution = floors[obs.product]
    if isinstance(obs, Selectivity):
        if any(fluxes[name] < -floors[name] for name in products):
            raise ValueError("selectivity_has_net_consumed_product")
        if any(-floors[name] <= fluxes[name] < 0 for name in products):
            fluxes = {name: max(flux, 0.0) for name, flux in fluxes.items()}
        total = math.fsum(fluxes.values())
        if total <= math.fsum(floors.values()):
            raise ValueError("selectivity_denominator_below_flux_resolution")
        fractions = {name: flux / total for name, flux in fluxes.items()}
        value, resolution = fractions[obs.product], None
    if isinstance(obs, TOF):
        denominator = obs.denominator
        count = (
            network["pools"][denominator.pool]
            if denominator.kind == "pool_capacity"
            else denominator.sites_per_reference_site
        )
        value /= count
        resolution /= count
    return value, resolution, steady, fractions


def fitted_network(prepared, parameters, values):
    shifts = {
        name: math.fsum(
            float(value)
            for p, value in zip(parameters, values, strict=True)
            if p.kind == "species_energy_shift" and name in p.targets
        )
        for name in prepared.network["species"]
    }
    return dict(
        prepared.network,
        species={
            name: dict(row, g_ev=row["g_ev"] + shifts[name])
            for name, row in prepared.network["species"].items()
        },
        steps=[
            dict(row, forward_barrier_ev=row["forward_barrier_ev"] + shift)
            for row, shift in zip(
                prepared.network["steps"],
                (prepared.barrier_coefficients @ values).tolist(),
                strict=True,
            )
        ],
    )


def _share_coverage_integrations(plan, observations):
    # Flux receipts keep their own endpoints and resolution checks. Dense
    # coverage samples can be read from the longest integration.
    required = set()
    for row in observations:
        if not isinstance(row.observable, Coverage) or row.time.mode != "instantaneous":
            required.add(row.time.end_s)
            if row.time.mode == "window_mean" and row.time.start_s:
                required.add(row.time.start_s)
    horizon = max(plan)
    shared = set(plan) - required - {horizon}
    if not shared:
        return plan, set()
    samples = tuple(sorted(shared | set(plan[horizon])))
    if len(samples) > 1000:
        return plan, set()
    return (
        {t: samples if t == horizon else times for t, times in plan.items() if t not in shared},
        shared,
    )


class _SurfaceSpecies(TypedDict):
    sites: dict[str, int]
    g_ev: float


class _EnergyStep(TypedDict):
    forward_barrier_ev: float


class _SolveRequest(TypedDict):
    initial: dict[str, float]
    species: dict[str, _SurfaceSpecies]
    steps: list[_EnergyStep]
    pools: dict[str, float]
    time_s: float
    sample_times_s: list[float]
    residual_tolerance_s_inv: float


class _Sample(TypedDict):
    time_s: float
    coverage: dict[str, float]


class _StoredSolve(TypedDict):
    history: list[_Sample]
    coverage: dict[str, float]
    yield_per_site: dict[str, float]
    residual_tolerance_s_inv: float
    solve_sha256: str


def _check_replayed_condition(request: _SolveRequest, output: _StoredSolve, key: str) -> None:
    times = request["sample_times_s"]
    expected = sorted({*times, request["time_s"]}) if times else []
    names = request["initial"].keys()
    if (
        [sample["time_s"] for sample in output["history"]] != expected
        or output["coverage"].keys() != names
        or output["yield_per_site"].keys() != request["species"].keys() - names
        or output["residual_tolerance_s_inv"] != request["residual_tolerance_s_inv"]
    ):
        raise CheckpointError("checkpoint_condition_mismatch")
    for pool, capacity in request["pools"].items():
        sites = {name: request["species"][name]["sites"].get(pool, 0) for name in names}
        for coverage in (output["coverage"], *(row["coverage"] for row in output["history"])):
            total = math.fsum(coverage[name] * count for name, count in sites.items())
            if not math.isclose(total, capacity, rel_tol=1e-8, abs_tol=1e-11 * min(1, capacity)):
                raise CheckpointError("checkpoint_site_balance_mismatch")
    # Distinct parameter trials can have the same time grid, species and total sites.
    fields = {name: value for name, value in output.items() if name != "solve_sha256"}
    if output.get("solve_sha256") != digest([key, fields]):
        raise CheckpointError("checkpoint_solve_binding_mismatch")


def predict(prepared, parameters, values, solve: Callable, *, with_endpoints=False):
    network: _SolveRequest = fitted_network(prepared, parameters, values)
    energy_key = digest(
        [
            prepared.forward_key,
            [species["g_ev"] for species in network["species"].values()],
            [step["forward_barrier_ev"] for step in network["steps"]],
        ]
    )
    item = prepared.specification
    outputs = {}
    plan = prepared.solves
    coverage_times = set()
    if not with_endpoints and len(plan) > 1:
        plan, coverage_times = _share_coverage_integrations(plan, item.observations)
    for time, samples in plan.items():
        try:
            request: _SolveRequest = {
                **network, "time_s": time, "sample_times_s": list(samples),
            }
            key = digest([energy_key, time, samples, with_endpoints])
            integrated = False

            def integrate(
                request: _SolveRequest = request, solve_key: str = key
            ) -> dict[str, object]:
                nonlocal integrated
                integrated = True
                raw = open_transient(request)
                fields = (
                    "history",
                    "coverage",
                    "residual_tolerance_s_inv",
                    "yield_per_site",
                    "reservoir_production_per_site_s",
                    "flux_resolution_per_site_s",
                )
                if with_endpoints:
                    fields += ("residual_s_inv", "reservoir_activities", "pool_totals", "rates")
                    if "film_boundary" in raw:
                        fields += ("film_boundary",)
                result = {k: raw[k] for k in fields}
                result["solve_sha256"] = digest([solve_key, result])
                return result

            outputs[time] = solve(key, integrate)
            if not integrated:
                _check_replayed_condition(request, outputs[time], key)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            raise PredictionError(item.id, "forward_solver", str(exc), time_s=time) from exc
    if coverage_times:
        outputs.update(
            (row["time_s"], row)
            for row in outputs[max(plan)]["history"]
            if row["time_s"] in coverage_times
        )

    observations = []
    for row in item.observations:
        try:
            value, resolution, steady, fractions = _predict_row(row, outputs, network)
            if row.conversion is not None:
                factor = row.conversion.units_per_model_unit
                value *= factor
                if resolution is not None:
                    resolution *= factor
            if not math.isfinite(value) or (
                resolution is not None and not math.isfinite(resolution)
            ):
                raise ValueError("nonfinite_observable")
            if row.noise.model == "log_gaussian" and value <= (resolution or 0.0):
                raise ValueError("log_gaussian_prediction_requires_resolved_positive_value")
        except (ValueError, ArithmeticError) as exc:
            raise PredictionError(item.id, "observable", str(exc), observation_id=row.id) from exc
        observation = dict(
            id=row.id,
            predicted=value,
            flux_resolution=resolution,
            steady_check=steady,
        )
        if fractions is not None:
            observation["product_fractions"] = fractions
        observations.append(observation)
    output = dict(
        condition_id=item.id,
        group=item.group,
        partition=item.partition,
        observations=observations,
    )
    if with_endpoints:
        output["fitted_network"] = network
        output["fitted_network_sha256"] = digest(network)
        output["endpoints"] = [
            dict(
                time_s=t,
                residual_s_inv=out["residual_s_inv"],
                reservoir_activities=out["reservoir_activities"],
                pool_totals=out["pool_totals"],
                rates=out["rates"],
                **({"film_boundary": out["film_boundary"]} if "film_boundary" in out else {}),
            )
            for t, out in outputs.items()
        ]
    return output
