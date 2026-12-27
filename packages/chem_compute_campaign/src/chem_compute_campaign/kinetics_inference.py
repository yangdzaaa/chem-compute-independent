"""Bounded inverse modeling of open microkinetics with condition-level validation.

Use kinetics_inference_schema() for the JSON input contract. Each parameter adds an
energy in eV to its named standard states or transition states across conditions.
Each barrier is the shifted transition-state energy minus its corresponding side.
Steady observations use the observed endpoint only after a sampled window check.
Gaussian errors are additive in the observable unit or in natural-log space.

fit_kinetics() returns a JSON checkpoint on budget exhaustion or cancellation.
The optimizer replays its decisions using completed integrations before spending
another solve. Completed checkpoints support either result view on later calls.
"""

import json
import math
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Set
from copy import deepcopy
from inspect import getsource
from typing import TypeGuard

import numpy as np
import scipy
from pydantic import ValidationError
from scipy.constants import Avogadro, elementary_charge
from scipy.optimize import least_squares
from scipy.stats import chi2

from .kinetics_inference_design import (
    candidate_prediction,
    design_portfolio,
    information_gain,
    prepare_candidate,
)
from .kinetics_inference_forward import (
    CheckpointError,
    PredictionError,
    digest,
    forward_source_sha256,
    predict,
    prepare,
)
from .kinetics_inference_inputs import INPUT_VERSION, InferenceInput
from .kinetics_inference_profiles import profile_specs, summarize_profile
from .kinetics_inference_replay import (
    extrapolation,
    forward_sample,
    lattice_sample,
    lattice_source_sha256,
    summarize_samples,
)
from .kinetics_inference_uncertainty import (
    joint_prediction_check,
    observation_interval,
    parameter_uncertainty,
)

RESULT_VERSION = "chem.compute.kinetics-inference-result.v1"
CHECKPOINT_VERSION = "chem.compute.kinetics-inference-checkpoint.v4"
RUNTIME = {
    "optimizer": "SciPy least_squares TRF",
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "forward_source_sha256": forward_source_sha256(),
    "lattice_source_sha256": lattice_source_sha256(),
    "inference_source_sha256": digest(
        {
            name: getsource(sys.modules[name])
            for name in (
                __name__,
                f"{__package__}.kinetics_inference_design",
                f"{__package__}.kinetics_inference_forward",
                f"{__package__}.kinetics_inference_inputs",
                f"{__package__}.kinetics_inference_profiles",
                f"{__package__}.kinetics_inference_replay",
                f"{__package__}.kinetics_inference_uncertainty",
            )
        }
    ),
}


def kinetics_inference_schema():
    """Return the JSON Schema for the document accepted by both public entry points."""
    return InferenceInput.model_json_schema()


class _Paused(Exception):
    pass


class _Budget:
    def __init__(self, limit, cancelled, cache_limit=0):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive_integer_forward_solve_budget_required")
        self.limit = limit
        self.cancelled = cancelled
        self.used = 0
        self.cache = {}
        self.failed = {}
        self.reused = 0
        self.memo = {}
        self.cache_limit = cache_limit

    def memoize(self, key, result):
        if not self.cache_limit:
            return
        if len(json.dumps(result, allow_nan=False)) > 65536:
            return
        self.memo[key] = result
        if len(self.memo) > self.cache_limit:
            del self.memo[next(iter(self.memo))]

    def check(self):
        if self.cancelled is not None and self.cancelled():
            raise _Paused("cancelled")

    def forward(self):
        self.check()
        if self.used >= self.limit:
            raise _Paused("forward_solve_budget_exhausted")
        self.used += 1

    def solve(self, key, integrate):
        self.check()
        if key in self.cache:
            self.reused += 1
            return self.cache[key]
        if key in self.memo:
            self.reused += 1
            self.cache[key] = self.memo[key]
            return self.cache[key]
        if key in self.failed:
            self.reused += 1
            raise ValueError(self.failed[key])
        self.forward()
        try:
            result = integrate()
        except (ValueError, ArithmeticError) as exc:
            # A deterministic rejection at an unchanged integration input must
            # not consume the entire budget on every replay of an active unit.
            self.failed[key] = str(exc)
            raise
        self.cache[key] = result
        self.memoize(key, result)
        return result


def _transform(value, noise):
    return math.log(value) if noise.model == "log_gaussian" else value


def _residual(predicted, target, sigma, condition_id, observation_id):
    residual = (predicted - target) / sigma
    if not math.isfinite(residual) or abs(residual) > 1e140:
        raise PredictionError(
            condition_id,
            "residual",
            "weighted_residual_out_of_range",
            observation_id=observation_id,
        )
    return residual


def _observation_rows(prepared, predictions):
    for observation, prediction in zip(
        prepared.specification.observations, predictions["observations"], strict=True
    ):
        noise = observation.noise
        value = prediction["predicted"]
        yield (
            observation,
            prediction,
            _transform(value, noise),
            _transform(observation.value, noise),
        )


def _steady_failures(predictions):
    return [
        dict(condition_id=p["condition_id"], observation_id=row["id"], **row["steady_check"])
        for p in predictions
        for row in p["observations"]
        if row["steady_check"] is not None and row["steady_check"]["status"] == "unresolved"
    ]


def _metrics(residuals):
    if not residuals:
        return None
    chi_squared = math.fsum(r * r for r in residuals)
    return dict(
        n_observations=len(residuals),
        chi_squared=chi_squared,
        weighted_rmse=math.sqrt(chi_squared / len(residuals)),
    )


def _assess(prepared, ids, parameters, values, budget):
    results = []
    usable = []
    for condition_id in ids:
        entry = prepared[condition_id]
        try:
            out = predict(entry, parameters, values, budget.solve, with_endpoints=True)
            residuals = []
            scoring_rows = []
            for row, prediction, transformed, target in _observation_rows(entry, out):
                residual = _residual(
                    transformed, target, row.noise.mean_sigma, condition_id, row.id
                )
                valid = not prediction["steady_check"] or (
                    prediction["steady_check"]["status"] == "within_tolerance"
                )
                prediction.update(
                    observation=row.model_dump(mode="json", exclude_none=True),
                    effective_source=(row.source or entry.specification.source).model_dump(
                        mode="json", exclude_none=True
                    ),
                    sigma_basis="natural_log"
                    if row.noise.model == "log_gaussian"
                    else row.conversion.unit
                    if row.conversion
                    else row.observable.unit,
                    weighted_residual=residual,
                    residual_in_reported_unit=prediction["predicted"] - row.value,
                    residual_in_error_space=transformed - target,
                    effective_sigma=row.noise.mean_sigma,
                    valid_for_scoring=valid,
                )
                if valid:
                    residuals.append(residual)
                    scoring_rows.append(prediction)
            if entry.error_factor is not None and residuals:
                mask = [row["valid_for_scoring"] for row in out["observations"]]
                residuals = entry.whiten(residuals, None if all(mask) else mask).tolist()
            for row, residual in zip(scoring_rows, residuals, strict=True):
                row["whitened_residual"] = residual
            out.update(status="steady_unresolved" if _steady_failures([out]) else "evaluated")
            out["metrics"] = _metrics(residuals)
            if entry.error_factor is not None:
                condition_number = float(np.linalg.cond(entry.error_factor) ** 2)
                out["error_correlation"] = dict(
                    status="near_singular" if condition_number >= 1e8 else "positive_definite",
                    condition_number=condition_number if math.isfinite(condition_number) else None,
                    whitened_order=[row["id"] for row in scoring_rows],
                )
        except PredictionError as exc:
            out = dict(
                condition_id=condition_id,
                group=entry.specification.group,
                partition=entry.specification.partition,
                status="prediction_failed",
                error=exc.diagnostic,
            )
            residuals = []
        results.append(out)
        usable.extend(residuals)
    failed = sum(row["status"] != "evaluated" for row in results)
    return dict(
        status="complete" if results and not failed else "partial" if results else "not_requested",
        conditions=results,
        metrics=_metrics(usable),
        failed_or_unresolved_conditions=failed,
    )


class _Objective:
    def __init__(self, prepared, counts, parameters, budget, targets=None):
        self.prepared = prepared
        self.counts = counts
        self.parameters = parameters
        self.budget = budget
        self.targets = targets or {}
        self.last = None
        self.residuals = None
        self.predictions = None

    def __call__(self, values):
        self.budget.check()
        if self.last is not None and np.array_equal(values, self.last):
            return self.residuals
        predictions, residuals = [], []
        for condition_id, count in self.counts.items():
            entry = self.prepared[condition_id]
            result = predict(entry, self.parameters, values, self.budget.solve)
            standardized = []
            for row, _, transformed, target in _observation_rows(entry, result):
                target = self.targets.get((condition_id, row.id), target)
                residual = _residual(
                    transformed, target, row.noise.mean_sigma, condition_id, row.id
                )
                standardized.append(residual)
            residuals.extend(entry.whiten(standardized) * math.sqrt(count))
            predictions.append(result)
        self.last = values.copy()
        self.residuals = np.asarray(residuals)
        self.predictions = predictions
        return self.residuals


def _jacobian(objective, values, lower, upper, difference_step):
    base = objective(values)
    columns = []
    for i, value in enumerate(values):
        distance_below, distance_above = value - lower[i], upper[i] - value
        step = min(difference_step, (upper[i] - lower[i]) / 4)
        offsets = (
            (-step, step)
            if min(distance_below, distance_above) >= step
            else ((0, step) if distance_above >= step else (-step, 0))
        )
        samples = []
        points = []
        for offset in offsets:
            trial = values.copy()
            trial[i] = np.clip(value + offset, lower[i], upper[i])
            points.append(trial[i])
            samples.append(objective(trial) if trial[i] != value else base)
        if points[0] == points[1]:
            raise ValueError("difference_step_below_parameter_float_resolution")
        columns.append((samples[1] - samples[0]) / (points[1] - points[0]))
    jac = np.column_stack(columns)
    if not np.isfinite(jac).all() or np.max(np.abs(jac)) > 1e140:
        raise ValueError("nonfinite_or_out_of_range_sensitivity")
    return jac


def _bounds(parameters):
    lower, upper = (
        np.asarray([getattr(p, name) for p in parameters]) for name in ("lower_ev", "upper_ev")
    )
    if not np.isfinite(upper - lower).all():
        raise ValueError("parameter_width_out_of_range")
    return lower, upper


def _starts(settings, parameters, *, sequence=0):
    lower, upper = _bounds(parameters)
    rng = np.random.default_rng(np.random.SeedSequence([settings.seed, 0, sequence]))
    first = [p.initial_ev for p in parameters]
    return [first, *rng.uniform(lower, upper, (settings.starts - 1, len(parameters))).tolist()]


def _fit_start(
    prepared, counts, settings, parameters, initial, budget, *, targets=None, fixed=None
):
    lower, upper = _bounds(parameters)
    objective = _Objective(prepared, counts, parameters, budget, targets)
    initial = np.asarray(initial).copy()
    free = np.ones(len(initial), dtype=bool)
    if fixed is not None:
        fixed_values = fixed if isinstance(fixed, dict) else dict([fixed])
        for index, value in fixed_values.items():
            free[index] = False
            initial[index] = value

    def expand(free_values):
        values = initial.copy()
        values[free] = free_values
        return values

    def residuals_at(free_values):
        return objective(expand(free_values))

    low, high = lower[free], upper[free]
    try:
        rank = 0
        if free.any():
            result = least_squares(
                residuals_at,
                initial[free],
                jac=lambda x: _jacobian(residuals_at, x, low, high, settings.difference_step_ev),
                bounds=(low, high),
                x_scale=high - low,
                method="trf",
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-8,
                max_nfev=settings.max_nfev_per_start,
            )
            values = expand(result.x)
            success = result.success
            singular = np.linalg.svd(result.jac * (high - low), compute_uv=False)
            rank = int(np.sum(singular > singular[0] * settings.rank_rtol))
            active = np.zeros(len(initial), dtype=int)
            active[free] = result.active_mask
            optimizer = dict(
                code=result.status,
                message=result.message,
                nfev=result.nfev,
                njev=result.njev,
                active_bounds=active.tolist(),
            )
        else:
            values = initial
            success = True
            optimizer = dict(
                code=None,
                message="all_parameters_fixed",
                nfev=1,
                njev=0,
                active_bounds=[0] * len(initial),
            )
        residuals = objective(values)
        unresolved = _steady_failures(objective.predictions)
        status = (
            "steady_unresolved" if unresolved else ("converged" if success else "optimizer_stopped")
        )
        return dict(
            status=status,
            initial_ev=initial.tolist(),
            values_ev=values.tolist(),
            chi_squared=float(residuals @ residuals),
            optimizer=optimizer,
            steady_failures=unresolved,
            local_rank=rank,
        )
    except PredictionError as exc:
        return dict(status="prediction_failed", initial_ev=initial.tolist(), error=exc.diagnostic)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(
            status="numerical_failure", initial_ev=initial.tolist(), error=dict(message=str(exc))
        )


def _best(starts):
    def priority(row):
        return (
            row["status"] != "converged",
            row["status"] == "steady_unresolved",
            row["chi_squared"],
        )

    return min((row for row in starts if "values_ev" in row), key=priority, default=None)


def _sensitivity(prepared, counts, specification, best, budget):
    parameters, settings = specification.parameters, specification.settings
    names = [p.id for p in parameters]
    lower, upper = _bounds(parameters)
    widths = upper - lower
    objective = _Objective(prepared, counts, parameters, budget)
    values = np.asarray(best["values_ev"])
    step = settings.difference_step_ev
    try:
        coarse = _jacobian(objective, values, lower, upper, step)
        jac = _jacobian(objective, values, lower, upper, step / 2)
        scaled = jac * widths
        _, singular, directions = np.linalg.svd(scaled, full_matrices=scaled.shape[0] < len(names))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(status="unavailable", message=str(exc))
    threshold = float(singular.max() * settings.rank_rtol)
    rank = int(np.sum(singular > threshold))
    difference = np.linalg.norm(coarse * widths - scaled, axis=0)
    norm = np.linalg.norm(scaled, axis=0)
    relative = difference / np.maximum(norm, 1e-12)
    near_bounds = np.minimum(values - lower, upper - values) / widths <= 1e-6
    chi_squared_gradient = 2 * jac.T @ objective(values)
    stable = bool(np.all(difference <= 1e-6 + 0.05 * norm))
    return dict(
        status="rank_deficient"
        if rank < len(names)
        else ("weak_sensitivity" if singular[-1] < 1 else "full_local_rank"),
        observation_order=[
            [i, row.id] for i in counts for row in prepared[i].specification.observations
        ],
        parameter_order=names,
        weighted_jacobian_per_ev=jac.tolist(),
        box_width_scaled_singular_values=singular.tolist(),
        box_width_scaled_null_directions=directions[rank:].tolist(),
        identifiable_combinations=[
            dict(
                normalized_direction=dict(zip(names, direction.tolist(), strict=True)),
                coefficients_per_ev=dict(zip(names, (direction / widths).tolist(), strict=True)),
                value=float(direction @ ((values - lower) / widths)),
            )
            for direction in directions[:rank]
        ],
        rank=rank,
        parameter_count=len(names),
        rank_rtol=settings.rank_rtol,
        singular_value_cutoff=threshold,
        difference_steps_ev=[step, step / 2],
        difference_relative_column_change=dict(zip(names, relative.tolist(), strict=True)),
        step_stable=stable,
        chi_squared_gradient_per_ev=dict(zip(names, chi_squared_gradient.tolist(), strict=True)),
        parameters_near_bounds=[n for n, flag in zip(names, near_bounds, strict=True) if flag],
        global_uniqueness_assessed=False,
    )


def _holdout_condition_intervals(entry, parameters, settings, values, matrix, budget):
    level = settings.interval_level
    lower, upper = _bounds(parameters)
    widths = upper - lower

    def predictions(at):
        result = predict(entry, parameters, at, budget.solve)
        if _steady_failures([result]):
            raise ValueError("perturbation_left_sampled_steady_window")
        return np.asarray(
            [
                _transform(prediction["predicted"], row.noise)
                for row, prediction in zip(
                    entry.specification.observations, result["observations"], strict=True
                )
            ]
        )

    try:
        center = predictions(values)
        step = settings.difference_step_ev
        coarse = _jacobian(predictions, values, lower, upper, step)
        jac = _jacobian(predictions, values, lower, upper, step / 2)
    except (ValueError, ArithmeticError) as exc:
        return dict(status="perturbation_unavailable", reason=str(exc))
    intervals = {}
    for row, mean, grad, coarse_grad in zip(
        entry.specification.observations, center, jac, coarse, strict=True
    ):
        if np.linalg.norm((grad - coarse_grad) * widths) > (
            1e-6 * row.noise.mean_sigma + 0.05 * np.linalg.norm(grad * widths)
        ):
            intervals[row.id] = dict(status="unstable_sensitivity")
            continue
        try:
            result = observation_interval(
                mean,
                grad,
                matrix,
                row.noise.mean_sigma,
                level,
                row.noise.model == "log_gaussian",
            )
        except (ValueError, ArithmeticError):
            intervals[row.id] = dict(status="numerically_unresolved")
            continue
        intervals[row.id] = dict(
            status="estimated",
            unit=row.conversion.unit if row.conversion else row.observable.unit,
            gradient_in_error_space_per_ev=grad.tolist(),
            **result,
        )
    result_status = (
        "estimated" if all(i["status"] == "estimated" for i in intervals.values()) else "partial"
    )
    return dict(status=result_status, observations=intervals)


def _design_candidate(candidate, config, specification, training, baseline, cutoff, values, budget):
    try:
        entry, coordinates = prepare_candidate(candidate, config, specification, training)
        parameters = specification.parameters
        lower, upper = _bounds(parameters)
        keys = set()

        def solve(key, integrate):
            if key not in keys and len(keys) >= config.max_forward_solves_per_candidate:
                raise ValueError("candidate_forward_solve_limit_reached")
            keys.add(key)
            return budget.solve(key, integrate)

        def response(offsets):
            return candidate_prediction(entry, parameters, offsets, solve)

        step = specification.settings.difference_step_ev
        coarse = _jacobian(response, values, lower, upper, step) * (upper - lower)
        fine = _jacobian(response, values, lower, upper, step / 2) * (upper - lower)
        if np.any(
            np.linalg.norm(coarse - fine, axis=0) > 1e-6 + 0.05 * np.linalg.norm(fine, axis=0)
        ):
            return dict(status="unstable_candidate_sensitivity", coordinates=coordinates)
        return dict(
            status="evaluated",
            cost=candidate.cost,
            sensitivity=fine.tolist(),
            standardized_sensitivity=(
                (entry.error_factor @ fine).tolist()
                if entry.error_factor is not None
                else fine.tolist()
            ),
            correlation=entry.specification.observation_correlation or np.eye(len(fine)).tolist(),
            coordinates=coordinates,
            forward_cases=len(keys),
            reference_state=entry.network["steps"][0]["reference_state"],
            potential_scale=(
                entry.che_evidence["convention"]["potential_scale"]
                if entry.che_evidence
                else entry.potential_evidence["potential_scale"]
                if entry.potential_evidence
                else None
            ),
            **information_gain(baseline, fine, cutoff),
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(status="candidate_unresolved", reason=str(exc))


def _experiment_design(specification, prepared, best, diagnostics, nearby, profiles, units, budget):
    config = specification.settings.experiment_design
    if config is None:
        return dict(status="not_requested")
    training = {
        key: item.specification
        for key, item in prepared.items()
        if item.specification.partition == "training"
    }
    if len({candidate.id for candidate in config.candidates}) != len(config.candidates):
        raise ValueError("duplicate_design_candidate_id")
    if any(candidate.training_template not in training for candidate in config.candidates):
        raise ValueError("design_requires_training_templates")
    if (
        best is None
        or best["status"] != "converged"
        or not diagnostics.get("step_stable")
        or diagnostics["parameters_near_bounds"]
        or (nearby and diagnostics["status"] != "rank_deficient")
        or any(p["status"] == "lower_objective_found" for p in profiles)
        or any(len(p.get("regions_ev", ())) > 1 for p in profiles)
    ):
        return dict(status="unresolved_local_design_anchor")
    values = np.asarray(best["values_ev"])
    lower, upper = _bounds(specification.parameters)
    baseline = np.linalg.qr(
        np.asarray(diagnostics["weighted_jacobian_per_ev"]) * (upper - lower), mode="r"
    )
    rows = [
        dict(
            id=candidate.id,
            training_template=candidate.training_template,
            **units.run(
                f"design/{index}",
                _design_candidate,
                candidate,
                config,
                specification,
                training,
                baseline,
                diagnostics["singular_value_cutoff"],
                values,
                budget,
            ),
        )
        for index, candidate in enumerate(config.candidates)
    ]

    def score(row):
        gain = row["log_determinant_gain"]
        return (
            -row["rank_gain"],
            -(row["training_nullspace_information"] if gain is None else gain),
            row["id"],
        )

    ranked = sorted((row for row in rows if row["status"] == "evaluated"), key=score)
    portfolio = (
        design_portfolio(config.portfolio, rows, baseline, diagnostics["singular_value_cutoff"])
        if config.portfolio
        else None
    )
    return dict(
        status="evaluated" if len(ranked) == len(rows) else "partial",
        scope="local_linear_information_at_selected_training_fit",
        ranking=[row["id"] for row in ranked],
        candidates=[
            {
                k: v
                for k, v in row.items()
                if k not in {"sensitivity", "standardized_sensitivity", "correlation"}
            }
            for row in rows
        ],
        portfolio=portfolio,
        baseline_rank=diagnostics["rank"],
        global_identifiability_assessed=False,
        holdout_used=False,
        temperature_assumption="template_standard_state_energies_held_fixed",
    )


def _holdout_intervals(
    prepared, validation, parameters, settings, values, covariance, budget, units
):
    """Differentiate blind predictions in their declared error space."""
    level = settings.interval_level
    if validation is None:
        return dict(status="holdout_unavailable", level=level)
    if covariance["status"] != "available":
        return dict(status=covariance["status"], level=level)
    matrix = np.asarray(covariance["covariance_ev2"])
    groups = {}
    for index, condition in enumerate(validation["conditions"]):
        condition_id = condition["condition_id"]
        if condition["status"] != "evaluated":
            groups[condition_id] = dict(status=condition["status"])
            continue
        groups[condition_id] = units.run(
            f"holdout_intervals/{index}",
            _holdout_condition_intervals,
            prepared[condition_id],
            parameters,
            settings,
            values,
            matrix,
            budget,
            dependency=_condition_dependency(prepared[condition_id], include_values=False),
        )
    return dict(
        status="estimated"
        if all(g["status"] == "estimated" for g in groups.values())
        else "partial",
        level=level,
        method="pointwise_delta_method_with_declared_marginal_noise",
        conditions=groups,
    )


def _holdout_interval_check(prepared, validation, holdout_intervals, local):
    intervals = holdout_intervals.get("conditions", {})
    if not intervals:
        return None
    total = eligible = covered = 0
    blocks = {}
    covariance = np.asarray(local["covariance_ev2"])
    level = holdout_intervals["level"]
    for condition in validation["conditions"]:
        condition_id = condition["condition_id"]
        entry = prepared[condition_id]
        condition_intervals = intervals.get(condition_id, {}).get("observations", {})
        n_rows = len(entry.specification.observations)
        total += n_rows
        residuals, gradients = [], []
        for row in condition.get("observations", ()):
            interval = condition_intervals.get(row["id"], {})
            if interval.get("status") != "estimated":
                continue
            lower, upper = interval["future_observation_interval"]
            eligible += 1
            covered += int(lower <= row["observation"]["value"] <= upper)
            residuals.append(row["weighted_residual"])
            gradients.append(
                np.asarray(interval["gradient_in_error_space_per_ev"]) / row["effective_sigma"]
            )
        if len(residuals) == n_rows:
            noise = entry.specification.observation_correlation
            blocks[condition_id] = joint_prediction_check(
                np.asarray(residuals),
                np.asarray(gradients),
                covariance,
                np.eye(n_rows) if noise is None else np.asarray(noise),
                level,
            )
        else:
            blocks[condition_id] = dict(status="incomplete_prediction_block")
    return dict(
        status="descriptive_only",
        nominal_level=level,
        observed_coverage=covered / eligible if eligible else None,
        covered=covered,
        eligible=eligible,
        observation_rows=total,
        joint_condition_checks=blocks,
    )


def _bootstrap_replicate(prepared, training_groups, specification, best, training, index, budget):
    cfg, parameters = specification.settings, specification.parameters
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 1, index]))
    targets = {}
    if cfg.bootstrap_method == "condition_groups":
        groups = list(training_groups)
        sampled = [groups[int(i)] for i in rng.integers(len(groups), size=len(groups))]
        group_counts = {group: sampled.count(group) for group in groups}
        counts = {
            condition_id: group_counts[group]
            for group, ids in training_groups.items()
            if group_counts[group]
            for condition_id in ids
        }
    else:
        sampled = None
        counts = {row["condition_id"]: 1 for row in training["conditions"]}
        for result in training["conditions"]:
            entry = prepared[result["condition_id"]]
            noise = rng.standard_normal(len(entry.specification.observations))
            if entry.error_factor is not None:
                noise = entry.error_factor @ noise
            for (row, _, predicted, _), deviation in zip(
                _observation_rows(entry, result), noise, strict=True
            ):
                targets[(result["condition_id"], row.id)] = (
                    predicted + deviation * row.noise.mean_sigma
                )
    starts = [best["values_ev"]]
    if cfg.bootstrap_starts > 1:
        lower, upper = _bounds(parameters)
        starts.extend(
            rng.uniform(lower, upper, (cfg.bootstrap_starts - 1, len(parameters))).tolist()
        )
    attempts = [
        _fit_start(prepared, counts, cfg, parameters, initial, budget, targets=targets)
        for initial in starts
    ]
    selected = _best(attempts)
    estimate = dict(selected or attempts[0])
    if estimate["status"] == "converged":
        if estimate["local_rank"] < len(parameters):
            estimate["status"] = "rank_deficient"
        elif _near_optima(attempts, selected, parameters):
            estimate["status"] = "ambiguous_basin"
    return dict(
        index=index,
        sampled_groups=sampled,
        estimate=estimate,
        attempted_start_statuses=[row["status"] for row in attempts],
    )


def _intervals(settings, replicates, diagnostics, parameters, local):
    samples = [
        r["estimate"]["values_ev"] for r in replicates if r["estimate"]["status"] == "converged"
    ]
    count, requested = len(samples), settings.bootstrap_replicates
    tail = (1 - settings.interval_level) / 2
    status, intervals = "not_requested", None
    if requested:
        status = "insufficient_replicates"
        if diagnostics is None or diagnostics.get("rank") != len(parameters):
            status = "unavailable_without_full_local_rank"
        elif len(replicates) < requested:
            status = "incomplete"
        elif count >= 10 and len({tuple(sample) for sample in samples}) < 2:
            status = "degenerate_bootstrap_samples"
        elif count >= max(10, math.ceil(0.8 * requested)):
            edges = np.quantile(samples, [tail, 1 - tail], axis=0).T.tolist()
            intervals = dict(zip((p.id for p in parameters), edges, strict=True))
            status = "estimated"
    confidence_limits = []
    if requested:
        if status != "estimated":
            confidence_limits.append(status)
        if local["status"] != "available":
            confidence_limits.append(local["status"])
        if count * tail < 5:
            confidence_limits.append("sparse_bootstrap_tails")
    return dict(
        status=status,
        method=settings.bootstrap_method,
        level=settings.interval_level,
        requested=requested,
        completed=len(replicates),
        usable=count,
        expected_samples_per_tail=count * tail,
        distinct_converged_parameter_vectors=len({tuple(sample) for sample in samples}),
        failure_counts=dict(
            Counter(
                r["estimate"]["status"]
                for r in replicates
                if r["estimate"]["status"] != "converged"
            )
        ),
        failure_fraction=(len(replicates) - count) / len(replicates) if replicates else None,
        confidence_status=(
            "not_requested" if not requested else "unknown" if confidence_limits else "conditional"
        ),
        confidence_limitations=confidence_limits,
        converged_boundary_count=sum(
            any(r["estimate"]["optimizer"]["active_bounds"])
            for r in replicates
            if r["estimate"]["status"] == "converged"
        ),
        confidence_interpretation=(
            "empirical_only_sparse_tails" if count * tail < 5 else "empirical_bootstrap_percentiles"
        )
        if status == "estimated"
        else None,
        interval_ev=intervals,
        replicates=replicates,
        scope="conditional_on_model_noise_or_group_sampling_and_selected_basin",
    )


def _bootstrap_available(best, diagnostics, parameters):
    return (
        best is not None
        and best["status"] == "converged"
        and diagnostics is not None
        and diagnostics.get("rank") == len(parameters)
    )


def _fit_fold(prepared, training_groups, group, specification, sequence, budget, units):
    parameters, settings = specification.parameters, specification.settings
    counts = {i: 1 for other, ids in training_groups.items() if other != group for i in ids}
    starts = [
        units.run(
            f"fold/{sequence}/start/{i}",
            _fit_start,
            prepared,
            counts,
            settings,
            parameters,
            initial,
            budget,
        )
        for i, initial in enumerate(_starts(settings, parameters, sequence=sequence))
    ]
    selected = _best(starts)
    validation = None
    if selected is not None and selected["status"] == "converged":
        validation = units.run(
            f"fold/{sequence}/score",
            _assess,
            prepared,
            training_groups[group],
            parameters,
            np.asarray(selected["values_ev"]),
            budget,
        )
    return dict(
        withheld_group=group,
        fitting_groups=[other for other in training_groups if other != group],
        status=validation["status"] if validation is not None else "no_converged_fit",
        starts=starts,
        selected=selected,
        selected_local_rank=selected["local_rank"] if selected else None,
        validation=validation,
    )


def _fold_influence(fold, baseline, best, widths):
    selected = fold["selected"]
    if selected is None or selected["status"] != "converged":
        return dict(status="refit_unresolved")
    validation = fold["validation"]
    baseline_metrics = [
        row["metrics"]
        for row in baseline["conditions"]
        if row["group"] == fold["withheld_group"] and row.get("metrics")
    ]
    training_score = sum(row["chi_squared"] for row in baseline_metrics)
    count = sum(row["n_observations"] for row in baseline_metrics)
    score = validation["metrics"]
    if not score or count != score["n_observations"] or validation["status"] != "complete":
        return dict(status="matched_observations_unavailable")
    delta = (np.asarray(selected["values_ev"]) - best["values_ev"]) / widths
    return dict(
        status="evaluated" if selected["local_rank"] == len(widths) else "refit_rank_deficient",
        parameter_shift_box_fraction=delta.tolist(),
        shift_norm=float(np.linalg.norm(delta)),
        full_fit_in_sample_chi_squared=training_score,
        withheld_prediction_chi_squared=score["chi_squared"],
        chi_squared_change=score["chi_squared"] - training_score,
    )


def _systematic_bias(folds, validation):
    sources = [("leave_group_out", fold["validation"]) for fold in folds]
    sources.append(("independent_holdout", validation))
    grouped = {}
    for partition, assessment in sources:
        for condition in (assessment or {}).get("conditions", ()):
            for row in condition.get("observations", ()):
                if not row["valid_for_scoring"]:
                    continue
                observation = row["observation"]
                key = (
                    partition,
                    digest(observation["observable"]),
                    observation["time"]["mode"],
                    row["sigma_basis"],
                    observation["noise"]["model"],
                )
                _, groups = grouped.setdefault(key, (observation["observable"], {}))
                groups.setdefault(condition["group"], []).append(row["weighted_residual"])
    reports = []
    for (partition, _, mode, unit, error_model), (observable, groups) in grouped.items():
        means = {group: math.fsum(rows) / len(rows) for group, rows in groups.items()}
        warning = len(means) >= 3 and (
            all(value >= 1 for value in means.values())
            or all(value <= -1 for value in means.values())
        )
        reports.append(
            dict(
                source=partition,
                observable=observable,
                time_mode=mode,
                sigma_basis=unit,
                error_model=error_model,
                n_groups=len(means),
                mean_standardized_residual_by_group=means,
                status="consistent_signed_bias"
                if warning
                else "no_screening_flag"
                if len(means) >= 3
                else "insufficient_groups",
            )
        )
    return dict(
        scope="descriptive_screen_requires_three_group_means_beyond_one_sigma", observations=reports
    )


def _valid_checkpoint_solve(row: object) -> bool:
    """Check the physical fields reused by the likelihood and steady-state tests."""
    def finite(value: object) -> TypeGuard[float]:
        # Compare before converting an unbounded JSON integer to a solver float.
        return (type(value) is float or type(value) is int) and (
            -sys.float_info.max <= value <= sys.float_info.max
        )

    def nonnegative(value: object) -> TypeGuard[float]:
        return finite(value) and value >= 0

    def vector(values: object, names: Set[str], *, positive: bool = False) -> bool:
        return (
            isinstance(values, dict) and values.keys() == names
            and all(finite(v) and (not positive or v >= 0) for v in values.values())
        )

    if (
        not isinstance(row, dict) or not isinstance(row.get("history"), list)
        or not isinstance(row.get("coverage"), dict) or not row["coverage"]
        or not isinstance(row.get("yield_per_site"), dict) or not row["yield_per_site"]
    ):
        return False
    surface = row["coverage"].keys()
    gases = row["yield_per_site"].keys()
    tolerance = row.get("residual_tolerance_s_inv")
    if (
        not nonnegative(tolerance) or tolerance == 0
        or not vector(row["coverage"], surface, positive=True)
        or not vector(row["yield_per_site"], gases)
        or not vector(row.get("reservoir_production_per_site_s"), gases)
        or not vector(row.get("flux_resolution_per_site_s"), gases, positive=True)
        or any(v < tolerance for v in row["flux_resolution_per_site_s"].values())
    ):
        return False
    last = -1
    for sample in row["history"]:
        if not isinstance(sample, dict):
            return False
        residual = sample.get("residual_s_inv")
        floor = sample.get("residual_resolution_s_inv")
        if (
            not nonnegative(sample.get("time_s")) or sample["time_s"] <= last
            or not vector(sample.get("coverage"), surface, positive=True)
            or not vector(sample.get("production_per_site_s"), gases)
            or not vector(sample.get("yield_per_site"), gases)
            or not nonnegative(residual) or not nonnegative(floor)
            or sample.get("residual_within_tolerance") is not (max(residual, floor) <= tolerance)
        ):
            return False
        last = sample["time_s"]
    return True


class _FitUnits:
    def __init__(
        self,
        problem_hash,
        training_hash,
        partitions,
        budget,
        checkpoint,
        callback,
        *,
        cache_only=False,
        reuse_training=False,
    ):
        self.header = dict(
            version=CHECKPOINT_VERSION,
            problem_sha256=problem_hash,
            training_sha256=training_hash,
            partitions=partitions,
            runtime=RUNTIME,
        )
        self.budget = budget
        self.callback = callback
        self.position = 0
        self.records = []
        self.active = None
        self.reusable = {}
        self.holdout_history = {
            name for name, partition in partitions.items() if partition == "holdout"
        }
        self.reused_units = 0
        if checkpoint is not None:
            try:
                payload = {
                    name: checkpoint[name]
                    for name in (
                        *self.header,
                        "records",
                        "active",
                        "forward_cache",
                        "pending_reuse",
                        "holdout_history",
                    )
                }
                revision = cache_only or reuse_training
                if (
                    any(
                        payload[name] != value
                        for name, value in self.header.items()
                        if not (
                            revision and name in {"problem_sha256", "training_sha256", "partitions"}
                        )
                    )
                    or checkpoint["sha256"] != digest(payload, stream=True)
                    or not isinstance(payload["records"], list)
                    or not isinstance(payload["forward_cache"], list)
                    or not isinstance(payload["pending_reuse"], list)
                    or not isinstance(payload["holdout_history"], list)
                    or not all(isinstance(name, str) for name in payload["holdout_history"])
                ):
                    raise ValueError("checkpoint_mismatch_or_corruption")
                if reuse_training and any(
                    partitions.get(name) == "training" for name in payload["holdout_history"]
                ):
                    raise ValueError("previous_holdout_cannot_be_promoted_in_checkpoint_revision")
                memo = payload["forward_cache"]
                if len(memo) > 64 or any(
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or not isinstance(pair[0], str)
                    or len(pair[0]) != 64
                    or not _valid_checkpoint_solve(pair[1])
                    for pair in memo
                ) or len({pair[0] for pair in memo}) != len(memo):
                    raise ValueError("invalid_checkpoint_forward_cache")
                record_ids = set()
                all_records = [*payload["records"], *payload["pending_reuse"]]
                for record in all_records:
                    if (
                        not isinstance(record["id"], str)
                        or record["id"] in record_ids
                        or type(record["forward_solves"]) is not int
                        or record["forward_solves"] < 0
                        or not isinstance(record["result"], dict)
                        or (
                            record["dependency"] is not None
                            and not isinstance(record["dependency"], str)
                        )
                    ):
                        raise ValueError("invalid_checkpoint_record")
                    record_ids.add(record["id"])
                active = payload["active"]
                if active is not None and (
                    not isinstance(active["id"], str)
                    or active["id"] in record_ids
                    or not isinstance(active["solves"], dict)
                    or not isinstance(active["failed_solves"], dict)
                    or active["failed_solves"].keys() & active["solves"].keys()
                    or any(
                        len(key) != 64 or not isinstance(reason, str)
                        for key, reason in active["failed_solves"].items()
                    )
                    or type(active["forward_solves"]) is not int
                    or active["forward_solves"] < 0
                    or any(
                        len(key) != 64 or not _valid_checkpoint_solve(value)
                        for key, value in active["solves"].items()
                    )
                ):
                    raise ValueError("invalid_checkpoint_active_unit")
            except (KeyError, TypeError) as exc:
                raise ValueError("invalid_checkpoint") from exc
            if self.budget.cache_limit:
                for key, result in deepcopy(memo[-self.budget.cache_limit :]):
                    self.budget.memoize(key, result)
            if not cache_only:
                self.holdout_history.update(payload["holdout_history"])
            if (
                reuse_training
                and payload["problem_sha256"] != problem_hash
                and payload["training_sha256"] == training_hash
            ):
                self.reusable = {
                    row["id"]: deepcopy(row)
                    for row in all_records
                    if row["id"].startswith(
                        (
                            "fit/",
                            "profile/",
                            "fold/",
                            "bootstrap/",
                            "design/",
                            "joint_profile/",
                            "temperature_constant/",
                            "temperature_constant_holdout/",
                            "holdout/",
                            "holdout_intervals/",
                            "sample_replay/",
                            "sample_lattice/",
                        )
                    )
                    or row["id"] in {"training", "sensitivity"}
                }
            elif not cache_only and (
                not reuse_training or payload["problem_sha256"] == problem_hash
            ):
                self.records = deepcopy(payload["records"])
                self.active = deepcopy(payload["active"])
                self.reusable = {row["id"]: deepcopy(row) for row in payload["pending_reuse"]}

    def checkpoint(self, *, complete=False):
        payload = deepcopy(
            dict(
                self.header,
                records=self.records,
                active=self.active,
                pending_reuse=[] if complete else list(self.reusable.values()),
                holdout_history=sorted(self.holdout_history),
                forward_cache=[[key, result] for key, result in self.budget.memo.items()],
            )
        )
        return dict(payload, sha256=digest(payload, stream=True))

    def run(self, unit_id, operation, *args, dependency=None, **kwargs):
        self.budget.check()
        reusable = self.reusable.pop(unit_id, None)
        if self.position < len(self.records):
            record = self.records[self.position]
            if record["id"] != unit_id:
                raise ValueError("checkpoint_work_unit_mismatch")
        elif reusable is not None and reusable["dependency"] == dependency:
            record = reusable
            self.records.append(record)
            self.reused_units += 1
        else:
            if self.active is None:
                self.active = dict(id=unit_id, forward_solves=0, solves={}, failed_solves={})
            if self.active["id"] != unit_id:
                raise ValueError("checkpoint_active_unit_mismatch")
            self.budget.cache = self.active["solves"]
            self.budget.failed = self.active["failed_solves"]
            start = self.budget.used
            try:
                result = operation(*args, **kwargs)
            finally:
                self.active["forward_solves"] += self.budget.used - start
            record = dict(
                id=unit_id,
                forward_solves=self.active["forward_solves"],
                result=result,
                dependency=dependency,
            )
            self.records.append(record)
            self.active = None
            self.budget.cache = {}
            self.budget.failed = {}
            if self.callback is not None:
                self.callback(self.checkpoint())
        self.position += 1
        return record["result"]


def bind_inference_document(document):
    if isinstance(document, InferenceInput):
        document = document.model_dump(mode="json")
    specification = InferenceInput.model_validate(document)
    return specification, digest(specification.model_dump(mode="json", exclude={"output"}))


def _training_identity(specification):
    return digest(
        dict(
            parameters=[p.model_dump(mode="json") for p in specification.parameters],
            settings=specification.settings.model_dump(mode="json", exclude={"sample_replay"}),
            training=[
                c.model_dump(mode="json")
                for c in specification.conditions
                if c.partition == "training"
            ],
        ),
        stream=True,
    )


def _condition_dependency(entry, *, include_values=True):
    condition = entry.specification.model_dump(mode="json")
    if not include_values:
        for observation in condition["observations"]:
            observation.pop("value")
    return digest(condition)


def _assess_holdout(prepared, ids, parameters, values, budget, units, *, prefix="holdout"):
    blocks = [
        units.run(
            f"{prefix}/{condition_id}",
            _assess,
            prepared,
            [condition_id],
            parameters,
            values,
            budget,
            dependency=_condition_dependency(prepared[condition_id]),
        )
        for condition_id in ids
    ]
    rows = [condition for block in blocks for condition in block["conditions"]]
    residuals = [
        observation["whitened_residual"]
        for row in rows
        for observation in row.get("observations", ())
        if observation["valid_for_scoring"]
    ]
    failed = sum(block["failed_or_unresolved_conditions"] for block in blocks)
    return dict(
        status="partial" if failed else "complete",
        conditions=rows,
        condition_metrics={row["condition_id"]: row.get("metrics") for row in rows},
        metrics=_metrics(residuals),
        failed_or_unresolved_conditions=failed,
    )


def _error(exc):
    if isinstance(exc, ValidationError):
        return dict(
            code="invalid_document",
            issues=exc.errors(include_url=False, include_context=False, include_input=False),
        )
    if isinstance(exc, PredictionError):
        return dict(code="invalid_condition", **exc.diagnostic)
    return dict(code="invalid_request", message=str(exc))


def _bindings(prepared):
    return [
        dict(
            id=item.specification.id,
            group=item.specification.group,
            partition=item.specification.partition,
            source=item.specification.source.model_dump(mode="json", exclude_none=True),
            network_sha256=digest(item.network),
            standard_state=item.network["steps"][0]["reference_state"],
            method_profile=item.network["steps"][0]["method_profile"],
            temperature_k=item.network["steps"][0]["temperature_k"],
            initial_per_reference_site=item.network["initial"],
            site_pools_per_reference_site=item.network["pools"],
            species_evidence={
                name: row["evidence"] for name, row in item.network["species"].items()
            },
            reservoirs={
                name: {
                    k: row[k]
                    for k in ("activity", "pressure_bar", "standard_pressure_bar", "ideal_solution")
                    if k in row
                }
                for name, row in item.network["species"].items()
                if not row["sites"]
            },
            che=item.che_evidence,
            potential_response=item.potential_evidence,
            observation_correlation=item.specification.observation_correlation,
        )
        for item in prepared.values()
    ]


def _base(problem_hash, mode):
    return dict(
        version=RESULT_VERSION,
        input_version=INPUT_VERSION,
        mode=mode,
        problem_sha256=problem_hash,
        runtime=RUNTIME.copy(),
        scientific_qualification="not_assessed",
        data_origin_verified=False,
    )


def evaluate_kinetics(
    document,
    parameter_values_ev: Mapping[str, float],
    *,
    condition_ids: list[str] | None = None,
    max_forward_solves: int = 20000,
):
    """Evaluate supplied offsets on fixed observations without refitting or reweighting."""
    problem_hash = None
    try:
        specification, problem_hash = bind_inference_document(document)
        prepared = prepare(specification)
        names = [p.id for p in specification.parameters]
        if set(parameter_values_ev) != set(names):
            raise ValueError("parameter_values_require_exact_parameter_ids")
        if any(type(parameter_values_ev[name]) not in (int, float) for name in names):
            raise ValueError("numeric_parameter_values_required")
        values = np.asarray([parameter_values_ev[name] for name in names], dtype=float)
        lower, upper = _bounds(specification.parameters)
        if not np.isfinite(values).all() or np.any(values < lower) or np.any(values > upper):
            raise ValueError("parameter_values_outside_bounds")
        ids = list(prepared) if condition_ids is None else condition_ids
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= prepared.keys():
            raise ValueError("condition_ids_require_distinct_known_conditions")
        budget = _Budget(max_forward_solves, None)
        assessment = _assess(prepared, ids, specification.parameters, values, budget)
        return dict(
            _base(problem_hash, "evaluation"),
            status=assessment["status"],
            parameter_values_ev=dict(zip(names, values.tolist(), strict=True)),
            input_conditions=_bindings({i: prepared[i] for i in ids}),
            evaluation=assessment,
            forward_solves=budget.used,
            reused_forward_solves=budget.reused,
        )
    except _Paused as exc:
        return dict(
            _base(problem_hash, "evaluation"),
            status="paused",
            reason=str(exc),
            forward_solves=budget.used,
        )
    except (ValueError, TypeError, ArithmeticError) as exc:
        return dict(_base(problem_hash, "evaluation"), status="invalid_input", error=_error(exc))


def _near_optima(starts, best, parameters):
    lower, upper = _bounds(parameters)
    if best is None or best["status"] != "converged":
        return []
    return [
        index
        for index, trial in enumerate(starts)
        if trial["status"] == "converged"
        and trial["chi_squared"] <= best["chi_squared"] + 1
        and np.max(np.abs(np.asarray(trial["values_ev"]) - best["values_ev"]) / (upper - lower))
        > 0.01
    ]


def _profiles(prepared, counts, specification, specs, best, diagnostics, nearby, units, budget):
    if best is None or best["status"] != "converged":
        return [
            dict(parameter=profile.parameter, status="no_converged_fit") for _, profile in specs
        ]
    parameters, settings = specification.parameters, specification.settings
    profiles = []
    for index, profile in specs:
        optimum = best["values_ev"][index]
        points = {optimum: dict(value_ev=optimum, estimate=best, attempts=[])}
        retries = _starts(settings, parameters, sequence=index + 1)

        def sample(value, warm, index=index, points=points, retries=retries):
            starts = [warm, *retries[1:]]
            fitted = []
            for start, initial in enumerate(starts):
                fitted.append(
                    units.run(
                        f"profile/{index}/{value.hex()}/{start}",
                        _fit_start,
                        prepared,
                        counts,
                        settings,
                        parameters,
                        initial,
                        budget,
                        fixed=(index, value),
                    )
                )
            selected = _best(fitted)
            if selected is None or selected["status"] != "converged":
                recovered = units.run(
                    f"profile/{index}/{value.hex()}/retry",
                    _fit_start,
                    prepared,
                    counts,
                    settings,
                    parameters,
                    retries[0],
                    budget,
                    fixed=(index, value),
                )
                fitted.append(recovered)
                selected = _best(fitted)
            points[value] = dict(
                value_ev=value,
                estimate=selected,
                attempts=[
                    {"status": row["status"], "diagnostic": row.get("error")} for row in fitted
                ],
            )
            return selected

        for values in (
            sorted((x for x in profile.values_ev if x < optimum), reverse=True),
            sorted(x for x in profile.values_ev if x > optimum),
        ):
            warm = best["values_ev"]
            for value in values:
                selected = sample(value, warm)
                if selected is not None and selected["status"] == "converged":
                    warm = selected["values_ev"]

        threshold = best["chi_squared"] + float(chi2.ppf(profile.level, 1))
        for _ in range(profile.refinement_steps):
            brackets = []
            for left, right in zip(sorted(points), sorted(points)[1:], strict=False):
                a, b = points[left]["estimate"], points[right]["estimate"]
                if not a or not b or a["status"] != "converged" or b["status"] != "converged":
                    continue
                if (a["chi_squared"] <= threshold) != (b["chi_squared"] <= threshold):
                    midpoint = left + (right - left) / 2
                    if left < midpoint < right:
                        brackets.append((midpoint, min((a, b), key=lambda x: x["chi_squared"])))
            if not brackets:
                break
            for value, warm in brackets:
                sample(value, warm["values_ev"])
        profiles.append(
            summarize_profile(
                profile,
                parameters[index],
                [points[x] for x in sorted(points)],
                best,
                diagnostics,
                nearby,
            )
        )
    return profiles


def _joint_profiles(prepared, counts, specification, best, units, budget):
    parameters, settings = specification.parameters, specification.settings
    indices = {parameter.id: i for i, parameter in enumerate(parameters)}
    output = []
    for index, profile in enumerate(settings.joint_profiles):
        names = profile.parameters
        if len(set(names)) != len(names) or set(names) - indices.keys():
            raise ValueError("joint_profile_requires_distinct_known_parameters")
        columns = [indices[name] for name in names]
        if len({tuple(point) for point in profile.points_ev}) != len(profile.points_ev) or any(
            len(point) != len(columns)
            or any(
                not parameters[column].lower_ev <= value <= parameters[column].upper_ev
                for column, value in zip(columns, point, strict=True)
            )
            for point in profile.points_ev
        ):
            raise ValueError("joint_profile_requires_distinct_in_bounds_points")
        if best is None or best["status"] != "converged":
            output.append(dict(parameters=names, status="fit_unresolved"))
            continue
        points = []
        threshold = float(chi2.ppf(profile.level, len(names)))
        for point_index, point in enumerate(profile.points_ev):
            estimates = [
                units.run(
                    f"joint_profile/{index}/{point_index}/{start}",
                    _fit_start,
                    prepared,
                    counts,
                    settings,
                    parameters,
                    initial,
                    budget,
                    fixed=dict(zip(columns, point, strict=True)),
                )
                for start, initial in enumerate(
                    [best["values_ev"], *_starts(settings, parameters)[1:]]
                )
            ]
            selected = _best(estimates)
            delta = (
                selected["chi_squared"] - best["chi_squared"]
                if selected and selected["status"] == "converged"
                else None
            )
            points.append(
                dict(
                    values_ev=point,
                    delta_chi_squared=delta,
                    within_threshold=None if delta is None else delta <= threshold,
                    estimates=estimates,
                )
            )
        output.append(
            dict(
                parameters=names,
                status="lower_objective_found"
                if any(
                    row["delta_chi_squared"] is not None
                    and row["delta_chi_squared"] < -max(1e-7, abs(best["chi_squared"]) * 1e-8)
                    for row in points
                )
                else "sampled",
                level=profile.level,
                delta_chi_squared_threshold=threshold,
                points=points,
                confidence_interpretation="diagnostic_grid_only",
            )
        )
    return output


def _temperature_models(
    prepared, counts, specification, best, diagnostics, local, validation, units, budget
):
    settings, parameters = specification.settings, specification.parameters
    fixed = {
        i: 0.0
        for i, parameter in enumerate(parameters)
        if parameter.entropy_reference_temperature_k is not None
    }
    if not fixed:
        return (
            dict(status="not_requested")
            if not settings.compare_constant_barrier
            else dict(status="missing_entropy_terms")
        )
    factor = elementary_charge * Avogadro
    training_temperatures = sorted(
        {prepared[i].network["steps"][0]["temperature_k"] for i in counts}
    )
    if best is None or best["status"] != "converged":
        return dict(status="fit_unresolved", training_temperatures_k=training_temperatures)
    terms = {}
    for index in fixed:
        parameter = parameters[index]
        scale = -factor / parameter.entropy_reference_temperature_k
        terms[parameter.id] = dict(
            targets=parameter.targets,
            reference_temperature_k=parameter.entropy_reference_temperature_k,
            entropy_j_mol_k=best["values_ev"][index] * scale,
            standard_error_j_mol_k=abs(scale) * local["standard_error_ev"][parameter.id]
            if local["status"] == "available"
            else None,
        )
    report = dict(
        status="identified_locally"
        if local["status"] == "available"
        else "entropy_evidence_unresolved",
        training_temperatures_k=training_temperatures,
        entropy_terms=terms,
        uncertainty_status=local["status"],
        local_rank=diagnostics.get("rank"),
        expanded_holdout_metrics=(validation or {}).get("metrics"),
    )
    if not settings.compare_constant_barrier:
        return report
    if any(not parameters[index].lower_ev <= 0 <= parameters[index].upper_ev for index in fixed):
        return report | dict(comparison_status="zero_entropy_outside_bounds")
    estimates = [
        units.run(
            f"temperature_constant/{index}",
            _fit_start,
            prepared,
            counts,
            settings,
            parameters,
            initial,
            budget,
            fixed=fixed,
        )
        for index, initial in enumerate([best["values_ev"], *_starts(settings, parameters)[1:]])
    ]
    constant = _best(estimates)
    report["constant_barrier_starts"] = estimates
    if constant is None or constant["status"] != "converged":
        return report | dict(comparison_status="constant_barrier_fit_unresolved")
    ids = [
        identifier
        for identifier in prepared
        if prepared[identifier].specification.partition == "holdout"
    ]
    prediction = (
        _assess_holdout(
            prepared,
            ids,
            parameters,
            np.asarray(constant["values_ev"]),
            budget,
            units,
            prefix="temperature_constant_holdout",
        )
        if ids
        else None
    )
    return report | dict(
        comparison_status="evaluated",
        expanded_training_chi_squared=best["chi_squared"],
        constant_training_chi_squared=constant["chi_squared"],
        constant_holdout_metrics=(prediction or {}).get("metrics"),
        constant_holdout_status=(prediction or {}).get("status", "not_requested"),
    )


def _result_view(result, output, units):
    if output.detail == "summary":
        for key in ("training", "independent_validation"):
            if result[key] is not None:
                result[key] = {k: v for k, v in result[key].items() if k != "conditions"}
        for key in ("parameters", "settings", "input_conditions", "starts"):
            del result[key]
        sensitivity = result["sensitivity"]
        if sensitivity is not None:
            fields = ("status", "rank", "parameter_count", "parameters_near_bounds", "step_stable")
            result["sensitivity"] = {k: sensitivity[k] for k in fields if k in sensitivity}
        result["uncertainty"].pop("replicates")
        result["cross_validation"] = [
            dict(
                withheld_group=fold["withheld_group"],
                status=fold["status"],
                metrics=fold["validation"]["metrics"] if fold["validation"] else None,
                influence=fold.get("influence"),
            )
            for fold in result["cross_validation"]
        ]
        result["profiles"] = [
            {k: v for k, v in row.items() if k != "points"} for row in result["profiles"]
        ]
        result["joint_profiles"] = [
            {k: v for k, v in row.items() if k != "points"} for row in result["joint_profiles"]
        ]
        result["temperature_models"].pop("constant_barrier_starts", None)
        local = result["local_parameter_uncertainty"]
        result["local_parameter_uncertainty"] = {
            k: v for k, v in local.items() if k not in {"correlation", "covariance_ev2"}
        }
        result["holdout_intervals"] = {
            k: v for k, v in result["holdout_intervals"].items() if k != "conditions"
        }
        for replay in result["sample_replay"].get("conditions", {}).values():
            replay.pop("samples")
        result["systematic_bias"]["observations"] = [
            {k: v for k, v in row.items() if k != "mean_standardized_residual_by_group"}
            for row in result["systematic_bias"]["observations"]
            if row["status"] == "consistent_signed_bias"
        ]
        interval_check = result["holdout_interval_check"]
        if interval_check is not None:
            blocks = interval_check["joint_condition_checks"].values()
            result["holdout_interval_check"] = {
                k: v for k, v in interval_check.items() if k != "joint_condition_checks"
            } | {
                "joint_conditions_eligible": sum(b["status"] == "estimated" for b in blocks),
                "joint_conditions_covered": sum(
                    b.get("within_nominal_region", False) for b in blocks
                ),
            }
    result["detail"] = output.detail
    if output.include_checkpoint:
        result["checkpoint"] = units.checkpoint(complete=True)
    return result


def _sample_replay(prepared, specification, replicates, validation, local, units, budget):
    settings = specification.settings
    config = settings.sample_replay
    if config is None:
        return dict(status="not_requested")
    metrics = (validation or {}).get("metrics") or {}
    condition_metrics = (validation or {}).get("condition_metrics") or {}
    if (
        local["status"] != "available"
        or (validation or {}).get("status") != "complete"
        or metrics.get("weighted_rmse", math.inf) > config.max_holdout_weighted_rmse
        or not condition_metrics
        or any(
            (row or {}).get("weighted_rmse", math.inf) > config.max_holdout_weighted_rmse
            for row in condition_metrics.values()
        )
    ):
        return dict(status="independent_validation_or_local_fit_unresolved")
    usable = [r for r in replicates if r["estimate"]["status"] == "converged"]
    if len(usable) < 2:
        return dict(status="insufficient_converged_bootstrap_samples", eligible=len(usable))
    positions = np.linspace(0, len(usable) - 1, min(config.max_samples, len(usable)), dtype=int)
    selected = [usable[i] for i in positions]
    train = [entry for entry in prepared.values() if entry.specification.partition == "training"]
    conditions = {}
    mappings = {mapping.condition_id: mapping for mapping in config.lattice_mappings}
    for identifier in config.condition_ids:
        entry = prepared[identifier]
        applicability = extrapolation(entry, train)
        if config.require_training_marginal_support and (
            applicability["status"] != "within_marginal_training_ranges"
        ):
            conditions[identifier] = dict(
                status="withheld_outside_or_unassessed_training_support",
                extrapolation=applicability,
                sample_count=0,
                samples=[],
            )
            continue
        mapping = mappings.get(identifier)
        spatial_applicability = (
            extrapolation(
                entry, train, observation_end_s=mapping.document.end_time_s,
                finite_reservoirs=mapping.document.inventory,
            )
            if mapping is not None
            else None
        )
        withhold_spatial = (
            config.require_training_marginal_support
            and spatial_applicability is not None
            and spatial_applicability["status"] != "within_marginal_training_ranges"
        )
        mapping_identity = digest(mapping.model_dump(mode="json")) if mapping is not None else None
        condition_dependency = _condition_dependency(entry, include_values=False)
        rows = []
        evaluated = {}
        lattice_evaluated = {}
        for sample in selected:
            index = sample["index"]
            values = np.asarray(sample["estimate"]["values_ev"])
            key = tuple(values)
            if key not in evaluated:
                evaluated[key] = units.run(
                    f"sample_replay/{identifier}/{index}",
                    forward_sample,
                    entry,
                    specification.parameters,
                    values,
                    budget,
                    dependency=digest([condition_dependency, values.tolist()]),
                )
            forward = evaluated[key]
            row = dict(
                bootstrap_index=index,
                parameter_values_ev=dict(
                    zip((p.id for p in specification.parameters), values.tolist(), strict=True)
                ),
                forward=forward,
            )
            if withhold_spatial:
                row["lattice"] = dict(status="withheld_outside_or_unassessed_training_support")
            elif (
                mapping is not None
                and forward["status"] == "evaluated"
                and not forward["unresolved_steady_observations"]
            ):
                network_key = forward["network_sha256"]
                lattice_key = (network_key, index if mapping.independent_sample_streams else None)
                if lattice_key not in lattice_evaluated:
                    lattice_evaluated[lattice_key] = units.run(
                        f"sample_lattice/{identifier}/{index}",
                        lattice_sample,
                        mapping,
                        forward,
                        index,
                        dependency=digest([network_key, mapping_identity, index]),
                    )
                row["lattice"] = lattice_evaluated[lattice_key]
            elif mapping is not None:
                row["lattice"] = dict(status="forward_prediction_unresolved")
            rows.append(row)
        conditions[identifier] = dict(
            sample_count=len(rows),
            distinct_parameter_vectors=len(evaluated),
            extrapolation=applicability,
            **({"lattice_extrapolation": spatial_applicability} if mapping is not None else {}),
            samples=rows,
            **summarize_samples(rows, settings.interval_level),
        )
    return dict(
        status="sampled"
        if any(row["sample_count"] for row in conditions.values())
        else "training_marginal_support_unresolved",
        bootstrap_method=settings.bootstrap_method,
        eligible=len(usable),
        level=settings.interval_level,
        scope="empirical_model_predictions_from_selected_bootstrap_samples",
        qualification_scope="selected_fit_checked_against_independent_holdout",
        conditions=conditions,
    )


def fit_kinetics(
    document,
    *,
    max_forward_solves: int = 20000,
    checkpoint: Mapping | None = None,
    cancelled: Callable[[], bool] | None = None,
    on_checkpoint: Callable[[dict], None] | None = None,
):
    """Fit training groups, score holdout groups, then run requested CV and resampling.

    The budget is a hard per-call count of forward integrations, including finite
    differences. Cancellation is checked between forward solves. A callback can
    persist each completed unit before another starts.
    """
    problem_hash = None
    try:
        specification, problem_hash = bind_inference_document(document)
        prepared = prepare(specification)
        budget = _Budget(max_forward_solves, cancelled, specification.output.forward_cache_entries)
        units = _FitUnits(
            problem_hash,
            _training_identity(specification),
            {
                f"{kind}/{name}": c.partition
                for c in specification.conditions
                for kind, name in (("condition", c.id), ("group", c.group))
            },
            budget,
            checkpoint,
            on_checkpoint,
            cache_only=specification.output.reuse_forward_cache_only,
            reuse_training=specification.output.reuse_unchanged_fit_units,
        )
        parameters, settings = specification.parameters, specification.settings
        if settings.sample_replay:
            replay = settings.sample_replay
            ids = set(replay.condition_ids)
            if len(ids) != len(replay.condition_ids) or ids - prepared.keys():
                raise ValueError("sample_replay_requires_distinct_known_conditions")
            mapped = [mapping.condition_id for mapping in replay.lattice_mappings]
            if len(mapped) != len(set(mapped)) or set(mapped) - ids:
                raise ValueError("sample_lattice_condition_must_be_selected_for_replay")
        specs = profile_specs(parameters, settings.profiles)
        training_groups: dict[str, list[str]] = {}
        holdout_ids = []
        for item in specification.conditions:
            if item.partition == "training":
                training_groups.setdefault(item.group, []).append(item.id)
            else:
                holdout_ids.append(item.id)
        if not training_groups:
            raise ValueError("training_conditions_required")
        if settings.cross_validate and len(training_groups) < 2:
            raise ValueError("cross_validation_requires_two_training_groups")
        if (
            settings.bootstrap_replicates
            and settings.bootstrap_method == "condition_groups"
            and len(training_groups) < 2
        ):
            raise ValueError("condition_bootstrap_requires_two_training_groups")
        counts = {i: 1 for i in prepared if prepared[i].specification.partition == "training"}
        starts = [
            units.run(
                f"fit/{index}", _fit_start, prepared, counts, settings, parameters, initial, budget
            )
            for index, initial in enumerate(_starts(settings, parameters))
        ]
        best = _best(starts)
        training = validation = diagnostics = None
        folds, replicates = [], []
        nearby = _near_optima(starts, best, parameters)
        local = dict(status="fit_unresolved")
        holdout_intervals = dict(status="not_requested")
        profiles = []
        if best is not None:
            values = np.asarray(best["values_ev"])
            training = units.run("training", _assess, prepared, counts, parameters, values, budget)
            diagnostics = units.run(
                "sensitivity", _sensitivity, prepared, counts, specification, best, budget
            )
            profiles = _profiles(
                prepared, counts, specification, specs, best, diagnostics, nearby, units, budget
            )
            joint_profiles = _joint_profiles(prepared, counts, specification, best, units, budget)
            local = parameter_uncertainty(
                diagnostics,
                best,
                nearby,
                sum(len(prepared[i].specification.observations) for i in counts),
                len(parameters),
                [*profiles, *joint_profiles],
            )
            if best["status"] == "converged" and holdout_ids:
                validation = _assess_holdout(
                    prepared, holdout_ids, parameters, values, budget, units
                )
            if settings.holdout_intervals:
                holdout_intervals = _holdout_intervals(
                    prepared,
                    validation,
                    parameters,
                    settings,
                    values,
                    local,
                    budget,
                    units,
                )
        elif settings.holdout_intervals:
            holdout_intervals = dict(status="fit_unresolved")
        if settings.cross_validate:
            folds = [
                _fit_fold(prepared, training_groups, group, specification, index, budget, units)
                for index, group in enumerate(training_groups, start=1)
            ]
            if best is not None:
                lower, upper = _bounds(parameters)
                for fold in folds:
                    fold["influence"] = _fold_influence(fold, training, best, upper - lower)
        if best is None:
            profiles = _profiles(
                prepared, counts, specification, specs, best, diagnostics, nearby, units, budget
            )
            joint_profiles = _joint_profiles(prepared, counts, specification, best, units, budget)
        temperature_models = _temperature_models(
            prepared, counts, specification, best, diagnostics, local, validation, units, budget
        )
        lower_profile_objective = local["status"] == "profile_found_lower_objective"
        if not lower_profile_objective and _bootstrap_available(best, diagnostics, parameters):
            replicates = [
                units.run(
                    f"bootstrap/{i}",
                    _bootstrap_replicate,
                    prepared,
                    training_groups,
                    specification,
                    best,
                    training,
                    i,
                    budget,
                )
                for i in range(settings.bootstrap_replicates)
            ]
        sample_replay = _sample_replay(
            prepared, specification, replicates, validation, local, units, budget
        )
        design = _experiment_design(
            specification,
            prepared,
            best,
            diagnostics,
            nearby,
            [*profiles, *joint_profiles],
            units,
            budget,
        )
        if units.position != len(units.records) or units.active is not None:
            raise ValueError("checkpoint_has_unexpected_work_units")
    except (KeyboardInterrupt, _Paused) as exc:
        result = dict(_base(problem_hash, "fit"), status="paused", reason=str(exc) or "interrupted")
        if "units" in locals():
            result.update(
                checkpoint=units.checkpoint(),
                forward_solves=budget.used,
                completed_units=len(units.records),
                reused_forward_solves=budget.reused,
            )
        return result
    except (CheckpointError, ValueError, TypeError, ArithmeticError) as exc:
        return dict(_base(problem_hash, "fit"), status="invalid_input", error=_error(exc))

    uncertainty = _intervals(settings, replicates, diagnostics, parameters, local)
    if settings.bootstrap_replicates and lower_profile_objective:
        uncertainty["status"] = "profile_found_lower_objective"
    bootstrap_intervals = uncertainty["interval_ev"] or {}
    uncertainty["profile_comparison"] = [
        dict(
            parameter=profile["parameter"],
            profile_level=profile["nominal_level"],
            bootstrap_level=settings.interval_level,
            bootstrap_interval_ev=bootstrap_intervals.get(profile["parameter"]),
            profile_regions_ev=profile["regions_ev"],
            matching_levels=profile["nominal_level"] == settings.interval_level,
        )
        for profile in profiles
        if "regions_ev" in profile and settings.bootstrap_replicates
    ]
    uncertainty["joint_profile_comparison"] = [
        dict(
            parameters=profile["parameters"],
            profile_level=profile["level"],
            bootstrap_level=settings.interval_level,
            matching_levels=profile["level"] == settings.interval_level,
            sampled_points_inside_threshold=sum(
                row["within_threshold"] is True for row in profile["points"]
            ),
            unresolved_grid_points=sum(
                row["within_threshold"] is None for row in profile["points"]
            ),
            bootstrap_intervals_ev={
                name: bootstrap_intervals.get(name) for name in profile["parameters"]
            },
        )
        for profile in joint_profiles
        if "points" in profile and settings.bootstrap_replicates
    ]
    result = dict(
        _base(problem_hash, "fit"),
        status=(
            "profile_found_lower_objective"
            if lower_profile_objective
            else best["status"]
            if best is not None
            else "no_usable_start"
        ),
        parameter_values_ev=(
            dict(zip((p.id for p in parameters), best["values_ev"], strict=True)) if best else None
        ),
        parameters=[p.model_dump() for p in parameters],
        settings=settings.model_dump(),
        input_conditions=_bindings(prepared),
        objective=dict(
            residual="Standardize by sigma / sqrt(repeats), then whiten using within-condition error correlation.",
            independence_assumption="Gaussian measurement error blocks are independent across conditions",
            steady_policy="fit_finite_endpoint_then_require_steady_window_for_acceptance",
        ),
        starts=starts,
        experiment_design=design,
        nearby_objective_distinct_start_indices=nearby,
        training=training,
        independent_validation=validation,
        cross_validation=folds,
        systematic_bias=_systematic_bias(folds, validation),
        sensitivity=diagnostics,
        local_parameter_uncertainty=local,
        holdout_intervals=holdout_intervals,
        holdout_interval_check=_holdout_interval_check(
            prepared, validation, holdout_intervals, local
        ),
        uncertainty=uncertainty,
        profiles=profiles,
        joint_profiles=joint_profiles,
        temperature_models=temperature_models,
        sample_replay=sample_replay,
        forward_solves=budget.used,
        reused_forward_solves=budget.reused,
        reused_revision_units=units.reused_units,
        total_committed_forward_solves=sum(x["forward_solves"] for x in units.records),
    )
    return _result_view(result, specification.output, units)
