"""Bounded inverse modeling of open microkinetics with condition-level validation.

Use kinetics_inference_schema() for the JSON input contract. Each parameter adds an
energy in eV to its named standard states or transition states across conditions.
Each barrier is the shifted transition-state energy minus its corresponding side.
Steady observations use the observed endpoint only after a sampled window check.
Gaussian errors are additive in the observable unit or in natural-log space.

fit_kinetics() returns a JSON checkpoint on budget exhaustion or cancellation.
Persist checkpoints with the caller's usual storage. Completed work is reused;
an interrupted work unit restarts from its original start and deterministic seed.
"""

import math
from collections.abc import Callable, Mapping
from copy import deepcopy

import numpy as np
import scipy
from pydantic import ValidationError
from scipy.optimize import least_squares

from .kinetics_inference_forward import (
    PredictionError,
    digest,
    forward_source_sha256,
    predict,
    prepare,
)
from .kinetics_inference_inputs import INPUT_VERSION, InferenceInput

RESULT_VERSION = "chem.compute.kinetics-inference-result.v1"
CHECKPOINT_VERSION = "chem.compute.kinetics-inference-checkpoint.v1"
RUNTIME = {
    "optimizer": "SciPy least_squares TRF",
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "forward_source_sha256": forward_source_sha256(),
}


def kinetics_inference_schema():
    """Return the JSON Schema for the document accepted by both public entry points."""
    return InferenceInput.model_json_schema()


class _Paused(Exception):
    pass


class _Budget:
    def __init__(self, limit, cancelled):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive_integer_forward_solve_budget_required")
        self.limit = limit
        self.cancelled = cancelled
        self.used = 0

    def check(self):
        if self.cancelled is not None and self.cancelled():
            raise _Paused("cancelled")

    def forward(self):
        self.check()
        if self.used >= self.limit:
            raise _Paused("forward_solve_budget_exhausted")
        self.used += 1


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
            out = predict(entry, parameters, values, budget.forward, with_endpoints=True)
            residuals = []
            for row, prediction, transformed, target in _observation_rows(entry, out):
                residual = _residual(transformed, target, row.noise.sigma, condition_id, row.id)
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
                    else row.observable.unit,
                    weighted_residual=residual,
                    valid_for_scoring=valid,
                )
                if valid:
                    residuals.append(residual)
            out.update(status="steady_unresolved" if _steady_failures([out]) else "evaluated")
            out["metrics"] = _metrics(residuals)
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
            result = predict(entry, self.parameters, values, self.budget.forward)
            for row, _, transformed, target in _observation_rows(entry, result):
                target = self.targets.get((condition_id, row.id), target)
                residual = _residual(transformed, target, row.noise.sigma, condition_id, row.id)
                residuals.append(residual * math.sqrt(count))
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


def _fit_start(prepared, counts, settings, parameters, initial, budget, *, targets=None):
    lower, upper = _bounds(parameters)
    objective = _Objective(prepared, counts, parameters, budget, targets)
    initial = np.asarray(initial)
    try:
        result = least_squares(
            objective,
            initial,
            jac=lambda x: _jacobian(objective, x, lower, upper, settings.difference_step_ev),
            bounds=(lower, upper),
            x_scale=upper - lower,
            method="trf",
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-8,
            max_nfev=settings.max_nfev_per_start,
        )
        residuals = objective(result.x)
        unresolved = _steady_failures(objective.predictions)
        status = (
            "steady_unresolved"
            if unresolved
            else ("converged" if result.success else "optimizer_stopped")
        )
        jac = result.jac * (upper - lower)
        singular = np.linalg.svd(jac, compute_uv=False)
        return dict(
            status=status,
            initial_ev=initial.tolist(),
            values_ev=result.x.tolist(),
            chi_squared=float(residuals @ residuals),
            optimizer=dict(
                code=result.status,
                message=result.message,
                nfev=result.nfev,
                njev=result.njev,
                active_bounds=result.active_mask.tolist(),
            ),
            steady_failures=unresolved,
            local_rank=int(np.sum(singular > singular[0] * settings.rank_rtol)),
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
        rank=rank,
        parameter_count=len(names),
        rank_rtol=settings.rank_rtol,
        singular_value_cutoff=threshold,
        difference_steps_ev=[step, step / 2],
        difference_relative_column_change=dict(zip(names, relative.tolist(), strict=True)),
        parameters_near_bounds=[n for n, flag in zip(names, near_bounds, strict=True) if flag],
        global_uniqueness_assessed=False,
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
            for row, _, predicted, _ in _observation_rows(entry, result):
                targets[(result["condition_id"], row.id)] = predicted + rng.normal(
                    0, row.noise.sigma
                )
    estimate = _fit_start(
        prepared, counts, cfg, parameters, best["values_ev"], budget, targets=targets
    )
    if estimate["status"] == "converged" and estimate["local_rank"] < len(parameters):
        estimate["status"] = "rank_deficient"
    return dict(index=index, sampled_groups=sampled, estimate=estimate)


def _intervals(settings, replicates, diagnostics, parameters):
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
        elif count >= max(10, math.ceil(0.8 * requested)):
            edges = np.quantile(samples, [tail, 1 - tail], axis=0).T.tolist()
            intervals = dict(zip((p.id for p in parameters), edges, strict=True))
            status = "estimated"
    return dict(
        status=status,
        method=settings.bootstrap_method,
        level=settings.interval_level,
        requested=requested,
        completed=len(replicates),
        usable=count,
        expected_samples_per_tail=count * tail,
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


def _fit_fold(prepared, training_groups, group, specification, sequence, budget):
    parameters, settings = specification.parameters, specification.settings
    counts = {i: 1 for other, ids in training_groups.items() if other != group for i in ids}
    starts = [
        _fit_start(prepared, counts, settings, parameters, initial, budget)
        for initial in _starts(settings, parameters, sequence=sequence)
    ]
    selected = _best(starts)
    validation = None
    if selected is not None and selected["status"] == "converged":
        validation = _assess(
            prepared, training_groups[group], parameters, np.asarray(selected["values_ev"]), budget
        )
    return dict(
        withheld_group=group,
        fitting_groups=[other for other in training_groups if other != group],
        status=validation["status"] if validation is not None else "no_converged_fit",
        starts=starts,
        selected=selected,
        validation=validation,
    )


class _FitUnits:
    def __init__(self, problem_hash, budget, checkpoint, callback):
        self.header = dict(version=CHECKPOINT_VERSION, problem_sha256=problem_hash, runtime=RUNTIME)
        self.budget = budget
        self.callback = callback
        self.position = 0
        self.records = []
        if checkpoint is not None:
            try:
                payload = {name: checkpoint[name] for name in (*self.header, "records")}
                if (
                    any(payload[name] != value for name, value in self.header.items())
                    or checkpoint["sha256"] != digest(payload)
                    or not isinstance(payload["records"], list)
                ):
                    raise ValueError("checkpoint_mismatch_or_corruption")
            except (KeyError, TypeError) as exc:
                raise ValueError("invalid_checkpoint") from exc
            self.records = deepcopy(payload["records"])

    def checkpoint(self):
        payload = deepcopy(dict(self.header, records=self.records))
        return dict(payload, sha256=digest(payload))

    def run(self, unit_id, operation, *args, **kwargs):
        self.budget.check()
        if self.position < len(self.records):
            record = self.records[self.position]
            if record["id"] != unit_id:
                raise ValueError("checkpoint_work_unit_mismatch")
        else:
            start = self.budget.used
            result = operation(*args, **kwargs)
            record = dict(id=unit_id, forward_solves=self.budget.used - start, result=result)
            self.records.append(record)
            if self.callback is not None:
                self.callback(self.checkpoint())
        self.position += 1
        return record["result"]


def _bound_document(document):
    if isinstance(document, InferenceInput):
        document = document.model_dump(mode="json")
    specification = InferenceInput.model_validate(document)
    return specification, digest(specification.model_dump(mode="json"))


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
                    for k in ("activity", "pressure_bar", "standard_pressure_bar")
                    if k in row
                }
                for name, row in item.network["species"].items()
                if not row["sites"]
            },
            che=item.che_evidence,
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
        specification, problem_hash = _bound_document(document)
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
    differences. The caller may pass a larger budget on resume when a single unit
    cannot finish within the previous budget. Cancellation is checked between
    forward solves. A callback can persist each completed unit before another starts.
    """
    problem_hash = None
    try:
        specification, problem_hash = _bound_document(document)
        prepared = prepare(specification)
        budget = _Budget(max_forward_solves, cancelled)
        units = _FitUnits(problem_hash, budget, checkpoint, on_checkpoint)
        parameters, settings = specification.parameters, specification.settings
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
        if best is not None:
            values = np.asarray(best["values_ev"])
            training = units.run("training", _assess, prepared, counts, parameters, values, budget)
            diagnostics = units.run(
                "sensitivity", _sensitivity, prepared, counts, specification, best, budget
            )
            if best["status"] == "converged" and holdout_ids:
                validation = units.run(
                    "holdout", _assess, prepared, holdout_ids, parameters, values, budget
                )
        if settings.cross_validate:
            folds = [
                units.run(
                    f"fold/{index}",
                    _fit_fold,
                    prepared,
                    training_groups,
                    group,
                    specification,
                    index,
                    budget,
                )
                for index, group in enumerate(training_groups, start=1)
            ]
        if _bootstrap_available(best, diagnostics, parameters):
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
        if units.position != len(units.records):
            raise ValueError("checkpoint_has_unexpected_work_units")
    except (KeyboardInterrupt, _Paused) as exc:
        result = dict(_base(problem_hash, "fit"), status="paused", reason=str(exc) or "interrupted")
        if "units" in locals():
            result.update(
                checkpoint=units.checkpoint(),
                forward_solves=budget.used,
                completed_units=len(units.records),
            )
        return result
    except (ValueError, TypeError, ArithmeticError) as exc:
        return dict(_base(problem_hash, "fit"), status="invalid_input", error=_error(exc))

    return dict(
        _base(problem_hash, "fit"),
        status=best["status"] if best is not None else "no_usable_start",
        parameter_values_ev=(
            dict(zip((p.id for p in parameters), best["values_ev"], strict=True)) if best else None
        ),
        parameters=[p.model_dump() for p in parameters],
        settings=settings.model_dump(),
        input_conditions=_bindings(prepared),
        objective=dict(
            residual="(prediction - observation) / sigma in declared noise space",
            independence_assumption="independent_gaussian_measurement_errors_in_declared_space",
            steady_policy="fit_finite_endpoint_then_require_steady_window_for_acceptance",
        ),
        starts=starts,
        nearby_objective_distinct_start_indices=_near_optima(starts, best, parameters),
        training=training,
        independent_validation=validation,
        cross_validation=folds,
        sensitivity=diagnostics,
        uncertainty=_intervals(settings, replicates, diagnostics, parameters),
        forward_solves=budget.used,
        total_committed_forward_solves=sum(x["forward_solves"] for x in units.records),
    )
