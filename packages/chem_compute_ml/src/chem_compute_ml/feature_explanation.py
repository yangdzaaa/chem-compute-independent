"""Explain a grouped forest regression in one explicitly chosen evaluation scope."""

import json
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from threading import Lock
from typing import Literal

from pydantic import Field, model_validator

from chem_compute_ml.feature_explanation_model import (
    check_portable,
    check_reference,
    evaluations,
    fit_forest,
    local_contributions,
    read_batch,
)
from chem_compute_ml.feature_explanation_statistics import (
    block_exchange,
    correlation_sets,
    error_summary,
    paired_effect,
)
from chem_compute_ml.grouped_regression import _Record
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.portable_forest import versions

_METHOD = "chem.compute.ml.feature_explanation.v1"


class FeatureExplanation(_Record):
    operation: Literal["feature_explanation_v1"] = "feature_explanation_v1"
    regression: dict
    scope: Literal["independent_test", "out_of_fold", "training"]
    regression_receipt: dict | None = None
    source_kind: Literal["unknown", "synthetic", "replay", "native"] = "unknown"
    feature_preparation: Literal["row_local", "global_prefit"] = "row_local"
    single_features: list[str] | None = Field(default=None, max_length=128)
    joint_features: list[list[str]] = Field(default_factory=list, max_length=32)
    correlation_threshold: float | None = Field(default=0.9, gt=0, le=1)
    permutation_repeats: int = Field(default=12, ge=0, le=100)
    permutation_donors: Literal["all_groups", "within_element"] = "all_groups"
    permutation_row_keys: dict[str, str] = Field(default_factory=dict, max_length=20000)
    ablate: bool = True
    bootstrap_repeats: int = Field(default=200, ge=0, le=2000)
    interval_level: float = Field(default=0.95, gt=0, lt=1)
    local_sample_ids: list[str] = Field(default_factory=list, max_length=64)
    replay_model: bool = False
    compact: bool = True
    max_work: int = Field(default=20_000_000, ge=1, le=200_000_000)

    @model_validator(mode="after")
    def check_scopes(self):
        if self.feature_preparation == "global_prefit":
            raise ValueError("preprocessing_leakage: supply inputs before cross-sample fitting")
        if self.replay_model and self.scope == "out_of_fold":
            raise ValueError("final_forest_cannot_explain_out_of_fold_predictions")
        if 0 < self.bootstrap_repeats < 50:
            raise ValueError("bootstrap_repeats: require zero or at least 50 draws")
        return self


class FeatureExplanationCache:
    """Optional process-local cache for compact, serialized reports (at most 4 MiB)."""

    def __init__(self):
        self._reports = OrderedDict()
        self._lock = Lock()

    def _get(self, key):
        with self._lock:
            saved = self._reports.get(key)
            if saved is not None:
                self._reports.move_to_end(key)
        return json.loads(saved) if saved is not None else None

    def _put(self, key, result):
        data = json.dumps(result, allow_nan=False).encode()
        if len(data) <= 1024 * 1024:
            with self._lock:
                self._reports[key] = data
                self._reports.move_to_end(key)
                if len(self._reports) > 4:
                    self._reports.popitem(last=False)


@dataclass
class Effect:
    indices: object
    deltas: object
    possible: int
    changed: object | None
    selected: bool


def explain_grouped_regression(raw, *, cache=None):
    """Return a finite JSON report for an inline grouped or electronic matrix regression.

    An optional grouped-regression receipt binds input order, fold selection and available
    predictions. The statistical methods describe the fitted model on these cohorts.
    """
    request = FeatureExplanation.model_validate(raw)
    runtime = dict(**versions(), scipy=version("scipy"), ase=version("ase"))
    try:
        shap_version = version("shap")
    except PackageNotFoundError:
        shap_version = None
    runtime["shap_distribution"] = shap_version
    input_sha = digest(request.model_dump(mode="json"))
    key = digest([_METHOD, runtime, input_sha])
    if cache is not None and request.compact:
        saved = cache._get(key)
        if saved is not None:
            return saved
    result = _analyse(request, runtime, input_sha)
    result["report_sha256"] = digest(result)
    if cache is not None and request.compact:
        cache._put(key, result)
    return result


def _contrasts(request, names):
    name_index = {name: i for i, name in enumerate(names)}
    singles = names if request.single_features is None else request.single_features
    groups = [[name] for name in singles] + request.joint_features
    if any(len(group) < 2 for group in request.joint_features):
        raise ValueError("joint_features_requires_two_or_more_columns")
    result = set()
    for group in groups:
        if set(group) - name_index.keys() or len(group) != len(set(group)):
            raise ValueError(f"unknown_or_duplicate_explanation_feature: {group}")
        contrast = tuple(sorted(name_index[name] for name in group))
        if contrast in result:
            raise ValueError(f"duplicate_explanation_contrast: {group}")
        result.add(contrast)
    return result


def _work_budget(batch, request, plans, count, columns):
    automatic = request.correlation_threshold is not None and (
        request.permutation_repeats or request.ablate
    )
    correlation_cost = columns**2 if automatic else 0
    contrasts = count + columns // 2 if automatic else count
    fits = 1 + contrasts * int(request.ablate)
    predicts = 1 + contrasts * (request.permutation_repeats + int(request.ablate))
    resamples = 1 + contrasts * (int(bool(request.permutation_repeats)) + int(request.ablate))
    estimated = sum(
        len(plan.train) * (batch.trees * columns * fits + correlation_cost)
        + len(plan.held) * (batch.trees * predicts + 2 * request.bootstrap_repeats * resamples)
        for plan in plans
    )
    if request.replay_model:
        estimated += len(batch.rows) * batch.trees * 4
    if estimated > request.max_work:
        raise ValueError(
            f"explanation_budget_exceeded: estimate={estimated}, max_work={request.max_work}"
        )
    return dict(
        estimated_work=estimated, max_work=request.max_work, max_fit_count=len(plans) * fits
    )


def _analyse(request, runtime, input_sha):
    import numpy as np
    from ase.data import atomic_numbers

    raw = request.regression
    reference = request.regression_receipt
    batch, matrix, values, targets, groups = read_batch(raw, reference)
    plans = evaluations(batch, groups, request.scope)
    rows = batch.rows
    names = [column.name for column in batch.features]
    declared = _contrasts(request, names)
    budget = _work_budget(batch, request, plans, len(declared), len(names))
    evaluated = np.sort(np.concatenate([plan.held for plan in plans]))
    eligible_ids = {rows[i].sample_id for i in evaluated}
    local_ids = set(request.local_sample_ids)
    if len(local_ids) != len(request.local_sample_ids) or not local_ids <= eligible_ids:
        raise ValueError(
            f"duplicate_or_out_of_scope_local_sample: {sorted(local_ids - eligible_ids)}"
        )
    if request.permutation_row_keys.keys() - {row.sample_id for row in rows}:
        raise ValueError("unknown_permutation_row_key_sample")
    if any(
        not role.strip() or role != role.strip() for role in request.permutation_row_keys.values()
    ):
        raise ValueError("invalid_permutation_row_role")

    predictions = np.empty(len(rows))
    baselines = np.empty(len(rows))
    outside = np.zeros(values.shape, dtype=bool)
    outside_selected = np.zeros(len(rows), dtype=bool)
    exact_overlap = np.zeros(len(rows), dtype=bool)
    effects = defaultdict(list)
    fold_reports, local = [], []
    prediction_checks = 0
    portable = None
    for fold, plan in enumerate(plans):
        model, selected = fit_forest(
            batch, values[plan.train], targets[plan.train], range(len(names))
        )
        held_x, held_y = values[plan.held], targets[plan.held]
        held_rows = [rows[i] for i in plan.held]
        predictions[plan.held] = predicted = model.predict(held_x[:, selected])
        baselines[plan.held] = baseline = float(np.median(targets[plan.train]))
        low, high = values[plan.train].min(axis=0), values[plan.train].max(axis=0)
        outside[plan.held] = (held_x < low) | (held_x > high)
        outside_selected[plan.held] = outside[plan.held][:, selected].any(axis=1)
        if request.scope != "training":
            training_vectors = set(map(tuple, values[plan.train]))
            exact_overlap[plan.held] = [tuple(vector) in training_vectors for vector in held_x]
        prediction_checks += check_reference(
            reference, request.scope, held_rows, predicted, selected, names, plan.name
        )
        exchange = block_exchange(
            held_rows,
            groups[plan.held],
            request.permutation_row_keys,
            request.permutation_donors == "within_element",
        )
        automatic = (
            set(correlation_sets(values[plan.train], request.correlation_threshold))
            if request.correlation_threshold is not None
            and (request.permutation_repeats or request.ablate)
            else set()
        )
        losses = np.abs(predicted - held_y)
        _measure_effects(
            effects,
            batch,
            request,
            plan,
            fold,
            values,
            targets,
            selected,
            model,
            exchange,
            declared | automatic,
            losses,
            baseline,
        )
        fold_report = dict(
            fold=plan.name,
            training_rows=len(plan.train),
            training_groups=len(set(groups[plan.train])),
            training_ids_sha256=digest([rows[i].sample_id for i in plan.train]),
            evaluation_ids_sha256=digest([row.sample_id for row in held_rows]),
            training_median=baseline,
            evaluated=error_summary(losses, groups[plan.held]),
            selected_features=[names[i] for i in selected],
            correlation_sets=[[names[i] for i in group] for group in sorted(automatic)],
            exchange=exchange.coverage,
        )
        if request.scope == "out_of_fold" and batch.leave_out_by:
            fold_report["held_out_category"] = getattr(held_rows[0], batch.leave_out_by)
        if not request.compact:
            fold_report.update(
                training_ids=[rows[i].sample_id for i in plan.train],
                evaluation_ids=[row.sample_id for row in held_rows],
            )
        fold_reports.append(fold_report)
        for index, row, point in zip(plan.held, held_rows, predicted, strict=True):
            if row.sample_id in local_ids:
                details = local_contributions(model, values[index], selected, point)
                details["contributions"] = dict(zip(names, details["contributions"], strict=True))
                local.append(
                    dict(
                        sample_id=row.sample_id,
                        group=groups[index].item(),
                        element=row.element,
                        fold=plan.name,
                        outside_features=[names[i] for i in np.flatnonzero(outside[index])],
                        outside_selected_features=[names[i] for i in selected if outside[index, i]],
                        **details,
                    )
                )
        if request.replay_model:
            portable = check_portable(
                raw,
                batch,
                matrix["spec"] if matrix else None,
                reference,
                model,
                selected,
                (low, high),
                model.predict(values[:, selected]),
            )

    elements = np.array([row.element if atomic_numbers.get(row.element) else "" for row in rows])
    errors = np.abs(predictions[evaluated] - targets[evaluated])
    baseline_errors = np.abs(baselines[evaluated] - targets[evaluated])
    eval_groups = groups[evaluated]
    masks = outside[evaluated].any(axis=1)
    by_element = {
        element: error_summary(
            errors[elements[evaluated] == element], eval_groups[elements[evaluated] == element]
        )
        for element in sorted(set(elements[evaluated]) - {""})
    }
    effects[("model_minus_training_median", ())].append(
        Effect(evaluated, errors - baseline_errors, len(evaluated), None, True)
    )
    reports = _effect_reports(
        effects, groups, elements, names, batch.target.unit, request, evaluated, batch.seed
    )
    return dict(
        schema_version=_METHOD,
        request_sha256=input_sha,
        regression_request_sha256=digest(batch.model_dump(mode="json")),
        evaluation_scope=request.scope,
        estimator=dict(name="RandomForestRegressor", trees=batch.trees, seed=batch.seed, threads=1),
        scope_evidence=dict(
            source_kind=request.source_kind,
            source_kind_basis="caller_declaration",
            input_preparation=request.feature_preparation,
            independent_group_identity="connected material, parent and rotation identifiers",
            reference_prediction_rows_checked=prediction_checks,
            reference_order="grouped_regression_receipt"
            if reference is not None
            else "declared_input",
            scientific_qualification="not_assessed",
            claim_ceiling="fitted_model_behavior",
        ),
        runtime=runtime,
        feature_columns=[column.model_dump() for column in batch.features],
        target=batch.target.model_dump(),
        target_reference=rows[0].reference,
        target_settings_hash=rows[0].settings_hash,
        matrix_evidence=_matrix_evidence(matrix, request.compact),
        methods=dict(
            loss="equal-group mean of row MAE, in target units",
            model_baseline="median of training labels",
            permutation="cycle matched whole groups together for every affected column",
            permutation_donors=request.permutation_donors,
            permutation_repeats=request.permutation_repeats,
            correlation="training-only connected absolute Pearson components",
            correlation_threshold=request.correlation_threshold,
            ablation="refit after removing columns, with training-only selection and median fallback",
            local="mean tree-root prediction plus signed split-path changes in target units",
            shap="distribution unavailable"
            if runtime["shap_distribution"] is None
            else "distribution present; no SHAP execution in this method",
            domain="marginal training ranges; joint support and perturbation validity unevaluated",
            interval="paired connected-group resampling conditional on fitted models and realized donors",
            cross_element="descriptive sign agreement across supported evaluation elements",
        ),
        budget=budget,
        metrics=dict(
            model=error_summary(errors, eval_groups),
            training_median=error_summary(baseline_errors, eval_groups),
            by_element=by_element,
            unknown_element_rows=int((elements[evaluated] == "").sum()),
            outside_training_marginals=error_summary(errors[masks], eval_groups[masks]),
            within_training_marginals=error_summary(errors[~masks], eval_groups[~masks]),
            outside_selected_training_marginals=error_summary(
                errors[outside_selected[evaluated]],
                eval_groups[outside_selected[evaluated]],
            ),
            exact_training_vector_overlap_rows=int(exact_overlap.sum())
            if request.scope != "training"
            else None,
        ),
        fold_reports=fold_reports,
        effects=reports,
        local=sorted(local, key=lambda row: row["sample_id"]),
        portable_replay=portable,
    )


def _matrix_evidence(matrix, compact):
    if matrix is None:
        return None
    return {
        key: value
        for key, value in matrix.items()
        if not compact or key not in {"provenance", "trainable_samples"}
    }


def _measure_effects(
    effects,
    batch,
    request,
    plan,
    fold,
    values,
    targets,
    selected,
    model,
    exchange,
    contrasts,
    losses,
    baseline,
):
    import numpy as np

    held_x, held_y = values[plan.held], targets[plan.held]
    available = set(range(values.shape[1]))
    if request.permutation_repeats and exchange.buckets:
        orders = list(exchange.orders(request.permutation_repeats, [batch.seed, fold, 0]))
    else:
        orders = []
    eligible = exchange.eligible
    for contrast in sorted(contrasts):
        affected = bool(set(contrast).intersection(selected))
        if request.permutation_repeats:
            deltas = np.zeros(len(held_y))
            changed = np.zeros(len(held_y), dtype=bool)
            original = held_x[:, contrast].astype(np.float32)
            for order in orders:
                donors = held_x[order][:, contrast]
                changed |= np.any(donors.astype(np.float32) != original, axis=1)
                if affected:
                    perturbed = held_x.copy()
                    perturbed[:, contrast] = donors
                    deltas += np.abs(model.predict(perturbed[:, selected]) - held_y) - losses
            effects[("permutation", contrast)].append(
                Effect(
                    plan.held[eligible],
                    deltas[eligible] / request.permutation_repeats,
                    len(held_y),
                    changed[eligible],
                    affected,
                )
            )
        if request.ablate:
            columns = sorted(available.difference(contrast))
            if columns:
                reduced, kept = fit_forest(batch, values[plan.train], targets[plan.train], columns)
                prediction = reduced.predict(held_x[:, kept])
            else:
                prediction = baseline
            delta = np.abs(prediction - held_y) - losses
            effects[("ablation", contrast)].append(
                Effect(plan.held, delta, len(held_y), None, affected)
            )


def _effect_reports(effects, groups, elements, names, unit, request, evaluated, seed):
    import numpy as np

    reports = []
    for index, ((kind, contrast), pieces) in enumerate(sorted(effects.items())):
        positions = np.concatenate([piece.indices for piece in pieces])
        deltas = np.concatenate([piece.deltas for piece in pieces])
        changed = (
            np.concatenate([piece.changed for piece in pieces]) if kind == "permutation" else None
        )
        group, element = groups[positions], elements[positions]
        options = (request.bootstrap_repeats, request.interval_level)
        report = paired_effect(deltas, group, *options, [seed, index, 0], request.scope)
        strata = []
        for metal_index, metal in enumerate(sorted(set(elements[evaluated]) - {""}), 1):
            mask = element == metal
            result = paired_effect(
                deltas[mask], group[mask], *options, [seed, index, metal_index], request.scope
            )
            _check_perturbation(result, changed[mask] if changed is not None else None)
            strata.append(dict(element=metal, **result))
        signs = [
            np.sign(item["delta_group_mae"])
            for item in strata
            if item["delta_group_mae"] is not None
        ]
        if len(signs) < 2:
            consistency = "insufficient_elements"
        elif all(sign > 0 for sign in signs):
            consistency = "positive_across_elements"
        elif all(sign < 0 for sign in signs):
            consistency = "negative_across_elements"
        else:
            consistency = "mixed_or_zero"
        _check_perturbation(report, changed)
        if report["status"] == "no_perturbation_variation":
            consistency = "no_perturbation_variation"
        reports.append(
            dict(
                kind=kind,
                features=[names[i] for i in contrast],
                unit=unit,
                **report,
                possible_rows=sum(piece.possible for piece in pieces),
                total_evaluation_rows=len(evaluated),
                covered_fits=len(pieces),
                selected_fits=sum(piece.selected for piece in pieces),
                by_element=strata,
                cross_element_consistency=consistency,
            )
        )
    return reports


def _check_perturbation(report, changed):
    if changed is not None:
        report["varied_rows"] = int(changed.sum())
        if report["status"] == "descriptive" and not report["varied_rows"]:
            report.update(
                status="no_perturbation_variation",
                delta_group_mae=None,
                interval=None,
                interval_status="no_perturbation_variation",
            )
