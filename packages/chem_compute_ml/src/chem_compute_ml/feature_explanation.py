"""Explain a grouped forest regression in one explicitly chosen evaluation scope."""

import json
from collections import OrderedDict, defaultdict
from concurrent.futures import Future
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from threading import Lock
from typing import Annotated, Literal

from pydantic import Field, model_validator

from chem_compute_ml.feature_explanation_model import (
    CandidateExplanation,
    check_held_labels,
    check_portable,
    check_reference,
    evaluations,
    fit_forest,
    local_contributions,
    read_batch,
    tree_shap_contributions,
)
from chem_compute_ml.feature_explanation_output import project_report
from chem_compute_ml.feature_explanation_statistics import (
    block_exchange,
    conditioning_strata,
    correlation_sets,
    error_summary,
    group_means,
    paired_effect,
    rank_stability,
)
from chem_compute_ml.grouped_regression import _Record
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.portable_forest import versions

_METHOD = "chem.compute.ml.feature_explanation.v1"
_REVISION = 10
_VIEW_FIELDS = {
    "compact",
    "detail_fold",
    "detail_holdout",
    "effect_offset",
    "effect_limit",
    "include_comparison_effects",
    "export_format",
    "show_cache_status",
    "cache_policy",
    "expected_analysis_sha256",
    "expected_page_sha256",
    "max_output_bytes",
    "candidate_offset",
    "candidate_limit",
}


class FeatureExplanation(_Record):
    operation: Literal["feature_explanation_v1"] = "feature_explanation_v1"
    regression: dict
    scope: Literal["independent_test", "out_of_fold", "training"]
    regression_receipt: dict | None = None
    expected_regression_receipt_sha256: str | None = Field(
        default=None,
        pattern="^[a-f0-9]{64}$",
        description="Independently retained canonical JSON SHA-256 of regression_receipt.",
    )
    expected_artifact_sha256: str | None = Field(
        default=None,
        pattern="^[a-f0-9]{64}$",
        description="Independently retained SHA-256 of the supplied reload artifact.",
    )
    source_kind: Literal["unknown", "synthetic", "replay", "native"] = "unknown"
    feature_preparation: Literal["row_local", "global_prefit"] = "row_local"
    single_features: list[str] | None = Field(default=None, max_length=128)
    joint_features: list[list[str]] = Field(default_factory=list, max_length=32)
    correlation_threshold: float | None = Field(default=0.9, gt=0, le=1)
    permutation_repeats: int = Field(default=12, ge=0, le=100)
    permutation_donors: Literal["all_groups", "within_element"] = "all_groups"
    evaluation_weights: dict[str, Annotated[float, Field(gt=0, le=1e12)]] = Field(
        default_factory=dict,
        max_length=20000,
        description="Relative weights by sample ID within each evaluated group; omitted rows have weight one. Model fitting and donor eligibility are unchanged.",
    )
    permutation_row_keys: dict[str, str] = Field(default_factory=dict, max_length=20000)
    conditional_on: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Match group donors by these training-quantile feature bins before perturbing disjoint features.",
    )
    conditioning_bins: int = Field(default=3, ge=2, le=8)
    comparison_holdouts: list[Literal["element", "material_id", "parent_id"]] = Field(
        default_factory=list,
        max_length=3,
        description="Compare leave-one-category-out fits inside the original training partition.",
    )
    negative_control_repeats: int = Field(
        default=0,
        ge=0,
        le=32,
        description="Refit with labels randomized across complete training blocks and score on unchanged held-out labels.",
    )
    negative_control_donors: Literal["all_groups", "within_element"] | None = Field(
        default=None,
        description="Optional training-label donor restriction, independent of feature permutation donors. Null uses permutation_donors.",
    )
    ablate: bool = True
    bootstrap_repeats: int = Field(default=200, ge=0, le=2000)
    interval_level: float = Field(default=0.95, gt=0, lt=1)
    local_sample_ids: list[str] = Field(default_factory=list, max_length=64)
    local_attribution: Literal["tree_path", "tree_shap"] = "tree_path"
    candidate_explanation: CandidateExplanation | None = None
    candidate_offset: int = Field(default=0, ge=0, le=1000)
    candidate_limit: int = Field(default=32, ge=1, le=128)
    replay_model: bool = False
    compact: bool = True
    detail_fold: int | Literal["train", "test"] | None = Field(
        default=None,
        description="Return membership and effects for this fold of the primary or selected comparison.",
    )
    detail_holdout: Literal["element", "material_id", "parent_id"] | None = Field(
        default=None, description="Read the folds and effects for this requested comparison."
    )
    effect_offset: int = Field(default=0, ge=0, le=1024)
    effect_limit: int | None = Field(
        default=32,
        ge=1,
        le=512,
        description="Effects per section. Null returns all effects within the output byte budget.",
    )
    include_comparison_effects: bool = False
    export_format: Literal["json", "csv"] | None = Field(
        default=None,
        description="Return an inline UTF-8 export of the selected report page, with a content SHA-256.",
    )
    cache_policy: Literal["use", "refresh", "bypass", "discard"] = Field(
        default="use",
        description="Discard evicts this analysis and computes the requested result without retaining it.",
    )
    show_cache_status: bool = False
    expected_analysis_sha256: str | None = Field(
        default=None,
        pattern="^[a-f0-9]{64}$",
        description="Pin a previous analysis across pages, detail views, or download formats.",
    )
    expected_page_sha256: str | None = Field(
        default=None,
        pattern="^[a-f0-9]{64}$",
        description="Verify the selected page before reading or exporting it.",
    )
    max_output_bytes: int = Field(default=2_000_000, ge=1024, le=8_000_000)
    max_work: int = Field(default=20_000_000, ge=1, le=200_000_000)

    @model_validator(mode="after")
    def check_scopes(self):
        if self.feature_preparation == "global_prefit":
            raise ValueError("preprocessing_leakage: supply inputs before cross-sample fitting")
        if self.replay_model and self.scope == "out_of_fold":
            raise ValueError("final_forest_cannot_explain_out_of_fold_predictions")
        if 0 < self.bootstrap_repeats < 50:
            raise ValueError("bootstrap_repeats: require zero or at least 50 draws")
        if self.comparison_holdouts and self.scope != "out_of_fold":
            raise ValueError("comparison_holdouts_require_out_of_fold_scope")
        if len(set(self.comparison_holdouts)) != len(self.comparison_holdouts):
            raise ValueError("duplicate_comparison_holdout")
        if self.detail_holdout and self.detail_holdout not in self.comparison_holdouts:
            raise ValueError("detail_holdout_requires_matching_comparison")
        if self.conditional_on and not self.permutation_repeats:
            raise ValueError("conditional_effect_requires_permutation_repeats")
        if self.negative_control_repeats and self.scope == "training":
            raise ValueError("negative_control_requires_held_out_evaluation")
        if self.expected_regression_receipt_sha256 and self.regression_receipt is None:
            raise ValueError("missing_pinned_regression_receipt")
        if self.expected_artifact_sha256 and (
            not self.replay_model or not (self.regression_receipt or {}).get("artifact")
        ):
            raise ValueError("missing_pinned_portable_artifact")
        if self.candidate_explanation and not (self.replay_model and self.expected_artifact_sha256):
            raise ValueError("candidate_explanation_requires_pinned_final_forest")
        if (
            self.candidate_explanation
            and self.candidate_explanation.ranking
            and self.scope != "training"
        ):
            raise ValueError("candidate_ranking_requires_training_scope")
        return self


class FeatureExplanationCache:
    """Process-local cache for immutable serialized analyses (at most 8 MiB)."""

    _MAX_BYTES = 8 * 1024 * 1024

    def __init__(self):
        self._reports = OrderedDict()
        self._pending = {}
        self._discard_pending = set()
        self._lock = Lock()

    def resolve(self, key, compute, policy):
        if policy == "bypass":
            result = compute()
            return result, digest(result), "bypassed"
        saved, pending, owner = self._lookup(key, policy)
        if saved is not None:
            payload, checksum, payload_sha = saved
            try:
                if sha256(payload).digest() != payload_sha:
                    raise ValueError("cached_explanation_digest_mismatch")
                analysis = json.loads(payload)
            except (ValueError, TypeError):
                with self._lock:
                    if self._reports.get(key) is saved:
                        self._reports.pop(key)
                return self.resolve(key, compute, policy)
            return analysis, checksum, "hit"
        if not owner:
            payload, checksum = pending.result()
            return json.loads(payload), checksum, "coalesced"

        try:
            result = compute()
            checksum = digest(result)
            payload = json.dumps(result, allow_nan=False).encode()
            status = "refreshed" if policy == "refresh" else "miss"
            with self._lock:
                if key in self._discard_pending:
                    self._discard_pending.remove(key)
                    status = "discarded"
                elif len(payload) <= self._MAX_BYTES:
                    self._reports[key] = (payload, checksum, sha256(payload).digest())
                    self._reports.move_to_end(key)
                    while (
                        len(self._reports) > 4
                        or sum(len(saved[0]) for saved in self._reports.values()) > self._MAX_BYTES
                    ):
                        self._reports.popitem(last=False)
                else:
                    self._reports.pop(key, None)
                    status = "result_too_large"
                pending.set_result((payload, checksum))
                self._pending.pop(key)
            return result, checksum, status
        except BaseException as exc:
            with self._lock:
                pending.set_exception(exc)
                self._pending.pop(key)
                self._discard_pending.discard(key)
            raise

    def _lookup(self, key, policy):
        with self._lock:
            if policy in {"refresh", "discard"}:
                self._reports.pop(key, None)
            if policy == "discard":
                self._discard_pending.add(key)
            pending = self._pending.get(key)
            if pending is not None:
                return None, pending, False
            saved = self._reports.get(key) if policy == "use" else None
            if saved is not None:
                self._reports.move_to_end(key)
                return saved, None, False
            pending = self._pending[key] = Future()
            return None, pending, True


_CACHE = FeatureExplanationCache()


@dataclass
class Effect:
    indices: object
    deltas: object
    possible: int
    changed: object | None
    selected: bool
    fold: int | str = "all"
    failure: str | None = None
    donor_support: dict | None = None


def explain_grouped_regression(raw, *, cache=None):
    """Return a finite JSON report for an inline grouped or electronic matrix regression.

    An optional grouped-regression receipt binds input order, fold selection and available
    predictions. The statistical methods describe the fitted model on these cohorts.
    """
    request = FeatureExplanation.model_validate(raw)
    runtime = dict(
        **versions(), scipy=version("scipy"), ase=version("ase"), pydantic=version("pydantic")
    )
    try:
        shap_version = version("shap")
    except PackageNotFoundError:
        shap_version = None
    runtime["shap_distribution"] = shap_version
    serialized = request.model_dump(mode="json")
    input_sha = digest(serialized)
    if (
        request.expected_regression_receipt_sha256
        and digest(request.regression_receipt) != request.expected_regression_receipt_sha256
    ):
        raise ValueError("regression_receipt_digest_mismatch")
    analysis_request_sha = digest(
        {key: value for key, value in serialized.items() if key not in _VIEW_FIELDS}
    )
    cache = _CACHE if cache is None else cache
    key = digest([_METHOD, _REVISION, runtime, analysis_request_sha])
    result, analysis_sha, cache_status = cache.resolve(
        key, lambda: _analyse(request, runtime, analysis_request_sha), request.cache_policy
    )
    return project_report(result, request, input_sha, analysis_sha, cache_status)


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
    permutation_modes = int(bool(request.permutation_repeats)) + int(bool(request.conditional_on))
    fits = 1 + contrasts * int(request.ablate) + request.negative_control_repeats
    predicts = (
        1
        + contrasts * (request.permutation_repeats * permutation_modes + int(request.ablate))
        + request.negative_control_repeats
    )
    resamples = (
        1
        + contrasts
        * (
            permutation_modes
            + int(request.ablate)
            + int(request.ablate and bool(request.permutation_repeats))
        )
        + int(bool(request.negative_control_repeats))
    )
    estimated = sum(
        len(plan.train) * (batch.trees * columns * fits + correlation_cost)
        + len(plan.held) * (batch.trees * predicts + 3 * request.bootstrap_repeats * resamples)
        for plan in plans
    )
    if request.replay_model:
        estimated += len(batch.rows) * batch.trees * 4
    if candidate := request.candidate_explanation:
        count = (
            len(candidate.candidates)
            if candidate.candidates
            else sum(len(m.samples) for m in candidate.feature_matrices)
        )
        estimated += count * batch.trees * 4
        if candidate.ranking:
            alternatives = len(candidate.ranking.feature_families or {"": None})
            estimated += alternatives * (
                batch.trees * (len(plans[0].train) * columns + count)
                + request.bootstrap_repeats * count
            )
            fits += alternatives
    return dict(
        estimated_work=estimated, max_work=request.max_work, max_fit_count=len(plans) * fits
    )


def _analyse(request, runtime, input_sha):
    import numpy as np

    batch, matrix, values, targets, groups = read_batch(
        request.regression, request.regression_receipt
    )
    columns = [column.name for column in batch.features]
    contrasts = _contrasts(request, columns)
    conditional = request.conditional_on
    if len(set(conditional)) != len(conditional) or not set(conditional) <= set(columns):
        raise ValueError("unknown_or_duplicate_conditioning_feature")
    condition_indices = [columns.index(feature) for feature in conditional]
    primary = evaluations(batch, groups, request.scope)
    evaluated_ids = {batch.rows[i].sample_id for plan in primary for i in plan.held}
    unused_weights = request.evaluation_weights.keys() - evaluated_ids
    if unused_weights:
        raise ValueError(f"evaluation_weights_out_of_scope: {sorted(unused_weights)[:5]}")
    weights = np.array([request.evaluation_weights.get(row.sample_id, 1.0) for row in batch.rows])
    comparisons = {}
    blocked = {}
    for category in request.comparison_holdouts:
        try:
            comparisons[category] = evaluations(batch, groups, request.scope, comparison=category)
        except ValueError as exc:
            blocked[category] = dict(status="blocked", reason=str(exc))
    budget = _work_budget(batch, request, primary, len(contrasts), len(columns))
    comparison_request = request.model_copy(update={"regression_receipt": None})
    for category, plans in comparisons.items():
        if category == batch.leave_out_by:
            continue
        extra = _work_budget(batch, comparison_request, plans, len(contrasts), len(columns))
        for key in ("estimated_work", "max_fit_count"):
            budget[key] += extra[key]
    if budget["estimated_work"] > request.max_work:
        raise ValueError(
            f"explanation_budget_exceeded: estimate={budget['estimated_work']}, max_work={request.max_work}"
        )

    inputs = (batch, values, targets, groups, columns, contrasts, condition_indices, weights)
    result = _evaluate(request, primary, inputs, leave_out_by=batch.leave_out_by, matrix=matrix)
    local_comparisons = {}
    for category, plans in comparisons.items():
        if category == batch.leave_out_by:
            section = result
        else:
            section = _evaluate(
                comparison_request, plans, inputs, leave_out_by=category, matrix=None
            )
        summary = {
            key: section[key] for key in ("metrics", "fold_reports", "effects", "negative_control")
        }
        summary.update(status="descriptive", evaluation_scope=request.scope, holdout_by=category)
        blocked[category] = summary
        if category != batch.leave_out_by:
            local_comparisons[category] = section["local"]
    _compare_local(result["local"], local_comparisons, blocked)
    result["ranking_stability"] = rank_stability(result["effects"], blocked)
    result.update(
        runtime=runtime,
        analysis_request_sha256=input_sha,
        budget=budget,
        holdout_comparisons=blocked,
        method_revision=_REVISION,
    )
    result["methods"]["shap"] = (
        "TreeSHAP with fitted tree-path frequencies for the requested local samples."
        if request.local_attribution == "tree_shap"
        else "Local attributions use tree-path decomposition."
    )
    return result


def _compare_local(locals_, comparisons, holdouts):
    indexed = {
        axis: {row["sample_id"]: row for row in records} for axis, records in comparisons.items()
    }
    for local in locals_:
        paths = {}
        for axis in holdouts:
            record = indexed.get(axis, {}).get(local["sample_id"])
            if record is None:
                status = (
                    "blocked" if holdouts[axis]["status"] == "blocked" else "same_as_primary_fit"
                )
                paths[axis] = dict(status=status)
                continue
            left, right = local["contributions"], record["contributions"]
            tolerance = max(local["additivity_tolerance"], record["additivity_tolerance"])
            paths[axis] = dict(
                status="compared",
                fold=record["fold"],
                prediction=record["prediction"],
                prediction_delta=record["prediction"] - local["prediction"],
                baseline_delta=record["baseline"] - local["baseline"],
                max_contribution_delta=max(abs(left[name] - right[name]) for name in left),
                sign_reversals=[
                    name
                    for name in left
                    if (left[name] > tolerance and right[name] < -tolerance)
                    or (left[name] < -tolerance and right[name] > tolerance)
                ],
            )
        if paths:
            local["holdout_stability"] = paths


def _evaluate(request, plans, inputs, *, leave_out_by, matrix):
    import numpy as np
    from ase.data import atomic_numbers

    raw = request.regression
    reference = request.regression_receipt
    batch, values, targets, groups, names, declared, condition_indices, weights = inputs
    rows = batch.rows
    evaluated = np.sort(np.concatenate([plan.held for plan in plans]))
    eligible_ids = {rows[i].sample_id for i in evaluated}
    local_ids = set(request.local_sample_ids)
    if len(local_ids) != len(request.local_sample_ids) or not local_ids <= eligible_ids:
        raise ValueError(
            f"duplicate_or_out_of_scope_local_sample: {sorted(local_ids - eligible_ids)}"
        )
    if request.local_attribution == "tree_shap" and not local_ids:
        raise ValueError("tree_shap_requires_local_sample_ids")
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
    controls = []
    prediction_checks = 0
    portable = None
    for fold, plan in enumerate(plans):
        model, selected = fit_forest(
            batch, values[plan.train], targets[plan.train], range(len(names))
        )
        if request.scope != "training":
            check_held_labels(values, targets, groups, plan.held)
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
        conditional_exchange = None
        conditioning = None
        if condition_indices:
            strata, conditioning = conditioning_strata(
                values[plan.train], held_x, condition_indices, request.conditioning_bins
            )
            conditional_exchange = block_exchange(
                held_rows,
                groups[plan.held],
                request.permutation_row_keys,
                request.permutation_donors == "within_element",
                strata=strata,
            )
        automatic = (
            set(correlation_sets(values[plan.train], request.correlation_threshold))
            if request.correlation_threshold is not None
            and (request.permutation_repeats or request.ablate)
            else set()
        )
        losses = np.abs(predicted - held_y)
        effects[("model_minus_training_median", ())].append(
            Effect(
                plan.held, losses - np.abs(baseline - held_y), len(held_y), None, True, plan.name
            )
        )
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
            conditional_exchange,
            set(condition_indices),
            outside[plan.held],
        )
        control = None
        if request.negative_control_repeats:
            control, control_errors = _negative_control(
                request, batch, plan, fold, groups, values, targets, losses, weights
            )
            if control_errors is not None:
                controls.append((plan.held, control_errors - losses))
        fold_report = dict(
            fold=plan.name,
            training_rows=len(plan.train),
            training_groups=len(set(groups[plan.train])),
            training_ids_sha256=digest([rows[i].sample_id for i in plan.train]),
            evaluation_ids_sha256=digest([row.sample_id for row in held_rows]),
            training_median=baseline,
            evaluated=error_summary(losses, groups[plan.held], weights[plan.held]),
            selected_features=[names[i] for i in selected],
            correlation_sets=[[names[i] for i in group] for group in sorted(automatic)],
            feature_diagnostics=_feature_diagnostics(values[plan.train], names),
            exchange=exchange.coverage,
        )
        if request.scope == "out_of_fold" and leave_out_by:
            fold_report["held_out_category"] = getattr(held_rows[0], leave_out_by)
            fold_report["descriptor_support"] = dict(
                evaluated_rows=len(held_rows),
                outside_marginal_rows=int(outside[plan.held].any(axis=1).sum()),
                outside_selected_marginal_rows=int(outside_selected[plan.held].sum()),
                scope="Training marginal ranges for this fold.",
            )
        if conditioning is not None:
            fold_report.update(
                conditional_exchange=conditional_exchange.coverage,
                conditioning_bins=dict(zip(request.conditional_on, conditioning, strict=True)),
            )
        if control is not None:
            fold_report["negative_control"] = control
        fold_report.update(
            training_ids=[rows[i].sample_id for i in plan.train],
            evaluation_ids=[row.sample_id for row in held_rows],
        )
        fold_reports.append(fold_report)
        local_indices = [index for index in plan.held if rows[index].sample_id in local_ids]
        if local_indices and request.local_attribution == "tree_shap":
            attributions = tree_shap_contributions(
                model, values[local_indices], selected, predictions[local_indices]
            )
        else:
            attributions = [
                local_contributions(model, values[index], selected, predictions[index])
                for index in local_indices
            ]
        for index, details in zip(local_indices, attributions, strict=True):
            details["contributions"] = dict(zip(names, details["contributions"], strict=True))
            if request.local_attribution == "tree_shap":
                details["method"] = "tree_shap"
            local.append(dict(
                sample_id=rows[index].sample_id,
                group=groups[index].item(),
                element=rows[index].element,
                fold=plan.name,
                outside_features=[names[i] for i in np.flatnonzero(outside[index])],
                outside_selected_features=[names[i] for i in selected if outside[index, i]],
                **details,
            ))
        if request.replay_model:

            def ranking_fit(ranking, vectors, train_indices=plan.train, training_median=baseline):
                families = ranking.feature_families or {"": ranking.removed_features}
                if any(set(columns) - set(names) for columns in families.values()):
                    raise ValueError("invalid_candidate_ranking_removed_features")
                candidate_values = np.asarray(list(vectors.values()))
                train_values, train_targets = values[train_indices], targets[train_indices]
                alternates = {}
                for family, columns in families.items():
                    removed = set(columns)
                    kept = [index for index, name in enumerate(names) if name not in removed]
                    if kept:
                        reduced, selected_kept = fit_forest(
                            batch, train_values, train_targets, kept
                        )
                        alternate = reduced.predict(candidate_values[:, selected_kept])
                    else:
                        alternate = [training_median] * len(vectors)
                    alternates[family] = dict(zip(vectors, map(float, alternate), strict=True))
                return alternates, (
                    request.bootstrap_repeats,
                    request.interval_level,
                    batch.seed,
                )

            portable = check_portable(
                raw,
                batch,
                matrix["spec"] if matrix else None,
                reference,
                model,
                selected,
                (low, high),
                model.predict(values[:, selected]),
                expected_pin=request.expected_artifact_sha256,
                local=local,
                candidates=request.candidate_explanation,
                ranking_fit=ranking_fit,
            )

    elements = np.array([row.element if atomic_numbers.get(row.element) else "" for row in rows])
    errors = np.abs(predictions[evaluated] - targets[evaluated])
    baseline_errors = np.abs(baselines[evaluated] - targets[evaluated])
    eval_groups = groups[evaluated]
    masks = outside[evaluated].any(axis=1)
    by_element = {
        element: error_summary(
            errors[elements[evaluated] == element],
            eval_groups[elements[evaluated] == element],
            weights[evaluated][elements[evaluated] == element],
        )
        for element in sorted(set(elements[evaluated]) - {""})
    }
    reports = _effect_reports(
        effects,
        groups,
        elements,
        names,
        batch.target.unit,
        request,
        evaluated,
        batch.seed,
        len(plans),
        weights,
    )
    return dict(
        schema_version=_METHOD,
        regression_request_sha256=digest(batch.model_dump(mode="json")),
        evaluation_scope=request.scope,
        estimator=dict(name="RandomForestRegressor", trees=batch.trees, seed=batch.seed, threads=1),
        scope_evidence=dict(
            source_kind=request.source_kind,
            source_kind_basis="caller_declaration",
            input_preparation=request.feature_preparation,
            independent_group_identity="connected material, parent and rotation identifiers",
            reference_prediction_rows_checked=prediction_checks,
            regression_receipt_independently_pinned=request.expected_regression_receipt_sha256
            is not None
            and reference is not None,
            reference_order="grouped_regression_receipt"
            if reference is not None
            else "declared_input",
            scientific_qualification="not_assessed",
            claim_ceiling="fitted_model_behavior",
        ),
        feature_columns=[column.model_dump() for column in batch.features],
        target=batch.target.model_dump(),
        target_reference=rows[0].reference,
        target_settings_hash=rows[0].settings_hash,
        matrix_evidence=matrix,
        methods=dict(
            loss="equal-group mean of within-group absolute errors, in target units",
            evaluation_weights=dict(
                specified_rows=len(request.evaluation_weights),
                missing_row_weight=1.0,
                application="within-group scoring only; row_mae and row_rmse are unweighted",
                sha256=digest(request.evaluation_weights),
            ),
            model_baseline="median of training labels",
            permutation="cycle matched whole groups together for every affected column",
            permutation_donors=request.permutation_donors,
            permutation_estimand="within-element reliance"
            if request.permutation_donors == "within_element"
            else "reliance allowing exchange across elements",
            permutation_repeats=request.permutation_repeats,
            correlation="training-only connected absolute Pearson components",
            correlation_threshold=request.correlation_threshold,
            conditional_on=request.conditional_on,
            conditional_permutation="Matched donor roles and training quantile bins, with complete groups inside training marginal ranges on model-selected and perturbed columns.",
            negative_control="training labels cycled by complete matched groups; scoring uses original held-out labels",
            ablation="refit after removing columns, with training-only selection and median fallback",
            local="mean tree-root prediction plus signed split-path changes in target units",
            domain="marginal training ranges; joint support and perturbation validity unevaluated",
            interval="paired connected-group resampling conditional on fitted models and realized donors",
            cross_element="descriptive sign agreement across supported evaluation elements",
            ranking="Spearman on shared supported contrasts within the same perturbation method",
            multiplicity="Pointwise exploratory intervals. Familywise error and false discovery rate are unassessed. Correlated and overlapping contrasts can share signal.",
        ),
        metrics=dict(
            model=error_summary(errors, eval_groups, weights[evaluated]),
            training_median=error_summary(baseline_errors, eval_groups, weights[evaluated]),
            by_element=by_element,
            unknown_element_rows=int((elements[evaluated] == "").sum()),
            outside_training_marginals=error_summary(
                errors[masks], eval_groups[masks], weights[evaluated][masks]
            ),
            within_training_marginals=error_summary(
                errors[~masks], eval_groups[~masks], weights[evaluated][~masks]
            ),
            outside_selected_training_marginals=error_summary(
                errors[outside_selected[evaluated]],
                eval_groups[outside_selected[evaluated]],
                weights[evaluated][outside_selected[evaluated]],
            ),
            exact_training_vector_overlap_rows=int(exact_overlap.sum())
            if request.scope != "training"
            else None,
        ),
        fold_reports=fold_reports,
        effects=reports,
        local=sorted(local, key=lambda row: row["sample_id"]),
        portable_replay=portable,
        negative_control=_control_summary(
            controls, request, groups, evaluated, batch.seed, weights
        ),
    )


def _feature_diagnostics(values, names):
    import numpy as np

    # Forest thresholds use float32 columns. Signed zero is numerically identical.
    effective = values.astype(np.float32)
    effective[effective == 0] = 0
    constant = np.all(effective == effective[0], axis=0)
    groups = defaultdict(list)
    for index, column in enumerate(effective.T):
        if not constant[index]:
            groups[column.tobytes()].append(names[index])
    return dict(
        constant=[name for name, same in zip(names, constant, strict=True) if same],
        duplicate_sets=[group for group in groups.values() if len(group) > 1],
        precision="forest_float32",
    )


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
    conditional_exchange,
    condition_indices,
    outside,
):
    import numpy as np

    held_x, held_y = values[plan.held], targets[plan.held]
    original_model_input = held_x[:, selected]
    model_positions = {column: position for position, column in enumerate(selected)}
    available = set(range(values.shape[1]))

    def design(donor, seed):
        orders = donor.weighted_orders(request.permutation_repeats, [batch.seed, fold, seed])
        coverage = dict(
            requested_orders=request.permutation_repeats,
            distinct_orders=len(orders),
            realized_orders=sum(weight for _, weight in orders),
        )
        return donor.eligible, orders, coverage

    base_designs = []
    if request.permutation_repeats:
        eligible, orders, coverage = design(exchange, 0)
        exchange.coverage.update(coverage)
        base_designs.append(("permutation", eligible, orders, None))
    conditional_designs = {}
    if conditional_exchange is not None:
        _, _, coverage = design(conditional_exchange, 1)
        conditional_exchange.coverage.update(coverage)
        selected_outside = outside[:, selected].any(axis=1)
    for contrast in sorted(contrasts):
        affected_columns = [
            (index, model_positions[column])
            for index, column in enumerate(contrast)
            if column in model_positions
        ]
        affected = bool(affected_columns)
        matched = None
        designs = base_designs.copy()
        if conditional_exchange is not None and not condition_indices.intersection(contrast):
            supported = ~(selected_outside | outside[:, contrast].any(axis=1))
            key = supported.tobytes()
            if key not in conditional_designs:
                donor = conditional_exchange.within_support(supported)
                eligible, orders, coverage = design(donor, 1)
                if len(conditional_designs) == 4:
                    conditional_designs.pop(next(iter(conditional_designs)))
                conditional_designs[key] = (
                    "conditional_permutation",
                    eligible,
                    orders,
                    dict(donor.coverage, **coverage),
                )
            designs.append(conditional_designs[key])
        for kind, eligible, orders, support in designs:
            deltas = np.zeros(len(held_y))
            changed = np.zeros(len(held_y), dtype=bool)
            original = held_x[:, contrast].astype(np.float32)
            for order, weight in orders:
                donors = held_x[np.ix_(order, contrast)]
                changed |= np.any(donors.astype(np.float32) != original, axis=1)
                if affected:
                    perturbed = original_model_input.copy()
                    for column, model_column in affected_columns:
                        perturbed[:, model_column] = donors[:, column]
                    deltas += weight * (np.abs(model.predict(perturbed) - held_y) - losses)
            effects[(kind, contrast)].append(
                Effect(
                    plan.held[eligible],
                    deltas[eligible] / request.permutation_repeats,
                    len(held_y),
                    changed[eligible],
                    affected,
                    plan.name,
                    donor_support=support,
                )
            )
            if kind == "permutation" and len(contrast) > 1:
                matched = (eligible, deltas / request.permutation_repeats)
        if request.ablate:
            columns = sorted(available.difference(contrast))
            try:
                if columns:
                    reduced, kept = fit_forest(
                        batch, values[plan.train], targets[plan.train], columns
                    )
                    prediction = reduced.predict(held_x[:, kept])
                else:
                    prediction = baseline
            except ValueError as exc:
                failure = Effect(
                    plan.held[:0], losses[:0], len(held_y), None, affected, plan.name, str(exc)
                )
                effects[("ablation", contrast)].append(failure)
                if matched is not None:
                    effects[("ablation_minus_permutation", contrast)].append(failure)
                continue
            delta = np.abs(prediction - held_y) - losses
            effects[("ablation", contrast)].append(
                Effect(plan.held, delta, len(held_y), None, affected, plan.name)
            )
            if matched is not None:
                eligible, permuted = matched
                effects[("ablation_minus_permutation", contrast)].append(
                    Effect(
                        plan.held[eligible],
                        (delta - permuted)[eligible],
                        len(held_y),
                        None,
                        affected,
                        plan.name,
                    )
                )


def _negative_control(request, batch, plan, fold, groups, values, targets, losses, weights):
    import numpy as np

    train_rows = [batch.rows[i] for i in plan.train]
    exchange = block_exchange(
        train_rows,
        groups[plan.train],
        request.permutation_row_keys,
        (request.negative_control_donors or request.permutation_donors) == "within_element",
    )
    record = dict(
        coverage=exchange.coverage,
        requested_repeats=request.negative_control_repeats,
        donors=request.negative_control_donors or request.permutation_donors,
    )
    if not exchange.eligible.all() or exchange.coverage["eligible_groups"] < 3:
        record.update(status="insufficient_exchangeable_training_groups", realized_repeats=0)
        return record, None
    train_x = values[plan.train]
    train_y = targets[plan.train]
    held_y = targets[plan.held]
    held_groups = groups[plan.held]
    held_weights = weights[plan.held]
    error_sum = np.zeros(len(held_y))
    scores = []
    distinct = {}
    unchanged = 0
    for order, count in exchange.weighted_orders(
        request.negative_control_repeats, [batch.seed, fold, 2909]
    ):
        shuffled = train_y[order]
        if np.array_equal(shuffled, train_y):
            unchanged += count
            continue
        key = shuffled.tobytes()
        distinct[key] = distinct.get(key, 0) + count
    for key, count in distinct.items():
        shuffled = np.frombuffer(key, dtype=train_y.dtype)
        control, kept = fit_forest(
            batch, train_x, shuffled, range(values.shape[1]), negative_control=True
        )
        errors = np.abs(control.predict(values[plan.held][:, kept]) - held_y)
        error_sum += count * errors
        scores.append(float(group_means(errors - losses, held_groups, held_weights).mean()))
    record["unchanged_draws"] = unchanged
    if not scores:
        record.update(status="no_variation_in_shuffled_labels", realized_repeats=0)
        return record, None
    draws = sum(distinct.values())
    record.update(
        status="descriptive",
        realized_repeats=len(scores),
        scored_draws=draws,
        mean_delta_group_mae=float(np.average(scores, weights=list(distinct.values()))),
        min_delta_group_mae=min(scores),
        max_delta_group_mae=max(scores),
    )
    return record, error_sum / draws


def _control_summary(controls, request, groups, evaluated, seed, weights):
    import numpy as np

    if not request.negative_control_repeats:
        return None
    if not controls:
        return dict(
            status="insufficient_control_support", covered_fits=0, total_rows=len(evaluated)
        )
    indices, deltas = (np.concatenate(parts) for parts in zip(*controls, strict=True))
    result = paired_effect(
        deltas,
        groups[indices],
        request.bootstrap_repeats,
        request.interval_level,
        [seed, 9834],
        request.scope,
        weights=weights[indices],
    )
    result.update(covered_fits=len(controls), total_rows=len(evaluated))
    if result["delta_group_mae"] is not None:
        result["signal_check"] = (
            "original_labels_lower_error"
            if result["delta_group_mae"] > 0
            else "review_signal_or_leakage"
        )
    return result


def _fold_stability(pieces, groups, request, seed, weights):
    import numpy as np

    signs = {"positive": 0, "negative": 0, "zero": 0}
    by_fold = []
    single_group = 0
    supported_scores = []
    interval_directions = {"positive": 0, "negative": 0, "includes_zero": 0}
    for fold_index, piece in enumerate(pieces):
        values = group_means(piece.deltas, groups[piece.indices], weights[piece.indices])
        score = None
        interval = None
        interval_status = "insufficient_groups"
        if piece.failure:
            status = "fit_failed"
        elif not len(values):
            status = "no_eligible_groups"
        elif piece.changed is not None and not piece.changed.any():
            status = "no_perturbation_variation"
            interval_status = status
        elif len(values) == 1:
            status = "single_group_descriptive"
            score = float(values[0])
            single_group += 1
        else:
            status = "descriptive"
            summary = paired_effect(
                piece.deltas,
                groups[piece.indices],
                request.bootstrap_repeats,
                request.interval_level,
                [*seed, fold_index],
                request.scope,
                weights=weights[piece.indices],
            )
            score = summary["delta_group_mae"]
            interval = summary["interval"]
            if interval:
                direction = (
                    "positive"
                    if interval["lower"] > 0
                    else "negative"
                    if interval["upper"] < 0
                    else "includes_zero"
                )
                interval_directions[direction] += 1
            interval_status = summary["interval_status"]
            supported_scores.append(score)
            signs["positive" if score > 0 else "negative" if score < 0 else "zero"] += 1
        by_fold.append(
            dict(
                fold=piece.fold,
                groups=len(values),
                rows=len(piece.indices),
                delta_group_mae=score,
                status=status,
                selected=piece.selected,
                interval=interval,
                interval_status=interval_status,
                failure=piece.failure,
                **({"donor_support": piece.donor_support} if piece.donor_support else {}),
            )
        )
    support = sum(signs.values())
    if support < 2:
        agreement = "insufficient_folds"
    elif max(signs.values()) == support:
        agreement = next(sign for sign, count in signs.items() if count == support)
    else:
        agreement = "mixed"
    return dict(
        status=agreement,
        supported_fits=support,
        single_group_fits=single_group,
        min_delta_group_mae=min(supported_scores, default=None),
        max_delta_group_mae=max(supported_scores, default=None),
        descriptive_fold_sd=float(np.std(supported_scores, ddof=1)) if support >= 2 else None,
        interval_directions=interval_directions,
        **signs,
    ), by_fold


def _effect_reports(
    effects, groups, elements, names, unit, request, evaluated, seed, fold_count, weights
):
    import numpy as np

    reports = []
    for index, ((kind, contrast), pieces) in enumerate(sorted(effects.items())):
        positions = np.concatenate([piece.indices for piece in pieces])
        deltas = np.concatenate([piece.deltas for piece in pieces])
        changed = (
            np.concatenate([piece.changed for piece in pieces])
            if kind in {"permutation", "conditional_permutation"}
            else None
        )
        group, element = groups[positions], elements[positions]
        options = (request.bootstrap_repeats, request.interval_level)
        report = paired_effect(
            deltas, group, *options, [seed, index, 0], request.scope, weights=weights[positions]
        )
        strata = []
        for metal_index, metal in enumerate(sorted(set(elements[evaluated]) - {""}), 1):
            mask = element == metal
            result = paired_effect(
                deltas[mask],
                group[mask],
                *options,
                [seed, index, metal_index],
                request.scope,
                weights=weights[positions][mask],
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
        fold_stability, fold_details = _fold_stability(
            pieces, groups, request, [seed, index, 763], weights
        )
        reports.append(
            dict(
                kind=kind,
                features=[names[i] for i in contrast],
                unit=unit,
                **report,
                possible_rows=sum(piece.possible for piece in pieces),
                total_evaluation_rows=len(evaluated),
                covered_fits=len(pieces),
                total_fits=fold_count,
                failed_fits=sum(piece.failure is not None for piece in pieces),
                selected_fits=sum(piece.selected for piece in pieces),
                by_element=strata,
                cross_element_consistency=consistency,
                cross_fold_consistency=fold_stability,
                by_fold=fold_details,
                **(
                    {
                        "conditional_support_scope": "Complete exchangeable groups inside training marginal ranges for model-selected and perturbed columns."
                    }
                    if kind == "conditional_permutation"
                    else {}
                ),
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
