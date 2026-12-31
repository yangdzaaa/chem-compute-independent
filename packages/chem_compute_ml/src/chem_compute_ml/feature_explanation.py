"""Explain a grouped tree regression in one explicitly chosen evaluation scope."""

import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from importlib.metadata import PackageNotFoundError, version
from math import fsum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from chem_compute_ml.feature_explanation_model import (
    EXACT_SHAP_MAX_COLUMNS,
    CandidateExplanation,
    check_held_labels,
    check_portable,
    check_reference,
    evaluations,
    fit_tree_regressor,
    local_contributions,
    local_interactions,
    native_boosting_contributions,
    read_batch,
    tree_shap_contributions,
    tuning_replay,
)
from chem_compute_ml.feature_explanation_output import project_report
from chem_compute_ml.feature_explanation_statistics import (
    block_exchange,
    conditioning_strata,
    correlation_sets,
    error_summary,
    group_error_records,
    group_means,
    paired_effect,
    rank_stability,
)
from chem_compute_ml.grouped_regression import (
    _Record,
    reporting_atomic_numbers,
    training_element_states,
)
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.portable_boosting import FORMATS, booster_version
from chem_compute_ml.portable_forest import versions
from chem_compute_ml.regression_cache import RegressionCache as FeatureExplanationCache

_METHOD = "chem.compute.ml.feature_explanation.v1"
_REVISION = 16
_SHAP_BACKGROUND_LIMIT = 100
_INTERACTION_COLUMN_LIMIT = 16
_INTERACTION_SAMPLE_LIMIT = 16
Holdout = Literal["element", "material_id", "parent_id"]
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
    "cache_scope",
    "expected_analysis_sha256",
    "expected_page_sha256",
    "max_output_bytes",
    "candidate_offset",
    "candidate_limit",
    "local_offset",
    "local_limit",
    "relative_offset",
    "relative_limit",
    "include_ranking_boundary_members",
    "group_error_offset",
    "group_error_limit",
}


class ComparisonTuningReceipt(_Record):
    receipt: dict
    expected_sha256: str = Field(pattern="^[a-f0-9]{64}$")


class FeatureExplanation(_Record):
    operation: Literal["feature_explanation_v1"] = "feature_explanation_v1"
    regression: dict
    scope: Literal["independent_test", "out_of_fold", "training"]
    regression_receipt: dict | None = Field(
        default=None,
        description="Original grouped-regression receipt, required with its independent digest to explain an Optuna-selected fit.",
    )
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
    comparison_holdouts: list[Holdout] = Field(
        default_factory=list,
        max_length=3,
        description="Compare leave-one-category-out fits inside the original training partition.",
    )
    comparison_tuning_receipts: dict[Holdout, ComparisonTuningReceipt] = Field(
        default_factory=dict,
        max_length=3,
        description="Independently pinned training receipts for additional tuned holdout axes.",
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
    local_sample_ids: list[str] = Field(
        default_factory=list, max_length=64,
        description="Samples in the evaluation scope. Native booster replay checks at most 32.",
    )
    local_offset: int = Field(default=0, ge=0, le=64)
    local_limit: int = Field(default=32, ge=1, le=64)
    relative_offset: int = Field(default=0, ge=0, le=512)
    relative_limit: int = Field(default=32, ge=1, le=128)
    local_attribution: Literal["tree_path", "tree_shap", "native_tree_shap"] = "tree_path"
    tree_shap_background: Literal["tree_path_dependent", "training_interventional"] = Field(
        default="tree_path_dependent",
        description="Forest TreeSHAP only. Interventional uses up to 100 rows from the current fit's training partition.",
    )
    background_rows: int = Field(default=_SHAP_BACKGROUND_LIMIT, ge=2, le=_SHAP_BACKGROUND_LIMIT)
    background_comparison_seed: int | None = Field(
        default=None, ge=0, le=4294967295,
        description="Compare a second training-only background at the same size on the same fitted forest.",
    )
    include_shap_interactions: bool = Field(
        default=False,
        description=(
            "Validate pair interactions for up to 16 named local samples and 16 selected "
            "columns per fit. Requires path-dependent SHAP. Candidate rows are excluded."
        ),
    )
    include_group_errors: bool = Field(
        default=False,
        description="Include paged scores by independent connected group for the primary scope.",
    )
    group_error_offset: int = Field(default=0, ge=0, le=20000)
    group_error_limit: int = Field(default=32, ge=1, le=128)
    candidate_explanation: CandidateExplanation | None = None
    candidate_offset: int = Field(default=0, ge=0, le=10000)
    candidate_limit: int = Field(default=32, ge=1, le=128)
    include_ranking_boundary_members: bool = Field(
        default=False,
        description="Include ordered IDs near each top-k boundary. Compact output retains the gap and count.",
    )
    replay_model: bool = False
    compact: bool = True
    detail_fold: int | Literal["train", "test"] | None = Field(
        default=None,
        description="Return membership and effects for this fold of the primary or selected comparison.",
    )
    detail_holdout: Holdout | None = Field(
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
    cache_scope: Literal["process", "cross_process"] = Field(
        default="process",
        description=(
            "Process keeps the bounded in-memory cache. Cross_process stores the immutable "
            "analysis under CHEM_COMPUTE_EVIDENCE_ROOT with an atomic file and lock."
        ),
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
        if self.comparison_tuning_receipts.keys() - set(self.comparison_holdouts):
            raise ValueError("comparison_tuning_receipt_requires_requested_holdout")
        if self.detail_holdout and self.detail_holdout not in self.comparison_holdouts:
            raise ValueError("detail_holdout_requires_matching_comparison")
        if self.conditional_on and not self.permutation_repeats:
            raise ValueError("conditional_effect_requires_permutation_repeats")
        if self.negative_control_repeats and self.scope == "training":
            raise ValueError("negative_control_requires_held_out_evaluation")
        if self.tree_shap_background != "tree_path_dependent" and self.local_attribution != "tree_shap":
            raise ValueError("interventional_background_requires_tree_shap")
        if (self.background_comparison_seed is not None or self.background_rows != _SHAP_BACKGROUND_LIMIT) and (
            self.tree_shap_background != "training_interventional" or not self.local_sample_ids
        ):
            raise ValueError("background_sensitivity_requires_interventional_local_samples")
        if self.include_shap_interactions and (
            self.local_attribution == "tree_path"
            or self.tree_shap_background != "tree_path_dependent"
            or not 0 < len(self.local_sample_ids) <= _INTERACTION_SAMPLE_LIMIT
        ):
            raise ValueError("interactions_require_path_dependent_shap_and_at_most_16_local_samples")
        if self.group_error_offset and not self.include_group_errors:
            raise ValueError("group_error_offset_requires_group_errors")
        if self.expected_regression_receipt_sha256 and self.regression_receipt is None:
            raise ValueError("missing_pinned_regression_receipt")
        if self.expected_artifact_sha256 and (
            not self.replay_model or not (self.regression_receipt or {}).get("artifact")
        ):
            raise ValueError("missing_pinned_portable_artifact")
        if self.candidate_explanation and not (self.replay_model and self.expected_artifact_sha256):
            raise ValueError("candidate_explanation_requires_pinned_final_model")
        if (
            self.candidate_explanation
            and self.candidate_explanation.ranking
            and self.scope != "training"
        ):
            raise ValueError("candidate_ranking_requires_training_scope")
        return self


_CACHE = FeatureExplanationCache()


class _CrossProcessExplanationCache:
    """Small evidence-root cache for immutable analysis results.

    Entries are keyed by the analysis digest and written atomically while a
    process-shared advisory lock is held. Pages remain projections of the
    cached analysis and are checked by the caller's page digest.
    """

    _MAX_BYTES = 16 * 1024 * 1024

    def __init__(self, evidence_root):
        if not evidence_root:
            raise ValueError("cross_process_cache_requires_evidence_root")
        self._directory = Path(evidence_root) / ".chem-ml-feature-explanations"
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        mode = self._directory.lstat()
        if self._directory.is_symlink() or mode.st_uid != os.getuid() or mode.st_mode & 0o077:
            raise ValueError("cross_process_cache_requires_private_directory")

    def resolve(self, key, compute, policy):
        import fcntl

        if policy == "bypass":
            result = compute()
            return result, digest(result), "bypassed"
        # A fixed number of locks keeps unrelated cold analyses independent and
        # bounds lock files even when a process is interrupted.
        path = self._directory / f"{key}.json"
        lock_path = self._directory / f".{key[0]}.lock"
        with os.fdopen(os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "rb") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if policy in {"refresh", "discard"}:
                path.unlink(missing_ok=True)
            if policy == "use":
                try:
                    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as saved:
                        payload = saved.read(self._MAX_BYTES + 1)
                    if len(payload) > self._MAX_BYTES:
                        raise ValueError("cached_feature_explanation_too_large")
                    entry = json.loads(payload)
                    result = entry["result"]
                    checksum = digest(result)
                    if (
                        not isinstance(result, dict) or entry["key"] != key
                        or entry["sha256"] != checksum or result.get("method_revision") != _REVISION
                    ):
                        raise ValueError("cached_feature_explanation_invalid_shape")
                    return result, checksum, "cross_process_hit"
                except (OSError, KeyError, TypeError, ValueError):
                    path.unlink(missing_ok=True)
            for stale in self._directory.glob(f".{key[0]}-*.tmp"):
                stale.unlink(missing_ok=True)
            result = compute()
            checksum = digest(result)
            if policy == "discard":
                return result, checksum, "discarded"
            multi = (((result.get("portable_replay") or {}).get("candidates") or {})
                     .get("multi_model_ranking") or {})
            if multi.get("failed_models"):
                return result, checksum, "partial_not_retained"
            entry = dict(key=key, sha256=checksum, result=result)
            payload = json.dumps(entry, allow_nan=False, separators=(",", ":")).encode()
            if len(payload) > self._MAX_BYTES:
                return result, checksum, "result_too_large"
            fd, name = tempfile.mkstemp(prefix=f".{key[0]}-", suffix=".tmp", dir=self._directory)
            temporary = Path(name)
            try:
                with os.fdopen(fd, "wb") as pending:
                    pending.write(payload)
                os.replace(temporary, path)
                retained = sorted(
                    self._directory.glob(f"{key[0]}*.json"), key=lambda item: item.lstat().st_mtime_ns,
                    reverse=True,
                )
                for old in retained[2:]:
                    old.unlink(missing_ok=True)
            finally:
                temporary.unlink(missing_ok=True)
            return result, checksum, "cross_process_miss"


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
    return explain_grouped_regression_run(raw, cache=cache)[0]


def explain_grouped_regression_run(raw, *, cache=None):
    """Keep the actual per-call refit flag out of the stable report and page hashes."""
    request = FeatureExplanation.model_validate(raw)
    runtime = dict(**versions(), scipy=version("scipy"), pydantic=version("pydantic"))
    # Include actual symbol availability in cross-process cache identity.
    try:
        runtime["ase"] = version("ase") if reporting_atomic_numbers() else None
    except PackageNotFoundError:
        runtime["ase"] = "unversioned"
    family = request.regression.get("model_family")
    if request.local_attribution == "tree_shap" or (
        request.include_shap_interactions and family == "lightgbm"
    ):
        try:
            runtime["shap_distribution"] = version("shap")
        except PackageNotFoundError:
            runtime["shap_distribution"] = None
    if isinstance(family, str) and family in FORMATS:
        runtime[family] = booster_version(family)
    if request.candidate_explanation and request.candidate_explanation.multi_model_ranking:
        for objective in request.candidate_explanation.multi_model_ranking.models:
            backend = objective.artifact.get("model_family")
            if isinstance(backend, str) and backend in FORMATS and backend not in runtime:
                try:
                    runtime[backend] = booster_version(backend)
                except ValueError:
                    runtime[backend] = None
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
    if cache is None:
        cache = (
            _CrossProcessExplanationCache(os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT"))
            if request.cache_scope == "cross_process" and request.cache_policy != "bypass"
            else _CACHE
        )
    key = digest([_METHOD, _REVISION, runtime, analysis_request_sha])
    refitted = False

    def compute():
        nonlocal refitted
        refitted = True
        return _analyse(request, runtime, analysis_request_sha)

    result, analysis_sha, cache_status = cache.resolve(key, compute, request.cache_policy)
    return project_report(result, request, input_sha, analysis_sha, cache_status), refitted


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
    correlation_cost = columns**2 if automatic or (
        request.correlation_threshold is not None and request.local_sample_ids
    ) else 0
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
        count = len(candidate.sample_ids())
        estimated += count * batch.trees * 4
        if batch.model_family != "random_forest":
            estimated += count * batch.trees * len(plans[0].train) * columns
        if candidate.multi_model_ranking:
            objectives = candidate.multi_model_ranking.models
            estimated += count * sum(
                sum(map(len, objective.artifact.get("trees") or ()))
                if isinstance(objective.artifact.get("trees"), list)
                and all(isinstance(tree, list) for tree in objective.artifact["trees"]) else 256
                for objective in objectives
            )
            if len(objectives) > 2:
                estimated += count * count * len(objectives)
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

    batch, matrix, values, targets, groups, labels = read_batch(
        request.regression, request.regression_receipt
    )
    forest = batch.model_family == "random_forest"
    allowed_attributions = {"tree_path", "tree_shap"} if forest else {"native_tree_shap"}
    if request.local_sample_ids and request.local_attribution not in allowed_attributions:
        raise ValueError("local_attribution_incompatible_with_model_family")
    if request.include_shap_interactions and (
        batch.select_k or len(batch.features)
    ) > _INTERACTION_COLUMN_LIMIT:
        raise ValueError("interaction_column_limit: select at most 16 columns in training")
    if not forest and request.candidate_explanation and len(request.candidate_explanation.sample_ids()) > 32:
        raise ValueError("native_replay_maximum_32_candidate_samples")
    if not forest and request.replay_model and len(request.local_sample_ids) > 32:
        raise ValueError("native_replay_maximum_32_local_samples")
    columns = [column.name for column in batch.features]
    contrasts = _contrasts(request, columns)
    conditional = request.conditional_on
    if len(set(conditional)) != len(conditional) or not set(conditional) <= set(columns):
        raise ValueError("unknown_or_duplicate_conditioning_feature")
    condition_indices = [columns.index(feature) for feature in conditional]
    primary = evaluations(batch, groups, request.scope)
    tuning = tuning_replay(
        batch, groups, request.scope, request.regression_receipt,
        request.expected_regression_receipt_sha256, primary,
    )
    evaluated_ids = {batch.rows[i].sample_id for plan in primary for i in plan.held}
    unused_weights = request.evaluation_weights.keys() - evaluated_ids
    if unused_weights:
        raise ValueError(f"evaluation_weights_out_of_scope: {sorted(unused_weights)[:5]}")
    weights = np.array([request.evaluation_weights.get(row.sample_id, 1.0) for row in batch.rows])
    comparisons = {}
    blocked = {}
    comparison_request = request.model_copy(update={
        "regression_receipt": None, "include_group_errors": False,
    })
    if request.comparison_tuning_receipts and (
        not tuning or batch.leave_out_by in request.comparison_tuning_receipts
    ):
        raise ValueError("comparison_tuning_receipts_require_additional_tuned_holdouts")
    for category in request.comparison_holdouts:
        if category == batch.leave_out_by:
            comparisons[category] = (primary, request, tuning)
            continue
        try:
            plans = evaluations(batch, groups, request.scope, comparison=category)
            scoped_request, scoped_tuning = comparison_request, None
            if tuning:
                pinned = request.comparison_tuning_receipts.get(category)
                if pinned is None:
                    raise ValueError("tuned_comparison_requires_its_own_pinned_regression_receipt")
                if digest(pinned.receipt) != pinned.expected_sha256:
                    raise ValueError("comparison_tuning_receipt_digest_mismatch")
                scoped_regression = dict(request.regression, leave_out_by=category, folds=None)
                scoped_batch, *_ = read_batch(scoped_regression, pinned.receipt)
                if scoped_batch != batch.model_copy(update={"leave_out_by": category, "folds": None}):
                    raise ValueError("comparison_tuning_receipt_row_order_drift")
                scoped_tuning = tuning_replay(
                    scoped_batch, groups, request.scope, pinned.receipt, pinned.expected_sha256, plans
                )
                scoped_request = comparison_request.model_copy(update={
                    "regression": scoped_regression, "regression_receipt": pinned.receipt,
                })
            comparisons[category] = (plans, scoped_request, scoped_tuning)
        except ValueError as exc:
            blocked[category] = dict(status="blocked", reason=str(exc).split("\n", 1)[0])
    budget = _work_budget(batch, request, primary, len(contrasts), len(columns))
    for category, (plans, scoped_request, _) in comparisons.items():
        if category == batch.leave_out_by:
            continue
        extra = _work_budget(batch, scoped_request, plans, len(contrasts), len(columns))
        for key in ("estimated_work", "max_fit_count"):
            budget[key] += extra[key]
    if budget["estimated_work"] > request.max_work:
        raise ValueError(
            f"explanation_budget_exceeded: estimate={budget['estimated_work']}, max_work={request.max_work}"
        )

    inputs = (batch, values, targets, groups, columns, contrasts, condition_indices, weights)
    result = _evaluate(
        request, primary, inputs, leave_out_by=batch.leave_out_by, matrix=matrix, budget=budget,
        tuning=tuning,
    )
    local_comparisons = {}
    for category, (plans, scoped_request, scoped_tuning) in comparisons.items():
        if category == batch.leave_out_by:
            section = result
        else:
            try:
                section = _evaluate(
                    scoped_request, plans, inputs, leave_out_by=category, matrix=None, budget=budget,
                    tuning=scoped_tuning,
                )
            except ValueError as exc:
                if not scoped_tuning:
                    raise
                blocked[category] = dict(status="blocked", reason=str(exc).split("\n", 1)[0])
                continue
        summary = {
            key: section[key] for key in ("metrics", "fold_reports", "effects", "negative_control")
        }
        summary.update(status="descriptive", evaluation_scope=request.scope, holdout_by=category)
        blocked[category] = summary
        if category != batch.leave_out_by:
            local_comparisons[category] = section["local"]
    _compare_local(result["local"], local_comparisons, result["fold_reports"], blocked)
    result["ranking_stability"] = rank_stability(result["effects"], blocked)
    result.update(
        runtime=runtime,
        analysis_request_sha256=input_sha,
        budget=budget,
        holdout_comparisons=blocked,
        method_revision=_REVISION,
    )
    result["explanation_stability"] = _stability_summary(result, batch, groups, request)
    result["methods"]["local_attribution"] = request.local_attribution
    if tuning:
        result["methods"]["model_tuning"] = (
            "Replay the selected hyperparameters from the pinned receipt for each fit. "
            "The tuning score averages row MAE across the group-isolated inner folds. "
            "If feature selection was enabled, its columns were selected on the outer training partition. "
            "Ablation, negative controls and candidate ranking keep these parameters fixed."
        )
    result["methods"]["local_joint_contributions"] = (
        "Sum of individual fitted-model contributions over each descriptor group. "
        "Overlapping groups are separate views of the same contributions."
    )
    if labels is not None:
        result["label_provenance"] = labels
    return result


def _stability_summary(result, batch, groups, request):
    local = result.get("local", [])
    backgrounds = [row["background"] for row in local if row.get("background")]
    diagnostics = [
        fold.get("feature_diagnostics", {})
        for fold in result.get("fold_reports", [])
        if fold.get("feature_diagnostics")
    ]
    outside_marginal = [
        fold.get("descriptor_support", {}).get("outside_marginal_rows", 0)
        for fold in result.get("fold_reports", [])
    ]
    outside_selected = [
        fold.get("descriptor_support", {}).get("outside_selected_marginal_rows", 0)
        for fold in result.get("fold_reports", [])
    ]
    fold_training = [
        set(fold.get("training_ids", []))
        for fold in result.get("fold_reports", [])
        if fold.get("training_ids")
    ]
    fold_evaluation = [
        set(fold.get("evaluation_ids", []))
        for fold in result.get("fold_reports", [])
        if fold.get("evaluation_ids")
    ]
    by_sample = dict(zip((row.sample_id for row in batch.rows), groups.tolist(), strict=True))
    evaluation_groups = {by_sample[sample] for members in fold_evaluation for sample in members}
    return dict(
        scope=request.scope,
        claim_ceiling="fitted_model_behavior",
        causal_interpretation="not_assessed",
        model_seed=result.get("estimator", {}).get("seed"),
        model_seed_binding="regression_request",
        background=dict(
            scopes=sorted({item.get("baseline_scope") for item in local if item.get("baseline_scope")}),
            rows=sorted({item["rows"] for item in backgrounds if "rows" in item}),
            groups=sorted({item["groups"] for item in backgrounds if "groups" in item}),
            sample_ids_sha256=sorted({
                item["sample_ids_sha256"]
                for item in backgrounds
                if item.get("sample_ids_sha256")
            }),
            selection="training-fold rows selected by seed and sample ID digest when interventional",
        ),
        feature_diagnostics=dict(
            constant=sorted({name for item in diagnostics for name in item.get("constant", [])}),
            duplicate_sets=[list(group) for group in sorted({
                tuple(group)
                for item in diagnostics
                for group in item.get("duplicate_sets", [])
            })],
            correlation_sets=[list(group) for group in sorted({
                tuple(group)
                for fold in result["fold_reports"]
                for group in fold["correlation_sets"]
            })],
            basis="training partition in each fit",
        ),
        distribution_drift=dict(
            fold_outside_marginal_rows=outside_marginal,
            fold_outside_selected_rows=outside_selected,
            local_outside_rows=sum(bool(row.get("outside_features")) for row in local),
            local_rows=len(local),
            criterion="held-out values outside each fit's training marginal range",
        ),
        blind_group_difference=dict(
            evaluated_groups=len(evaluation_groups),
            fold_training_group_overlap=[
                len({by_sample[sample] for sample in left} & {by_sample[sample] for sample in right})
                for left, right in zip(fold_training, fold_evaluation, strict=False)
            ],
            holdout_axes={
                name: section.get("status", "descriptive")
                for name, section in result.get("holdout_comparisons", {}).items()
            },
            by_element=result.get("metrics", {}).get("by_element", {}),
        ),
        resampling=dict(
            effect_intervals="connected-group bootstrap conditional on fitted models and realized donors",
        ),
    )


def _compare_local(locals_, comparisons, primary_folds, holdouts):
    indexed = {
        axis: {row["sample_id"]: row for row in records} for axis, records in comparisons.items()
    }
    local_folds = {row["fold"] for row in locals_}
    primary = {
        fold["fold"]: set(fold["training_ids"]) for fold in primary_folds
        if fold["fold"] in local_folds
    }
    alternate = {
        axis: {
            fold["fold"]: set(fold["training_ids"]) for fold in holdouts[axis]["fold_reports"]
            if fold["fold"] in used
        }
        for axis, records in comparisons.items()
        if (used := {row["fold"] for row in records})
    }
    overlap = {}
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
            fold_pair = (axis, local["fold"], record["fold"])
            if fold_pair not in overlap:
                fit_a, fit_b = primary[local["fold"]], alternate[axis][record["fold"]]
                overlap[fold_pair] = dict(
                    primary_rows=len(fit_a), comparison_rows=len(fit_b),
                    shared_rows=len(fit_a & fit_b),
                )
            paths[axis] = dict(
                status="compared",
                fold=record["fold"],
                prediction=record["prediction"],
                prediction_delta=record["prediction"] - local["prediction"],
                baseline_delta=record["baseline"] - local["baseline"],
                baseline_scope=record.get("baseline_scope"),
                background=record.get("background"),
                training_overlap=overlap[fold_pair],
                element_support=record["element_support"],
                max_contribution_delta=max(abs(left[name] - right[name]) for name in left),
                total_absolute_contribution_delta=fsum(abs(left[name] - right[name]) for name in left),
                sign_reversals=[
                    name
                    for name in left
                    if (left[name] > tolerance and right[name] < -tolerance)
                    or (left[name] < -tolerance and right[name] > tolerance)
                ],
            )
        if paths:
            local["holdout_stability"] = paths


def _evaluate(request, plans, inputs, *, leave_out_by, matrix, budget, tuning=None):
    import numpy as np

    atomic_numbers = reporting_atomic_numbers()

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
    if request.local_attribution != "tree_path" and not local_ids:
        raise ValueError(f"{request.local_attribution}_requires_local_sample_ids")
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
    group_folds = {}
    prediction_checks = 0
    portable = None
    background_keys = (
        [digest([batch.seed, row.sample_id]) for row in rows]
        if request.tree_shap_background == "training_interventional" else None
    )
    for fold, plan in enumerate(plans):
        if request.include_group_errors:
            group_folds.update(dict.fromkeys(groups[plan.held].tolist(), plan.name))
        selection = tuning.get(plan.name) if tuning else None
        params = selection["parameters"] if selection else None
        model, selected = fit_tree_regressor(
            batch, values[plan.train], targets[plan.train], range(len(names)), params=params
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
            and (request.permutation_repeats or request.ablate or local_ids)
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
            params=params,
        )
        control = None
        if request.negative_control_repeats:
            control, control_errors = _negative_control(
                request, batch, plan, fold, groups, values, targets, losses, weights,
                params=params,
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
            feature_diagnostics=_feature_diagnostics(values[plan.train], names, batch.model_family),
            exchange=exchange.coverage,
        )
        if request.scope != "training":
            fold_report["descriptor_support"] = dict(
                evaluated_rows=len(held_rows),
                outside_marginal_rows=int(outside[plan.held].any(axis=1).sum()),
                outside_selected_marginal_rows=int(outside_selected[plan.held].sum()),
                scope="Training marginal ranges for this fold.",
            )
        if request.scope == "out_of_fold" and leave_out_by:
            fold_report["held_out_category"] = getattr(held_rows[0], leave_out_by)
        if conditioning is not None:
            fold_report.update(
                conditional_exchange=conditional_exchange.coverage,
                conditioning_bins=dict(zip(request.conditional_on, conditioning, strict=True)),
            )
        if control is not None:
            fold_report["negative_control"] = control
        if selection is not None:
            fold_report["tuning_replay"] = selection
        fold_report.update(
            training_ids=[rows[i].sample_id for i in plan.train],
            evaluation_ids=[row.sample_id for row in held_rows],
        )
        fold_reports.append(fold_report)
        local_indices = [index for index in plan.held if rows[index].sample_id in local_ids]
        element_counts = Counter()
        element_groups = defaultdict(set)
        if local_indices:
            for index in plan.train:
                element = rows[index].element
                element_counts[element] += 1
                element_groups[element].add(groups[index])
            states = training_element_states(element_counts, atomic_numbers)
        background_evidence = None
        if local_indices and request.local_attribution == "native_tree_shap":
            work = len(local_indices) * batch.trees * len(plan.train) * len(selected)
            _charge_shap_work(budget, work, "native_tree_shap_work")
            attributions = native_boosting_contributions(
                model, batch.model_family, values[local_indices], selected, predictions[local_indices]
            )
        elif local_indices and request.local_attribution == "tree_shap":
            background = None
            if background_keys is not None:
                # Rank IDs independently of labels, feature values and input order.
                chosen = nsmallest(request.background_rows, plan.train, key=background_keys.__getitem__)
                background = values[np.ix_(chosen, selected)].astype(np.float32)
                background_ids = [rows[i].sample_id for i in chosen]
                background_evidence = dict(
                    rows=len(chosen),
                    groups=len(set(groups[chosen])),
                    sample_ids_sha256=digest(background_ids),
                    selected_values_sha256=digest(background.tolist()),
                    precision="float32",
                    selection="training rows in seed-and-ID digest order; uniform row weights",
                    limit=request.background_rows,
                )
            work = len(local_indices) * int(sum(
                tree.get_n_leaves() * max(1, tree.get_depth()) ** 2
                for tree in model.estimators_
            ))
            if background is not None:
                work *= len(background)
                if len(selected) <= EXACT_SHAP_MAX_COLUMNS:
                    work += len(local_indices) * len(background) * (2 ** len(selected)) * int(sum(
                        max(1, tree.get_depth()) for tree in model.estimators_
                    ))
            _charge_shap_work(budget, work, "tree_shap_work")
            attributions = tree_shap_contributions(
                model,
                values[local_indices],
                selected,
                predictions[local_indices],
                background=background,
            )
            if request.background_comparison_seed is not None:
                _compare_background(
                    request, plan, inputs, selected, model, local_indices, predictions,
                    attributions, chosen, budget, work,
                )
        else:
            attributions = [
                local_contributions(model, values[index], selected, predictions[index])
                for index in local_indices
            ]
        if request.include_shap_interactions and local_indices:
            _charge_shap_work(
                budget, work * len(selected), "tree_shap_interaction_work",
            )
            interactions = local_interactions(
                model, batch.model_family, values[local_indices], selected, names, attributions
            )
            for details, interaction in zip(attributions, interactions, strict=True):
                details["shap_interactions"] = interaction
        for index, details in zip(local_indices, attributions, strict=True):
            contributions = details["contributions"]
            contrasts = sorted(group for group in declared | automatic if len(group) > 1)
            if contrasts:
                details["joint_contributions"] = [
                    dict(features=[names[j] for j in group],
                         contribution_sum=fsum(contributions[j] for j in group))
                    for group in contrasts
                ]
            details["contributions"] = dict(zip(names, contributions, strict=True))
            if request.local_attribution == "tree_shap" and batch.model_family == "random_forest":
                details["method"] = "tree_shap"
            if background_evidence is not None:
                details["background"] = background_evidence
            state = states.get(rows[index].element)
            local.append(dict(
                sample_id=rows[index].sample_id,
                group=groups[index].item(),
                element=rows[index].element,
                element_support=dict(
                    training_rows=element_counts[rows[index].element] if state else None,
                    training_groups=len(element_groups[rows[index].element]) if state else None,
                    status={"seen": "represented_in_fit", "unseen": "unseen_in_fit"}.get(state, "unknown"),
                ),
                fold=plan.name,
                unit=batch.target.unit,
                outside_features=[names[i] for i in np.flatnonzero(outside[index])],
                outside_selected_features=[names[i] for i in selected if outside[index, i]],
                **details,
            ))
        if request.replay_model:

            def ranking_fit(
                ranking, vectors, predictions, train_indices=plan.train,
                training_median=baseline, params=params, selected=selected,
            ):
                families = ranking.feature_families or {"": ranking.removed_features}
                if any(set(columns) - set(names) for columns in families.values()):
                    raise ValueError("invalid_candidate_ranking_removed_features")
                candidate_values = None
                train_values, train_targets = values[train_indices], targets[train_indices]
                alternates, fits = {}, {}
                used_names = {names[index] for index in selected}
                for family, columns in families.items():
                    removed = set(columns)
                    fits[family] = False
                    if not vectors or removed.isdisjoint(used_names):
                        alternates[family] = predictions
                        continue
                    kept = [index for index, name in enumerate(names) if name not in removed]
                    if kept:
                        if candidate_values is None:
                            candidate_values = np.asarray(list(vectors.values()))
                        reduced, selected_kept = fit_tree_regressor(
                            batch, train_values, train_targets, kept, params=params
                        )
                        alternate = reduced.predict(candidate_values[:, selected_kept])
                        fits[family] = True
                    else:
                        alternate = [training_median] * len(vectors)
                    alternates[family] = dict(zip(vectors, map(float, alternate), strict=True))
                return alternates, (
                    request.bootstrap_repeats,
                    request.interval_level,
                    batch.seed,
                ), fits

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
                cache_policy=request.cache_policy,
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
    result = dict(
        schema_version=_METHOD,
        regression_request_sha256=digest(batch.model_dump(mode="json")),
        evaluation_scope=request.scope,
        estimator=dict(name=type(model).__name__, family=batch.model_family,
                       trees=batch.trees, seed=batch.seed, threads=1),
        scope_evidence=dict(
            source_kind=request.source_kind,
            source_kind_basis="caller_declaration",
            input_preparation=request.feature_preparation,
            independent_group_identity="connected material, parent and rotation identifiers",
            reference_prediction_rows_checked=prediction_checks,
            reference_prediction_status=(
                "not_supplied" if reference is None else "matched" if prediction_checks else "unavailable"
            ),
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
            local="signed fitted-model contributions in target units with a method-specific baseline",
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
    if request.include_shap_interactions:
        result["methods"]["shap_interactions"] = (
            "Symmetric tree-path interactions in target units. Each reported pair is one "
            "off-diagonal entry. Count it twice when summing with the diagonal and baseline. "
            "Interactions describe the fitted model."
        )
    if request.include_group_errors:
        result["group_errors"] = dict(
            unit=batch.target.unit,
            weighting="within-group sample weights",
            records=group_error_records(
                predictions[evaluated] - targets[evaluated],
                baseline_errors,
                eval_groups,
                weights[evaluated],
                outside_selected[evaluated],
                exact_overlap[evaluated] if request.scope != "training" else None,
                group_folds,
            ),
        )
    return result


def _compare_background(
    request, plan, inputs, selected, model, indices, predictions, attributions, chosen, budget, work
):
    import numpy as np

    batch, values, _, groups, names, *_ = inputs
    seed = request.background_comparison_seed
    alternate = nsmallest(
        request.background_rows, plan.train, key=lambda i: digest([seed, batch.rows[i].sample_id]),
    )
    differences = set(chosen).symmetric_difference(alternate)
    samples = [batch.rows[i].sample_id for i in alternate]
    report = dict(
        seed=seed, status="same_membership" if not differences else "compared",
        rows=len(alternate), groups=len(set(groups[alternate])),
        shared_rows=len(alternate) - len(differences) // 2,
        sample_ids_sha256=digest(samples),
    )
    if not differences:
        for details in attributions:
            details["background_sensitivity"] = report
        return
    _charge_shap_work(budget, work, "tree_shap_background_comparison_work")
    background = values[np.ix_(alternate, selected)].astype(np.float32)
    comparison = tree_shap_contributions(
        model, values[indices], selected, predictions[indices], background=background,
    )
    for original, revised in zip(attributions, comparison, strict=True):
        changes = np.asarray(revised["contributions"]) - original["contributions"]
        baseline = revised["baseline"] - original["baseline"]
        original["background_sensitivity"] = dict(
            report, baseline_delta=baseline, contribution_delta=dict(zip(names, changes.tolist(), strict=True)),
            max_abs_contribution_delta=float(np.max(np.abs(changes))),
            selected_values_sha256=digest(background.tolist()),
            additivity_residual=fsum([baseline, *changes]),
            additivity_tolerance=original["additivity_tolerance"] + revised["additivity_tolerance"],
        )


def _charge_shap_work(budget, work, counter):
    remaining = budget["max_work"] - budget["estimated_work"]
    if work > remaining:
        raise ValueError(
            f"explanation_shap_budget_exceeded: estimated_tree_work={work}, "
            f"remaining={remaining}; select fewer local_sample_ids"
        )
    budget["estimated_work"] += work
    budget[counter] = budget.get(counter, 0) + work


def _feature_diagnostics(values, names, family):
    import numpy as np

    # LightGBM's numeric interface retains double precision. Signed zero is identical.
    precision = "float64" if family == "lightgbm" else "float32"
    effective = values.astype(precision)
    effective[effective == 0] = 0
    constant = np.all(effective == effective[0], axis=0)
    groups = defaultdict(list)
    for index, column in enumerate(effective.T):
        if not constant[index]:
            groups[column.tobytes()].append(names[index])
    return dict(
        constant=[name for name, same in zip(names, constant, strict=True) if same],
        duplicate_sets=[group for group in groups.values() if len(group) > 1],
        precision="forest_float32" if family == "random_forest" else precision,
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
    *,
    params=None,
):
    import numpy as np

    held_x, held_y = values[plan.held], targets[plan.held]
    original_model_input = held_x[:, selected]
    model_positions = {column: position for position, column in enumerate(selected)}
    available = set(range(values.shape[1]))
    precision = np.float64 if batch.model_family == "lightgbm" else np.float32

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
            original = held_x[:, contrast].astype(precision, copy=False)
            for order, weight in orders:
                donors = held_x[np.ix_(order, contrast)]
                changed |= np.any(donors.astype(precision, copy=False) != original, axis=1)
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
                    reduced, kept = fit_tree_regressor(
                        batch, values[plan.train], targets[plan.train], columns, params=params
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


def _negative_control(
    request, batch, plan, fold, groups, values, targets, losses, weights, *, params=None
):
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
        control, kept = fit_tree_regressor(
            batch, train_x, shuffled, range(values.shape[1]), negative_control=True, params=params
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
