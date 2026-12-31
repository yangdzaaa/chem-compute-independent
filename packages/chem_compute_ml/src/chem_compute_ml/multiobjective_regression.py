"""Train and acquire material candidates with several measured responses."""

from collections import Counter
from math import isfinite
from types import SimpleNamespace
from typing import ClassVar, Literal

from pydantic import Field, model_validator

from chem_compute_ml.acquisition_continuation import AcquisitionContinuation, NextRound, next_round
from chem_compute_ml.candidate_eligibility import ExactIdentifier
from chem_compute_ml.grouped_regression import (
    GroupedRegression,
    TuningInterrupted,
    _check_groups,
    _Record,
    grouped_regression,
    timestamp,
)
from chem_compute_ml.matrix_regression import (
    DescriptorMatrix,
    MatrixRegression,
    convert,
    digest,
    electronic_features,
)
from chem_compute_ml.portable_forest import IntervalContext, PredictGrouped, _predict
from chem_compute_ml.regression_acquisition import (
    MULTIOBJECTIVE_METHODS,
    AcquisitionConstraints,
    AcquisitionRow,
    FeedbackOutcome,
    _check_feedback_budget,
    _pareto_ranks,
    feedback_choices,
    multiobjective_bayesian,
    propose,
)
from chem_compute_ml.regression_cache import RegressionCache
from chem_compute_ml.split_calibration import components

_IDENTITY = (
    "sample_id", "source_sha256", "task_id", "values", "material_id", "parent_id",
    "rotation_group", "split", "element", "species", "material_class",
)
_HASH = r"^[a-f0-9]{64}$"
_CACHE = RegressionCache()


class MultiobjectiveFeedback(_Record):
    next_round: NextRound | None = Field(default=None, exclude_if=lambda value: value is None)
    plan: dict
    expected_plan_sha256: str = Field(pattern=_HASH)
    outcomes: dict[str, list[FeedbackOutcome]] = Field(default_factory=dict)
    new_batches: dict[str, int] = Field(default_factory=dict)
    previous: "MultiobjectiveFeedback | None" = None


class MultiobjectiveFit(_Record):
    operation: Literal["multiobjective_matrix_v1"]
    targets: list[MatrixRegression] = Field(min_length=2, max_length=4)
    feedback: MultiobjectiveFeedback | None = None
    detail: bool = False
    blind_objectives: dict[str, Literal["minimize", "maximize"]] = Field(default_factory=dict)


class MultiobjectiveTuningInterrupted(TuningInterrupted):
    def __init__(self, target, cause):
        super().__init__(cause.checkpoint, cause.work, str(cause))
        self.target = target


class Objective(_Record):
    direction: Literal["minimize", "maximize"]
    score: Literal["point", "conservative"] = "point"
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def ordered_bounds(self):
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("multiobjective_reversed_bounds")
        return self


class MultiobjectiveBayesian(_Record):
    reference_point: dict[str, float]
    seed: int = Field(ge=0, le=2**32 - 1)
    length_scale: float = Field(default=0.5, gt=0, le=10)
    noise_variance: float = Field(default=0.01, ge=1e-5, le=1)
    mc_samples: Literal[16, 32, 64, 128] = 32


class MultiobjectiveSelection(_Record):
    rows: list[AcquisitionRow] = Field(min_length=1, max_length=10000)
    count: int = Field(ge=1, le=128)
    budget: int = Field(ge=1)
    cost_unit: ExactIdentifier
    continuation: AcquisitionContinuation | None = Field(default=None, exclude_if=lambda value: value is None)
    exclude_candidates: list[ExactIdentifier] = Field(default_factory=list, exclude_if=lambda value: not value)
    manual_sample_ids: list[ExactIdentifier] = Field(
        default_factory=list, min_length=1, exclude_if=lambda value: not value,
        description="Exact ordered choices this round only; no automatic additions or substitutions.",
    )
    diversity_weight: float = Field(ge=0, le=1)
    outside: Literal["explore", "exclude"]
    predicted_at: str | None = None
    max_cost: int | None = Field(default=None, ge=1)
    include_cost_in_front: bool = False
    front_verification: Literal["botorch", "optuna"] | None = None
    front_mode: Literal["ids", "summary"] = Field(default="ids", exclude_if=lambda value: value == "ids")
    objectives: dict[str, Objective]
    bayesian: MultiobjectiveBayesian | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def check_limits(self):
        if self.front_verification and len(self.rows) > 512:
            raise ValueError("acquisition_external_front_maximum_512_rows")
        if self.include_cost_in_front and any(row.cost > 2**53 for row in self.rows):
            raise ValueError("acquisition_pareto_cost_exceeds_exact_float_range")
        if self.bayesian:
            if self.bayesian.reference_point.keys() != self.objectives.keys():
                raise ValueError("multiobjective_bayesian_reference_targets_mismatch")
            if len(self.rows) > 512 or self.count > 16:
                raise ValueError("multiobjective_bayesian_maximum_512_rows_and_16_selections")
            if any(row.cost > 2**53 for row in self.rows):
                raise ValueError("acquisition_bayesian_cost_exceeds_exact_float_range")
        return self

    @property
    def constraints(self):
        return AcquisitionConstraints(max_cost=self.max_cost) if self.max_cost is not None else None

    selection_mode: ClassVar[str] = "pareto"


class MultiobjectivePredict(_Record):
    operation: Literal["predict_multiobjective_v1"]
    bundle: dict
    expected_bundle_sha256: str = Field(pattern=_HASH)
    feature_matrix: DescriptorMatrix
    dataset: dict | None = None
    selection: MultiobjectiveSelection
    interval_contexts: dict[str, dict[str, IntervalContext]] = Field(default_factory=dict)
    page_offset: int = Field(default=0, ge=0)
    page_size: int = Field(default=64, ge=1, le=512)
    expected_plan_sha256: str | None = Field(default=None, pattern=_HASH)
    compact: bool = True
    cache_policy: Literal["bypass", "use", "refresh", "discard"] = "bypass"
    disagreement: "Disagreement | None" = None


class ModelReference(_Record):
    artifact: dict
    sha256: str = Field(pattern=_HASH)


class Disagreement(_Record):
    target: str
    comparison: ModelReference


def _identity(rows):
    return {
        row.sample_id: {
            **{key: getattr(row, key) for key in _IDENTITY},
            **({"structure_sha256": row.structure_sha256} if row.structure_sha256 else {}),
        }
        for row in rows
    }


def _objective_feedback(feedback, units):
    names = set(units)
    plan = {key: value for key, value in feedback.plan.items() if key != "plan_sha256"}
    if (
        plan.get("method") not in MULTIOBJECTIVE_METHODS
        or digest(plan) != feedback.expected_plan_sha256
        or feedback.plan.get("plan_sha256") != feedback.expected_plan_sha256
        or not isinstance(plan.get("targets"), dict)
        or set(plan["targets"]) != names
        or plan.get("units") != units
        or set(feedback.outcomes) - names
        or set(feedback.new_batches) - names
    ):
        raise ValueError("multiobjective_feedback_plan_mismatch")
    _check_feedback_budget(plan, MultiobjectiveSelection, previous=feedback.previous)
    parameters = plan["parameters"]
    proofs = plan["targets"]
    if (
        set(parameters["objectives"]) != names or "predicted_at" not in parameters
        or any(
            not isinstance(proof, dict)
            or set(proof) != {"parent_request_sha256", "artifact_sha256", "dataset_sha256"}
            for proof in proofs.values()
        )
        or any(
            plan.get(field) != digest({key: proof[field] for key, proof in proofs.items()})
            for field in ("parent_request_sha256", "dataset_sha256")
        )
    ):
        raise ValueError("multiobjective_feedback_plan_mismatch")
    projected = {}
    previous = _objective_feedback(feedback.previous, units) if feedback.previous else {}
    for key in sorted(names):
        proof = proofs[key]
        batch_count = feedback.new_batches.get(key, 0)
        target_outcomes = feedback.outcomes.get(key, [])
        choices, late = feedback_choices(feedback, key)
        if batch_count < 0 or len(target_outcomes) > len(choices):
            raise ValueError(f"multiobjective_invalid_target_feedback:{key}")
        target_plan = dict(
            method=plan["method"], parameters={"predicted_at": plan["parameters"]["predicted_at"]},
            selected=list(choices.values()), **proof,
            **({"late_from_plan": late} if late else {}),
        )
        checksum = digest(target_plan)
        projected[key] = dict(
            plan=target_plan | {"plan_sha256": checksum}, expected_plan_sha256=checksum,
            expected_artifact_sha256=proof["artifact_sha256"],
            outcomes=[row.model_dump() for row in target_outcomes],
            new_batches=batch_count,
            previous=previous.get(key),
        )
    return projected


def _point_error(point, model, key, label):
    prediction = point["prediction"]
    if point["sample_id"] != key or type(prediction) not in (int, float) or not isfinite(prediction - label):
        raise ValueError("invalid_selected_prediction:" + key)
    return dict(
        artifact_sha256=model, prediction=prediction, error=prediction - label,
        absolute_error=abs(prediction - label),
        **{k: point[k] for k in ("interval_evidence", "lower", "upper") if k in point},
    )


def _forecast_review(feedback, verified, target, rows):
    """Use only frozen plan forecasts and observations already bound to that attempt."""
    current = feedback.expected_plan_sha256
    unit = feedback.plan["units"][target]
    plans = {}
    while feedback:
        plans[feedback.expected_plan_sha256] = feedback.plan
        feedback = feedback.previous
    observations = {row["sample_id"]: row for row in rows}
    report = []
    unavailable = {}
    for key in verified["appended"]:
        origin = verified.get("late_from_plan", {}).get(key, current)
        plan = plans[origin]
        primary = plan.get("selected_predictions", {}).get(key, {}).get(target)
        if not primary:
            unavailable[key] = "original_prediction_not_retained"
            continue  # Never score with a refit.
        source = observations[key]
        label = source["label"]
        item = dict(
            sample_id=key, task_id=source["task_id"], source_sha256=source["source_sha256"],
            plan_sha256=origin, predicted_at=plan["parameters"]["predicted_at"],
            reference_available_at=source.get("reference_available_at"), observed=label,
            primary=_point_error(primary, plan["targets"][target]["artifact_sha256"], key, label),
        )
        comparison = plan.get("disagreement", {})
        if comparison.get("target") == target and "selected_predictions" in comparison:
            other = _point_error(comparison["selected_predictions"][key], comparison["alternative_sha256"], key, label)
            gap = abs(primary["prediction"] - other["prediction"])
            if not isfinite(gap) or comparison["unit"] != plan["units"][target]:
                raise ValueError("invalid_selected_disagreement:" + key)
            item.update(alternative=other, model_disagreement=gap)
        elif comparison.get("target") == target:
            unavailable[key] = "alternative_prediction_not_retained"
        report.append(item)
    return dict(
        target=target, unit=unit, rows=report, unavailable=unavailable,
        scope="Prediction minus appended label on a selected batch. Absolute model gap is not confidence "
              "or performance. No independent test, calibration or chronology inferred from a plan digest.",
    )


def fit_multiobjective(raw):
    request = MultiobjectiveFit.model_validate(raw)
    names = {item.target.name for item in request.targets}
    if len({name.casefold() for name in names}) != len(request.targets):
        raise ValueError("multiobjective_duplicate_target")
    if request.blind_objectives and request.blind_objectives.keys() != names:
        raise ValueError("multiobjective_blind_requires_all_directions")
    units = {item.target.name: item.target.unit for item in request.targets}
    projected = _objective_feedback(request.feedback, units) if request.feedback else {}
    inputs, membership, protected = {}, {}, None
    configuration = None
    for item, original in zip(request.targets, raw["targets"], strict=True):
        key = item.target.name
        if item.feedback and item.feedback.next_round:
            raise ValueError("multiobjective_use_joint_next_round")
        if item.feedback and request.feedback:
            raise ValueError("multiobjective_conflicting_feedback")
        # Matrix fingerprints bind exact upstream JSON, including explicit nulls.
        payload = dict(original, export_model=True)
        target_feedback = projected.get(key)
        if target_feedback:
            if not target_feedback["new_batches"] and not target_feedback["outcomes"]:
                raise ValueError(f"multiobjective_feedback_missing_target_status:{key}")
            # The existing binding checks matrix values, identity, split and label timing.
            if request.feedback and request.feedback.next_round:
                # Expose reusable descriptor inputs per target, not separate selections.
                target_feedback["next_round"] = {}
            payload["feedback"] = target_feedback
        batch_raw, matrix = convert(payload, joint_projection=target_feedback is not None)
        batch = GroupedRegression.model_validate(batch_raw)
        if not matrix["spec"].get("compatibility_policy") or any(
            not (row.task_id and row.source_sha256 and row.rotation_group) for row in batch.rows
        ):
            raise ValueError(f"multiobjective_missing_matrix_identity:{key}")
        identity = _identity(batch.rows)
        held = {sample: row for sample, row in identity.items() if row["split"] in ("calibration", "test")}
        current = (matrix["spec"], batch.leave_out_by, batch.folds, batch.coverage is not None)
        if configuration is not None and (current != configuration or held != protected):
            raise ValueError(f"multiobjective_incompatible_holdout_or_descriptors:{key}")
        configuration, protected = current, held
        if not request.feedback and membership and membership != identity:
            raise ValueError(f"multiobjective_initial_labels_must_align:{key}")
        if membership and batch.leave_out_by is None and list(membership) != list(identity):
            raise ValueError(f"multiobjective_group_kfold_requires_same_order_and_membership:{key}")
        for sample, row in identity.items():
            if membership.setdefault(sample, row) != row:
                raise ValueError(f"multiobjective_shared_sample_identity_mismatch:{sample}")
        inputs[key] = (batch_raw, matrix, len(identity))
    shared = [SimpleNamespace(**row) for row in membership.values()]
    _check_groups(shared, configuration[1])
    components(shared)

    summary, models, blind = {}, {}, {}
    for key, (batch, matrix, count) in inputs.items():
        try:
            receipt = grouped_regression(
                batch, matrix_spec=matrix["spec"], include_test_predictions=bool(request.blind_objectives),
            )
        except TuningInterrupted as exc:
            raise MultiobjectiveTuningInterrupted(key, exc) from exc
        if request.blind_objectives:
            blind[key] = {row["sample_id"]: row for row in receipt.get("test_predictions", [])}
        models[key] = dict(artifact=receipt["artifact"], sha256=receipt["artifact_sha256"])
        summary[key] = {
            field: receipt[field] for field in ("metrics", "baseline", "test_metrics", "test_strata", "symbolic")
            if field in receipt
        } | dict(unit=receipt["request"]["target"]["unit"], labelled=count, missing=len(membership) - count)
        if calibration := receipt.get("calibration"):
            summary[key]["interval_summary"] = {
                field: calibration[field]
                for field in ("status", "nominal", "radius", "calibration_groups", "test_groups",
                              "group_coverage", "group_coverage_interval", "mean_width")
                if field in calibration
            }
        if request.detail:
            summary[key]["folds"] = receipt["folds"]
            summary[key]["calibration"] = receipt.get("calibration")
            if "tuning_checkpoint" in receipt:
                summary[key]["tuning_checkpoint"] = receipt["tuning_checkpoint"]
                summary[key]["tuning_checkpoint_sha256"] = receipt["tuning_checkpoint_sha256"]
                summary[key]["tuning_work"] = receipt["tuning_work"]
        if "feedback" in matrix:
            summary[key]["feedback"] = matrix["feedback"]
            if request.feedback and matrix["feedback"]["appended"]:
                summary[key]["feedback"]["forecast_review"] = _forecast_review(
                    request.feedback, matrix["feedback"], key, batch["rows"],
                )
    bundle = dict(
        schema="chem.ml.multiobjective.v1", models=models,
        membership_sha256=digest(membership), holdout_sha256=digest(protected),
    )
    bundle_sha256 = digest(bundle)
    result = dict(bundle=bundle, bundle_sha256=bundle_sha256, targets=summary)
    if request.feedback:
        if request.feedback.next_round:
            result["next_round"] = next_round(
                request.feedback, bundle_sha256,
                (item["artifact"]["dataset_version"]["training_and_calibration_latest"] for item in models.values()),
                {key: set(matrix["trainable_samples"]) for key, (_, matrix, _) in inputs.items()},
            )
        selected = request.feedback.plan["selected"]
        counts = {key: Counter() for key in summary}
        joint = Counter()
        statuses = {key: target["feedback"]["statuses"] for key, target in summary.items()}
        completed = {key: set(target["feedback"]["completed"]) for key, target in summary.items()}
        for row in selected:
            sample = row["sample_id"]
            observed_targets = 0
            for key in summary:
                state = "completed" if sample in completed[key] else statuses[key].get(sample, "unreported")
                counts[key][state] += 1
                observed_targets += state == "completed"
            joint[observed_targets] += 1
        result["feedback_coverage"] = dict(
            selected=len(selected),
            by_target={key: dict(values) for key, values in counts.items()},
            completed_targets_per_candidate={str(n): count for n, count in sorted(joint.items())},
            scope="Observed outcomes among the selected candidates in this round.",
        )
    if request.blind_objectives:
        result["blind_front"] = _blind_front(request.blind_objectives, blind, shared)
        result["blind_interval_coverage"] = _blind_interval_coverage(blind, shared)
    return result


def _blind_interval_coverage(predictions, rows):
    test = [row for row in rows if row.split == "test"]
    groups = components(test)
    covered = dict.fromkeys(groups, True)
    group_count = len(covered)
    if group_count < 2:
        return dict(status="insufficient_blind_groups", groups=group_count)
    missing = sorted(
        target for target, samples in predictions.items()
        if any("covered" not in samples.get(row.sample_id, {}) for row in test)
    )
    if missing:
        return dict(status="missing_target_intervals", groups=group_count, missing_targets=missing)
    for group, row in zip(groups, test, strict=True):
        covered[group] &= all(samples[row.sample_id]["covered"] for samples in predictions.values())
    covered_count = sum(covered.values())
    return dict(
        status="descriptive", groups=group_count, covered_groups=covered_count,
        coverage=covered_count / group_count,
        scope="Observed coverage of all targets and rows in each shared blind group.",
    )


def _blind_front(directions, predictions, rows):
    test = [row for row in rows if row.split == "test"]
    identities = [row.sample_id for row in test]
    group_count = len(set(components(test)))
    if group_count < 2:
        return dict(status="insufficient_blind_groups", rows=len(test), groups=group_count)
    if any(set(identities) != by_id.keys() for by_id in predictions.values()):
        raise ValueError("multiobjective_blind_prediction_identity_mismatch")
    fronts = {}
    for field in ("prediction", "baseline_prediction", "label"):
        values = [
            [predictions[key][sample][field] * (1 if direction == "minimize" else -1)
             for key, direction in directions.items()]
            for sample in identities
        ]
        ranks = _pareto_ranks(identities, values)
        fronts[field] = {sample for sample, rank in ranks.items() if rank == 0}
    reference = fronts["label"]
    return dict(
        status="descriptive", rows=len(test), groups=group_count, objectives=directions,
        measured_front=sorted(reference), predicted_front=sorted(fronts["prediction"]),
        baseline_front=sorted(fronts["baseline_prediction"]),
        recall=len(fronts["prediction"] & reference) / len(reference),
        precision=len(fronts["prediction"] & reference) / len(fronts["prediction"]),
        baseline_recall=len(fronts["baseline_prediction"] & reference) / len(reference),
        baseline_precision=len(fronts["baseline_prediction"] & reference) / len(fronts["baseline_prediction"]),
        scope="Point Pareto front on the supplied independent test pool. The median baseline ties all rows.",
    )


def _objective_values(objectives, scored):
    values, excluded = {}, {}
    for sample, predictions in scored.items():
        values[sample], excluded[sample] = [], []
        for name, options in objectives.items():
            row = predictions[name]
            lower, upper = row.get("lower"), row.get("upper")
            if options.score == "conservative" and (lower is None or upper is None):
                excluded[sample].append(f"{name}:interval_unavailable")
                continue
            low = lower if options.score == "conservative" else row["prediction"]
            high = upper if options.score == "conservative" else row["prediction"]
            if options.minimum is not None and low < options.minimum:
                excluded[sample].append(f"{name}:below_minimum")
            if options.maximum is not None and high > options.maximum:
                excluded[sample].append(f"{name}:above_maximum")
            values[sample].append(high if options.direction == "minimize" else -low)
    return values, excluded


def _predict_pool(request):
    import numpy as np

    if request.bundle.get("schema") != "chem.ml.multiobjective.v1":
        raise ValueError("multiobjective_bundle_schema_mismatch")
    models, selection = request.bundle["models"], request.selection
    if (
        not 2 <= len(models) <= 4 or models.keys() != selection.objectives.keys()
        or request.interval_contexts.keys() - models.keys()
    ):
        raise ValueError("multiobjective_unknown_or_missing_objective")
    features, spec, vectors = electronic_features(request.feature_matrix, request.dataset)
    ids = list(request.feature_matrix.samples)
    if len(selection.rows) != len(ids) or {row.sample_id for row in selection.rows} != set(ids):
        raise ValueError("acquisition_candidate_set_mismatch")
    metadata = request.dataset["sample_metadata"] if request.dataset is not None else {}
    comparison = request.disagreement
    if selection.bayesian and comparison is not None:
        raise ValueError("multiobjective_choose_bayesian_or_model_disagreement")
    alternative = None
    if comparison is not None:
        if comparison.target not in models:
            raise ValueError("multiobjective_disagreement_unknown_target")
        alternative = comparison.comparison.artifact
        primary = models[comparison.target]
        if digest(alternative) != comparison.comparison.sha256:
            raise ValueError("multiobjective_disagreement_digest_mismatch")
        if comparison.comparison.sha256 == primary["sha256"]:
            raise ValueError("multiobjective_disagreement_requires_distinct_models")
        comparable = (
            "target", "features", "matrix_spec", "dataset_version", "label_context",
            "label_provenance", "leave_out_by", "identity_bound",
        )
        if not all(alternative.get(field) == primary["artifact"].get(field) for field in comparable):
            raise ValueError("multiobjective_disagreement_incompatible_models")
    scored = {key: {} for key in ids}
    proofs, seen, held = {}, {}, set()
    bounds, cutoffs = [], []
    holdout_axis = None
    domains = {}
    for key in sorted(models):
        item = models[key]
        artifact = item["artifact"]
        if artifact["target"]["name"] != key or artifact["features"] != features or artifact["matrix_spec"] != spec:
            raise ValueError(f"multiobjective_artifact_target_or_descriptors_mismatch:{key}")
        category = artifact["leave_out_by"]
        if proofs and category != holdout_axis:
            raise ValueError("multiobjective_artifact_holdout_axis_mismatch")
        holdout_axis = category
        held.update(artifact["held_out_categories"])
        for field, identifiers in artifact["seen"].items():
            seen.setdefault(field, set()).update(identifiers)
        if digest(artifact) != item["sha256"]:
            raise ValueError(f"multiobjective_artifact_digest_mismatch:{key}")
        limits = np.asarray(artifact.get("training_bounds"), dtype=float)
        if (
            limits.shape != (2, len(features)) or not np.isfinite(limits).all()
            or (limits[0] > limits[1]).any()
        ):
            raise ValueError(f"multiobjective_invalid_training_bounds:{key}")
        bounds.append(limits)
        model_request = PredictGrouped(
            operation="predict_grouped_v1", artifact=artifact, expected_sha256=item["sha256"],
            feature_matrix=request.feature_matrix, dataset=request.dataset, interval_policy="supported_only",
            interval_contexts=request.interval_contexts.get(key, {}),
        )
        result = _predict(model_request, bind_pool=False, prepared_matrix=(features, spec, vectors))
        if not artifact["identity_bound"]:
            raise ValueError(f"multiobjective_missing_matrix_identity:{key}")
        cutoff = artifact["dataset_version"]["training_and_calibration_latest"]
        cutoffs.append(cutoff)
        if selection.predicted_at is not None and (
            cutoff is None or timestamp(selection.predicted_at) < timestamp(cutoff)
        ):
            raise ValueError(f"acquisition_prediction_predates_training_or_calibration:{key}")
        proofs[key] = dict(
            artifact_sha256=item["sha256"], parent_request_sha256=artifact["request_sha256"],
            dataset_sha256=artifact["dataset_version"]["sha256"],
        )
        for row in result["predictions"]:
            scored[row["sample_id"]][key] = row
        for row in result["domain"]:
            sample = row["sample_id"]
            if sample not in domains or row["status"] == "outside" or domains[sample]["status"] == "inside":
                domains[sample] = row
    scores, excluded = _objective_values(dict(sorted(selection.objectives.items())), scored)
    disagreement = {}
    alternatives = {}
    if alternative is not None:
        compared = _predict(
            PredictGrouped(
                operation="predict_grouped_v1", artifact=alternative,
                expected_sha256=comparison.comparison.sha256, feature_matrix=request.feature_matrix,
                dataset=request.dataset, interval_policy="supported_only",
                interval_contexts=request.interval_contexts.get(comparison.target, {}),
            ), bind_pool=False, prepared_matrix=(features, spec, vectors),
        )
        for row in compared["predictions"]:
            sample = row["sample_id"]
            gap = abs(scored[sample][comparison.target]["prediction"] - row["prediction"])
            if not np.isfinite(gap):
                raise ValueError("multiobjective_nonfinite_disagreement")
            disagreement[sample] = gap
            alternatives[sample] = row
    if selection.include_cost_in_front:
        for row in selection.rows:
            scores[row.sample_id].append(row.cost)
    # Staggered responses can have different training sets. Use their joint
    # training range for diversity, independent of names and support estimates.
    limits = np.asarray(bounds, dtype=float)
    center = limits[:, 0].min(axis=0)
    scale = limits[:, 1].max(axis=0) - center
    if not np.isfinite(scale).all():
        raise ValueError("multiobjective_invalid_training_bounds")
    scale[scale == 0] = 1
    template = dict(
        joint_scopes=[models[key]["artifact"].get("electronic_scope") or {} for key in sorted(models)],
        seen=seen, held_out_categories=sorted(held), leave_out_by=holdout_axis, identity_bound=True,
        request_sha256=digest({k: v["parent_request_sha256"] for k, v in proofs.items()}),
        dataset_version=dict(
            sha256=digest({k: v["dataset_sha256"] for k, v in proofs.items()}),
            training_and_calibration_latest=max(cutoffs, key=timestamp) if all(cutoffs) else None,
        ),
    )
    outcomes = {"values": scores, "excluded": excluded, "disagreement": disagreement}
    if selection.bayesian:
        outcomes["batch_acquisition"] = lambda: multiobjective_bayesian(selection, models, ids, vectors)
    plan = propose(
        SimpleNamespace(acquisition=selection, artifact=template, expected_sha256=request.expected_bundle_sha256),
        [{"sample_id": sample} for sample in ids], result["input_links"], list(domains.values()),
        scale, center, np.asarray(vectors), metadata,
        outcomes=outcomes,
    )
    plan.pop("plan_sha256")
    front = plan["pareto_front_ids"]
    if selection.front_mode == "summary":
        plan.pop("pareto_front_ids")
        plan["pareto_front"] = {"count": len(front), "sha256": digest(front)}
    plan["targets"] = proofs
    if not selection.manual_sample_ids:
        plan["diversity_scaling"] = "pooled_training_range_v1"
    plan["units"] = {key: model["artifact"]["target"]["unit"] for key, model in models.items()}
    requested = len(selection.manual_sample_ids) or selection.count
    plan["selection_shortfall"] = requested - len(plan["selected"])
    chosen = {row["sample_id"] for row in plan["selected"]}
    plan["selected_predictions"] = {key: value for key, value in scored.items() if key in chosen}
    if comparison is not None:
        if selection.manual_sample_ids:
            for row in plan["selected"]:
                row["model_disagreement"] = disagreement[row["sample_id"]]
        plan["disagreement"] = dict(
            target=comparison.target, unit=plan["units"][comparison.target],
            alternative_sha256=comparison.comparison.sha256,
            selected_predictions={k: alternatives[k] for k in ids if k in chosen},
            scope="Absolute same-target prediction gap." if selection.manual_sample_ids else
                  "Absolute same-target prediction gap. Used within Pareto fronts.",
        )
    plan["candidate_analysis_sha256"] = digest([ids, scored, excluded, disagreement])
    plan["plan_sha256"] = digest(plan)
    return dict(
        plan=plan, ids=ids, scored=scored, excluded=excluded, disagreement=disagreement,
        front=front if selection.front_mode == "summary" else None,
    )


def predict_multiobjective(raw):
    request = MultiobjectivePredict.model_validate(raw)
    if digest(request.bundle) != request.expected_bundle_sha256:
        raise ValueError("multiobjective_bundle_digest_mismatch")
    if request.cache_policy == "bypass":
        analysis = _predict_pool(request)
        status = None
    else:
        view = {"bundle", "page_offset", "page_size", "expected_plan_sha256", "compact", "cache_policy"}
        key = digest({name: value for name, value in raw.items() if name not in view})
        analysis, _, status = _CACHE.resolve(key, lambda: _predict_pool(request), request.cache_policy)
    plan, ids, scored, excluded = (analysis[name] for name in ("plan", "ids", "scored", "excluded"))
    if request.expected_plan_sha256 and request.expected_plan_sha256 != plan["plan_sha256"]:
        raise ValueError("multiobjective_prediction_plan_mismatch")
    response = dict(plan=plan, candidate_count=len(ids))
    if status is not None:
        response["cache_status"] = status
    if not request.compact:
        start, end = request.page_offset, request.page_offset + request.page_size
        if start >= len(ids):
            raise ValueError("multiobjective_page_offset_out_of_range")
        reasons = Counter(reason for errors in excluded.values() for reason in errors)
        front = set(analysis["front"]) if analysis["front"] is not None else None
        response.update(
            candidates=[
                dict(sample_id=key, predictions=scored[key], diagnostics=excluded[key])
                | ({"model_disagreement": analysis["disagreement"][key]} if request.disagreement else {})
                | ({"on_pareto_front": key in front} if front is not None else {})
                for key in ids[start:end]
            ],
            page=dict(offset=start, next_offset=end if end < len(ids) else None),
            constraint_diagnostics=dict(reasons),
        )
    return response
