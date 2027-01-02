"""Project retained grouped predictions as descriptive data, never estimator inputs."""

import csv
import io
import json
import re
from collections import defaultdict
from collections.abc import Callable
from hashlib import sha256
from html import escape
from math import isclose, isfinite
from statistics import fmean, linear_regression
from typing import Any

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.candidate_eligibility import finite_number
from chem_compute_ml.feature_explanation_model import evaluations, read_batch
from chem_compute_ml.feature_explanation_statistics import (
    error_summary,
    group_error_records,
    group_means,
)
from chem_compute_ml.grouped_regression import (
    GroupedRegression,
    _compare_baselines,
    _dataset_version,
    _group_error,
    reporting_atomic_numbers,
    select_training_columns,
    training_element_states,
)
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.split_calibration import components


def _reference_line(values: list[float], labels: list[float]) -> JsonDict:
    """OLS on a prespecified descriptor. Never drop a constant training fold."""
    low, high = min(values), max(values)
    if low == high:
        slope, offset = 0.0, fmean(labels)
    else:
        # Scale by the training range before taking products for tiny descriptors.
        slope, offset = linear_regression([(x - low) / (high - low) for x in values], labels)
        slope /= high - low
    intercept = offset - slope * low
    if not isfinite(slope) or not isfinite(intercept):
        raise ValueError("linear_reference_numeric_range")
    return dict(
        slope=slope, intercept=intercept, train_min=low, train_max=high,
        at_train_min=offset, training_mean=fmean(labels), training_rows=len(labels),
        constant_feature=low == high,
    )


def _electronic_origins(receipt: JsonDict, sample_ids: list[str]) -> list[JsonDict]:
    """Trace retained rows to batches, without opening any files named in a model."""
    sources = receipt.get("reopened_electronic", {}).get("batch_sources")
    if sources is None:
        return []
    matrix = receipt["matrix"]
    sizes, hashes = matrix["batch_sizes"], matrix["batch_hashes"]
    if (not isinstance(sources, list) or not len(sources) == len(sizes) == len(hashes)
            or any(type(n) is not int or n < 0 for n in sizes) or sum(sizes) != len(sample_ids)
            or sample_ids != matrix["trainable_samples"] or digest(hashes) != matrix["matrix_sha256"]):
        raise ValueError("electronic_batch_trace_mismatch")
    rows = []
    for i, (source, size, fingerprint) in enumerate(zip(sources, sizes, hashes, strict=True), 1):
        if source is not None and (
            not isinstance(source, dict) or source.get("matrix_sha256") != fingerprint
            or not re.fullmatch("[0-9a-f]{64}", source.get("file_sha256", ""))
        ):
            raise ValueError("electronic_batch_trace_mismatch")
        rows.extend([dict(
            electronic_batch_1based=i, electronic_receipt_sha256=source["file_sha256"] if source else None,
            electronic_matrix_sha256=fingerprint,
        )] * size)
    return rows


def _test_intervals(
    points: list[JsonDict], lookup: dict[str, JsonDict], calibration: JsonDict, nominal: float,
) -> None:
    """Check retained arithmetic, not calibration quality. Never derive bounds from test errors."""
    status = calibration.get("status", "not_retained")
    measured = status == "empirical"
    radius = calibration.get("radius")
    if measured and (
        not finite_number(radius) or radius < 0 or not isfinite(2.0 * radius)
        or calibration.get("nominal") != nominal
    ):
        raise ValueError("saved_regression_interval_radius_or_nominal")
    failed = set()
    for point in points:
        row = lookup[point["sample_id"]]
        if measured:
            lower, upper = row.get("lower"), row.get("upper")
            covered = point["absolute_error"] <= radius
            if (
                not finite_number(lower) or not finite_number(upper)
                or lower != point["prediction"] - radius or upper != point["prediction"] + radius
                or row.get("covered") is not covered
            ):
                raise ValueError("saved_regression_interval_drift:" + point["sample_id"])
            if not covered:
                failed.add(point["group"])
            point.update(interval_lower=lower, interval_upper=upper, interval_covered=covered)
        elif status not in ("not_retained", "insufficient_calibration_groups") or (
            radius is not None or {"lower", "upper", "covered"} & row.keys()
        ):
            raise ValueError("saved_regression_interval_status_mismatch")
        point.update(interval_status=status, interval_nominal=nominal)
    if measured:
        for point in points:
            point["interval_group_covered"] = point["group"] not in failed


def _interval_summary(points: list[JsonDict], prefix: str = "") -> JsonDict:
    status = points[0][prefix + "interval_status"]
    summary = dict(status=status, nominal=points[0][prefix + "interval_nominal"])
    if status == "empirical":
        groups = {p["group"]: p[prefix + "interval_group_covered"] for p in points}
        summary.update(
            row_coverage=fmean(p[prefix + "interval_covered"] for p in points),
            group_coverage=fmean(groups.values()), groups=len(groups), covered_groups=sum(groups.values()),
            scope="Retained diagnostic bounds, not recalibrated. Unweighted; a group requires every row covered. "
                  "No coverage guarantee for new elements or shifted descriptors.",
        )
    return summary


def _legacy_test_rows(receipt: JsonDict, batch: Any, plan: Any, x: Any, y: Any) -> list[JsonDict]:
    """Old under-calibrated exports retained final predictions for *all* input rows."""
    import numpy as np

    checks = receipt["export_check"]
    formats = {"random_forest": "grouped_rf_json_v1", "pysr": "grouped_pysr_formula_v1", "sissopp": "grouped_sissopp_formula_v1"}
    artifact = receipt.get("artifact")
    train = x[plan.train]
    low, high = train.min(axis=0), train.max(axis=0)
    median = float(np.median(y[plan.train]))
    if (
        not isinstance(artifact, dict) or digest(artifact) != receipt.get("artifact_sha256")
        or not batch.export_model or batch.model_family not in formats or artifact.get("format") != formats[batch.model_family]
        or any(artifact.get(k) != receipt[k] for k in ("dataset_version", "request_sha256", "selected_features", "training_bounds"))
        or artifact["features"] != receipt["request"]["features"] or artifact["target"] != receipt["request"]["target"]
        or artifact["training_bounds"] != [low.tolist(), high.tolist()] or artifact["training_median"] != median
        or not isinstance(checks, list) or len(checks) != len(batch.rows)
        or any(not isinstance(r, dict) or set(r) != {"sample_id", "prediction"}
               or r["sample_id"] != sample.sample_id or not finite_number(r["prediction"])
               for r, sample in zip(checks, batch.rows, strict=True))
    ):
        raise ValueError("saved_regression_export_check_mismatch")
    groups = components(batch.rows)
    rows = []
    for i in plan.held:
        sample = batch.rows[i]
        rows.append(dict(
            sample_id=sample.sample_id, split="test", group=groups[i], label=sample.label,
            prediction=checks[i]["prediction"], baseline_prediction=median, element=sample.element, species=sample.species,
            outside_features=[batch.features[j].name for j in np.flatnonzero((x[i] < low) | (x[i] > high))],
        ))
    if _group_error(rows) != receipt.get("test_group_validation"):
        raise ValueError("saved_regression_export_check_group_mismatch")
    return rows


def _replay_formula(receipt: JsonDict, batch: Any, plan: Any, x: Any, y: Any, stored: Any) -> list[JsonDict]:
    """Recompute the frozen final equation, never a fit or an out-of-fold estimate."""
    import numpy as np

    from chem_compute_ml.symbolic_regression import check_displayed_formula, evaluate_formula

    artifact = receipt["artifact"]
    family = batch.model_family
    if (
        family not in ("pysr", "sissopp") or artifact["format"] != f"grouped_{family}_formula_v1"
        or artifact["preprocessing"] != "ordered_numeric" or receipt.get("partition", "final") != "final"
    ):
        raise ValueError("parity_requires_final_symbolic_formula")
    selected = artifact["selected_features"]
    report = artifact["symbolic"]
    check_displayed_formula(family, report, selected, batch.target.unit)
    names = [c.name for c in batch.features]
    indices = [names.index(name) for name in selected]
    train = x[plan.train]
    low, high = train.min(axis=0), train.max(axis=0)
    median = float(np.median(y[plan.train]))
    if artifact["training_bounds"] != [low.tolist(), high.tolist()] or artifact["training_median"] != median:
        raise ValueError("saved_formula_training_evidence_mismatch")
    evaluate: Callable[..., Any] = evaluate_formula
    estimates = evaluate(report["formula"], x[plan.held][:, indices], [batch.features[j] for j in indices], batch.target)
    inspection = "partition" in receipt
    previous = receipt.get("withheld")
    if inspection:
        if previous is not None and previous["partition"] != "test":
            raise ValueError("saved_formula_wrong_partition")
        stored = previous.get("predictions") if previous else None
    if stored is None and not inspection:
        raise ValueError("saved_formula_missing_test_rows")
    lookup = {r["sample_id"]: r for r in stored or []}
    if stored is not None and (len(lookup) != len(stored) or lookup.keys() != {batch.rows[i].sample_id for i in plan.held}):
        raise ValueError("saved_formula_test_membership_mismatch")
    rows = []
    groups = components(batch.rows)
    for i, value in zip(plan.held, estimates, strict=True):
        sample = batch.rows[i]
        key = sample.sample_id
        original = lookup.get(key)
        if original is not None and (
            original["prediction"] != value or original["label"] != sample.label
            or original["baseline_prediction"] != median
            or (inspection and (
                original["request_index"] != i or original["parent_id"] != sample.parent_id
                or original["residual"] != value - sample.label
            ))
        ):
            raise ValueError("saved_formula_test_prediction_mismatch:" + key)
        if inspection:
            rows.append(dict(
                sample_id=key, split="test", group=groups[i], label=sample.label, prediction=float(value),
                baseline_prediction=median, element=sample.element, species=sample.species,
                outside_features=[names[j] for j in np.flatnonzero((x[i] < low) | (x[i] > high))],
            ))
        else:
            rows.append(dict(lookup[key], prediction=float(value)))
    return rows


def _points(
    receipt: JsonDict, scope: str, weights: dict[str, float], linear_feature: str | None,
    *, formula: bool = False,
) -> tuple[JsonDict, list[JsonDict], JsonDict | None]:
    import numpy as np

    atomic_numbers = reporting_atomic_numbers()

    raw = receipt.get("request")
    if (
        not isinstance(raw, dict) or raw.get("operation") != "grouped_regression_v1"
        or digest(raw) != receipt.get("request_sha256")
    ):
        raise ValueError("saved_regression_training_request_mismatch")
    read: Callable[..., Any] = read_batch
    version: Callable[..., JsonDict] = _dataset_version
    plans_for: Callable[..., Any] = evaluations
    select: Callable[..., list[int]] = select_training_columns
    # A full symbolic fit retains real fold predictions. A final-only
    # inspected report does not: never substitute its equation for folds.
    symbolic = raw.get("model_family") in ("sissopp", "pysr")
    if symbolic and "partition" in receipt and not formula:
        raise ValueError("saved_final_formula_requires_independent_test_and_expected_formula_sha256")
    batch, _, x, y, groups, provenance = read(raw, None, formula_parity=symbolic)
    if version(batch) != receipt.get("dataset_version") or provenance != receipt.get("label_provenance"):
        raise ValueError("saved_regression_dataset_version_mismatch")
    plans = plans_for(batch, groups, scope, descriptive=True)
    test = scope == "independent_test"
    calibration = receipt.get("calibration", {})
    if not isinstance(calibration, dict):
        raise ValueError("invalid_reference_calibration")
    records = (
        calibration.get("tests", receipt.get("test_predictions")) if test else receipt.get("predictions")
    )
    legacy = (
        test and "test_transfer" not in receipt and "test_predictions" not in receipt
        and "tests" not in calibration and calibration.get("status") == "insufficient_calibration_groups"
        and "export_check" in receipt and "partition" not in receipt
    )
    if legacy:
        records = _legacy_test_rows(receipt, batch, plans[0], x, y)
    if formula:
        records = _replay_formula(receipt, batch, plans[0], x, y, records)
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("saved_regression_missing_evaluation_rows")
    lookup = {item["sample_id"]: item for item in records}
    ids = {batch.rows[i].sample_id for plan in plans for i in plan.held}
    if set(lookup) != ids or len(records) != len(ids):
        raise ValueError("saved_regression_evaluation_membership_mismatch")
    if weights.keys() - ids:
        raise ValueError("evaluation_weights_out_of_scope")
    origins = _electronic_origins(receipt, [r.sample_id for r in batch.rows])
    names = [column.name for column in batch.features]
    cohort = [row for row in batch.rows if test or row.split in (None, "train")]
    indices = {r.sample_id: g for r, g in zip(cohort, components(cohort), strict=True)}
    has_structure = any(row.structure_sha256 for row in cohort)
    folds = [receipt] if test else receipt.get("folds")
    if not isinstance(folds, list) or len(folds) != len(plans):
        raise ValueError("saved_regression_fold_mismatch")
    points: list[JsonDict] = []
    linear: JsonDict | None = None
    if linear_feature is not None:
        if linear_feature not in names:
            raise ValueError("linear_reference_unknown_feature")
        axis = names.index(linear_feature)
        linear = dict(
            feature=batch.features[axis].model_dump(), target_unit=batch.target.unit,
            method="ordinary_least_squares_with_intercept", fits=[],
            training_weights="uniform_rows", constant_feature_policy="training_mean",
        )
    for plan, fold in zip(plans, folds, strict=True):
        train = x[plan.train]
        training_groups = len(set(groups[plan.train]))
        median = float(np.median(y[plan.train]))
        selected = select(train, y[plan.train], batch.select_k)
        if (
            not isinstance(fold, dict) or (not test and fold.get("fold") != plan.name)
            or fold.get("selected_features") != [names[i] for i in selected]
        ):
            raise ValueError("saved_regression_selection_mismatch")
        low, high = train.min(axis=0), train.max(axis=0)
        selected_columns = set(selected)
        states = training_element_states((batch.rows[i].element for i in plan.train), atomic_numbers)
        parents = {batch.rows[i].parent_id for i in plan.train}
        if linear is not None:
            line = _reference_line(train[:, axis].tolist(), y[plan.train].tolist())
            linear["fits"].append(dict(fold=plan.name, **line))
        for i in plan.held:
            sample = batch.rows[i]
            row = lookup[sample.sample_id]
            outside = np.flatnonzero((x[i] < low) | (x[i] > high))
            if (
                (row.get("split") if test else row.get("fold")) != plan.name
                or type(row.get("group")) is not int or row["group"] != indices[sample.sample_id]
                or not finite_number(row.get("label")) or not finite_number(row.get("baseline_prediction"))
                or row.get("element") != sample.element or row.get("species") != sample.species
                or row.get("label") != sample.label or row.get("baseline_prediction") != median
                or row.get("outside_features") != [names[j] for j in outside]
                or not finite_number(row.get("prediction")) or abs(row["prediction"]) > 1e140
            ):
                raise ValueError(f"saved_regression_evaluation_drift:{sample.sample_id}")
            element_status = states.get(sample.element, "unknown")
            points.append(dict(
                sample_id=sample.sample_id, material_id=sample.material_id, parent_id=sample.parent_id,
                request_index=int(i), task_id=sample.task_id, source_sha256=sample.source_sha256,
                **(origins[i] if origins else {}),
                **({"structure_sha256": sample.structure_sha256} if has_structure else {}),
                element=sample.element, species=sample.species, group=str(groups[i]), fold=plan.name,
                label=sample.label, prediction=row["prediction"], training_median=median, training_groups=training_groups,
                prediction_minus_label=row["prediction"] - sample.label,
                absolute_error=abs(row["prediction"] - sample.label),
                training_median_absolute_error=abs(median - sample.label),
                weight=weights.get(sample.sample_id, 1.0),
                training_element_status=element_status,
                unseen_training_element=None if element_status == "unknown" else element_status == "unseen",
                parent_in_training=sample.parent_id in parents,
                outside_selected_features=[
                    dict(name=names[j], unit=batch.features[j].unit, value=float(x[i, j]),
                         train_min=float(low[j]), train_max=float(high[j]))
                    for j in outside if j in selected_columns
                ],
            ))
            if legacy and not formula:
                points[-1]["prediction_origin"] = "export_check"
            elif symbolic and not formula:
                points[-1]["prediction_origin"] = "stored_test_prediction" if test else "stored_fold_prediction"
            if evidence := sample.label_evidence:
                points[-1].update(
                    observation_id=evidence.observation_id, label_artifact_sha256=evidence.artifact_sha256,
                    label_kind=evidence.kind, label_source_verified=False,
                )
            if linear is not None:
                value = float(x[i, axis])
                estimate = line["at_train_min"] + line["slope"] * (value - line["train_min"])
                if not isfinite(estimate) or abs(estimate) > 1e140:
                    raise ValueError("linear_reference_numeric_range")
                points[-1].update(
                    linear_feature=linear_feature, linear_value=value,
                    linear_unit=batch.features[axis].unit, linear_prediction=estimate,
                    linear_prediction_minus_label=estimate - sample.label,
                    linear_absolute_error=abs(estimate - sample.label),
                    outside_linear_range=not line["train_min"] <= value <= line["train_max"],
                )
    if test:
        _test_intervals(points, lookup, calibration, batch.coverage)
    return batch.target.model_dump(), points, linear


def _parent_errors(points: list[JsonDict], table_sha: str | None, audit: JsonDict) -> JsonDict:
    """Summarize dependent subgroups, without changing connected-group scores."""
    import numpy as np

    parents: dict[str, list[JsonDict]] = defaultdict(list)
    for row in points:
        if table_sha:
            # One parsed record for each sample, in the exact original request
            # order. CSV record numbers include the header, not physical lines.
            offset = row["request_index"]
            records = audit.get("labelled_record_numbers")
            number = records[offset] if records else offset + 2
            row.update(csv_record_number=number, csv_sha256=table_sha)
            # Only after check_training_table matched the entire join. The
            # mapping follows primary records, including unlabelled candidates.
            if sources := audit.get("descriptor_tables"):
                row["descriptor_records"] = [
                    dict(table_1based=n, file_sha256=src["file_sha256"],
                         csv_record_number=src["record_numbers_in_primary_order"][number - 2])
                    for n, src in enumerate(sources, 1)
                ]
        parents[row["parent_id"]].append(row)

    def order(row: JsonDict) -> tuple[float, int]:
        return -abs(row["prediction_minus_label"]), row["request_index"]

    summaries = []
    for parent, rows in parents.items():
        weights = [row["weight"] for row in rows]
        errors = [abs(row["prediction_minus_label"]) for row in rows]
        worst = min(rows, key=order)
        p50, p90 = (errors[0], errors[0]) if len(errors) == 1 else np.percentile(errors, [50, 90]).tolist()
        stats = dict(
            parent_rows=len(rows), parent_mae=fmean(errors, weights=weights),
            parent_median_baseline_mae=fmean(
                [abs(r["label"] - r["training_median"]) for r in rows], weights=weights,
            ),
            parent_p50_absolute_error=p50, parent_p90_absolute_error=p90,
            parent_max_absolute_error=max(errors),
        )
        if "comparison_absolute_error" in worst:
            stats["parent_comparison_mae"] = fmean([r["comparison_absolute_error"] for r in rows], weights=weights)
        if "linear_prediction" in worst:
            stats["parent_linear_mae"] = fmean(
                [abs(r["linear_prediction_minus_label"]) for r in rows], weights=weights,
            )
        for row in rows:
            row.update(**stats, parent_worst_sample=row is worst)
        summaries.append(dict(parent_id=parent, group=worst["group"], **stats, worst_sample=worst))
    return dict(
        parents=len(parents), worst_sample=min(points, key=order),
        worst_parents=sorted(summaries, key=lambda item: (-item["parent_mae"], item["parent_id"]))[:10],
        scope="Descriptive only: parents can share a connected group. MAEs use within-parent evaluation "
              "weights. Quantiles and extrema use all unweighted rows. Ties use first request index.",
    )


def _check_metrics(saved: JsonDict | None, summary: JsonDict) -> None:
    if not isinstance(saved, dict) or saved.get("count") != summary["rows"] or any(
        not finite_number(saved.get(key))
        or not isclose(saved[key], summary["row_" + key], rel_tol=1e-12, abs_tol=1e-14)
        for key in ("mae", "rmse")
    ):
        raise ValueError("saved_regression_evaluation_metric_mismatch")


def budget_guidance(receipt: JsonDict, weights: dict[str, float] | None = None) -> JsonDict:
    """Audit the retained test separately from training-fold advice. Never select with test labels."""
    weights = weights or {}
    training = (receipt.get("artifact") or {}).get("model_driven_expansion", "unassessed")
    advice = dict(
        training_fold_guidance=training, timing=receipt["dataset_version"]["timing"],
        label_context_declared=bool(receipt.get("label_context")),
        independent_validation=False, automatic_budget_granted=False,
        scope="Advisory only. Reused or retrospective groups are not fresh blind evidence. "
              "Review paired feedback_round before expansion. A separate exploration rationale remains possible.",
    )
    if not receipt["request"].get("coverage"):
        return dict(advice, model_driven_expansion=(
            training if training == "stop_baseline_not_improved" else "pause_no_fixed_test"
        ))
    # Older/partial evidence must not disable otherwise valid prediction or plotting.
    try:
        batch = GroupedRegression.model_validate(receipt["request"])
        ids = components(batch.rows)
        tests = {r.sample_id: (g, r.label) for r, g in zip(batch.rows, ids, strict=True) if r.split == "test"}
        train = {r.sample_id: r.label for r in batch.rows if r.split == "train"}
        records = receipt.get("calibration", {}).get("tests", receipt.get("test_predictions"))
        if (not isinstance(records, list) or not tests or len(records) != len(tests)
                or {r["sample_id"] for r in records} != tests.keys()
                or any(r["split"] != "test" or (r["group"], r["label"]) != tests[r["sample_id"]]
                       or train[r["nearest_sample_id"]] != r["nearest_prediction"]
                       or not all(finite_number(r[k]) for k in (
                           "prediction", "baseline_prediction", "ridge_prediction", "nearest_prediction",
                       )) for r in records)):
            raise ValueError("unverified_test_rows")
        if batch.compare_training_mean:
            import numpy as np

            mean = float(np.mean([train[k] for k in sorted(train)]))
            if any(r.get("training_mean_prediction") != mean for r in records):
                raise ValueError("unverified_training_mean")
        check = _group_error(records)
        _compare_baselines(check, records)
        if check != receipt["test_group_validation"]:
            raise ValueError("unverified_test_metrics")
    except (KeyError, ValueError, TypeError, ArithmeticError, ImportError, AttributeError):
        return dict(advice, model_driven_expansion="pause_unverified_test_baselines")
    scores = check["baseline_group_mae_by_method"]
    model_mae = check["group_mae"]
    if weights:
        import numpy as np

        groups = np.asarray([row["group"] for row in records])
        relative = np.asarray([weights.get(row["sample_id"], 1.0) for row in records])

        means: Callable[..., Any] = group_means

        def weighted(field: str) -> float:
            errors = np.asarray([abs(row[field] - row["label"]) for row in records])
            return float(means(errors, groups, relative).mean())

        scores = dict(training_median=weighted("baseline_prediction"), ridge=weighted("ridge_prediction"),
                      nearest=weighted("nearest_prediction"))
        if batch.compare_training_mean:
            scores["training_mean"] = weighted("training_mean_prediction")
        model_mae = weighted("prediction")
    best = min(scores, key=scores.__getitem__)
    if check["groups"] < 2:
        decision = "insufficient_independent_groups"
    elif training == "stop_baseline_not_improved":
        decision = training
    elif model_mae >= scores[best]:
        decision = "stop_test_baseline_not_improved"
    elif advice["timing"] == "temporal_overlap":
        decision = "pause_temporal_overlap"
    elif not advice["label_context_declared"]:
        decision = "pause_unverified_label_context"
    else:
        decision = "requires_independent_evidence"
    return dict(advice, model_driven_expansion=decision, test_groups=check["groups"],
                test_group_mae=model_mae, test_baseline_group_mae=scores, best_test_baseline=best,
                unit=batch.target.unit)


def _feedback_link(current: JsonDict, previous: JsonDict) -> JsonDict:
    """Allow one recorded append-only feedback transition on an unchanged independent test."""
    for run in (current, previous):
        model, matrix = run.get("artifact"), run.get("matrix")
        if (
            not isinstance(model, dict) or not isinstance(matrix, dict)
            or run.get("artifact_sha256") != digest(model)
            or model.get("request_sha256") != run["request_sha256"]
            or model.get("dataset_version") != run["dataset_version"]
            or model.get("matrix_spec") != matrix.get("spec")
            or model.get("selected_features") != run["selected_features"]
        ):
            raise ValueError("feedback_comparison_requires_bound_matrix_models")
    link = current["matrix"].get("feedback")
    if (
        not isinstance(link, dict) or link.get("previous_artifact_sha256") != previous["artifact_sha256"]
        or link.get("previous_dataset_sha256") != previous["dataset_version"]["sha256"]
        or current["matrix"]["spec"] != previous["matrix"]["spec"]
    ):
        raise ValueError("feedback_comparison_wrong_parent")
    continuation = current.get("next_round")
    if continuation is not None and (
        not isinstance(continuation, dict) or continuation.get("previous_plan_sha256") != link.get("plan_sha256")
    ):
        raise ValueError("feedback_comparison_wrong_plan")
    request = current["request"]
    n = len(previous["request"]["rows"])
    extra = request["rows"][n:]
    ids = [r["sample_id"] for r in extra]
    if (
        not extra or any(r.get("split") != "train" for r in extra)
        or digest(dict(request, rows=request["rows"][:n])) != previous["request_sha256"]
        or link.get("appended") != ids or link.get("completed") != sorted(ids)
        or any(set(ids).intersection(link.get(key, [])) for key in ("failed", "pending", "running", "disputed"))
    ):
        raise ValueError("feedback_comparison_not_training_append")
    return dict(
        plan_sha256=link["plan_sha256"], completed=ids,
        previous_artifact_sha256=previous["artifact_sha256"], current_artifact_sha256=current["artifact_sha256"],
        previous_dataset_sha256=previous["dataset_version"]["sha256"],
        training_rows_before=previous["dataset_version"]["partitions"]["train"]["count"],
        training_rows_after=current["dataset_version"]["partitions"]["train"]["count"],
        scope="Current minus previous error on the same retained test. Not causal gain or a fresh blind evaluation.",
    )


def check_mixed_update(
    new: JsonDict, audit: JsonDict, previous: JsonDict, saved: JsonDict,
) -> None:
    """A mixed table promotes rows in place. Require the same measured and unmeasured identities."""
    plan, evidence = saved["plan"], saved["evidence"]
    keys = ("plan_sha256", "artifact_sha256", "calculator", "reference", "results_file_sha256",
            "observations", "original_file_sha256", "updated_file_sha256")
    if (
        not isinstance(plan, dict) or not isinstance(evidence, dict)
        or digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]
        or digest({k: evidence[k] for k in (*keys, "deferred") if k in evidence}) != evidence["evidence_sha256"]
        or not set(keys) <= evidence.keys()
        or plan["plan_sha256"] != evidence["plan_sha256"]
        or not plan["artifact_sha256"] == evidence["artifact_sha256"] == previous["artifact_sha256"]
        or not plan["pool_sha256"] == evidence["original_file_sha256"] == previous["table_audit"]["file_sha256"]
        or evidence["updated_file_sha256"] != audit["file_sha256"]
    ):
        raise ValueError("mixed_feedback_plan_or_evidence_mismatch")
    old = previous["request"]
    observations = evidence["observations"]
    selected = {row["sample_id"]: row for row in plan["selected"]}
    deferred = evidence.get("deferred", {})
    if (not isinstance(deferred, dict) or not deferred.keys() < selected.keys()
            or any(status not in ("missing", "quarantined") for status in deferred.values())):
        raise ValueError("mixed_feedback_invalid_deferred_samples")
    chosen = {k: row for k, row in selected.items() if k not in deferred}
    if (
        not chosen or plan["status"] != "review_only" or not isinstance(observations, dict)
        or chosen.keys() != observations.keys() or len(selected) != len(plan["selected"])
        or type(plan["budget"]) is not int or len(selected) > plan["budget"]
        or old["target"] != dict(name="energy", unit="eV", source="ASE_EMT")
        or digest(dict(new, rows=old["rows"], candidates=old["candidates"])) != previous["request_sha256"]
        or [r for r in new["rows"] if r["sample_id"] not in chosen] != old["rows"]
        or [r for r in old["candidates"] if r["sample_id"] not in chosen] != new["candidates"]
    ):
        raise ValueError("mixed_feedback_requires_only_selected_training_additions")
    candidates = {row["sample_id"]: row["values"] for row in old["candidates"]}
    records = {row["sample_id"]: row for row in previous["table_audit"]["candidate_records"]}
    labels = {row["sample_id"]: row for row in new["rows"]}
    for key, pick in chosen.items():
        row, obs, source = labels[key], observations[key], records[key]
        if (
            not isinstance(obs, dict) or row["split"] != "train" or row["values"] != candidates[key]
            or not finite_number(obs["energy_ev"]) or row["label"] != obs["energy_ev"]
            or row["settings_hash"] != digest(evidence["calculator"]) or row["reference"] != evidence["reference"]
            or row["structure_sha256"] != obs["poscar_sha256"] or source["linked_partitions"]
            or any(row[k] != obs[k] for k in ("task_id", "source_sha256"))
            or any(not row[k] == source[k] == pick[k] for k in (
                "material_id", "parent_id", "task_id", "source_sha256", "structure_sha256", "element",
            ))
            or any(row[k] != source[k] for k in ("species", "rotation_group", "material_class"))
        ):
            raise ValueError("mixed_feedback_label_or_source_mismatch:" + key)


def _mixed_feedback_link(current: JsonDict, previous: JsonDict, saved: JsonDict) -> JsonDict:
    check_mixed_update(current["request"], current["table_audit"], previous, saved)
    if any(previous["dataset_version"]["partitions"][split] != current["dataset_version"]["partitions"][split]
           for split in ("calibration", "test")):
        raise ValueError("mixed_feedback_requires_only_selected_training_additions")
    plan, observations = saved["plan"], saved["evidence"]["observations"]
    chosen = sorted(observations)
    reused = [key for key in chosen if "reused_from" in observations[key]]
    return dict(
        completed=chosen, plan_sha256=plan["plan_sha256"], evidence_file_sha256=saved["file_sha256"],
        previous_artifact_sha256=previous["artifact_sha256"], current_artifact_sha256=current["artifact_sha256"],
        training_rows_before=previous["dataset_version"]["partitions"]["train"]["count"],
        training_rows_after=current["dataset_version"]["partitions"]["train"]["count"],
        prior_plan_budget=plan["budget"], prior_plan_count=len(plan["selected"]),
        **({"deferred": saved["evidence"]["deferred"]} if "deferred" in saved["evidence"] else {}),
        **({"reused_sample_ids": reused} if reused else {}),
        scope="Retained model and feedback evidence only. Not a fresh test, issuer verification or authorization.",
    )


def _pair(
    receipt: JsonDict, reference: JsonDict, points: list[JsonDict], scope: str, weights: dict[str, float],
    feedback_round: bool, feedback: JsonDict | None,
) -> JsonDict | None:
    """Validate both evaluations first; a partial intersection is never a comparison."""
    target, other, _ = _points(reference, scope, weights, None)
    request, second = receipt["request"], reference["request"]
    link = None
    if feedback_round:
        link = _mixed_feedback_link(receipt, reference, feedback) if feedback else _feedback_link(receipt, reference)
    if not link and (
        target != request["target"] or request["features"] != second["features"]
        or receipt["dataset_version"]["sha256"] != reference["dataset_version"]["sha256"]
        or request.get("leave_out_by") != second.get("leave_out_by")
    ):
        raise ValueError("parity_incompatible_target_features_or_dataset")
    lookup = {row["sample_id"]: row for row in other}
    if lookup.keys() != {r["sample_id"] for r in points}:
        raise ValueError("parity_incompatible_samples")
    # GroupKFold numbers folds locally. Reordering input groups can permute
    # the numbers without changing either cohort. On the complete ID join,
    # a bijection rules out both splitting and merging any held-out fold.
    forward: dict[int | str, int | str] = {}
    reverse: dict[int | str, int | str] = {}
    for row in points:
        partner = lookup[row["sample_id"]]
        a, b = row["fold"], partner["fold"]
        if (
            any(row[key] != partner[key] for key in ("label", "group"))
            or forward.setdefault(a, b) != b or reverse.setdefault(b, a) != a
            or (not link and row["training_median"] != partner["training_median"])
        ):
            raise ValueError("parity_incompatible_partitions")
        row.update(
            comparison_request_index=partner["request_index"], comparison_fold=b,
            comparison_prediction=partner["prediction"],
            **({"comparison_prediction_origin": partner["prediction_origin"]} if "prediction_origin" in partner else {}),
            comparison_training_median=partner["training_median"],
            comparison_prediction_minus_label=partner["prediction_minus_label"],
            comparison_absolute_error=partner["absolute_error"],
            absolute_error_delta=row["absolute_error"] - partner["absolute_error"],
            comparison_outside_selected_features=partner["outside_selected_features"],
            **{"comparison_" + key: value for key, value in partner.items() if key.startswith("interval_")},
        )
    return link


def _sparse_points(panel: JsonDict, key: str, scope: str) -> tuple[JsonDict, list[JsonDict], JsonDict]:
    """Only score retained measured rows. The panel need not contain a model or input table."""
    from statistics import median

    from chem_compute_ml.sparse_multiobjective import saved_layer

    layer, obs = saved_layer(panel, key)
    labels = {r.sample_id: r.label for r in obs}
    groups, folds = panel["groups"], panel["folds"]
    train, held = set(folds), set(panel["test_subjects"])
    test = scope == "independent_test"
    target = layer["target"]
    part = held if test else train
    saved = layer["test_predictions" if test else "oof_predictions"]
    lookup = {row["sample_id"]: row for row in saved}
    if len(saved) != len(lookup) or lookup.keys() != part & labels.keys():
        raise ValueError("saved_sparse_prediction_membership_mismatch")
    if not lookup:
        raise ValueError("saved_sparse_no_measured_rows_in_scope")
    features = {f["name"]: f["unit"] for f in panel["features"]}
    points = []
    measured_train = sorted(train & labels.keys())
    for index, record in enumerate(obs):
        sid = record.sample_id
        if sid not in part:
            continue
        row = lookup[sid]
        training = [k for k in measured_train if test or folds[k] != folds[sid]]
        if (
            row["group"] != groups[sid] or row["label"] != record.label or row.get("fold") != folds.get(sid)
            or not training or row["baseline_prediction"] != median(labels[k] for k in training)
            or not finite_number(row["prediction"]) or not finite_number(row["ridge_prediction"])
            or not set(row["outside_features"]) <= features.keys()
        ):
            raise ValueError("saved_sparse_prediction_mismatch:" + sid)
        evidence = record.label_evidence
        error = row["prediction"] - record.label
        points.append(dict(
            sample_id=sid, layer=key, fidelity=layer["fidelity"], reference=layer["reference"],
            material_id=row.get("material_id"), parent_id=row.get("parent_id"),
            energy_kind=layer.get("energy_kind"), settings_hash=layer["settings_hash"],
            group=groups[sid], fold=folds.get(sid, "test"), observation_index=index,
            observation_id=evidence.observation_id, label_artifact_sha256=evidence.artifact_sha256,
            label_kind=evidence.kind, method=evidence.method, structure_sha256=(panel.get("structure_groups") or {}).get(sid),
            label=record.label, prediction=row["prediction"], prediction_minus_label=error, absolute_error=abs(error),
            training_median=row["baseline_prediction"], training_median_absolute_error=abs(row["baseline_prediction"] - record.label),
            ridge_prediction=row["ridge_prediction"], training_groups=len({groups[k] for k in training}), weight=1.0,
            outside_selected_features=[dict(name=n, unit=features[n]) for n in row["outside_features"]],
        ))
    if test:
        support = layer["calibration"]
        if support["status"] not in ("empirical", "insufficient_calibration_groups"):
            support = {}
        _test_intervals(points, lookup, support, layer["coverage"])
        # Occurrence of an element/species pair in both training and
        # calibration is separate from a descriptor-range flag or coverage.
        if "unsupported_test_subjects" in support:
            unsupported = set(support["unsupported_test_subjects"])
            if not unsupported <= lookup.keys():
                raise ValueError("saved_sparse_interval_context_mismatch")
            for point in points:
                point["interval_context_supported"] = point["sample_id"] not in unsupported
    return target, points, dict(
        layer=key, fidelity=layer["fidelity"], missing_labels=sorted(part - labels.keys()),
        panel_sha256=panel["receipt_sha256"], subject_sha256=panel["subject_sha256"],
        training_request_sha256=layer["request_sha256"],
    )


def grouped_parity(
    receipt: JsonDict, file_sha: str, scope: str, weights: dict[str, float], export_format: str | None,
    linear_feature: str | None = None, table_sha: str | None = None,
    comparison: tuple[JsonDict, str] | None = None, plot: str = "parity", feedback_round: bool = False,
    *, review: JsonDict | None = None, layer: str | None = None, formula: bool = False,
    feedback: JsonDict | None = None,
) -> JsonDict:
    import numpy as np

    if formula and (scope != "independent_test" or linear_feature or comparison or layer or export_format == "aligned_csv"):
        raise ValueError("formula_parity_requires_single_final_model_independent_test")
    if export_format == "aligned_csv" and (not table_sha or layer or comparison or linear_feature):
        raise ValueError("aligned_csv_requires_single_model_and_checked_source_table")
    if layer is not None:
        if comparison or feedback_round or linear_feature or weights or table_sha or review:
            raise ValueError("saved_sparse_use_layer_scope_and_export_only")
        target, points, panel_info = _sparse_points(receipt, layer, scope)
        linear = None
    else:
        target, points, linear = _points(receipt, scope, weights, linear_feature, formula=formula)
        if formula:
            for point in points:
                point.update(prediction_origin="formula_replay", formula_sha256=receipt["artifact_sha256"])
    if feedback_round and (comparison is None or scope != "independent_test"):
        raise ValueError("feedback_comparison_requires_independent_test_and_parent")
    link = _pair(receipt, comparison[0], points, scope, weights, feedback_round, feedback) if comparison else None
    groups = np.array([r["group"] for r in points])
    folds = {r["group"]: r["fold"] for r in points}
    relative = np.array([r["weight"] for r in points])
    residual = np.array([r["prediction_minus_label"] for r in points], dtype=float)
    baseline = np.array([abs(r["training_median"] - r["label"]) for r in points])
    outside = np.array([bool(r["outside_selected_features"]) for r in points])
    summarize: Callable[..., JsonDict] = error_summary
    grouped: Callable[..., list[JsonDict]] = group_error_records
    by_group = grouped(residual, baseline, groups, relative, outside, None, folds)

    if linear is not None or comparison is not None:
        prefix = "comparison" if comparison is not None else "linear"
        errors = np.array([abs(r[prefix + "_prediction_minus_label"]) for r in points])
        means: Callable[..., Any] = group_means
        losses = dict(zip(np.unique(groups).tolist(), means(errors, groups, relative).tolist(), strict=True))
        for row in by_group:
            row[prefix + "_mae"] = losses[row["group"]]
            if comparison is not None:
                row["model_minus_comparison_mae"] = row["model_mae"] - losses[row["group"]]
        for row in points:
            row[prefix + "_group_mae"] = losses[row["group"]]

    def scores(mask: Any) -> JsonDict:
        model = summarize(abs(residual[mask]), groups[mask], relative[mask])
        median = summarize(baseline[mask], groups[mask], relative[mask])
        count = model["groups"]
        return dict(
            model=model, training_median=median,
            **({prefix: summarize(errors[mask], groups[mask], relative[mask])}
               if linear is not None or comparison is not None else {}),
            status="unavailable" if not count else "single_group_descriptive_only" if count == 1 else "descriptive",
        )

    overall = scores(slice(None))
    if layer is not None:
        test = scope == "independent_test"
        retained = receipt["layers"][layer]["test" if test else "oof"]
        _check_metrics(retained, overall["model"])
        if not isclose(retained["macro_mae"], overall["model"]["group_mae"], rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError("saved_sparse_group_metric_mismatch")
        report = dict(
            schema_version="chem.compute.ml.grouped_parity.v1", **panel_info, scope=scope, target=target,
            file_sha256=file_sha, points_sha256=digest([scope, target, points]), overall=overall,
            worst_groups=sorted(by_group, key=lambda g: (-g["model_mae"], g["group"]))[:10],
            worst_samples=sorted(points, key=lambda r: (-r["absolute_error"], r["sample_id"]))[:10],
            outside_rows=int(outside.sum()), refitted=False, inference_executed=False,
            limitation="Measured rows in this layer only. Range flags retained, not recalculated. "
                       "Observation index is zero-based in the saved layer, not the original input. Sources not reread.",
        )
        if test:
            report["intervals"] = _interval_summary(points)
            if "interval_context_supported" in points[0]:
                report["intervals"]["unsupported_test_subjects"] = [
                    r["sample_id"] for r in points if not r["interval_context_supported"]
                ]
        return _export(points, by_group, report, export_format, plot)
    metric_key = "test_metrics" if scope == "independent_test" else "metrics"
    if formula and "partition" in receipt:
        if "withheld" in receipt:
            _check_metrics(receipt["withheld"]["metrics"], overall["model"])
    else:
        _check_metrics(receipt.get(metric_key), overall["model"])
    if comparison is not None:
        _check_metrics(comparison[0].get(metric_key), overall["comparison"])
    # Each point enters exactly one bin, using only that point's training fold.
    bins: dict[tuple[str, bool, bool | None], list[int]] = defaultdict(list)
    unseen: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(points):
        if row["training_element_status"] == "unseen":
            unseen[row["element"]].append(index)
        bins[row["training_element_status"], bool(outside[index]), row.get("outside_linear_range")].append(index)
    by_element = []
    for element, indices in unseen.items():
        stats = scores(indices)
        delta = stats["model"]["group_mae"] - stats["training_median"]["group_mae"]
        by_element.append(dict(
            element=element, model_minus_median_group_mae=delta, **stats,
            outside_selected_rows=int(outside[indices].sum()),
            overlapping_parent_rows=sum(points[i]["parent_in_training"] for i in indices),
        ))
    transfer = dict(
        unseen_by_element=sorted(by_element, key=lambda e: (-e["model"]["group_mae"], e["element"])),
        element_rows={name: sum(r["training_element_status"] == name for r in points)
                      for name in ("seen", "unseen", "unknown")},
        overlapping_parent_rows=sum(r["parent_in_training"] for r in points),
        outside_selected_rows=int(outside.sum()),
        outside_linear_rows=sum(r["outside_linear_range"] for r in points) if linear else None,
        strata=[
            dict(training_element_status=element, outside_selected_marginals=model_out,
                 outside_linear_range=line_out, **scores(indices))
            for (element, model_out, line_out), indices in sorted(bins.items())
        ],
        scope="Only evaluated rows unseen by their fit enter unseen_by_element, worst group MAE first. "
              "Nonnegative model minus median does not support model-led expansion. Negative is not validation "
              "or an estimate for unmeasured metals. Parent IDs, element occurrence and marginal ranges are distinct "
              "checks, not joint support. Groups can span strata; weights normalize within each stratum.",
    )
    parents = _parent_errors(points, table_sha, receipt.get("table_audit", {}))
    report = dict(
        transfer=transfer,
        parent_diagnostics=parents, csv_checked=bool(table_sha),
        schema_version="chem.compute.ml.grouped_parity.v1", scope=scope, target=target,
        file_sha256=file_sha, training_request_sha256=receipt["request_sha256"],
        dataset_sha256=receipt["dataset_version"]["sha256"], evaluation_weights_sha256=digest(weights),
        points_sha256=digest([scope, target, points]), overall=overall, within_selected_marginals=scores(~outside),
        outside_selected_marginals=scores(outside),
        worst_groups=sorted(by_group, key=lambda g: (-g["model_mae"], g["group"]))[:10],
        refitted=False, inference_executed=False, independent_validation=False,
        limitation="Stored predictions only. Equal groups, weights within groups; row scores unweighted. "
                   "Inside selected ranges is not joint support. No model or source authenticity check.",
    )
    if formula:
        report.update(
            inference_executed=True, formula_sha256=receipt["artifact_sha256"], model_family=receipt["model_family"],
            expression=receipt["symbolic"]["expression"], selected_features=receipt["selected_features"],
            limitation="Final data-only formula replay on declared test rows. Not cross-validation, "
                       "verification of an external run or evidence the formula was selected independently.",
        )
    if linear is not None:
        linear["model_minus_linear_group_mae"] = overall["model"]["group_mae"] - overall["linear"]["group_mae"]
        report.update(
            linear_reference=linear, baseline_fit_executed=True,
            limitation="Stored estimator predictions; only a single prespecified linear baseline was fitted. "
                       "Equal groups, weights within groups; row scores unweighted. Published ranges refer to "
                       "the estimator. No model selection, screening qualification or verification of origin.",
        )
    if comparison is not None:
        other, other_sha = comparison
        report["model_comparison"] = dict(
            primary_family=receipt["request"].get("model_family", "random_forest"),
            comparison_family=other["request"].get("model_family", "random_forest"),
            file_sha256=other_sha, training_request_sha256=other["request_sha256"],
            model_minus_comparison_group_mae=overall["model"]["group_mae"] - overall["comparison"]["group_mae"],
            groups_lower=sum(g["model_minus_comparison_mae"] < 0 for g in by_group),
            groups_higher=sum(g["model_minus_comparison_mae"] > 0 for g in by_group),
            groups_tied=sum(g["model_minus_comparison_mae"] == 0 for g in by_group),
            comparison_outside_rows=sum(bool(r["comparison_outside_selected_features"]) for r in points),
            scope="A minus B absolute error. Same rows and weights. Range strata use A; no automatic selection.",
        )
    if scope == "independent_test":
        report["intervals"] = _interval_summary(points)
        if comparison:
            report["model_comparison"]["intervals"] = _interval_summary(points, "comparison_")
    if scope == "independent_test" and receipt["request"].get("compare_baselines"):
        report["budget_guidance"] = budget_guidance(receipt, weights)
    if link:
        previous_baseline = np.array([abs(r["comparison_training_median"] - r["label"]) for r in points])
        link["previous_median_errors"] = summarize(previous_baseline, groups, relative)
        link["group_mae_change"] = report["model_comparison"]["model_minus_comparison_group_mae"]
        link["median_group_mae_change"] = (
            overall["training_median"]["group_mae"] - link["previous_median_errors"]["group_mae"]
        )
        delta = link["group_mae_change"]
        baseline = receipt["artifact"].get("model_driven_expansion", "unassessed")
        guidance = report.get("budget_guidance", {})
        test_advice = guidance.get("model_driven_expansion")
        groups_tested = overall["model"]["groups"]
        if groups_tested < 2:
            advice = "insufficient_independent_groups"
        elif baseline == "stop_baseline_not_improved":
            advice = "stop_baseline_not_improved"
        elif test_advice == "stop_test_baseline_not_improved":
            advice = test_advice
        elif delta >= 0:
            advice = "pause_no_fixed_test_improvement"
        elif test_advice and test_advice != "requires_independent_evidence":
            advice = test_advice
        else:
            advice = "review_fresh_validation_and_budget_before_expanding"
        link.update(
            fixed_test_groups=groups_tested, unit=target["unit"],
            group_mae_before=overall["comparison"]["group_mae"], group_mae_after=overall["model"]["group_mae"],
            error_direction="higher" if delta > 0 else "lower" if delta < 0 else "unchanged",
            observed_improvement=delta < 0, training_fold_guidance=baseline, model_driven_expansion=advice,
            interpretation="Equal-group MAE, current minus previous. Descriptive only; reused test, no causal "
                           "or significance claim. Exploration remains possible. No budget or execution granted.",
        )
        if guidance:
            guidance.update(model_driven_expansion=advice, group_mae_change=delta)
        report["feedback_round"] = link
    single_group_folds = sorted({row["fold"] for row in points if row["training_groups"] == 1})
    if single_group_folds:
        report["single_training_group_folds"] = single_group_folds
        report["limitation"] += " Some folds trained on one group only. Descriptive errors, not transfer evidence."
    if review:
        report["review"] = _residual_review(points, receipt["request"]["rows"], by_group, report, **review)
    return _export(points, by_group, report, export_format, plot, receipt)


def _aligned_csv(points: list[JsonDict], report: JsonDict, receipt: JsonDict) -> str:
    """Project onto checked primary records. Never combine evaluation and candidate predictions."""
    audit = receipt["table_audit"]
    labels = receipt["request"]["rows"]
    numbers = audit.get("labelled_record_numbers", range(2, 2 + len(labels)))
    rows = dict(zip(numbers, labels, strict=True))
    candidates = audit.get("candidate_records", [])
    rows.update({r["csv_record_number"]: r for r in candidates})
    if set(rows) != set(range(2, audit["rows"] + 2)):
        raise ValueError("aligned_csv_source_membership_mismatch")
    evaluated = {r["sample_id"]: r for r in points}
    # Never append manually supplied predictions that did not come from the table.
    saved = receipt.get("candidates", []) if candidates else []
    pool = {r["sample_id"]: r for r in saved}
    if len(pool) != len(saved) or pool.keys() != {r["sample_id"] for r in candidates} or any(
        not finite_number(r.get("prediction")) or "label" in r for r in saved
    ):
        raise ValueError("aligned_csv_candidate_mismatch")

    data = io.StringIO(newline="")
    writer = csv.writer(data)
    identifiers = ("sample_id", "material_id", "parent_id", "rotation_group")
    sources = audit.get("descriptor_tables", [])
    writer.writerow([
        "csv_record_number", *identifiers, "split", "target", "unit", "label", "evaluation_scope", "fold",
        "evaluation_prediction", "prediction_minus_label", "absolute_error", "candidate_prediction",
        "source_table_sha256", "receipt_file_sha256", *[f"descriptor_{i+1}_record" for i in range(len(sources))],
    ])
    for number, row in sorted(rows.items()):
        key = row["sample_id"]
        scored = evaluated.get(key, {})
        if scored and scored["csv_record_number"] != number:
            raise ValueError("aligned_csv_evaluation_identity_mismatch")
        writer.writerow([
            number, *("id:" + row[name] if row.get(name) else "" for name in identifiers),
            "candidate" if key in pool else row.get("split") or "train",
            "target:" + report["target"]["name"], "unit:" + report["target"]["unit"], row.get("label"),
            report["scope"] if scored else "", scored.get("fold"), scored.get("prediction"),
            scored.get("prediction_minus_label"), scored.get("absolute_error"), pool.get(key, {}).get("prediction"),
            "sha256:" + audit["file_sha256"], "sha256:" + report["file_sha256"],
            *(src["record_numbers_in_primary_order"][number - 2] for src in sources),
        ])
        if data.tell() > 4_000_000:
            raise ValueError("parity_export_too_large_use_summary")
    return data.getvalue()


_CSV_TEXT = (
    "For exact text IDs read CSV as text and remove one leading apostrophe if present. "
    "It escapes formula prefixes and literal leading apostrophes. Keep escapes in spreadsheets."
)


def _export(
    points: list[JsonDict], by_group: list[JsonDict], report: JsonDict, export_format: str | None, plot: str,
    receipt: JsonDict | None = None,
) -> JsonDict:
    if export_format:
        extra: JsonDict = {}
        if export_format == "aligned_csv":
            if receipt is None:
                raise ValueError("aligned_csv_requires_single_model_and_checked_source_table")
            content = _aligned_csv(points, report, receipt)
            audit = receipt["table_audit"]
            export_format, media = "csv", "text/csv"
            extra = dict(
                layout="aligned_csv", rows=audit["rows"], evaluated_rows=len(points),
                candidate_rows=len(audit.get("candidate_records", [])),
                descriptor_file_sha256=[r["file_sha256"] for r in audit.get("descriptor_tables", [])],
                scope="All primary records. Errors only for the requested scope. Candidate predictions are not labels.",
            )
        elif export_format == "csv":
            content = _csv(points, by_group, report)
            extra["text_escaping"] = _CSV_TEXT
            media = "text/csv"
        else:
            content = _svg(points, report, plot == "absolute_error")
            report["plot"] = plot
            media = "image/svg+xml"
        encoded = content.encode()
        if len(encoded) > 4_000_000:
            raise ValueError("parity_export_too_large_use_summary")
        report["export"] = dict(
            format=export_format, media_type=media, sha256=sha256(encoded).hexdigest(), content=content, **extra,
        )
    return report


def _residual_review(
    points: list[JsonDict], original: list[JsonDict], groups: list[JsonDict], report: JsonDict, *,
    limit: int, min_absolute_error: float, label_tolerance: float | None,
) -> JsonDict:
    """Inspect only observations in the chosen evaluation scope, after scoring every row."""
    repeats: dict[tuple[Any, ...], list[JsonDict]] = defaultdict(list)
    selected = []
    for point in points:
        src = original[point["request_index"]]
        evidence = src.get("label_evidence") or {}
        row = dict(
            point, range_status="outside_selected_ranges" if point["outside_selected_features"] else "within_selected_ranges_only",
            meets_error_threshold=point["absolute_error"] >= min_absolute_error,
            reference=src.get("reference"), settings_hash=src.get("settings_hash"),
            observation_id=evidence.get("observation_id"), label_artifact_sha256=evidence.get("artifact_sha256"),
            label_check="not_requested" if label_tolerance is None else "insufficient_identity",
            repeat_label_span=None, peer_sample_id=None, peer_task_id=None, peer_label=None,
        )
        selected.append(row)
        if label_tolerance is None or not (src.get("structure_sha256") and row["reference"] and row["settings_hash"]):
            continue
        # A shared structure is not evidence of the same calculation or state.
        # Require matching reported context and exact inputs; never infer error.
        key = (
            src["structure_sha256"], row["reference"], row["settings_hash"], point["fold"],
            point["material_id"], point["parent_id"], point["species"], point["element"],
            src.get("electronic_observation_sha256"), evidence.get("kind"), evidence.get("method"), tuple(src["values"]),
        )
        repeats[key].append(row)
    if label_tolerance is not None:
        for cohort in repeats.values():
            if len(cohort) == 1:
                cohort[0]["label_check"] = "no_comparable_repeat"
                continue
            low = min(cohort, key=lambda r: r["label"])
            high = max(cohort, key=lambda r: r["label"])
            span = high["label"] - low["label"]
            for row in cohort:
                peer = high if row["label"] - low["label"] <= high["label"] - row["label"] else low
                if peer is row:
                    peer = cohort[1]
                row.update(
                    label_check="spread_above_tolerance" if span > label_tolerance else "within_tolerance",
                    repeat_label_span=span, peer_sample_id=peer["sample_id"], peer_task_id=peer["task_id"], peer_label=peer["label"],
                )
    matched = [r for r in selected if r["meets_error_threshold"] or r["label_check"] == "spread_above_tolerance"]
    matched.sort(key=lambda r: (-r["absolute_error"], r["request_index"]))
    rows = matched[:limit]
    export = None
    if rows:
        content = _csv(rows, groups, report)
        encoded = content.encode()
        if len(encoded) > 4_000_000:
            raise ValueError("review_export_too_large_reduce_limit")
        export = dict(
            format="csv", media_type="text/csv", content=content, sha256=sha256(encoded).hexdigest(),
            text_escaping=_CSV_TEXT,
        )
    return dict(
        population=len(points), matched=len(matched), omitted=len(matched) - len(rows), rows=rows, export=export,
        min_absolute_error=min_absolute_error, label_tolerance=label_tolerance, unit=report["target"]["unit"],
        scope="Review signals only: full-scope metrics unchanged. Matched records are not verified replicates. "
              "Large residuals or label spread do not establish mislabelling. Marginal ranges are not joint support.",
    )


def _csv(points: list[JsonDict], groups: list[JsonDict], report: JsonDict) -> str:
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    comparison = report.get("model_comparison")
    extra = ["model_minus_comparison_group_mae", "primary_file_sha256", "comparison_file_sha256"] if comparison else []
    writer.writerow([*points[0], "group_mae", "baseline_group_mae", "scope", "target", "unit", "points_sha256", *extra])
    by_id = {row["group"]: row for row in groups}
    for point in points:
        group = by_id[point["group"]]
        values = [
            *point.values(), group["model_mae"], group["training_median_mae"], report["scope"],
            report["target"]["name"], report["target"]["unit"], report["points_sha256"],
        ]
        if comparison:
            values.extend([group["model_minus_comparison_mae"], report["file_sha256"], comparison["file_sha256"]])
        writer.writerow([
            json.dumps(v) if isinstance(v, list) else
            # Also escape the escape marker, so -12 and '-12 remain distinct IDs.
            "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@", "'")) else v
            for v in values
        ])
        if data.tell() > 4_000_000:
            raise ValueError("parity_export_too_large_use_summary")
    return data.getvalue()


def _bounds(row: JsonDict, prefix: str, unit: str) -> str:
    if prefix + "interval_lower" not in row:
        return ""
    return (
        f' · interval [{row[prefix+"interval_lower"]:.8g}, {row[prefix+"interval_upper"]:.8g}] {unit}'
        f' · covered: {row[prefix+"interval_covered"]} · group covered: {row[prefix+"interval_group_covered"]}'
    )


def _point_origin(row: JsonDict, unit: str) -> str:
    if "observation_index" in row:
        return (
            f' · reference: {row["label"]:.12g} {unit} · layer: {escape(row["layer"])}'
            f' · group: {escape(row["group"])} · observation index: {row["observation_index"]}'
            f' · declared observation: {escape(row["observation_id"])} ({row["label_artifact_sha256"][:12]})'
        )
    origin = (
        f' · reference: {row["label"]:.12g} {unit} · parent: {escape(row["parent_id"])}'
        f' · request index: {row["request_index"]} · parent overlap: {row["parent_in_training"]}'
        f' · element: {row["training_element_status"]} {escape(row["element"] or "")}'
    )
    if row["training_groups"] == 1:
        origin += " · trained on one group only"
    if row.get("task_id"):
        origin += f' · task: {escape(row["task_id"])}'
    if row.get("observation_id"):
        origin += f' · declared observation: {escape(row["observation_id"])} ({row["label_artifact_sha256"][:12]})'
    if "csv_record_number" in row:
        origin += f' · CSV record: {row["csv_record_number"]}'
    for src in row.get("descriptor_records", []):
        origin += f' · descriptor {src["table_1based"]} record: {src["csv_record_number"]} ({src["file_sha256"][:12]})'
    return origin


def _outside(row: JsonDict, prefix: str = "") -> str:
    # Keep large holdout plots readable; the point data and CSV are unabridged.
    columns = row[prefix + "outside_selected_features"]
    omitted = max(0, len(columns) - 3)
    return "".join(
        f' · {escape(item["name"])}: {item["value"]:.8g} {escape(item["unit"])}'
        f' outside [{item["train_min"]:.8g}, {item["train_max"]:.8g}]'
        if "value" in item else f' · outside: {escape(item["name"])} ({escape(item["unit"])})'
        for item in columns[:3]
    ) + (f" · {omitted} more outside selected ranges" if omitted else "")


def _svg(points: list[JsonDict], report: JsonDict, error_plot: bool) -> str:
    """Square shared axes, all observed points, no smoothing or data-dependent clipping."""
    target = report["target"]
    title = f'{target["name"]} ({target["unit"]})'
    if not title.isprintable() or len(title) > 48:
        raise ValueError("parity_axis_label_not_displayable_use_csv")
    label = escape(title)
    linear = report.get("linear_reference")
    comparison = report.get("model_comparison")
    axes = ["label", "prediction", "linear_prediction"] if linear else ["label", "prediction"]
    if comparison:
        axes.append("comparison_prediction")
    heading, horizontal, vertical = "Predicted vs reference", "Reference", "Predicted"
    equality = "prediction = label"
    if error_plot:
        opponent = "comparison" if comparison else "linear" if linear else "training_median"
        name = "B" if comparison else "Linear" if linear else "Training median"
        axes = ["absolute_error", opponent + "_absolute_error"]
        heading, horizontal, vertical = "Paired absolute errors", "A |error| ·", name + " |error| ·"
        equality = "equal absolute errors"
    values = [row[k] for row in points for k in axes]
    lo, hi = (0.0 if error_plot else min(values)), max(values)
    span = hi - lo
    if not span:
        span = max(abs(lo) * .1, 1.0)
        if not error_plot:
            lo -= span / 2
    if "layer" in report:
        footer = (f'Layer {escape(report["layer"])} · {escape(report["fidelity"])} · '
                  f'{len(report["missing_labels"])} missing labels not scored')
    else:
        transfer = report["transfer"]
        elements = transfer["element_rows"]
        footer = (
            f'Rows · element seen {elements["seen"]} / unseen {elements["unseen"]} / unknown {elements["unknown"]}'
            f' · parent overlap {transfer["overlapping_parent_rows"]}'
        )
        if linear:
            footer += f' · Linear outside {transfer["outside_linear_rows"]}'
    actual = report["overall"]
    model, baseline = actual["model"], actual["training_median"]
    height = 808 if "intervals" in report else 780
    unseen = report.get("transfer", {}).get("unseen_by_element", [])
    caption_y = height + 15
    if error_plot and unseen:
        height += 30 + 20 * min(10, len(unseen))
    status = "one training group in some folds · descriptive only" if report.get("single_training_group_folds") else actual["status"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}" viewBox="0 0 720 {height}" '
        'font-family="sans-serif" fill="#163149" font-size="14">',
        f'<metadata>{report["points_sha256"]}</metadata>',
        f'<rect width="720" height="{height}" fill="white"/>',
        f'<text x="50" y="38" font-size="22">{heading} · {report["scope"]}</text>',
        f'<text x="50" y="65">{model["rows"]} rows · {model["groups"]} groups · {status}</text>',
        f'<text x="50" y="87">Group MAE: {model["group_mae"]:.5g}  ·  '
        f'training median: {baseline["group_mae"]:.5g} {escape(target["unit"])}</text>',
        '<g text-anchor="middle">',
        f'<text x="390" y="708">{horizontal} {label}</text>',
        f'<text transform="translate(23 392) rotate(-90)">{vertical} {label}</text>',
    ]
    if report.get("formula_sha256"):
        svg.append(f'<text x="50" y="107">Final formula replay · {report["formula_sha256"][:12]}</text>')
    if comparison:
        marker = "" if error_plot else "◇ "
        outside_mark = "" if error_plot else "◆ "
        svg.append(
            f'<text x="50" y="107" text-anchor="start" fill="#6b399e">A: {report["file_sha256"][:10]}'
            f' · {marker}B: {comparison["file_sha256"][:10]} · B group MAE: '
            f'{actual["comparison"]["group_mae"]:.5g} · {outside_mark}B outside: {comparison["comparison_outside_rows"]}</text>'
        )
    if linear:
        marker = "" if error_plot else "◇ "
        name = str(linear["feature"]["name"])
        if not name.isprintable() or len(name) > 32:
            raise ValueError("parity_axis_label_not_displayable_use_csv")
        svg.append(
            f'<text x="50" y="107" text-anchor="start" fill="#6b399e">{marker}Linear ({escape(name)}): '
            f'{actual["linear"]["group_mae"]:.5g} {escape(target["unit"])}</text>'
        )
    # Absolute energies can share many leading digits. Never round a tick
    # farther than half a pixel on the 500 px axis, or change the zero of energy.
    positions = [lo + span * (i / 4) for i in range(5)]
    for digits in range(5, 13):
        ticks = [f"{value:.{digits}g}" for value in positions]
        if len(set(ticks)) == 5 and all(
            abs(float(tick) - value) <= span / 1000 for tick, value in zip(ticks, positions, strict=True)
        ):
            break
    else:
        raise ValueError("parity_axis_precision_insufficient_use_csv")
    for i, tick in enumerate(ticks):
        x, y = 140 + 125 * i, 640 - 125 * i
        # Reserve the rotated axis title's gutter for long absolute values.
        fit = ' textLength="78" lengthAdjust="spacingAndGlyphs" font-size="12"' if len(tick) > 9 else ""
        svg.extend([
            f'<path d="M{x} 120V660 M120 {y}H660" stroke="#dbe4ed"/>',
            f'<text x="{x}" y="677"{fit}>{tick}</text>',
            f'<text x="112" y="{y+5}" text-anchor="end"{fit}>{tick}</text>',
        ])
    diagonal = "M140 640L640 140" if error_plot else "M120 660L660 120"
    svg.extend([
        f'</g><path d="{diagonal}" stroke="#64748b" stroke-dasharray="6 4"/>',
        '<text x="64" y="745" fill="#006b73">● Within A selected ranges</text>',
        '<text x="300" y="745" fill="#b54413">▲ Outside</text>',
        f'<text x="460" y="745">Dashed: {equality}</text>',
        f'<text x="360" y="769" font-size="12" text-anchor="middle">{footer}</text>',
    ])
    if "intervals" in report:
        def caption(info: JsonDict) -> str:
            if info["status"] == "empirical":
                return f'{info["covered_groups"]}/{info["groups"]} groups covered (nominal {info["nominal"]:.3g})'
            return "insufficient calibration" if info["status"] == "insufficient_calibration_groups" else "not retained"

        note = "Diagnostic intervals · A: " + caption(report["intervals"])
        if unsupported := report["intervals"].get("unsupported_test_subjects"):
            note += f" · unsupported contexts: {len(unsupported)}"
        if comparison:
            note += " · B: " + caption(comparison["intervals"])
        svg.append(f'<text x="360" y="792" font-size="12" text-anchor="middle">{note}</text>')
    if error_plot and unseen:
        svg.append(
            f'<text x="50" y="{caption_y}">Unseen elements · largest group MAE first '
            f'({min(10, len(unseen))}/{len(unseen)}) · A vs training median ({escape(target["unit"])})</text>'
        )
        for k, entry in enumerate(unseen[:10], 1):
            stats = entry["model"]
            svg.append(
                f'<text x="50" y="{caption_y + 20*k}" font-size="13">'
                f'{escape(entry["element"])} · {stats["groups"]} groups / {stats["rows"]} rows · '
                f'{stats["group_mae"]:.5g} vs {entry["training_median"]["group_mae"]:.5g} · '
                f'Δ {entry["model_minus_median_group_mae"]:+.5g}</text>'
            )
    unit = escape(target["unit"])
    for row in points:
        x = 140 + 500 * ((row[axes[0]] - lo) / span)
        y = 640 - 500 * ((row[axes[1]] - lo) / span)
        origin = _point_origin(row, unit)
        if row.get("interval_context_supported") is False:
            origin += " · unsupported element/species interval context"
        bounds = _bounds(row, "", unit)
        other_bounds = _bounds(row, "comparison_", unit)
        if error_plot:
            if other_bounds:
                bounds += " · B" + other_bounds
            origin += f' · paired absolute error: {row[axes[1]]:.12g}'
            if comparison:
                origin += f' · B index: {row["comparison_request_index"]} · B outside: {bool(row["comparison_outside_selected_features"])}'
                origin += _outside(row, "comparison_")
        elif linear or comparison:
            prefix = "linear" if linear else "comparison"
            other = 640 - 500 * ((row[prefix + "_prediction"] - lo) / span)
            outside = row["outside_linear_range"] if linear else bool(row["comparison_outside_selected_features"])
            fill = "#6b399e" if outside else "none"
            details = (
                f'outside linear range: {outside} · linear - label: {row["linear_prediction_minus_label"]:.6g}'
                if linear else
                f'B prediction: {row["comparison_prediction"]:.12g} · absolute error: '
                f'{row["comparison_absolute_error"]:.12g} · B outside: {outside} · '
                f'B index: {row["comparison_request_index"]} · A - B absolute error: {row["absolute_error_delta"]:.12g}'
            )
            svg.append(
                f'<path transform="translate({x:.3f} {other:.3f})" d="M0 -6L6 0L0 6L-6 0Z" '
                f'fill="{fill}" stroke="#6b399e"><title>{escape(row["sample_id"])} · '
                f'{details}{other_bounds}{_outside(row, "comparison_") if comparison else ""}{origin}</title></path>'
            )
        symbol = (
            '<path d="M0 -5L5 4H-5Z" fill="#b54413"/>' if row["outside_selected_features"] else
            '<circle r="4" fill="#006b73"/>'
        )
        svg.append(
            f'<g transform="translate({x:.3f} {y:.3f})" opacity="0.75">'
            f'<title>{escape(row["sample_id"])} · prediction: {row["prediction"]:.12g} · '
            f'prediction - label: {row["prediction_minus_label"]:.6g} · absolute error: '
            f'{row["absolute_error"]:.12g}{bounds}{_outside(row)}{origin}</title>'
            f'{symbol}</g>'
        )
    return "".join(svg) + "</svg>"
