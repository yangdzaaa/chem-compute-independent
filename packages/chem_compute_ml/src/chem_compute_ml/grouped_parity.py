"""Project retained grouped predictions as descriptive data, never estimator inputs."""

import csv
import io
import json
from collections.abc import Callable
from hashlib import sha256
from html import escape
from math import isclose
from typing import Any

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.candidate_eligibility import finite_number
from chem_compute_ml.feature_explanation_model import evaluations, read_batch
from chem_compute_ml.feature_explanation_statistics import error_summary, group_error_records
from chem_compute_ml.grouped_regression import _dataset_version, select_training_columns
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.split_calibration import components


def _points(receipt: JsonDict, scope: str, weights: dict[str, float]) -> tuple[JsonDict, list[JsonDict]]:
    import numpy as np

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
    batch, _, x, y, groups, provenance = read(raw, None)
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
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("saved_regression_missing_evaluation_rows")
    lookup = {item["sample_id"]: item for item in records}
    ids = {batch.rows[i].sample_id for plan in plans for i in plan.held}
    if set(lookup) != ids or len(records) != len(ids):
        raise ValueError("saved_regression_evaluation_membership_mismatch")
    if weights.keys() - ids:
        raise ValueError("evaluation_weights_out_of_scope")
    names = [column.name for column in batch.features]
    cohort = [row for row in batch.rows if test or row.split in (None, "train")]
    indices = {r.sample_id: g for r, g in zip(cohort, components(cohort), strict=True)}
    folds = [receipt] if test else receipt.get("folds")
    if not isinstance(folds, list) or len(folds) != len(plans):
        raise ValueError("saved_regression_fold_mismatch")
    points = []
    for plan, fold in zip(plans, folds, strict=True):
        train = x[plan.train]
        median = float(np.median(y[plan.train]))
        selected = select(train, y[plan.train], batch.select_k)
        if (
            not isinstance(fold, dict) or (not test and fold.get("fold") != plan.name)
            or fold.get("selected_features") != [names[i] for i in selected]
        ):
            raise ValueError("saved_regression_selection_mismatch")
        low, high = train.min(axis=0), train.max(axis=0)
        selected_columns = set(selected)
        elements = {batch.rows[i].element for i in plan.train}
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
            points.append(dict(
                sample_id=sample.sample_id, material_id=sample.material_id, parent_id=sample.parent_id,
                element=sample.element, species=sample.species, group=str(groups[i]), fold=plan.name,
                label=sample.label, prediction=row["prediction"], training_median=median,
                prediction_minus_label=row["prediction"] - sample.label,
                weight=weights.get(sample.sample_id, 1.0),
                unseen_training_element=sample.element not in elements if sample.element else None,
                outside_selected_features=[
                    dict(name=names[j], unit=batch.features[j].unit, value=float(x[i, j]),
                         train_min=float(low[j]), train_max=float(high[j]))
                    for j in outside if j in selected_columns
                ],
            ))
    return batch.target.model_dump(), points


def grouped_parity(
    receipt: JsonDict, file_sha: str, scope: str, weights: dict[str, float], export_format: str | None,
) -> JsonDict:
    import numpy as np

    target, points = _points(receipt, scope, weights)
    groups = np.array([r["group"] for r in points])
    folds = {r["group"]: r["fold"] for r in points}
    relative = np.array([r["weight"] for r in points])
    residual = np.array([r["prediction_minus_label"] for r in points], dtype=float)
    baseline = np.array([abs(r["training_median"] - r["label"]) for r in points])
    outside = np.array([bool(r["outside_selected_features"]) for r in points])
    summarize: Callable[..., JsonDict] = error_summary
    grouped: Callable[..., list[JsonDict]] = group_error_records
    by_group = grouped(residual, baseline, groups, relative, outside, None, folds)

    def scores(mask: Any) -> JsonDict:
        model = summarize(abs(residual[mask]), groups[mask], relative[mask])
        median = summarize(baseline[mask], groups[mask], relative[mask])
        count = model["groups"]
        return dict(
            model=model, training_median=median,
            status="unavailable" if not count else "single_group_descriptive_only" if count == 1 else "descriptive",
        )

    overall = scores(slice(None))
    saved = receipt.get("test_metrics" if scope == "independent_test" else "metrics")
    if not isinstance(saved, dict) or saved.get("count") != len(points) or any(
        not finite_number(saved.get(key))
        or not isclose(saved[key], overall["model"]["row_" + key], rel_tol=1e-12, abs_tol=1e-14)
        for key in ("mae", "rmse")
    ):
        raise ValueError("saved_regression_evaluation_metric_mismatch")
    report = dict(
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
    if export_format:
        if export_format == "csv":
            content = _csv(points, by_group, report)
            media = "text/csv"
        else:
            content = _svg(points, report)
            media = "image/svg+xml"
        encoded = content.encode()
        if len(encoded) > 4_000_000:
            raise ValueError("parity_export_too_large_use_summary")
        report["export"] = dict(
            format=export_format, media_type=media, sha256=sha256(encoded).hexdigest(), content=content,
        )
    return report


def _csv(points: list[JsonDict], groups: list[JsonDict], report: JsonDict) -> str:
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow([*points[0], "group_mae", "baseline_group_mae", "scope", "target", "unit", "points_sha256"])
    by_id = {row["group"]: row for row in groups}
    for point in points:
        group = by_id[point["group"]]
        values = [
            *point.values(), group["model_mae"], group["training_median_mae"], report["scope"],
            report["target"]["name"], report["target"]["unit"], report["points_sha256"],
        ]
        writer.writerow([
            json.dumps(v) if isinstance(v, list) else
            "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
            for v in values
        ])
        if data.tell() > 4_000_000:
            raise ValueError("parity_export_too_large_use_summary")
    return data.getvalue()


def _svg(points: list[JsonDict], report: JsonDict) -> str:
    """Square shared axes, all observed points, no smoothing or data-dependent clipping."""
    target = report["target"]
    title = f'{target["name"]} ({target["unit"]})'
    if not title.isprintable() or len(title) > 48:
        raise ValueError("parity_axis_label_not_displayable_use_csv")
    label = escape(title)
    values = [row[k] for row in points for k in ("label", "prediction")]
    lo, hi = min(values), max(values)
    span = hi - lo
    if not span:
        span = max(abs(lo) * .1, 1.0)
        lo -= span / 2
    actual = report["overall"]
    model, baseline = actual["model"], actual["training_median"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="780" viewBox="0 0 720 780" '
        'font-family="sans-serif" fill="#163149" font-size="14">',
        f'<metadata>{report["points_sha256"]}</metadata>',
        '<rect width="720" height="780" fill="white"/>',
        f'<text x="50" y="38" font-size="22">Predicted vs reference · {report["scope"]}</text>',
        f'<text x="50" y="65">{model["rows"]} rows · {model["groups"]} groups · {actual["status"]}</text>',
        f'<text x="50" y="87">Group MAE: {model["group_mae"]:.5g}  ·  '
        f'training median: {baseline["group_mae"]:.5g} {escape(target["unit"])}</text>',
        '<g text-anchor="middle">',
        f'<text x="390" y="708">Reference {label}</text>',
        f'<text transform="translate(23 392) rotate(-90)">Predicted {label}</text>',
    ]
    ticks = [f"{lo + span * (i / 4):.5g}" for i in range(5)]
    if len(set(ticks)) != len(ticks):
        raise ValueError("parity_axis_precision_insufficient_use_csv")
    for i, tick in enumerate(ticks):
        x, y = 140 + 125 * i, 640 - 125 * i
        svg.extend([
            f'<path d="M{x} 120V660 M120 {y}H660" stroke="#dbe4ed"/>',
            f'<text x="{x}" y="677">{tick}</text>',
            f'<text x="112" y="{y+5}" text-anchor="end">{tick}</text>',
        ])
    svg.extend([
        '</g><path d="M120 660L660 120" stroke="#64748b" stroke-dasharray="6 4"/>',
        '<text x="64" y="745" fill="#006b73">● Within selected ranges</text>',
        '<text x="300" y="745" fill="#b54413">▲ Outside</text>',
        '<text x="470" y="745">Dashed: prediction = label</text>',
    ])
    for row in points:
        x = 140 + 500 * ((row["label"] - lo) / span)
        y = 640 - 500 * ((row["prediction"] - lo) / span)
        symbol = (
            '<path d="M0 -5L5 4H-5Z" fill="#b54413"/>' if row["outside_selected_features"] else
            '<circle r="4" fill="#006b73"/>'
        )
        svg.append(
            f'<g transform="translate({x:.3f} {y:.3f})" opacity="0.75">'
            f'<title>{escape(row["sample_id"])} · prediction - label: {row["prediction_minus_label"]:.6g}</title>'
            f'{symbol}</g>'
        )
    return "".join(svg) + "</svg>"
