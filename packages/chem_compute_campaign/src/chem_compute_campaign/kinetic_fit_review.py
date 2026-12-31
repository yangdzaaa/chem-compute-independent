"""Inspect recorded observation errors, without fitting or integrating again."""

from typing import Any

from pydantic import Field

from .kinetic_handoff import Input, Name

Row = dict[str, Any]


class FitReview(Input):
    condition_id: Name | None = None
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=12, ge=1, le=64)
    include_plot: bool = False


def _window(total: int, pick: FitReview) -> Row:
    stop = pick.offset + pick.limit
    return dict(offset=pick.offset, next_offset=stop if stop < total else None)


def _plot(review: Row) -> Row:
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSeriesStyle,
        PlotSource,
        ScientificPlot,
    )

    datasets = []
    title = "Held out" if review["partition"] == "holdout" else "Training"
    origin = ", ".join(sorted({r["effective_source"]["kind"] for r in review["rows"]}))
    for key, label, style in (
        ("full", title, PlotSeriesStyle(marker="circle", marker_size_pt=12)),
        ("omitted_group", "Group omitted", PlotSeriesStyle(marker="square", marker_size_pt=7)),
    ):
        points, sources = [], {}
        for i, row in enumerate(review["rows"], review["offset"] + 1):
            value = row if key == "full" else row.get(key)
            if not value or not value.get("valid_for_scoring"):
                continue
            points.append(PlotPoint(point_id=row["id"], x=i, y=value["weighted_residual"]))
            sources[row["id"]] = dict(
                observation=row["observation"], effective_source=row["effective_source"],
                **{k: value[k] for k in ("predicted", "effective_sigma", "sigma_basis", "residual_in_reported_unit")},
            )
        if points:
            datasets.append(PlotDataset(
                dataset_id=key, label=label, points=points,
                style=style,
                source=PlotSource(
                    source_ref={k: review[k] for k in ("problem_sha256", "condition_id", "group", "partition")},
                    analysis_input_identity={"condition": review["condition"]}, point_sources=sources,
                    data_note="Prediction minus observation in the noise model, divided by effective sigma. "
                    "Not whitened; correlated observations are not independent.",
                ),
            ))
    if not datasets:
        return dict(status="unavailable", reason="no_scored_observations_on_page")
    plot = ScientificPlot(
        figure_id="kinetic-fit-residuals", kind="scatter", title=f"Fit residuals: {review['condition_id']} ({origin})",
        x_axis=PlotAxis(label="Observation index (1-based)", minor_ticks=0),
        y_axis=PlotAxis(label="Signed standardized residual"), datasets=datasets,
    )
    return dict(status="ok", document=plot.model_dump(mode="json"), figure_identity=plot.identity())


def _omit_group(fit: Row, review: Row) -> None:
    """Compare only the same observations, refitted without this entire group."""
    matches = [f for f in fit.get("cross_validation", []) if f["withheld_group"] == review["group"]]
    if not matches:
        return
    fold, = matches
    fields = ("withheld_group", "fitting_groups", "status", "selected_local_rank")
    meta = review["omitted_group"] = {k: fold[k] for k in fields if k in fold}
    if review["group"] in meta.get("fitting_groups", []):
        raise ValueError("withheld_group_in_refit_training")
    validation = fold.get("validation") or {}
    for condition in validation.get("conditions", []):
        if (condition["condition_id"], condition["group"]) != (review["condition_id"], review["group"]):
            continue
        meta.update(condition_status=condition["status"], error=condition.get("error"))
        alternatives = {r["id"]: r for r in condition.get("observations", [])}
        for row in review["rows"]:
            other = alternatives.get(row["id"])
            if not other or any(other[k] != row[k] for k in ("observation", "effective_source", "sigma_basis")):
                row["omitted_group"] = {"reason": "matching_observation_unavailable"}
                continue
            row["omitted_group"] = {k: v for k, v in other.items() if k not in ("observation", "effective_source")}
        return


def fit_review(fit: Row, pick: FitReview) -> Row:
    if fit.get("mode") != "fit":
        raise ValueError("expected_recorded_fit_kinetics")
    report = dict(
        fit_status=fit["status"], problem_sha256=fit["problem_sha256"], scientific_qualification=fit["scientific_qualification"],
        data_origin_verified=fit["data_origin_verified"],
    )
    if "observation_table" in fit:
        report["observation_table"] = fit["observation_table"]
    if fit["status"] != "converged" or "input_conditions" not in fit:
        return dict(report, status="unavailable", reason="fit_not_converged" if fit["status"] != "converged"
                    else "condition_rows_not_saved_in_summary")
    conditions = fit["input_conditions"]
    if not pick.condition_id:
        if pick.include_plot:
            raise ValueError("choose_fit_condition_before_plotting")
        return dict(
            report, status="available", condition_count=len(conditions), **_window(len(conditions), pick),
            conditions=[{k: row[k] for k in ("id", "partition", "group", "temperature_k")}
                        for row in conditions[pick.offset:pick.offset + pick.limit]],
        )
    context = next((row for row in conditions if row["id"] == pick.condition_id), None)
    if not context:
        raise ValueError("unknown_kinetic_fit_condition")
    assessment = "training" if context["partition"] == "training" else "independent_validation"
    data = next((c for c in (fit.get(assessment) or {}).get("conditions", [])
                 if c["condition_id"] == pick.condition_id and c["group"] == context["group"]), None)
    report.update(condition_id=pick.condition_id, partition=context["partition"], group=context["group"],
                  condition={k: context[k] for k in (
                      "source", "network_sha256", "standard_state", "method_profile", "temperature_k",
                      "che", "potential_response",
                  ) if k in context})
    if not data:
        return dict(report, status="unavailable", reason="condition_predictions_not_recorded")
    observations = data.get("observations", [])
    report.update(
        status=data["status"], observation_count=len(observations), error=data.get("error"),
        **_window(len(observations), pick),
        score_basis=fit["objective"]["residual"], condition_metrics=data.get("metrics"),
        rows=[dict(row) for row in observations[pick.offset:pick.offset + pick.limit]],
    )
    if data.get("error_correlation"):
        correlation = data["error_correlation"]
        report["error_correlation"] = {k: v for k, v in correlation.items() if k != "whitened_order"}
        positions = {name: i for i, name in enumerate(correlation["whitened_order"])}
        for row in report["rows"]:
            if row["id"] in positions:
                row["whitened_index"] = positions[row["id"]]
    if assessment == "training":
        _omit_group(fit, report)
    if pick.include_plot:
        report["plot"] = _plot(report)
    return report
