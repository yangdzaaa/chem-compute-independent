"""Render measured MSD curves without pooling mismatched grids or block errors."""

from __future__ import annotations

import csv
import io
import json

from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot

from .bias_report import _style
from .msd_comparison import Record, _mean_fit


def msd_files(
    conditions: list[Record], common: Record | None = None
) -> list[tuple[str, bytes]]:
    # shared_lag is local to replicas of one condition, even for a single run.
    across = set(common["lag_ps"]) if common and "lag_ps" in common else None
    files = []
    occupancy: dict[str, list[Record]] = {
        "retained_origin_fraction": [],
        "endpoint_occupied_fraction": [],
    }
    counts = (
        (
            "initially_occupied_origins",
            "surviving_origins",
            "reentered_origins",
            "endpoint_occupied_fraction",
        )
        if conditions and "marker" in conditions[0]["msd_comparison"]
        else ()
    )
    stream = io.StringIO(newline="")
    has_reference = any(
        run.get("drift_reference_atom_indices")
        for condition in conditions for run in condition["msd_comparison"]["replicas"]
    )
    writer = csv.writer(stream)
    writer.writerow(
        [
            "condition",
            "basis",
            "component",
            "series",
            "seed",
            "blocks",
            "lag_ps",
            "msd_nm2",
            "sem_nm2",
            "sem_kind",
            "fit_point",
            "slope_nm2_ps",
            "candidate_diffusion_cm2_s",
            "marker",
            "layer_left_nm",
            "layer_right_nm",
            "cohort",
            "origin_pairs",
            "retained_origin_fraction",
            "other_cohort_msd_nm2",
            "mobile_selection",
            "mobile_atom_count",
            "mobile_molecule_count",
            "refit_status",
            "log_log_exponent",
            "log_log_unavailable",
            "log_log_point",
            "shared_lag",
            "comparison_status",
            *(["shared_across_conditions", "cross_condition_status"] if common else []),
            *(["drift_reference_count", "drift_reference_first_indices"] if has_reference else []),
            *counts,
        ]
    )
    for i, condition in enumerate(conditions):
        motion = condition["msd_comparison"]
        series = list(motion["replicas"])
        if len(series) > 1 and motion["status"] == "common_grid":
            series.append(motion)
        datasets: list[Record] = []
        for j, curve in enumerate(series):
            aggregate = curve is motion
            refs = (series[0] if aggregate else curve).get("drift_reference_atom_indices") or []
            fit = motion if aggregate else curve.get("fit") or {}
            support = curve.get("fit_lag_ps") or []
            review = (motion.get("mean_fit") if aggregate else fit) or {}
            if "requested_fit_ps" not in review:
                review = {}
            # Native directional fits already have an exact measured window.
            # Diagnose that support without changing the block fit or marking
            # it as a user-requested refit. Regional curves may contain gaps.
            log_review = review
            if support and not review and "marker" not in motion:
                log_review = _mean_fit(curve, motion["dimensions"], [support[0], support[-1]])
            errors = curve.get("sem_nm2" if aggregate else "block_sem_nm2")
            points = []
            origins = curve.get("origin_pairs")
            retained = curve.get("retained_origin_fraction")
            other = curve.get("other_cohort_msd_nm2")
            blocks = curve.get("molecule_blocks") or []
            atom_count = len(curve.get("mobile_atom_indices") or []) or sum(
                b["count"] * len(b["masses_da"]) for b in blocks
            )
            molecule_count = len(curve.get("molecules") or []) or sum(b["count"] for b in blocks)
            for k, (t, y) in enumerate(zip(curve["lag_ps"], curve["msd_nm2"], strict=True)):
                error = errors[k] if errors is not None else None
                writer.writerow(
                    [
                        condition["label"],
                        motion["basis"],
                        motion["component"],
                        "mean" if aggregate else "run",
                        curve.get("seed"),
                        curve.get("completed_blocks"),
                        t,
                        y,
                        error,
                        "replica"
                        if aggregate
                        else "block"
                        if errors is not None
                        else "unavailable",
                        t in support,
                        fit.get("slope_nm2_ps"),
                        fit.get("candidate_diffusion_cm2_s"),
                        motion.get("marker"),
                        *motion.get("layer_nm", (None, None)),
                        motion.get("cohort"),
                        origins[k] if origins else None,
                        retained[k] if retained else None,
                        other[k] if other else None,
                        curve.get("mobile_selection"),
                        atom_count or None,
                        molecule_count or None,
                        review.get("reason", review.get("status")),
                        log_review.get("log_log_exponent"),
                        log_review.get("exponent_unavailable", log_review.get("reason")),
                        t in log_review["positive_log_lag_ps"]
                        if log_review.get("log_log_exponent") is not None
                        else None,
                        t in motion["shared_lag_ps"] if motion.get("shared_lags_only") else None,
                        motion["status"],
                        *([t in across if across is not None else None, common["status"]] if common else []),
                        *([len(refs), ",".join(map(str, refs[:8]))] if has_reference else []),
                        *(curve[key][k] if key in curve else None for key in counts),
                    ]
                )
                # Do not superimpose within- and between-replica errors.
                points.append(
                    dict(
                        x=t,
                        y=y,
                        point_id=f"series-{j}-lag-{k}",
                        error=error if aggregate or len(series) == 1 else None,
                    )
                )
            label = (
                "Mean (replica SEM)"
                if aggregate
                else f"Seed {curve['seed']}"
                if curve.get("seed") is not None
                else "Run"
            )
            if refs and motion["status"] == "different_drift_reference":
                label += f" (relative to {len(refs)} atoms)"
            if len(series) == 1 and errors is not None:
                label += " (block SEM)"
            if len(series) == 1 and other:
                label += f" ({motion['cohort']})"
            datasets.append(
                dict(
                    dataset_id=f"series-{j}",
                    label=label,
                    x_unit="ps",
                    y_unit="nm²",
                    points=points,
                    style=dict(
                        marker="circle",
                        marker_size_pt=4,
                        color="#161616" if aggregate else None,
                        width_pt=2.4 if aggregate else 1.4,
                        opacity=0.6 if len(series) > 1 and not aggregate else 1,
                    ),
                    source=dict(
                        engine="md_analysis_interface",
                        source_sha256=condition["profile_sha256"],
                        source_ref={"file": condition["profile_file"]},
                        data_note=motion["scope"],
                    ),
                )
            )
            _add_occupancy(occupancy, condition, curve, i, j, datasets[-1]["source"])
            if len(series) == 1 and other:
                datasets.append(
                    dict(
                        dataset_id="other-cohort",
                        label="Initial cohort" if motion["cohort"] == "survivors" else "Survivors",
                        x_unit="ps",
                        y_unit="nm²",
                        source=datasets[-1]["source"],
                        style=dict(dash="dash", marker="square", marker_size_pt=4, width_pt=1.3),
                        points=[
                            dict(x=t, y=y, point_id=f"other-lag-{k}")
                            for k, (t, y) in enumerate(zip(curve["lag_ps"], other, strict=True))
                        ],
                    )
                )
        support = motion.get("fit_lag_ps")
        title = f"{motion['basis']} {motion['component']} MSD"
        if (axis := motion.get("axis_vs_reference")) and axis != "same_axis":
            title += f" (normal vs first: {axis.replace('_', ' ')})"
        if motion.get("drift_reference_count"):
            refs = series[0]["drift_reference_atom_indices"]
            title += f" relative to atom {refs[0]}" if len(refs) == 1 else f" relative to {len(refs)} atoms"
        elif motion["status"] == "different_drift_reference":
            title += " (different drift references)"
        if motion["status"] == "shared_replica_samples":
            title += " (shared samples; runs only)"
        elif motion.get("shared_lags_only") and len(series) > 1 and common is None:
            title += " (shared lags only for mean)"
        if motion.get("mobile_selection") == "explicit":
            title += f" ({len(motion['mobile_atom_indices'])} tracer atoms)"
        if motion.get("molecules"):
            title += f" ({len(motion['molecules'])} molecular COMs)"
        if motion.get("molecule_blocks"):
            title += f" ({sum(b['count'] for b in motion['molecule_blocks'])} molecular COMs)"
        if "marker" in motion:
            lo, hi = motion["layer_nm"]
            title = f"{motion['marker']} {lo:g} to {hi:g} nm, {motion['cohort']} lateral MSD"
        if across is not None:
            title += f" (cross-condition lags: {len(across)})"
        if condition.get("shared_source_with") or condition.get("shared_geometry"):
            title += " (shared samples)"
        plot = lag_plot(f"msd-{i}", f"{condition['label']}: {title}", datasets, support)
        files.extend(
            [
                (f"msd-{i}.plot.json", plot.model_dump_json().encode()),
                (f"msd-{i}.png", render_plot(plot, dpi=160)),
            ]
        )
    if any(occupancy.values()):
        files.extend(_occupancy_files(occupancy, conditions[0]["msd_comparison"], "msd"))
    files.append(("msd.csv", stream.getvalue().encode()))
    if any("window_sensitivity" in c["msd_comparison"] for c in conditions):
        files.append(("msd-windows.csv", _window_table(conditions)))
    return files


def _window_table(conditions: list[Record]) -> bytes:
    """Keep user windows separate from the plotted fit and its error estimate."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    diagnostics = (
        "status", "reason", "slope_nm2_ps", "log_log_exponent", "exponent_unavailable",
        "candidate_diffusion_cm2_s", "change_vs_first_pct", "same_support_as_index",
        "shared_lag_count_with_first",
    )
    writer.writerow([
        "condition", "basis", "component", "observable", "window_index",
        "requested_start_ps", "requested_end_ps", "measured_lag_ps", *diagnostics,
        "replica_count", "msd_sem_kind", "slope_replica_sem_nm2_ps",
        "shared_source_with", "shared_geometry", "scope",
    ])
    for condition in conditions:
        motion = condition["msd_comparison"]
        scan = motion.get("window_sensitivity")
        if not scan:
            continue
        for index, row in enumerate(scan["windows"]):
            # No SEM from overlapping windows, lag errors, or a different support.
            same_fit = (
                "slope_nm2_ps" in row and row["measured_lag_ps"] == motion.get("fit_lag_ps")
            )
            writer.writerow([
                condition["label"], motion["basis"], motion["component"], motion["observable"],
                index, *row["requested_fit_ps"], json.dumps(row["measured_lag_ps"]),
                *(row.get(key) for key in diagnostics),
                scan["replica_count"], motion["sem_kind"],
                motion.get("slope_replica_sem_nm2_ps") if same_fit else None,
                json.dumps(condition.get("shared_source_with", []), ensure_ascii=False),
                json.dumps(condition.get("shared_geometry", []), ensure_ascii=False),
                "Descriptive only. Same curve across windows; replica SEM assumes independent runs.",
            ])
    return stream.getvalue().encode()


def lag_plot(
    figure_id: str,
    title: str,
    datasets: list[Record],
    support: list[float] | None,
    *,
    y_label: str = "Mean squared displacement",
    y_unit: str = "nm²",
) -> ScientificPlot:
    """Plot observed physical lags in ps. Vertical guides use common measured endpoints only."""
    return ScientificPlot.model_validate(
        dict(
            figure_id=figure_id,
            title=title,
            x_axis=dict(label="Lag", unit="ps"),
            y_axis=dict(label=y_label, unit=y_unit),
            style=_style()
            | dict(
                show_legend=len(datasets) <= 9, legend_font=dict(family="DejaVu Sans", size_pt=12)
            ),
            datasets=datasets,
            guides=[
                dict(guide_id=f"fit-{k}", axis="x", value=t)
                for k, t in enumerate((support[0], support[-1]))
            ]
            if support
            else [],
        )
    )


def _add_occupancy(
    occupancy: dict[str, list[Record]],
    condition: Record,
    curve: Record,
    i: int,
    j: int,
    source: Record,
) -> None:
    for key, group in occupancy.items():
        if key not in curve or all(v is None for v in curve[key]):
            continue
        points = [
            dict(x=t, y=v, point_id=f"condition-{i}-run-{j}-lag-{k}")
            for k, (t, v) in enumerate(zip(curve["lag_ps"], curve[key], strict=True))
            if v is not None
        ]
        group.append(
            dict(
                dataset_id=f"condition-{i}-run-{j}",
                label=condition["label"]
                + (f" (seed {curve['seed']})" if curve.get("seed") is not None else ""),
                x_unit="ps",
                y_unit="1",
                points=points,
                source=source,
                style=dict(marker="circle", marker_size_pt=5, width_pt=0),
            )
        )


def _occupancy_files(
    occupancy: dict[str, list[Record]], region: Record, prefix: str
) -> list[tuple[str, bytes]]:
    files = []
    for key, slug, axis in (
        ("retained_origin_fraction", "-retained", "Stayed at all observations"),
        ("endpoint_occupied_fraction", "-endpoint", "In layer at endpoint, including returns"),
    ):
        if occupancy[key]:
            slug = prefix + slug
            lo, hi = region["layer_nm"]
            plot = lag_plot(
                slug,
                f"{region['marker']} {lo:g} to {hi:g} nm, occupied origins",
                occupancy[key],
                None,
                y_label=axis,
                y_unit="1",
            )
            files.extend(
                [
                    (f"{slug}.plot.json", plot.model_dump_json().encode()),
                    (f"{slug}.png", render_plot(plot, dpi=160)),
                ]
            )
    return files


def residence_files(conditions: list[Record]) -> list[tuple[str, bytes]]:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    fields = (
        "initially_occupied_origins",
        "surviving_origins",
        "reentered_origins",
        "retained_origin_fraction",
        "endpoint_occupied_fraction",
    )
    writer.writerow(
        [
            "condition",
            "seed",
            "marker",
            "lower_nm",
            "upper_nm",
            "start_ps",
            "end_ps",
            "stride",
            "max_input_gap_ps",
            "lag_ps",
            *fields,
        ]
    )
    occupancy: dict[str, list[Record]] = {
        "retained_origin_fraction": [],
        "endpoint_occupied_fraction": [],
    }
    for i, condition in enumerate(conditions):
        region = condition["residence_lags"]
        for j, curve in enumerate(region["replicas"]):
            source = dict(
                engine="md_analysis_interface",
                source_sha256=condition["profile_sha256"],
                source_ref=dict(file=condition["profile_file"], replica=str(j)),
                data_note=region["scope"],
            )
            _add_occupancy(occupancy, condition, curve, i, j, source)
            for k, lag in enumerate(curve["lag_ps"]):
                writer.writerow(
                    [
                        condition["label"],
                        curve["seed"],
                        region["marker"],
                        *region["layer_nm"],
                        *curve["time_range_ps"],
                        curve["retained_stride"],
                        curve["maximum_observed_gap_ps"],
                        lag,
                        *(curve[key][k] for key in fields),
                    ]
                )
    files = _occupancy_files(occupancy, conditions[0]["residence_lags"], "residence")
    files.append(("residence.csv", stream.getvalue().encode()))
    return files
