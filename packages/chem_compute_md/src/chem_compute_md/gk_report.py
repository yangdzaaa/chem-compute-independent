"""Plot unit-converted Green-Kubo integrals without treating lags as replicates."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from chem_compute_core.scientific_plot_render import render_plot

from .aimd_sampling_export import _write_new_bundle
from .msd_report import lag_plot
from .transport_properties import Record, curve_bounds


def _run_label(curve: Record, tag: str, result: Record) -> str:
    seed = curve.get("current_source", {}).get("seed")
    if result.get("replicas"):
        member = result["replicas"][int(tag) - 1]
        if member.get("condition_label") or (
            seed is None and member.get("archive_sha256") and member.get("id")
        ):
            return f"Run {tag}: {member['id']}"
    return f"Run {tag} (seed {seed})" if seed is not None else f"Run {tag}"


def _means(result: Record) -> list[tuple[str, int, Record]]:
    if "replica_summary" in result:
        return [("", result["replica_count"], result["replica_summary"])]
    return [
        (label, group["replica_count"], group["replica_summary"])
        for label, group in result.get("condition_summaries", {}).items()
        if "replica_summary" in group
    ]


def _running_files(result: Record, curves: list[Record], digest: str) -> list[tuple[str, bytes]]:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    grouped = bool(result.get("condition_summaries"))
    writer.writerow(
        [
            "run",
            "component",
            "lag_ps",
            "lag_pairs",
            "correlation",
            "correlation_units",
            "raw_integral",
            "raw_integral_units",
            "coefficient",
            "coefficient_units",
            "replica_sem",
            "in_plateau",
            *(["condition", "sem_replicas"] if grouped else []),
        ]
    )
    datasets: dict[str, list[Record]] = {}
    bounds = [c.get("plateau", {}).get("lag_bounds_ps") for c in curves]
    common = bounds[0] if all(b == bounds[0] for b in bounds) else None
    rows = list(curves)
    for condition, count, summary in _means(result):
        running = summary["running"]
        if running.get("status") == "matched_lags":
            rows.append(
                dict(
                    lag_ps=running["lag_ps"],
                    running_estimate=running["mean"],
                    components=summary["components"],
                    sem=running["sem"],
                    condition=condition,
                    count=count,
                    window=summary.get("plateau_lag_bounds_ps"),
                )
            )
    units = curves[0]["units"]
    for i, curve in enumerate(rows):
        mean = i >= len(curves)
        if mean:
            condition = curve["condition"]
            tag = f"mean-{condition}" if condition else "mean"
            window = curve["window"] if condition else common
            label = (
                f"{condition} mean (replica SEM, n={curve['count']})"
                if condition
                else "Mean (replica SEM)"
            )
        else:
            condition = result["replicas"][i]["condition_label"] if grouped else ""
            tag = str(i + 1)
            window = bounds[i]
            label = _run_label(curve, tag, result)
        for j, component in enumerate(curve["components"]):
            column = 0 if mean else curve["correlation_components"].index(component)
            points = []
            for k, t in enumerate(curve["lag_ps"]):
                y = curve["running_estimate"][k][j]
                sem = curve["sem"][k][j] if mean else None
                writer.writerow(
                    [
                        tag,
                        component,
                        t,
                        None if mean else curve["lag_pair_counts"][k],
                        None if mean else curve["correlation"][k][column],
                        None if mean else curve["correlation_units"],
                        None if mean else curve["cumulative_integral"][k][column],
                        None if mean else curve["cumulative_integral_units"],
                        y,
                        units,
                        sem,
                        window[0] <= t <= window[1] if window else None,
                        *([condition, curve["count"] if mean else None] if grouped else []),
                    ]
                )
                points.append(dict(x=t, y=y, error=sem, point_id=f"run-{tag}-{k}"))
            datasets.setdefault(component, []).append(
                dict(
                    dataset_id=f"run-{tag}",
                    label=label,
                    points=points,
                    x_unit="ps",
                    y_unit=units,
                    style=dict(
                        color="#161616" if mean and not grouped else None,
                        width_pt=2.2 if mean else 1.3,
                    ),
                    source=dict(
                        engine="md_analysis_transport_properties",
                        source_sha256=digest,
                        source_ref={"file": "analysis.json", "run": tag, "component": component},
                        data_note="Signed running estimates. Pointwise SEM is not a plateau uncertainty or an equilibrium test.",
                    ),
                )
            )
    files = [("green-kubo.csv", stream.getvalue().encode())]
    name = result["property"].capitalize()
    for component, series in datasets.items():
        slug = f"gk-{component}"
        plot = lag_plot(
            slug,
            f"Green-Kubo {name} ({component})",
            series,
            common,
            y_label=f"Running {name.lower()}",
            y_unit=units,
        )
        files.extend(
            [
                (slug + ".plot.json", plot.model_dump_json().encode()),
                (slug + ".png", render_plot(plot, dpi=160)),
            ]
        )
    return files


def _helfand_files(curves: list[Record], digest: str, result: Record) -> list[tuple[str, bytes]]:
    """Use the measured moment grid, never a second coefficient axis."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["component", "lag_ps", "origins", "helfand_msd", "msd_units", "in_fit", "run"])
    summary = io.StringIO(newline="")
    fit = csv.writer(summary)
    fit.writerow(
        [
            "run",
            "component",
            "lag_start_ps",
            "lag_end_ps",
            "lag_points",
            "units",
            "green_kubo_mean",
            "helfand_estimate",
            "helfand_minus_green_kubo",
        ]
    )
    datasets: dict[str, list[Record]] = {}
    unit = curves[0]["paired_helfand"]["helfand_msd_units"]
    windows = [c["paired_helfand"]["fit_lag_bounds_ps"] for c in curves]
    common = windows[0] if all(w == windows[0] for w in windows) else None
    for i, curve in enumerate(curves, 1):
        eh = curve["paired_helfand"]
        bounds = windows[i - 1]
        for j, component in enumerate(eh["components"]):
            fit.writerow(
                [
                    i,
                    component,
                    *bounds,
                    eh["fit_lag_point_count"],
                    eh["units"],
                    eh["green_kubo_plateau_mean"][j],
                    eh["estimate"][j],
                    eh["estimate_minus_green_kubo"][j],
                ]
            )
            points = []
            for k, t in enumerate(eh["lag_ps"]):
                y = eh["helfand_msd"][k][j]
                writer.writerow(
                    [component, t, eh["origin_counts"][k], y, unit, bounds[0] <= t <= bounds[1], i]
                )
                points.append(dict(x=t, y=y, point_id=f"{component}-{i}-{k}"))
            # Keep the one-run overlay compact. Separate components for comparisons.
            key = component if len(curves) > 1 else ""
            datasets.setdefault(key, []).append(
                dict(
                    dataset_id=f"{component}-{i}" if key else component,
                    label=_run_label(curve, str(i), result) if key else component,
                    points=points,
                    x_unit="ps",
                    y_unit=unit,
                    source=dict(
                        engine="md_analysis_transport_properties",
                        source_sha256=digest,
                        source_ref={
                            "file": "analysis.json",
                            "run": str(i),
                            "section": "paired_helfand",
                            "component": component,
                        },
                        data_note=eh["comparison_note"],
                    ),
                )
            )
    files = [
        ("helfand.csv", stream.getvalue().encode()),
        ("paired-estimates.csv", summary.getvalue().encode()),
    ]
    for key, series in datasets.items():
        slug = f"helfand-{key}" if key else "helfand"
        plot = lag_plot(
            slug,
            f"Einstein-Helfand: raw flux ({key})" if key else "Einstein-Helfand: raw flux",
            series,
            common,
            y_label="Mean squared moment increment",
            y_unit=unit,
        )
        files.extend(
            [
                (slug + ".plot.json", plot.model_dump_json().encode()),
                (slug + ".png", render_plot(plot, dpi=160)),
            ]
        )
    return files


def write_gk_report(
    destination: Path, result: Record, readiness: Record, page: Record | None
) -> None:
    """Archive full measured support first. Page only the in-memory response."""
    data = json.dumps(
        dict(readiness=readiness, result=result), sort_keys=True, allow_nan=False
    ).encode()
    rows = result.get("replicas")
    curves = [row["result"] for row in rows] if rows else [result]
    digest = hashlib.sha256(data).hexdigest()
    files = [
        ("analysis.json", data),
        *_running_files(result, curves, digest),
    ]
    if "paired_helfand" in curves[0]:
        files.extend(_helfand_files(curves, digest, result))
    manifest: Record = dict(
        schema_version="chem.compute.md.gk-report.v1",
        file_sha256={},
        property=result["property"],
        units=curves[0]["units"],
        run_count=len(curves),
        replica_summary_status=result.get("replica_summary_status"),
        qualification="not_evaluated",
        note="Runs follow request order. Guides mark matched plateau endpoints. The raw integral is not in coefficient units. Verify cadence, equilibrium and independent sampling.",
    )
    page_curves(result, page)
    path = Path(_write_new_bundle(destination, files, manifest))
    result["report"] = dict(
        **manifest,
        manifest_path=str(path),
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def page_curves(result: Record, page: Record | None) -> None:
    """Page only after validation, statistics, and any archive write preparation."""
    rows = result.get("replicas")
    curves = [row["result"] for row in rows] if rows else [result]
    if page is not None:
        for curve in curves:
            section, curve["curve_page"] = curve_bounds(page, len(curve["lag_ps"]))
            if "paired_helfand" in curve:
                eh = curve["paired_helfand"]
                eh["curve_page"] = curve["curve_page"]
                for key in ("lag_ps", "origin_counts", "helfand_msd"):
                    eh[key] = eh[key][section]
            for key in (
                "lag_ps",
                "correlation",
                "cumulative_integral",
                "running_estimate",
                "lag_pair_counts",
            ):
                curve[key] = curve[key][section]
        for _, _, summary in _means(result):
            running = summary["running"]
            if running.get("status") == "matched_lags":
                section, _ = curve_bounds(page, len(running["lag_ps"]))
                for key in ("lag_ps", "mean", "sem"):
                    running[key] = running[key][section]
                if not running["lag_ps"]:
                    summary["running"] = dict(status="no_display_points")
