"""Compare reported thermo means on native windows, never pooling traces or errors."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Callable
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot

from .aimd_sampling_export import _write_new_bundle
from .bias_report import _style
from .interface_report import saved_results

# Native columns and *reported* units; readers already convert real pressure to bar.
_FIELDS = {
    "pressure_bar": {
        "openmm": ("pressure_bar", "bar"),
        "lammps": ("Press", "bar"),
        "gromacs": ("Pressure", "bar"),
    },
    "temperature_k": {
        "openmm": ("temperature_k", "K"),
        "lammps": ("Temp", "K"),
        "gromacs": ("Temperature", "K"),
    },
    "volume_nm3": {
        "openmm": ("volume_nm3", "nm³"),
        "gromacs": ("Volume", "nm^3"),
        "lammps": ("Volume", "nm^3"),
    },
    "density_kg_m3": {
        "gromacs": ("Density", "kg/m^3"),
        "lammps": ("Density", "kg/m^3"),
        "openmm": ("density_kg_m3", "kg/m^3"),
    },
}


def _series(row: JsonDict, source: JsonDict, label: str, engine: str) -> JsonDict:
    diagnostics = row["sampling_diagnostics"]
    estimates = diagnostics.get("series") or [{}]
    estimate = estimates[0]
    available = estimate.get("status") == "estimated"
    if available and not (
        len(estimates) == 1
        and estimate["label"] == source["column"]
        and diagnostics["sample_count"] == row["row_count"]
        and estimate["mean"] == row["mean"]
    ):
        raise ValueError("inconsistent saved sampling diagnostics")
    start, end = row["time_range_ps"]
    return dict(
        label=label,
        engine=engine,
        seed=row.get("seed"),
        column=source["column"],
        unit=source["unit"],
        start_ps=start,
        end_ps=end,
        row_count=row["row_count"],
        mean=row["mean"],
        correlated_sem=estimate["correlated_sem"] if available else None,
        effective_sample_count=estimate["effective_sample_count"] if available else None,
        unavailable_reason=None if available else estimate.get("reason", diagnostics.get("reason")),
        source_manifest_sha256=row["manifest_sha256"],
    )


def compare(
    resolve: Callable[[str], Path],
    saved: list[JsonDict],
    column: str,
    destination: Path | None,
    *,
    window: list[float] | None = None,
    window_origin: str = "absolute",
) -> JsonDict:
    relative = window_origin == "first_retained"
    if window_origin not in {"absolute", "first_retained"} or (relative and window is None):
        raise ValueError("choose absolute or first_retained for a thermo_window_ps")
    if column not in _FIELDS:
        raise ValueError(
            "compare reported pressure_bar, temperature_k, volume_nm3 or density_kg_m3 only"
        )
    if len({s["label"] for s in saved}) != len(saved):
        raise ValueError("require distinct thermo labels")
    conditions = []
    series: list[JsonDict] = []
    evidence: dict[str, set[tuple[str, str]]] = {}
    for spec, receipt in zip(saved, saved_results(saved, resolve, kind="thermo"), strict=True):
        source = receipt
        if window is not None:
            from .thermo_window import recut, reopen, replica_values

            source = reopen(resolve, spec, receipt)
        engines = [
            key
            for key, field in (
                ("openmm", "replicas"),
                ("lammps", "lammps_runs"),
                ("gromacs", "gromacs_energy"),
                ("gromacs", "gromacs_runs"),
            )
            if field in source
        ]
        original = source.get("column")
        if window is not None and engines == ["openmm"] and original != column:
            # OpenMM seed CSVs retain all observables, but diagnostics in
            # analysis.json refer only to the original plotting column.
            units = source.get("column_units")
            if not isinstance(units, dict) or "openmm" not in _FIELDS[column]:
                raise ValueError("incompatible saved thermo column, unit or source")
            source = dict(source, column=column, unit=units.get(column))
        if len(engines) != 1 or _FIELDS[column].get(engines[0]) != (
            source.get("column"),
            source.get("unit"),
        ):
            raise ValueError("incompatible saved thermo column, unit or source")
        engine = engines[0]
        try:
            batch = "gromacs_runs" in source
            runs = source["gromacs_runs"] if batch else source.get("replicas", [source])
            if not 1 <= len(runs) <= 8:
                raise ValueError("require 1-8 saved runs per report")
            # A GROMACS or LAMMPS analysis manifest includes the selected
            # start row. The raw EDR, XVG or log may be common to other cuts.
            keys = {("manifest", run["manifest_sha256"]) for run in runs}
            extra = {}
            if batch:
                seeds = [run["seed"] for run in runs]
                if len(set(seeds)) != len(seeds) or any(
                    run["column"] != original
                    or run["unit"] != source["unit"]
                    or run.get("status") != "ok"
                    or not run["gromacs_energy"]
                    for run in runs
                ):
                    raise ValueError("inconsistent archived GROMACS seeds or observations")
                extra = dict(
                    excluded_seeds=source["excluded_seeds"],
                    shared_seed_sources=[
                        dict(seed=run["seed"], shared_source_with=run["shared_source_with"])
                        for run in runs
                        if run["shared_source_with"]
                    ],
                )
            for run in runs:
                for segment in run.get("gromacs_energy", []):
                    for key in ("source_sha256", "source_edr_sha256"):
                        if digest := segment.get(key):
                            keys.add((key, digest))
            for segment in source.get("lammps_runs", []):
                if digest := segment.get("log_sha256"):
                    keys.add(("log_sha256", digest))
            evidence[spec["label"]] = keys
            mean = None if batch else source["mean"]
            sem = source.get("replica_sem") if engine == "openmm" else None
            if window is not None:
                runs = [
                    recut(
                        resolve, spec, receipt, source, run, engine, window, first_retained=relative
                    )
                    for run in runs
                ]
                if not batch:
                    mean, sem = replica_values(runs)
            elif sem is not None:
                # A pinned archive can still be internally inconsistent. Never
                # plot a between-seed error ascribed to different measurements.
                from .thermo_window import replica_values

                observed, error = replica_values(runs)
                if (
                    error is None
                    or mean is None
                    or any(type(run["seed"]) is not int for run in runs)
                    or not math.isclose(observed, mean, rel_tol=1e-12, abs_tol=1e-12)
                    or not math.isclose(error, sem, rel_tol=1e-12, abs_tol=1e-12)
                ):
                    raise ValueError("saved OpenMM replica statistics disagree with seed means")
            for run in runs:
                item = _series(run, source, spec["label"], engine)
                if window is not None:
                    item.update(
                        {k: run[k] for k in ("csv_sha256", "first_data_row", "last_data_row")}
                    )
                if relative:
                    item.update(
                        {
                            k: run[k]
                            for k in (
                                "first_retained_ps",
                                "requested_absolute_window_ps",
                                "observed_elapsed_ps",
                            )
                        }
                    )
                series.append(item)
            conditions.append(
                dict(
                    **spec,
                    engine=engine,
                    original_column=original,
                    mean=mean,
                    run_count=len(runs),
                    replica_sem=sem,
                    **extra,
                )
            )
        except (TypeError, KeyError, IndexError, AttributeError) as exc:
            raise ValueError("incomplete saved thermo summary") from exc
    for item in conditions:
        item["difference_from_first"] = (
            item["mean"] - conditions[0]["mean"]
            if item["mean"] is not None and conditions[0]["mean"] is not None
            else None
        )
    result: JsonDict = dict(
        status="ok",
        column=column,
        unit=series[0]["unit"].replace("³", "^3"),
        conditions=conditions,
        series=series,
        scope="Descriptive differences between original report means only. No shared window or independent lineage assumed. Verify conditions and observable definitions. Within-run SEM assumes stationarity. OpenMM replica SEM from original reports assumes independent seeds and is not a within-run error. No data pooled.",
        scientific_qualification_passed=False,
    )
    if window is not None:
        result.update(
            thermo_window_ps=window,
            thermo_window_origin=window_origin,
            scope=(
                "Closed ps interval since each run's first retained observation, not equilibration or evidence of matched conditions. "
                if relative
                else "Closed absolute ps interval within each retained production window. "
            )
            + "Equal native observation weights; actual first/last times may differ. No interpolation or paired-time assumption. Within-run SEM assumes stationarity. OpenMM replica SEM assumes independent seeds within a report. No pooling across reports.",
        )
    for condition in conditions:
        name = condition["label"]
        condition["shared_source_with"] = sorted(
            other for other, keys in evidence.items() if other != name and keys & evidence[name]
        )
    if any("excluded_seeds" in condition for condition in conditions):
        result["scope"] += (
            " GROMACS seed batches retain one point per available run and no pooled mean, difference or replica SEM."
        )
    result["scope"] += (
        " Shared sources mark common recorded inputs, not necessarily overlapping samples. "
        "No match does not establish independence."
    )
    encoded = json.dumps(result, allow_nan=False, sort_keys=True).encode()
    if destination:
        result["report"] = _publish(result, encoded, destination)
    return result


def _publish(result: JsonDict, encoded: bytes, destination: Path) -> JsonDict:
    rows = result["series"]
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = table.getvalue().encode()
    points: list[JsonDict] = []
    ticks = {}
    for position, group in enumerate(result["conditions"], 1):
        ticks[position] = group["label"]
        runs = [s for s in rows if s["label"] == group["label"]]
        for j, row in enumerate(runs):
            offset = 0.6 * ((j + 0.5) / len(runs) - 0.5)
            points.append(
                dict(
                    point_id=f"row-{len(points)}",
                    x=position + offset,
                    y=row["mean"],
                    error=row["correlated_sem"],
                )
            )
    plot = ScientificPlot.model_validate(
        dict(
            figure_id="thermo-comparison",
            title=(
                "Run means and available within-run SEM"
                if "thermo_window_ps" not in result
                else "Run means over "
                + " to ".join(map(str, result["thermo_window_ps"]))
                + " ps"
                + (
                    " since first retained sample"
                    if result["thermo_window_origin"] == "first_retained"
                    else ""
                )
            ),
            kind="scatter",
            x_axis=dict(
                label="Report (runs offset)", tick_labels=ticks, bounds=[0.5, len(ticks) + 0.5]
            ),
            y_axis=dict(
                label=result["column"].split("_", 1)[0].capitalize(),
                unit=result["unit"],
            ),
            datasets=[
                dict(
                    dataset_id="means",
                    label="Run means",
                    y_unit=result["unit"],
                    points=points,
                    source=dict(
                        engine="md_analysis_energy_table",
                        source_sha256=hashlib.sha256(data).hexdigest(),
                        source_ref=dict(file="means.csv"),
                        data_note="Offset by run within each report. Missing errors are unavailable, not zero. No across-run SEM shown.",
                    ),
                    style=dict(marker="circle", marker_size_pt=6, width_pt=1.2),
                )
            ],
            style=_style(),
        )
    )
    manifest: JsonDict = dict(
        schema_version="chem.compute.md.thermo-comparison.v1",
        file_sha256={},
        qualification="not_evaluated",
    )
    files = [
        ("analysis.json", encoded),
        ("means.csv", data),
        ("thermo.plot.json", plot.model_dump_json().encode()),
        ("thermo.png", render_plot(plot, dpi=160)),
    ]
    if any(group["replica_sem"] is not None for group in result["conditions"]):
        files.extend(_replica_files(result))
    path = Path(_write_new_bundle(destination, files, manifest))
    return dict(
        **manifest,
        manifest_path=str(path),
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _replica_files(result: JsonDict) -> list[tuple[str, bytes]]:
    """Separate between-seed uncertainty from the autocorrelation plot."""
    rows = []
    points = []
    ticks = {}
    for group in result["conditions"]:
        if group["engine"] != "openmm":
            continue
        label = group["label"]
        runs = [run for run in result["series"] if run["label"] == label]
        rows.append(
            dict(
                label=label,
                column=result["column"],
                unit=result["unit"],
                run_count=len(runs),
                seeds=json.dumps([run["seed"] for run in runs]),
                start_ps=json.dumps([run["start_ps"] for run in runs]),
                end_ps=json.dumps([run["end_ps"] for run in runs]),
                mean=group["mean"],
                replica_sem=group["replica_sem"],
                shared_source_with=json.dumps(group["shared_source_with"]),
                archive_sha256=group["sha256"],
            )
        )
        plot_index = len(rows)
        ticks[plot_index] = f"{label} (n={len(runs)})"
        points.append(
            dict(
                point_id=f"row-{plot_index - 1}",
                x=plot_index,
                y=group["mean"],
                error=group["replica_sem"],
            )
        )
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = table.getvalue().encode()
    shared = any(group["shared_source_with"] for group in result["conditions"])
    plot = ScientificPlot.model_validate(
        dict(
            figure_id="thermo-replicas",
            title="OpenMM means and available between-seed SEM",
            kind="scatter",
            x_axis=dict(
                label="Report (shared inputs)" if shared else "Report",
                tick_labels=ticks,
                bounds=[0.5, len(ticks) + 0.5],
            ),
            y_axis=dict(label=result["column"].split("_", 1)[0].capitalize(), unit=result["unit"]),
            datasets=[
                dict(
                    dataset_id="replicas",
                    label="Equal seed means",
                    y_unit=result["unit"],
                    points=points,
                    source=dict(
                        engine="md_analysis_energy_table",
                        source_sha256=hashlib.sha256(data).hexdigest(),
                        source_ref=dict(file="replicas.csv"),
                        data_note="SEM of equal-weight seed means assumes independent runs within each report. Missing errors are unavailable. No independence across reports implied. Seed order, actual windows and shared inputs in replicas.csv.",
                    ),
                    style=dict(marker="square", marker_size_pt=6, width_pt=1.2),
                )
            ],
            style=_style(),
        )
    )
    return [
        ("replicas.csv", data),
        ("replicas.plot.json", plot.model_dump_json().encode()),
        ("replicas.png", render_plot(plot, dpi=160)),
    ]
