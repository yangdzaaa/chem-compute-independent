"""Publish a solved PMF profile or surface without rerunning or refitting it."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import build_figure, render_plot

from .aimd_sampling_export import _write_new_bundle

Record = dict[str, Any]


def _style() -> Record:
    return dict(
        show_legend=False,
        **{
            field: dict(family="DejaVu Sans", size_pt=size)
            for field, size in (("tick_font", 15), ("title_font", 16), ("axis_font", 19))
        },
    )


def _table(result: Record, centers: list[float]) -> bytes:
    edges = result["edges"]
    unit = result["cv_unit"]
    columns = {
        "bin": range(len(centers)),
        f"left [{unit}]": edges[:-1],
        f"right [{unit}]": edges[1:],
        f"center [{unit}]": centers,
        "probability_mass": result["probability_mass"],
        "pmf_kj_mol": result["pmf_kj_mol"],
    }
    if "counts" in result:
        columns.update(
            counts=result["counts"], windows_per_bin=result["coverage"]["windows_per_bin"]
        )
    if "relative_pmf_kj_mol" in result:
        columns["relative_pmf_kj_mol"] = result["relative_pmf_kj_mol"]
    stats = result.get("replica_uncertainty", result)
    if "relative_ci95_kj_mol" in stats:
        # Intervals describe mean differences, not the minimum-shifted pooled curve.
        kind = "replica" if "replica_uncertainty" in result else "block"
        key = "relative_mean_kj_mol" if kind == "replica" else "relative_block_mean_kj_mol"
        columns["reference_bin"] = [stats["reference_bin"]] * len(centers)
        columns[f"contributing_{kind}s"] = stats[f"contributing_{kind}s"]
        columns[f"relative_{kind}_mean_kj_mol"] = stats[key]
        columns[f"relative_{kind}_sem_kj_mol"] = stats["relative_sem_kj_mol"]
        for i, bound in enumerate(("low", "high")):
            columns[f"relative_{kind}_ci95_{bound}_kj_mol"] = [
                pair[i] if pair else None for pair in stats["relative_ci95_kj_mol"]
            ]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    writer.writerows(zip(*columns.values(), strict=True))
    return stream.getvalue().encode()


def _plot(result: Record, centers: list[float], digest: str) -> ScientificPlot:
    unit = result["cv_unit"]
    edges = result["edges"]
    label = (
        "Distance" if result.get("input_kind") == "trajectory_windows" else "Collective variable"
    )
    names = {s.get("cv") for s in result.get("sources", [result.get("source", {})])}
    if len(names) == 1 and (name := names.pop()):
        label = f"Collective variable: {name}"
    method = {
        "unbinned_mbar": "Unbinned MBAR",
        "binned_wham": "Binned WHAM",
        "metadynamics_reweighted": "Reweighted metadynamics",
    }[result["method"]]
    points = [
        dict(x=x, y=y, point_id=f"bin-{i}")
        for i, (x, y) in enumerate(zip(centers, result["pmf_kj_mol"], strict=True))
    ]
    return ScientificPlot.model_validate(
        dict(
            figure_id="pmf",
            title=f"{method} at {result['temperature_k']:g} K",
            x_axis=dict(label=label, unit=unit, bounds=[edges[0], edges[-1]]),
            y_axis=dict(label="PMF (minimum = 0)", unit="kJ/mol"),
            style=_style(),
            datasets=[
                dict(
                    dataset_id="pmf",
                    label="PMF",
                    x_unit=unit,
                    y_unit="kJ/mol",
                    points=points,
                    style=dict(color="#11658C", marker="circle", marker_size_pt=5, width_pt=1.6),
                    source=dict(
                        engine=result["method"],
                        source_sha256=digest,
                        source_ref={"file": "analysis.json"},
                        data_note=result["normalization"]
                        + ". Empty bins are gaps. "
                        + result["limitations"],
                    ),
                )
            ],
        )
    )


def _relative_plot(result: Record, base: ScientificPlot, table: bytes) -> ScientificPlot:
    """Intervals describe aligned differences, not the minimum-shifted pooled PMF."""
    stats = result.get("replica_uncertainty", result)
    kind = "replica" if "replica_uncertainty" in result else "block"
    n = len(stats["replicas"]) if kind == "replica" else stats["blocks"]
    reference = stats["reference_bin"]
    key = "relative_mean_kj_mol" if kind == "replica" else "relative_block_mean_kj_mol"
    points = []
    for point, mean, interval in zip(
        base.datasets[0].points, stats[key], stats["relative_ci95_kj_mol"], strict=True
    ):
        points.append(
            dict(
                point_id=point.point_id,
                x=point.x,
                y=mean,
                error_low=mean - interval[0] if interval else None,
                error_high=interval[1] - mean if interval else None,
            )
        )
    return ScientificPlot.model_validate(
        dict(
            figure_id="pmf-relative",
            title=f"Mean PMF difference ({n} {kind}s, Student 95% CI)",
            x_axis=base.x_axis,
            y_axis=dict(label=f"PMF difference from bin {reference}", unit="kJ/mol"),
            style=_style(),
            datasets=[
                dict(
                    dataset_id="pmf-relative",
                    label=f"Mean over {kind}s",
                    x_unit=result["cv_unit"],
                    y_unit="kJ/mol",
                    points=points,
                    style=dict(color="#924714", marker="circle", marker_size_pt=5, width_pt=1.6),
                    source=dict(
                        engine=result["method"],
                        source_sha256=hashlib.sha256(table).hexdigest(),
                        source_ref=dict(file="pmf.csv", column=f"relative_{kind}_mean_kj_mol"),
                        data_note=f"{stats['interval_method']}. Zero-based reference bin {reference}; requires support in all {n} {kind}s. Gaps are incomplete support. Intervals assume independent {kind}s and do not describe the pooled PMF.",
                    ),
                )
            ],
        )
    )


def _surface_table(result: Record) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    x, y = result["axes"]
    header = ["x_bin", "y_bin"]
    for key, axis in zip(("x", "y"), (x, y), strict=True):
        header.extend(
            f"{key}_{side} {axis['name']} [{axis['unit']}]" for side in ("left", "right", "center")
        )
    header.extend(("probability_mass", "pmf_kj_mol"))
    stats = result.get("block_uncertainty")
    if stats:
        header.extend(
            (
                "reference_x_bin",
                "reference_y_bin",
                "relative_pmf_kj_mol",
                "contributing_blocks",
                "relative_block_ci95_low_kj_mol",
                "relative_block_ci95_high_kj_mol",
            )
        )
    writer.writerow(header)
    for i, (xl, xr) in enumerate(pairwise(x["edges"])):
        for j, (yl, yr) in enumerate(pairwise(y["edges"])):
            row = [
                i,
                j,
                xl,
                xr,
                (xl + xr) / 2,
                yl,
                yr,
                (yl + yr) / 2,
                result["probability_mass"][i][j],
                result["pmf_kj_mol"][i][j],
            ]
            if stats:
                interval = stats["relative_ci95_kj_mol"][i][j]
                row.extend(
                    [
                        *result["reference_cell"],
                        result["relative_pmf_kj_mol"][i][j],
                        stats["contributing_blocks"][i][j],
                        *(interval or (None, None)),
                    ]
                )
            writer.writerow(row)
    return stream.getvalue().encode()


def _surface_png(result: Record) -> bytes:
    def axis(spec: Record) -> Record:
        edges = spec["edges"]
        return dict(label=spec["name"], unit=spec["unit"], bounds=[edges[0], edges[-1]])

    x, y = result["axes"]
    method = (
        "Unbinned MBAR"
        if result["method"] == "unbinned_mbar_surface"
        else "Reweighted metadynamics"
    )
    title = f"{method} at {result['temperature_k']:g} K  |  white: unsampled"
    ref = result.get("reference_cell")
    if ref is not None:
        title += "  |  +: reference"
    frame = ScientificPlot.model_validate(
        dict(
            figure_id="pmf-surface",
            title=title,
            x_axis=axis(x),
            y_axis=axis(y),
            style=_style(),
            datasets=[],
        )
    )
    figure = build_figure(frame)
    try:
        panel = figure.axes[0]
        # Solver order is [x][y]; Matplotlib takes rows of y and columns of x.
        values = np.ma.masked_invalid(np.asarray(result["pmf_kj_mol"], dtype=float).T)
        mesh = panel.pcolormesh(
            x["edges"], y["edges"], values, shading="flat", cmap="viridis", antialiased=False
        )
        if values.max() > 0:
            figure.colorbar(mesh, ax=panel, label="PMF (kJ/mol), minimum = 0")
        else:
            panel.set_title(title + "\nOccupied cells: 0 kJ/mol")
        if ref is not None:
            point = [sum(a["edges"][i : i + 2]) / 2 for a, i in zip((x, y), ref, strict=True)]
            for color, width in (("black", 4), ("white", 2)):
                panel.plot(*point, marker="+", color=color, markersize=13, markeredgewidth=width)
        stream = io.BytesIO()
        figure.savefig(stream, format="png", dpi=160, facecolor="white", transparent=False)
        return stream.getvalue()
    finally:
        figure.clear()


def write_profile_report(
    destination: Path, options: Record, result: Record, readiness: Record, compact: bool
) -> Record:
    if "axes" not in result and not (result.get("cv_unit") or "").strip():
        raise ValueError("PMF report requires explicit CV units")
    # Keep original window order and restraints even when solving a pooled replica grid.
    analysis = {
        "inputs": {k: v for k, v in options.items() if k != "colvar_segment_state"},
        "readiness": readiness,
        "result": {k: v for k, v in result.items() if k != "colvar_segment_state"},
    }
    data = json.dumps(analysis, allow_nan=False, sort_keys=True).encode()
    files = [("analysis.json", data)]
    if "axes" in result:
        files.extend([("pmf.csv", _surface_table(result)), ("pmf.png", _surface_png(result))])
        grid: Record = dict(
            axes=result["axes"],
            shape=[len(a["edges"]) - 1 for a in result["axes"]],
            empty_cell_count=sum(row.count(None) for row in result["pmf_kj_mol"]),
            reference_cell_for_differences=result.get("reference_cell"),
            interval_method=result.get("block_uncertainty", {}).get("method"),
            gaps="CSV blank, JSON null and white cells mean unobserved, not zero energy.",
            layout="Outer index x, inner index y. Cell-area density PMF; minimum shifted to zero.",
        )
        if "windows" in options["surface"]:
            grid["harmonic_k_unit"] = [f"kJ/mol/({a['unit']})^2" for a in result["axes"]]
    else:
        centers = [(lo + hi) / 2 for lo, hi in pairwise(result["edges"])]
        plot = _plot(result, centers, hashlib.sha256(data).hexdigest())
        table = _table(result, centers)
        files.extend(
            [
                ("pmf.csv", table),
                ("pmf.plot.json", plot.model_dump_json(exclude_none=False).encode()),
                ("pmf.png", render_plot(plot, dpi=160)),
            ]
        )
        stats = result.get("replica_uncertainty", result)
        if "relative_ci95_kj_mol" in stats:
            relative = _relative_plot(result, plot, table)
            files.extend(
                [
                    ("pmf-relative.plot.json", relative.model_dump_json().encode()),
                    ("pmf-relative.png", render_plot(relative, dpi=160)),
                ]
            )
        grid = dict(
            cv_unit=result["cv_unit"],
            period=result["period"],
            bins=len(centers),
            empty_bin_count=len(result["empty_bins"]),
            reference_bin_for_differences=stats.get("reference_bin"),
            interval_method=stats.get("interval_method"),
            gaps="CSV blank and plot null PMF values mean unobserved bins, not zero energy.",
        )
    manifest = dict(
        schema_version="chem.compute.md.pmf-report.v1",
        file_sha256={},
        **grid,
        energy_unit="kJ/mol",
        weight_ess_note="Importance weight ESS is not a time correlation correction.",
        **{
            k: result[k]
            for k in (
                "method",
                "temperature_k",
                "normalization",
                "limitations",
                "scientific_qualification_passed",
            )
        },
    )
    if "centers" in result:
        manifest["harmonic_k_unit"] = f"kJ/mol/({result['cv_unit']})^2"
    path = Path(_write_new_bundle(destination, files, manifest))
    receipt = dict(
        **manifest,
        manifest_path=str(path),
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if compact:
        keys = (
            "method",
            "temperature_k",
            "cv_unit",
            "period",
            "normalization",
            "weight_ess",
            "limitations",
            "scientific_qualification_passed",
            "colvar_segment_state",
        )
        result = {k: result[k] for k in keys if k in result}
    return {**result, "report": receipt}
