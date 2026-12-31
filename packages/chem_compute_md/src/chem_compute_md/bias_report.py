"""Publish a solved one-dimensional PMF without rerunning or refitting it."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot

from .aimd_sampling_export import _write_new_bundle

Record = dict[str, Any]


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
            style=dict(
                show_legend=False,
                **{
                    field: dict(family="DejaVu Sans", size_pt=size)
                    for field, size in (("tick_font", 15), ("title_font", 16), ("axis_font", 19))
                },
            ),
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


def write_profile_report(
    destination: Path, options: Record, result: Record, readiness: Record, compact: bool
) -> Record:
    if not (result.get("cv_unit") or "").strip():
        raise ValueError("PMF report requires explicit CV units")
    edges = result["edges"]
    centers = [(lo + hi) / 2 for lo, hi in pairwise(edges)]
    # Keep original window order and restraints even when solving a pooled replica grid.
    analysis = {
        "inputs": {k: v for k, v in options.items() if k != "colvar_segment_state"},
        "readiness": readiness,
        "result": {k: v for k, v in result.items() if k != "colvar_segment_state"},
    }
    data = json.dumps(analysis, allow_nan=False, sort_keys=True).encode()
    plot = _plot(result, centers, hashlib.sha256(data).hexdigest())
    files = [
        ("analysis.json", data),
        ("pmf.csv", _table(result, centers)),
        ("pmf.plot.json", plot.model_dump_json(exclude_none=False).encode()),
        ("pmf.png", render_plot(plot, dpi=160)),
    ]
    stats = result.get("replica_uncertainty", result)
    manifest = dict(
        schema_version="chem.compute.md.pmf-report.v1",
        file_sha256={},
        bins=len(centers),
        empty_bin_count=len(result["empty_bins"]),
        energy_unit="kJ/mol",
        reference_bin_for_differences=stats.get("reference_bin"),
        interval_method=stats.get("interval_method"),
        gaps="CSV blank and plot null PMF values mean unobserved bins, not zero energy.",
        weight_ess_note="Importance weight ESS is not a time correlation correction.",
        **{
            k: result[k]
            for k in (
                "method",
                "temperature_k",
                "cv_unit",
                "period",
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
