"""Portable OpenMM, GROMACS or LAMMPS production tables and a selected thermodynamic trace."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot
from numpy.typing import NDArray

from .aimd_sampling_export import _write_new_bundle
from .bias_report import _style

LABELS = dict(
    temperature_k="Kinetic temperature",
    pressure_bar="Pressure",
    volume_nm3="Volume",
    density_kg_m3="Full-cell mass density",
    kinetic_kj_mol="Kinetic energy",
    potential_kj_mol="Potential energy",
)


def _display(values: NDArray[np.float64]) -> list[int]:
    """Show real extrema in time order, including narrow transients and endpoints."""
    if len(values) <= 1024:
        return list(range(len(values)))
    indices = {0, len(values) - 1}
    start = 1
    for block in np.array_split(values[1:-1], 511):
        indices.update([start + int(block.argmin()), start + int(block.argmax())])
        start += len(block)
    return sorted(indices)


def _artifacts(result: JsonDict, traces: list[JsonDict]) -> Iterator[tuple[str, bytes]]:
    yield "analysis.json", json.dumps(result, allow_nan=False, sort_keys=True).encode()
    column, unit = result["column"], result["unit"]
    datasets = []
    sampled = False
    lammps = "lammps_runs" in result
    single = lammps or "gromacs_energy" in result
    gromacs = "gromacs_energy" in result or "gromacs_runs" in result
    rows = [result] if single else result["gromacs_runs" if gromacs else "replicas"]
    irregular = (lammps and not result["uniform_steps"]) or (
        gromacs and any(not r["uniform_time"] for r in rows)
    )
    for row, series in zip(rows, traces, strict=True):
        key = "dynamics" if single else f"seed-{row['seed']}"
        filename = f"{key}.csv"
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(series)
        writer.writerows(zip(*series.values(), strict=True))
        data = stream.getvalue().encode()
        yield filename, data
        first = row["discarded_rows"]
        values = series[column][first:]
        indices = [first + i for i in _display(values)]
        reduced = len(indices) < len(values)
        sampled |= reduced
        datasets.append(
            dict(
                dataset_id=key,
                label="Observed" if single else f"Seed {row['seed']}",
                x_unit="ps",
                y_unit=unit,
                points=[
                    dict(
                        point_id=f"row-{i}" if gromacs else f"step-{series['step'][i]}",
                        x=float(series["time_ps"][i]),
                        y=float(series[column][i]),
                    )
                    for i in indices
                ],
                source=dict(
                    engine="md_analysis_energy_table",
                    source_sha256=hashlib.sha256(data).hexdigest(),
                    source_ref=dict(file=filename, column=column),
                    data_status="sampled" if reduced else "complete",
                    data_note="Display retains endpoints and time-ordered extrema of 511 interior groups. CSV retains every production row; statistics use all selected records."
                    if reduced
                    else "All selected production records.",
                ),
                style=dict(
                    marker="circle" if irregular or len(values) < 80 else "none",
                    marker_size_pt=3,
                    width_pt=0 if irregular else 1.1,
                ),
            )
        )
    guides = []
    if (
        column in {"temperature_k", "pressure_bar"}
        and result["replicas"][0][f"target_{column}"] is not None
    ):
        guides.append(
            dict(
                guide_id="target",
                axis="y",
                value=result["replicas"][0][f"target_{column}"],
                label="Setpoint",
            )
        )
    plot = ScientificPlot.model_validate(
        dict(
            figure_id="thermo",
            kind="scatter" if irregular else "line",
            title=(
                "GROMACS energy"
                if gromacs
                else "LAMMPS production"
                if lammps
                else "OpenMM NVT production"
                if result["replicas"][0].get("production_ensemble") == "nvt"
                else "OpenMM production"
            )
            + (" (partial seed set)" if result.get("excluded_seeds") else "")
            + (" (sampled extrema)" if sampled else ""),
            x_axis=dict(label="Simulation time", unit="ps"),
            y_axis=dict(
                label=column
                if gromacs
                else (column + (" per atom" if result["energy_per_atom"] else ""))
                if lammps
                else LABELS[column],
                unit=unit,
            ),
            datasets=datasets,
            guides=guides,
            style=_style()
            | dict(show_legend=True, legend_font=dict(family="DejaVu Sans", size_pt=12)),
        )
    )
    yield "thermo.plot.json", plot.model_dump_json().encode()
    yield "thermo.png", render_plot(plot, dpi=160)


def publish(destination: Path, result: JsonDict, traces: list[JsonDict]) -> JsonDict:
    manifest: JsonDict = dict(
        schema_version="chem.compute.md.gromacs-thermo-seeds.v1"
        if "gromacs_runs" in result
        else "chem.compute.md.gromacs-thermo.v1"
        if "gromacs_energy" in result
        else "chem.compute.md.lammps-thermo.v1"
        if "lammps_runs" in result
        else "chem.compute.md.openmm-thermo.v1",
        file_sha256={},
        source_manifest_sha256=result["manifest_sha256"],
        column=result["column"],
        qualification="not_evaluated",
    )
    path = Path(_write_new_bundle(destination, _artifacts(result, traces), manifest))
    return dict(
        **manifest,
        manifest_path=str(path),
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
