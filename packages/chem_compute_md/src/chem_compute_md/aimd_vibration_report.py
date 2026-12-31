"""Archive native velocity power and VACF grids from the same AIMD observation pass."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Iterator
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot
from scipy.constants import speed_of_light

from .aimd_sampling_export import _write_new_bundle
from .bias_report import _style

CM_INV_PER_THZ = 1e12 / (100 * speed_of_light)
SCOPE = (
    "Sampled velocity power, not infrared absorption. No line assignments, interpolation "
    "or sub-bin peak estimates. Check cadence, aliasing, block length and discarded samples. "
    "Per-bin SEM, when available, assumes independent stationary block spectra."
)


def _trace(
    name: str,
    title: str,
    axes: tuple[str, str, str, str],
    columns: JsonDict,
    y_key: str,
) -> Iterator[tuple[str, bytes]]:
    x_label, x_unit, y_label, y_unit = axes
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    writer.writerows(zip(*columns.values(), strict=True))
    data = stream.getvalue().encode()
    yield f"{name}.csv", data
    x = next(iter(columns.values()))
    plot = ScientificPlot.model_validate(
        dict(
            figure_id=name,
            kind="scatter" if len(x) == 1 else "line",
            title=title,
            x_axis=dict(label=x_label, unit=x_unit),
            y_axis=dict(label=y_label, unit=y_unit),
            style=_style(),
            datasets=[
                dict(
                    dataset_id=name,
                    label=title,
                    x_unit=x_unit,
                    y_unit=y_unit,
                    style=dict(
                        marker="circle" if len(x) <= 64 else "none",
                        marker_size_pt=3.5,
                        width_pt=1.2,
                    ),
                    points=[
                        dict(x=t, y=y, point_id=f"{name}-{i}")
                        for i, (t, y) in enumerate(zip(x, columns[y_key], strict=True))
                    ],
                    source=dict(
                        engine="md_analysis_aimd",
                        source_sha256=hashlib.sha256(data).hexdigest(),
                        source_ref=dict(file=f"{name}.csv", column=y_key),
                        data_status="complete",
                        data_note=SCOPE,
                    ),
                )
            ],
        )
    )
    yield f"{name}.plot.json", plot.model_dump_json().encode()
    yield f"{name}.png", render_plot(plot, dpi=160)


def _artifacts(result: JsonDict, options: JsonDict) -> Iterator[tuple[str, bytes]]:
    spectrum = result["spectrum"]
    yield (
        "analysis.json",
        json.dumps(
            dict(result=result, options=options, scope=SCOPE), sort_keys=True, allow_nan=False
        ).encode(),
    )
    frequency = spectrum["frequencies_thz"]
    density = spectrum["density_per_thz"]
    # A change of spectral coordinate also changes the density and its standard error.
    columns: JsonDict = dict(
        frequency_thz=frequency,
        density_per_thz=density,
        wavenumber_cm_inverse=[f * CM_INV_PER_THZ for f in frequency],
        density_per_cm_inverse=[p / CM_INV_PER_THZ for p in density],
    )
    error = spectrum.get("uncertainty", {}).get("density_standard_error_per_thz")
    if error is not None:
        columns["conditional_sem_per_thz"] = error
        columns["conditional_sem_per_cm_inverse"] = [s / CM_INV_PER_THZ for s in error]
    for i, group in enumerate(spectrum["groups"]):
        columns[f"group_{i}_per_thz"] = group["density_per_thz"]
    yield from _trace(
        "velocity-power",
        "Velocity power spectrum",
        ("Frequency", "THz", "Normalized density", "1/THz"),
        columns,
        "density_per_thz",
    )
    yield from _trace(
        "vacf",
        "Velocity autocorrelation",
        ("Lag", "fs", "Normalized VACF", "1"),
        dict(lag_fs=spectrum["lags_fs"], normalized_vacf=spectrum["normalized_vacf"]),
        "normalized_vacf",
    )


def publish(destination: Path | None, result: JsonDict, options: JsonDict) -> str:
    spectrum = result["spectrum"]
    if destination is None or spectrum["status"] != "ok" or spectrum["normalized_vacf"] is None:
        raise ValueError(
            f"velocity report needs complete blocks and nonzero power: {spectrum['status']}"
        )
    manifest = dict(
        schema_version="chem.compute.md.aimd-velocity-report.v1",
        evidence_sha256=result["evidence_sha256"],
        frequency_bins=len(spectrum["frequencies_thz"]),
        lag_bins=len(spectrum["lags_fs"]),
        group_labels=[row["label"] for row in spectrum["groups"]],
        wavenumber_cm_inverse_per_thz=CM_INV_PER_THZ,
        file_sha256={},
        scientific_qualification="not_evaluated",
        scope=SCOPE,
    )
    return str(_write_new_bundle(destination, _artifacts(result, options), manifest))
