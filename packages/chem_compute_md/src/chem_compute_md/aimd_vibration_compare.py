"""Compare native velocity spectra by summing recorded bins, never resampling."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot
from numpy.typing import NDArray

from .aimd_sampling_export import _write_new_bundle
from .aimd_vibration_report import SCOPE
from .bias_report import _style

if TYPE_CHECKING:
    from .aimd_mcp import CompareVibrations, ProjectPaths

Array = NDArray[np.float64]


def _read(path: Path, expected: str, budget: int) -> tuple[JsonDict, int]:
    with path.open("rb") as stream:
        data = stream.read(budget + 1)
    if len(data) > budget or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"velocity report size limit or digest mismatch: {path.name}")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("invalid velocity report")
    return result, budget - len(data)


def _bands(
    frequency: Array, density: Array, width: float, ceiling: float, edges: list[float]
) -> list[JsonDict]:
    # Align grid-edge equality within the accumulated rounding of the FFT frequency axis.
    cuts = np.searchsorted(frequency, np.nextafter(edges, -np.inf))
    cuts[-1] = np.searchsorted(frequency, np.nextafter(edges[-1], np.inf), side="right")
    bands = []
    for i, (a, b) in enumerate(pairwise(cuts)):
        status = (
            "outside_recorded_band"
            if edges[i + 1] > ceiling
            else "no_bin_centers"
            if b == a
            else "ok"
        )
        bands.append(
            dict(
                lower_thz=edges[i],
                upper_thz=edges[i + 1],
                right_inclusive=i == len(cuts) - 2,
                status=status,
                observed_bins=int(b - a),
                power_fraction=float(density[a:b].sum() * width) if status == "ok" else None,
            )
        )
    return bands


def compare(paths: ProjectPaths, request: CompareVibrations) -> JsonDict:
    edges = request.frequency_edges_thz
    if not np.all(np.diff(edges) > 0):
        raise ValueError("require strictly increasing frequency edges in THz")
    if len({ref.label.casefold() for ref in request.reports}) != len(request.reports):
        raise ValueError("use distinct report labels")
    destination = paths.destination(request.destination)
    budget = 64 * 1024**2
    rows = []
    datasets = []
    for ref in request.reports:
        path = paths.file(ref.manifest_path)
        manifest, _ = _read(path, ref.manifest_sha256, 1_000_000)
        if manifest.get("schema_version") != "chem.compute.md.aimd-velocity-report.v1":
            raise ValueError("expected a velocity spectrum manifest")
        digest = manifest["file_sha256"]["analysis.json"]
        report, budget = _read(paths.file(path.with_name("analysis.json")), digest, budget)
        result = report["result"]
        spectrum = result["spectrum"]
        freq = np.asarray(spectrum["frequencies_thz"], float)
        density = np.asarray(spectrum["density_per_thz"], float)
        df = spectrum["frequency_bin_width_thz"]
        if (
            result["evidence_sha256"] != manifest["evidence_sha256"]
            or spectrum["status"] != "ok"
            or freq.ndim != 1
            or not 1 <= freq.size <= 4097
            or freq.size != manifest["frequency_bins"]
            or df <= 0
            or not np.allclose(freq, np.arange(freq.size) * df, rtol=1e-12, atol=0)
            or density.shape != freq.shape
            or not np.isfinite(density).all()
            or np.any(density < 0)
            or not np.isclose(
                density.sum() * df,
                spectrum["fraction_of_power_in_frequency_window"],
                atol=1e-12,
                rtol=1e-10,
            )
        ):
            raise ValueError("inconsistent stored velocity density, grid or evidence")
        ceiling = min(
            spectrum["analysis_max_frequency_thz"] or spectrum["nyquist_thz"],
            spectrum["nyquist_thz"],
        )
        last_bin = (report["options"]["block_frames"] // 2) * df
        rows.append(
            dict(
                label=ref.label,
                manifest_sha256=ref.manifest_sha256,
                analysis_sha256=digest,
                evidence_sha256=result["evidence_sha256"],
                normalization_bin_range_thz=[0.0, last_bin],
                recorded_upper_bound_thz=ceiling,
                active_atom_count=len(result["atom_indices"]),
                velocity_sample_origins=result["velocity_sample_origins"],
                atom_mass_selection_sha256=hashlib.sha256(
                    json.dumps([result["atom_indices"], result["masses_amu"]]).encode()
                ).hexdigest(),
                **{
                    key: result[key]
                    for key in (
                        "velocity_source",
                        "kinetic_temperature_k",
                        "kinetic_degrees_of_freedom",
                        "coordinate_frame",
                        "mass_weighted",
                        "window",
                        "mean_removed",
                    )
                },
                **{
                    key: spectrum[key]
                    for key in (
                        "sampled_interval_fs",
                        "nyquist_thz",
                        "unnormalized_power_integral",
                        "power_integral_unit",
                        "fraction_of_power_in_frequency_window",
                        "complete_blocks",
                        "frequency_bin_width_thz",
                        "analysis_max_frequency_thz",
                    )
                },
                bands=_bands(freq, density, df, ceiling, edges),
            )
        )
        if destination is not None:
            datasets.append(
                dict(
                    dataset_id=ref.label,
                    label=ref.label,
                    x_unit="THz",
                    y_unit="1/THz",
                    points=[
                        dict(x=x, y=y, point_id=f"{ref.label}-{i}")
                        for i, (x, y) in enumerate(zip(freq, density, strict=True))
                    ],
                    style=dict(
                        marker="circle" if len(freq) <= 64 else "none",
                        marker_size_pt=3.5,
                        width_pt=1.1,
                    ),
                    source=dict(
                        engine="md_analysis_aimd",
                        source_sha256=digest,
                        source_ref=dict(
                            file=str(path.with_name("analysis.json").relative_to(paths.root))
                        ),
                        data_status="complete",
                        data_note=SCOPE,
                    ),
                )
            )
    summary: JsonDict = dict(
        schema_version="chem.compute.md.velocity-comparison.v1",
        reports=rows,
        common_upper_bound_thz=min(row["recorded_upper_bound_thz"] for row in rows),
        jointly_observed_bands=[
            all(row["bands"][i]["status"] == "ok" for row in rows) for i in range(len(edges) - 1)
        ],
        varying_settings=[
            key
            for key in (
                "velocity_source",
                "atom_mass_selection_sha256",
                "kinetic_degrees_of_freedom",
                "coordinate_frame",
                "mass_weighted",
                "window",
                "mean_removed",
                "sampled_interval_fs",
                "frequency_bin_width_thz",
                "analysis_max_frequency_thz",
            )
            if len({row[key] for row in rows}) > 1
        ],
        scope="Native bin-center sums normalized by each full power spectrum. Kinetic temperatures refer to selected velocities with declared DOF, not thermostat setpoints. No pooling or band SEM: bins share a normalization. Check atom selections, masses and comparability of acquisition and analysis settings. "
        + SCOPE,
        scientific_qualification="not_evaluated",
    )
    if destination is not None:
        summary["manifest_path"] = _publish(destination, summary, datasets)
    return summary


def _publish(destination: Path, summary: JsonDict, datasets: list[JsonDict]) -> str:
    plot = ScientificPlot.model_validate(
        dict(
            figure_id="velocity-power",
            title="Velocity power spectra",
            x_axis=dict(label="Frequency", unit="THz"),
            y_axis=dict(label="Normalized density", unit="1/THz"),
            datasets=datasets,
            style=_style() | dict(show_legend=True),
        )
    )
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["label", *summary["reports"][0]["bands"][0]])
    for report in summary["reports"]:
        for band in report["bands"]:
            writer.writerow([report["label"], *band.values()])
    files = [
        ("analysis.json", json.dumps(summary, allow_nan=False, sort_keys=True)),
        ("bands.csv", table.getvalue()),
        ("velocity-power.plot.json", plot.model_dump_json()),
        ("velocity-power.png", render_plot(plot, dpi=160)),
    ]
    return str(
        _write_new_bundle(
            destination,
            files,
            dict(schema_version=summary["schema_version"], file_sha256={}, scope=summary["scope"]),
        )
    )
