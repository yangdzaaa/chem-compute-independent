"""Portable MSD overlays with native-source diagnostics and no assumed common grid."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

from chem_compute_core.scientific_plot_render import render_plot

from .aimd_sampling_export import _write_new_bundle
from .msd_report import msd_plot
from .msd_xvg_files import Record


def _dataset(i: int, row: Record) -> Record:
    display = row["display"]
    series = row["msd_fit_diagnostics"]["header_evidence"]["series_index"]
    return dict(
        dataset_id=f"file-{i}",
        label=f"File {i} (s{series})",
        x_unit="ps",
        y_unit="nm²",
        points=[
            dict(point_id=f"file-{i}-{j}", x=t * display["time_to_ps"], y=y * display["msd_to_nm2"])
            for j, (t, y) in enumerate(display["points"])
        ],
        source=dict(
            engine="md_analysis_diffusion_from_msd",
            source_sha256=row["source_sha256"],
            source_ref={"file": row["path"], "series": f"s{series}"},
            data_note="Selected original XVG points in ps and nm². Fit used the full native window.",
            data_status="sampled" if display["sampled"] else "complete",
        ),
        style=dict(marker="circle", marker_size_pt=3, width_pt=1.5),
    )


def _table(result: Record) -> bytes:
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(
        [
            "file_number",
            "source_sha256",
            "series_index",
            "fit_count",
            "first_lag_ps",
            "last_lag_ps",
            "signed_slope_nm2_ps",
            "replica_sem_nm2_ps",
            "candidate_diffusion_cm2_s",
            "candidate_replica_sem_cm2_s",
            "status",
        ]
    )
    for i, row in enumerate(result["replicas"], 1):
        diagnostic = row["msd_fit_diagnostics"]
        writer.writerow(
            [
                i,
                row["source_sha256"],
                diagnostic["header_evidence"]["series_index"],
                row["fit_count"],
                *row["fit_bounds_ps"],
                row["signed_slope_nm2_ps"],
                None,
                diagnostic.get("candidate_diffusion_cm2_s"),
                None,
                diagnostic.get("reason", diagnostic["status"]),
            ]
        )
    if summary := result.get("replica_summary"):
        writer.writerow(
            [
                "mean",
                None,
                None,
                summary["fit_count"],
                *summary["fit_bounds_ps"],
                summary["signed_slope_nm2_ps"],
                summary["slope_sem_nm2_ps"],
                summary["candidate_diffusion_cm2_s"],
                summary["candidate_sem_cm2_s"],
                result["replica_summary_status"],
            ]
        )
    return table.getvalue().encode()


def write_xvg_report(destination: Path, result: Record, readiness: Record, compact: bool) -> Record:
    data = json.dumps(
        dict(result=result, readiness=readiness), allow_nan=False, sort_keys=True
    ).encode()
    files = [("analysis.json", data), ("msd-fits.csv", _table(result))]
    rows = result["replicas"]
    bounds = rows[0]["fit_bounds_ps"]
    common = (
        bounds
        if all(
            math.isclose(a, b, rel_tol=1e-15)
            for row in rows
            for a, b in zip(row["fit_bounds_ps"], bounds, strict=True)
        )
        else None
    )
    for start in range(0, len(rows), 6):
        datasets = [_dataset(i, row) for i, row in enumerate(rows[start : start + 6], start + 1)]
        figure = f"msd-{start // 6}"
        title = f"{result['requested_window']['dimensions']}D MSD"
        if any(row["display"]["sampled"] for row in rows[start : start + 6]):
            title += " (sampled display)"
        plot = msd_plot(figure, title, datasets, common)
        files.extend(
            [
                (figure + ".plot.json", plot.model_dump_json().encode()),
                (figure + ".png", render_plot(plot, dpi=160)),
            ]
        )
    manifest: Record = dict(
        schema_version="chem.compute.md.xvg-msd-report.v1",
        file_sha256={},
        replica_summary_status=result["replica_summary_status"],
        file_order=[
            dict(
                number=i,
                path=row["path"],
                sha256=row["source_sha256"],
                display_sampled=row["display"]["sampled"],
            )
            for i, row in enumerate(rows, 1)
        ],
        fit_note="Fits used the native raw rows, never resampled display points. Common guides, when present, mark measured endpoints only.",
        qualification="not_evaluated",
    )
    path = Path(_write_new_bundle(destination, files, manifest))
    receipt = dict(
        **manifest,
        manifest_path=str(path),
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if compact:
        result = dict(
            result,
            replicas=[
                {k: v for k, v in row.items() if k not in {"display", "msd_fit_diagnostics"}}
                for row in rows
            ],
        )
    return dict(result, report=receipt)
