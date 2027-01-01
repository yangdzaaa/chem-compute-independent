"""Verified GROMACS text output summaries without trajectory qualification."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from chem_compute_core.contracts import ArtifactBundle, ArtifactReceipt, ParsedResult
from chem_compute_core.local_engine_files import local_reference_path, verify_artifact_file
from chem_compute_core.log_stream import scan_text_log

from chem_compute_md.msd_fit import MsdFitParameters, xvg_msd_fit
from chem_compute_md.sampling_diagnostics import MAX_ROWS, MAX_SCALARS, sampling_diagnostics
from chem_compute_md.xvg_headers import XvgHeaders

_MAX_PLOT_POINTS = 10_000
_MAX_SAMPLING_ROWS = MAX_ROWS


def _compact_plot_points(points: list[list[float]]) -> list[list[float]]:
    """Keep original first/last and local extrema; never average or smooth."""
    kept = {0, len(points) - 1}
    for start in range(0, len(points), 4):
        indices = range(start, min(start + 4, len(points)))
        kept.add(min(indices, key=lambda i: points[i][1]))
        kept.add(max(indices, key=lambda i: points[i][1]))
    return [points[i] for i in sorted(kept)]


def _project_xvg_stat(path: Path, kind: str) -> os.stat_result:
    if path.suffix.lower() != ".xvg":
        raise ValueError(f"expected_{kind}_xvg_file")
    before = path.stat()
    if not 0 < before.st_size <= 64 * 1024**2:
        raise ValueError(f"{kind}_xvg_file_size_out_of_range")
    return before


def project_xvg(path: Path, kind: str, expected_sha256: str | None = None) -> ArtifactBundle:
    """Make an analysis receipt for an already project-scoped local file."""
    size = _project_xvg_stat(path, kind).st_size
    if expected_sha256 is None:
        with path.open("rb") as handle:
            expected_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    artifact = ArtifactReceipt(
        artifact_id=f"xvg.{kind}",
        uri=str(path),
        sha256=expected_sha256,
        byte_size=size,
        media_type="text/plain",
        role="analysis",
    )
    return ArtifactBundle(run_id=f"run.{kind}", artifacts=[artifact])


def parse_project_xvg(
    path: Path,
    kind: str,
    expected_sha256: str | None = None,
    *,
    msd_fit_parameters: MsdFitParameters | None = None,
    msd_series_index: int | None = None,
) -> dict[str, Any]:
    """Parse the bytes hashed by the stream, not a second copy of a project file."""
    path = local_reference_path(str(path))
    before = _project_xvg_stat(path, kind)
    (parsed,) = _scan_text_sources(
        [(path, expected_sha256)],
        msd_fit_parameters=msd_fit_parameters,
        msd_series_index=msd_series_index,
        include_msd_series=msd_fit_parameters is not None,
        include_xvg_rows=msd_fit_parameters is None,
    )
    after = path.stat()
    if (
        parsed["source_bytes"] != before.st_size
        or before.st_ino != after.st_ino
        or before.st_dev != after.st_dev
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise ValueError("artifact_changed_during_parsing")
    return parsed


def parse_md_artifacts(
    bundle: ArtifactBundle,
    *,
    include_plot_data: bool = False,
    include_sampling_diagnostics: bool = False,
    energy_column: str | None = None,
    msd_fit_parameters: MsdFitParameters | None = None,
    msd_series_index: int | None = None,
    include_msd_series: bool = False,
    include_xvg_rows: bool = False,
) -> ParsedResult:
    if len(bundle.artifacts) > 128:
        raise ValueError("artifact_count_exceeds_128")
    refs: list[str] = []

    def verified() -> Iterable[tuple[Path, str | None]]:
        for artifact in bundle.artifacts:
            path = verify_artifact_file(artifact)
            if path.suffix.lower() in {".xvg", ".log"}:
                refs.append(artifact.artifact_id)
                yield path, artifact.sha256

    files = _scan_text_sources(
        verified(),
        include_plot_data=include_plot_data,
        include_sampling_diagnostics=include_sampling_diagnostics,
        energy_column=energy_column,
        msd_fit_parameters=msd_fit_parameters,
        msd_series_index=msd_series_index,
        include_msd_series=include_msd_series,
        include_xvg_rows=include_xvg_rows,
    )
    if not files:
        raise ValueError("supported_md_output_artifacts_missing")
    return ParsedResult(
        task_id=bundle.artifacts[0].producer_ref or bundle.run_id,
        parser_id="md.collected_text.v1",
        data={"files": files},
        artifact_refs=refs,
    )


def _scan_text_sources(
    sources_to_read: Iterable[tuple[Path, str | None]],
    *,
    include_plot_data: bool = False,
    include_sampling_diagnostics: bool = False,
    energy_column: str | None = None,
    msd_fit_parameters: MsdFitParameters | None = None,
    msd_series_index: int | None = None,
    include_msd_series: bool = False,
    include_xvg_rows: bool = False,
) -> list[dict[str, Any]]:
    if msd_series_index is not None and (
        msd_fit_parameters is None or type(msd_series_index) is not int or msd_series_index < 0
    ):
        raise ValueError("invalid_msd_series_index")
    need_rows = (
        include_sampling_diagnostics or include_xvg_rows or msd_fit_parameters is not None
    )
    files = []
    for path, expected_sha256 in sources_to_read:
        summary: dict[str, Any] = {
            "name": path.name,
            "row_count": 0,
            "column_count": None,
            "first_row": None,
            "last_row": None,
            "axis_labels": [],
            "mdrun_finished": False,
        }
        headers = XvgHeaders()
        plot_series: list[list[list[float]]] = []
        raw_rows: list[list[float]] = []
        sampling_state: dict[str, Any] = {"exceeded": False, "scalars": 0}

        def consume(
            text: str,
            summary: dict[str, Any] = summary,
            path: Path = path,
            headers: XvgHeaders = headers,
            plot_series: list[list[list[float]]] = plot_series,
            raw_rows: list[list[float]] = raw_rows,
            sampling_state: dict[str, Any] = sampling_state,
        ) -> None:
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("@"):
                    if "axis" in line.lower() and "label" in line.lower():
                        summary["axis_labels"] = (summary["axis_labels"] + [line])[-4:]
                    if (include_plot_data or need_rows) and path.suffix.lower() == ".xvg":
                        headers.observe(line)
                        type_match = re.match(r"@\s*TYPE\b(.*)", line, re.IGNORECASE)
                        if type_match and type_match[1].partition("#")[0].strip().lower() not in {
                            "xy",
                            "nxy",
                        }:
                            raise ValueError("xvg_plot_type_unsupported")
                elif line and not line.startswith("#") and path.suffix.lower() == ".xvg":
                    if line.startswith("&"):
                        raise ValueError("xvg_multiple_datasets_unsupported")
                    values = [float(value) for value in line.partition("#")[0].split()]
                    if len(values) < 2 or not all(math.isfinite(v) for v in values):
                        raise ValueError("invalid_xvg_numeric_row")
                    if (
                        summary["column_count"] is not None
                        and len(values) != summary["column_count"]
                    ):
                        raise ValueError("inconsistent_xvg_columns")
                    summary["column_count"] = len(values)
                    summary["row_count"] += 1
                    if summary["first_row"] is None:
                        summary["first_row"] = values
                    summary["last_row"] = values
                    if need_rows and not sampling_state["exceeded"]:
                        sampling_state["scalars"] += len(values)
                        if (
                            len(raw_rows) >= _MAX_SAMPLING_ROWS
                            or sampling_state["scalars"] > MAX_SCALARS
                        ):
                            sampling_state["exceeded"] = True
                            raw_rows.clear()
                        else:
                            raw_rows.append(values)
                    if include_plot_data:
                        if len(values) > 33:
                            raise ValueError("xvg_plot_series_limit_exceeded")
                        if not plot_series:
                            plot_series.extend([] for _ in values[1:])
                        for index, value in enumerate(values[1:]):
                            plot_series[index].append([values[0], value])
                            if len(plot_series[index]) > _MAX_PLOT_POINTS:
                                plot_series[index] = _compact_plot_points(plot_series[index])
                if "Finished mdrun" in line:
                    summary["mdrun_finished"] = True

        receipt = scan_text_log(path, consume)
        if receipt["truncated"]:
            raise ValueError("artifact_changed_during_parsing")
        if expected_sha256 is not None and receipt["source_sha256"] != expected_sha256.lower():
            raise ValueError("artifact_hash_mismatch_or_source_changed")
        if path.suffix.lower() == ".xvg" and not summary["row_count"]:
            raise ValueError("xvg_numeric_rows_missing")
        metadata = {k: v for k, v in headers.values.items() if k not in headers.conflicts}
        legends = {int(k[1:]): v for k, v in metadata.items() if k.startswith("s")}
        if headers.conflicts:
            summary["header_conflicts"] = headers.conflicts
        if include_xvg_rows and path.suffix.lower() == ".xvg":
            if sampling_state["exceeded"]:
                raise ValueError("raw_statistics_limit_exceeded")
            if headers.conflicts:
                raise ValueError("xvg_metadata_conflict")
            # For in-process transport consumers, not a sampled plot or MCP reply.
            summary.update(xvg_rows=raw_rows, xvg_labels=metadata)
        if include_plot_data and path.suffix.lower() == ".xvg":
            summary["plot_data"] = {
                "schema_version": "chem.compute.md.xvg-plot.v1",
                "source_sha256": receipt["source_sha256"],
                "title": headers.plot_label("title", path.stem),
                "x_axis_label": headers.plot_label("xaxis", "X (单位未标注)"),
                "y_axis_label": headers.plot_label("yaxis", "Y (单位未标注)"),
                "warnings": (
                    (
                        []
                        if metadata.get("xaxis") and metadata.get("yaxis")
                        else ["units_not_declared"]
                    )
                    + (["xvg_metadata_conflict"] if headers.conflicts else [])
                ),
                "row_count": summary["row_count"],
                "sampled": any(len(points) < summary["row_count"] for points in plot_series),
                "series": [
                    {"label": headers.plot_label(f"s{i}", f"数据列 {i + 2}"), "points": points}
                    for i, points in enumerate(plot_series)
                ],
            }
        if include_sampling_diagnostics and path.suffix.lower() == ".xvg":
            if energy_column is not None:
                if headers.conflicts.keys() & {"title", "yaxis"}:
                    raise ValueError("xvg_metadata_conflict")
                indices = [i + 1 for i, label in legends.items() if label == energy_column]
                if len(indices) != 1 or indices[0] >= summary["column_count"]:
                    raise ValueError("energy_table_column_missing")
                if sampling_state["exceeded"]:
                    raise ValueError("raw_statistics_limit_exceeded")
                data = [row[indices[0]] for row in raw_rows]
                summary["energy_table"] = {
                    "value_count": len(data),
                    "min": min(data),
                    "max": max(data),
                    "mean": math.fsum(data) / len(data),
                    "last": data[-1],
                    "time_window": None
                    if "xaxis" in headers.conflicts
                    else [raw_rows[0][0], raw_rows[-1][0]],
                }
            summary["sampling_diagnostics"] = sampling_diagnostics(
                raw_rows,
                sample_count=summary["row_count"],
                source_sha256=receipt["source_sha256"],
                metadata=metadata,
                legends=legends,
                limit_exceeded=sampling_state["exceeded"],
                header_conflicts=headers.conflicts,
                lag_axis=msd_fit_parameters is not None,
            )
        if msd_fit_parameters is not None and path.suffix.lower() == ".xvg":
            summary["msd_fit_diagnostics"] = xvg_msd_fit(
                raw_rows,
                parameters=msd_fit_parameters,
                source_sha256=receipt["source_sha256"],
                sample_count=summary["row_count"],
                legends=legends,
                limit_exceeded=sampling_state["exceeded"],
                headers=headers,
                series_index=msd_series_index,
            )
            diagnostic = summary["msd_fit_diagnostics"]
            # Internal handoff only: avoid fitting or matching a decimated plot.
            if include_msd_series and "slope" in diagnostic:
                column = diagnostic["header_evidence"]["series_index"] + 1
                summary["msd_points"] = [[r[0], r[column]] for r in raw_rows]
            sources = diagnostic.get("header_evidence", {}).get("unit_source", {})
            if (
                include_plot_data
                and diagnostic["status"] == "estimated"
                and "caller" in sources.values()
            ):
                warnings = summary["plot_data"]["warnings"]
                if "units_not_declared" not in warnings:
                    warnings.append("units_not_declared")
        files.append({**summary, **receipt})
    return files
