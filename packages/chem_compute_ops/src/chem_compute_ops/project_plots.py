"""Portable figure documents using the project's existing file revisions."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import PurePosixPath
from typing import Any

from chem_compute_core.molecular_analysis import identity
from chem_compute_core.scientific_plot import (
    PlotAxis,
    PlotDataset,
    PlotPoint,
    PlotSeriesStyle,
    PlotSource,
    PlotStick,
    ScientificPlot,
    SpectrumProcessing,
    process_ir,
)
from chem_compute_core.scientific_plot_render import render_plot

from chem_compute_ops.project_file_store import ProjectFileError, ProjectFileStore
from chem_compute_ops.workbench_projection_models import WorkbenchFigure


def plot_from_figure(figure: WorkbenchFigure) -> ScientificPlot:
    """Reuse already analyzed figure data without reopening scientific outputs."""
    if figure.data_status == "unavailable" or figure.xvg_source_problem():
        raise ValueError("project_figure_unavailable")
    if not any(point.y is not None for series in figure.series for point in series.points):
        raise ValueError("project_figure_no_data")
    categories = {}
    datasets = []
    x_unit, y_unit = figure.x_axis_unit, figure.y_axis_unit
    y_label = figure.y_axis_label
    # MD workbench curves can carry the verified units in their labels alone.
    # Restrict extraction to literal suffixes, never infer them from the title.
    if figure.figure_type == "md_timeseries":
        if not x_unit and figure.x_axis_label.endswith(" (ps)"):
            x_unit = "ps"
        for unit in ("nm²", "kJ/mol"):
            if not y_unit and (y_label == f"({unit})" or y_label.endswith(f" ({unit})")):
                y_unit = unit
                if y_label == f"({unit})" and len(figure.series) == 1:
                    y_label = figure.series[0].label
    for series in figure.series:
        points = []
        for point in series.points:
            if isinstance(point.x, str):
                categories.setdefault(point.x, float(len(categories)))
            points.append(PlotPoint(x=categories[point.x] if isinstance(point.x, str) else point.x,
                                    y=point.y, point_id=point.point_id, error=point.error,
                                    error_low=point.error_low, error_high=point.error_high))
        options = {"style": PlotSeriesStyle(color=series.color)} if series.color else {}
        tasks = list(dict.fromkeys([*series.task_ids, *(task for p in series.points for task in p.task_ids)]))
        tasks = tasks or figure.task_ids
        calculation = series.calculation_id or figure.calculation_id
        # Inherit common provenance once, even on a long sampled trajectory.
        point_sources = {}
        for point in series.points:
            detail = {}
            if point.task_ids and point.task_ids != tasks:
                detail["task_ids"] = point.task_ids
            if point.calculation_id and point.calculation_id != calculation:
                detail["calculation_id"] = point.calculation_id
            if point.source_ref and point.source_ref != figure.source_ref:
                detail["source_ref"] = point.source_ref.model_dump()
            if point.status != "preliminary":
                detail["status"] = point.status
            if point.label is not None:
                detail["label"] = point.label
            if detail:
                point_sources[point.point_id] = detail
        datasets.append(PlotDataset(dataset_id=series.series_id, label=series.label,
            x_unit=x_unit, y_unit=y_unit, points=points,
            source=PlotSource(task_id=tasks[0] if len(tasks) == 1 else None, task_ids=tasks,
                point_sources=point_sources, source_ref=figure.source_ref.model_dump() if figure.source_ref else {},
                calculation_id=calculation, analysis_id=figure.analysis_id, output_origin=figure.output_origin,
                data_note=figure.data_note, data_status=figure.data_status,
                analysis_input_identity=figure.analysis_input_identity,
                input_identity=figure.input_identity, output_identity=figure.output_identity,
                parser_contract=figure.parser_contract), **options))
    return ScientificPlot(figure_id=figure.figure_id, title=figure.title,
        kind=figure.chart_type if figure.chart_type in {"line", "scatter", "bar"} else "line",
        x_axis=PlotAxis(label=figure.x_axis_label, unit=x_unit,
                        tick_labels={value: label for label, value in categories.items()}),
        y_axis=PlotAxis(label=y_label, unit=y_unit), datasets=datasets)


def _scaled_sticks(sticks: list[PlotStick], scale: float) -> list[PlotPoint]:
    return [PlotPoint(x=s.frequency_cm1 * scale, y=s.intensity_km_mol, point_id=str(s.mode_index))
            for s in sticks]


def plot_from_profile(profile: dict[str, Any], grid: dict[str, Any]) -> ScientificPlot:
    """Use distances from the start point and the field's native scalar unit."""
    points = profile["points"]
    digest = profile["source_sha256"]
    path = grid.get("path")
    component = grid.get("component", "Scalar")
    parameters = {key: value for key, value in profile.items() if key not in {"points", "source_sha256"}}
    parameters.update(start=points[0]["position"], end=points[-1]["position"], samples=len(points))
    analysis_id = identity(profile)
    source = PlotSource(
        engine=grid.get("engine"), source_sha256=digest, analysis_id=analysis_id,
        output_identity={path: {"sha256": digest}} if path and digest else {},
        parser_contract=grid.get("parser_version"), field_parameters=parameters,
    )
    return ScientificPlot(
        figure_id=f"profile.{analysis_id}", title="Field profile",
        x_axis=PlotAxis(label="Distance", unit=profile["x_unit"]),
        y_axis=PlotAxis(label="Field", unit=profile["y_unit"]),
        datasets=[PlotDataset(
            dataset_id="profile", label=component, source=source,
            x_unit=profile["x_unit"], y_unit=profile["y_unit"],
            points=[PlotPoint(x=p["x"], y=p["y"]) for p in points],
        )],
    )


def plot_from_spectra(rows: list[dict[str, Any]], figure_id: str) -> ScientificPlot:
    """Project analyzed rows as-is. Never broaden a spectrum a second time."""
    if not rows or any(row.get("status") != "available" or not row.get("points") for row in rows):
        raise ValueError("plot_requires_available_spectra_check_each_row")
    first = rows[0]
    kind = first["parameters"]["kind"]
    if any((row["parameters"]["kind"], row["x_unit"], row["y_unit"]) !=
           (kind, first["x_unit"], first["y_unit"]) for row in rows):
        raise ValueError("plot_requires_matching_spectrum_kind_and_units")
    # Same dimensions do not guarantee the same magnetic reference.
    reference = {"nmr": ("element", "reference_name"), "epr": ("microwave_ghz", "directions")}.get(kind, ())
    if any(row["request"].get(key) != first["request"].get(key) for row in rows for key in reference):
        raise ValueError("plot_requires_matching_magnetic_reference")
    if kind == "uv_vis" and any(row["wavelength_view"] != first["wavelength_view"] for row in rows):
        raise ValueError("plot_requires_matching_wavelength_density_convention")
    x_label, stick_unit = {
        "ir": ("Wavenumber", "km/mol"), "raman": ("Raman shift", "relative Stokes intensity"),
        "uv_vis": ("Wavelength" if first["x_unit"] == "nm" else "Energy", "f"),
        "nmr": ("Chemical shift", "sites"), "epr": ("Magnetic field", "sites"),
    }[kind]
    datasets = []
    engines = [row["engine"] for row in rows]
    for index, row in enumerate(rows):
        engine = row["engine"]
        label = engine.upper() if engines.count(engine) == 1 else f"{engine.upper()} · {index + 1}"
        outputs = row.get("output_identity") or {}
        if row.get("path") and row.get("sha256"):
            outputs = {**outputs, row["path"]: {"sha256": row["sha256"]}}
        request = row.get("request", {})
        # Printed mode/root IDs and the selected nucleus can differ from
        # array positions after omitting unusable lines or selecting sites.
        stick_id = next(field for field in ("mode_index", "root", "atom_index", "index")
                        if all(field in stick for stick in row["sticks"]))
        settings = {key: request[key] for key in ("method", "basis", "element", "reference_name", "reference_ppm",
            "reference_method", "reference_basis", "microwave_ghz", "directions") if key in request}
        source = PlotSource(
            engine=engine, task_id=row.get("task_id"), calculation_id=row.get("calculation_id"),
            task_analysis_id=row.get("task_analysis_id"),
            analysis_id=row["analysis_id"], parser_contract=row.get("reader") or row.get("parser_version")
            or row.get("parser_contract"), segment_index=row.get("segment", row.get("segment_index")),
            sample_index=row.get("sample_index"), source_sha256=row.get("sha256"),
            input_identity=row.get("input_identity") or {}, output_identity=outputs,
            analysis_input_identity=row.get("analysis_input_identity") or {},
            spectrum_parameters={**settings, **row["parameters"], "stick_id_field": stick_id, "fwhm_unit": row["fwhm_unit"],
                "normalization_divisor": row["normalization_divisor"], "omitted": row["omitted"],
                "wavelength_view": row["wavelength_view"]},
        )
        datasets.append(PlotDataset(
            dataset_id=kind if len(rows) == 1 else f"{kind}.{index}", label=label, source=source,
            style=PlotSeriesStyle(dash=("solid", "dash", "dot", "dash-dot")[index % 4]),
            points=row["points"], x_unit=row["x_unit"], y_unit=row["y_unit"],
            processing_id=row["processing_id"], stick_unit=stick_unit,
            sticks=[PlotPoint(x=s["x"], y=s["weight"], point_id=str(s[stick_id]))
                    for s in row["sticks"]],
        ))
    return ScientificPlot(
        figure_id=figure_id, title=kind.upper().replace("_", "-"), kind="spectrum",
        x_axis=PlotAxis(label=x_label, unit=first["x_unit"], reverse=kind in {"ir", "nmr"}),
        y_axis=PlotAxis(label="Intensity", unit=first["y_unit"]), datasets=datasets,
    )


class ProjectPlotService:
    """The same JSON document can be edited by any host or an Agent."""

    def __init__(self, files: ProjectFileStore):
        self.files = files

    def load(self, path: str) -> tuple[ScientificPlot, str]:
        saved = self.files.get(path, format="json")
        return ScientificPlot.model_validate(saved["content"]), saved["hash"]

    def save(self, path: str, document: ScientificPlot, *, base_sha256: str | None = None) -> dict[str, Any]:
        # Omit only unused optional point fields. Keep explicit null ordinates,
        # processing settings and physical defaults for lossless replay.
        payload = document.model_dump(mode="json")
        count = 0
        for dataset in payload["datasets"]:
            for key in ("points", "sticks"):
                count += len(dataset[key])
                for point in dataset[key]:
                    for field in ("point_id", "error", "error_low", "error_high"):
                        if point[field] is None:
                            del point[field]
        # Reserve 128 bytes per formatted point before choosing compact JSON.
        formatted = count * 128 < self.files.max_file_bytes
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                          indent=2 if formatted else None, separators=None if formatted else (",", ":"))
        if formatted and len(text.encode()) + 1 > self.files.max_file_bytes:
            text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        result = self.files.save(path, {"type": "file", "format": "text",
            "content": text + "\n",
            "base_sha256": base_sha256})
        return {"path": path, "sha256": result["hash"], "figure_id": document.figure_id,
                "figure_identity": document.identity()}

    def from_result(self, result: dict[str, Any], *, task_id: str, engine: str) -> ScientificPlot:
        parsed = result.get("analysis_result") or {}
        spectrum = parsed.get("ir_spectrum") or {}
        if spectrum.get("status") != "available":
            raise ValueError("analyzed_ir_spectrum_required")
        digest = spectrum.get("source_sha256") or parsed.get("source_sha256")
        segment = parsed.get("current_segment") or parsed.get("log_scope") or {}
        if ((parsed.get("source_sha256") and parsed["source_sha256"] != digest)
            or (parsed.get("engine") and engine != "unknown" and parsed["engine"] != engine)
            or (segment.get("segment_index") is not None and segment["segment_index"] != spectrum.get("segment_index"))):
            raise ValueError("ir_spectrum_analysis_identity_mismatch")
        if spectrum["x_axis_unit"] not in {"cm⁻¹", "cm^-1"} or spectrum.get("stick_intensity_unit", "km/mol") != "km/mol":
            raise ValueError("ir_spectrum_requires_wavenumber_and_km_mol")
        outputs = result.get("output_identity") or {}
        hashes = {item["sha256"] for item in outputs.values() if item.get("sha256")}
        if digest and hashes and digest not in hashes:
            raise ValueError("ir_spectrum_output_identity_mismatch")
        raw = [PlotStick(mode_index=s["mode_index"], frequency_cm1=s["x"], intensity_km_mol=s["y"])
               for s in spectrum["sticks"]]
        profile = spectrum.get("profile") or {}
        source = PlotSource(engine=engine, task_id=task_id, calculation_id=result.get("calculation_id"),
            analysis_id=result.get("analysis_id"), output_identity=outputs, source_sha256=digest,
            input_identity=result.get("input_identity") or {}, spectrum_parameters=profile,
            analysis_input_identity=result.get("analysis_input_identity") or {},
            parser_contract=result.get("parser_contract"), segment_index=spectrum.get("segment_index"))
        return ScientificPlot(figure_id=f"{engine}.{task_id}.ir", title=f"{engine.upper()} · {task_id} · IR",
            kind="spectrum", x_axis=PlotAxis(label="Wavenumber", unit=spectrum["x_axis_unit"], reverse=True),
            y_axis=PlotAxis(label="IR intensity density", unit=spectrum["y_axis_unit"]),
            datasets=[PlotDataset(dataset_id="ir", label=engine.upper(), source=source,
                x_unit=spectrum["x_axis_unit"], y_unit=spectrum["y_axis_unit"],
                points=[PlotPoint(**point) for point in spectrum["points"]],
                raw_sticks=raw, sticks=_scaled_sticks(raw, profile.get("frequency_scale_factor", 1)),
                stick_unit=spectrum.get("stick_intensity_unit", "km/mol"))])

    def process(self, document: ScientificPlot, dataset_id: str, processing: SpectrumProcessing) -> ScientificPlot:
        output = document.model_copy(deep=True)
        dataset = next((item for item in output.datasets if item.dataset_id == dataset_id), None)
        if dataset is None or not dataset.raw_sticks:
            raise ValueError("raw_spectrum_dataset_required")
        if dataset.x_unit not in {"cm⁻¹", "cm^-1"} or dataset.stick_unit not in {None, "km/mol"}:
            raise ValueError("ir_spectrum_requires_wavenumber_and_km_mol")
        if len(output.datasets) > 1 and processing.normalize != (dataset.y_unit == "relative"):
            raise ValueError("normalize_all_overlay_datasets_to_matching_units")
        dataset.points, dataset.processing_id = process_ir(dataset.raw_sticks, processing)
        dataset.sticks = _scaled_sticks(dataset.raw_sticks, processing.frequency_scale)
        dataset.stick_unit = "km/mol"
        dataset.processing = processing
        # Molecular batches spell the same wavenumber density in ASCII.
        # Keep that spelling so reprocessing one member does not change
        # the shared axis while leaving every other series untouched.
        density = "(km/mol)/(cm^-1)" if dataset.y_unit == "(km/mol)/(cm^-1)" else "(km/mol)/(cm⁻¹)"
        dataset.y_unit = "relative" if processing.normalize else density
        output.y_axis.unit = dataset.y_unit
        return ScientificPlot.model_validate(output.model_dump())

    def export(self, document: ScientificPlot, *, output_stem: str, preview: bool = False,
        formats: list[str] | None = None) -> dict[str, Any]:
        if PurePosixPath(output_stem).name in {"", ".", ".."}:
            raise ValueError("plot_export_stem_required")
        if not any(
            series.style.visible and (
                ((series.style.display != "sticks" or document.kind == "bar")
                 and any(p.y is not None for p in series.points))
                or (series.style.display in {"sticks", "curve_and_sticks"}
                    and any(p.y is not None for p in series.sticks or series.points))
            )
            for series in document.datasets
        ):
            raise ValueError("plot_has_no_visible_data")
        artifacts = []
        for format in dict.fromkeys(("png",) if preview else formats or ("png", "pdf")):
            data = render_plot(document, format=format, dpi=120 if preview else 600)
            path = output_stem + (".preview" if preview else "") + "." + format
            artifacts.append(save_binary(self.files, path, data))
        return {"figure_identity": document.identity(), "artifacts": artifacts,
                "page_mm": [document.style.page.width_mm, document.style.page.height_mm]}


def save_binary(files: ProjectFileStore, path: str, raw: bytes) -> dict[str, Any]:
    """A competing export can be reused only if the exact bytes agree."""
    digest = hashlib.sha256(raw).hexdigest()
    try:
        existing = files.get(path, content=False)
    except ProjectFileError as exc:
        if exc.status_code != 404:
            raise
    else:
        if existing.get("hash") == digest:
            return {"path": path, "sha256": digest, "bytes": len(raw), "reused": True}
    try:
        result = files.save(
            path, {"format": "base64", "type": "file", "content": base64.b64encode(raw).decode("ascii")}
        )
    except ProjectFileError as exc:
        if exc.status_code != 409 or files.get(path, content=False).get("hash") != digest:
            raise
        return {"path": path, "sha256": digest, "bytes": len(raw), "reused": True}
    return {"path": path, "sha256": result["hash"], "bytes": len(raw), "reused": False}
