"""Portable figure documents using the project's existing file revisions."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import PurePosixPath
from typing import Any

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
    categories = {}
    datasets = []
    for series in figure.series:
        points = []
        for point in series.points:
            if isinstance(point.x, str):
                categories.setdefault(point.x, float(len(categories)))
            points.append(PlotPoint(x=categories[point.x] if isinstance(point.x, str) else point.x,
                                    y=point.y, point_id=point.point_id, error=point.error,
                                    error_low=point.error_low, error_high=point.error_high))
        options = {"style": PlotSeriesStyle(color=series.color)} if series.color else {}
        datasets.append(PlotDataset(dataset_id=series.series_id, label=series.label,
            x_unit=figure.x_axis_unit, y_unit=figure.y_axis_unit, points=points,
            source=PlotSource(task_id=(series.task_ids or figure.task_ids or [None])[0],
                calculation_id=figure.calculation_id, analysis_id=figure.analysis_id,
                input_identity=figure.input_identity, output_identity=figure.output_identity,
                parser_contract=figure.parser_contract), **options))
    return ScientificPlot(figure_id=figure.figure_id, title=figure.title,
        kind=figure.chart_type if figure.chart_type in {"line", "scatter", "bar"} else "line",
        x_axis=PlotAxis(label=figure.x_axis_label, unit=figure.x_axis_unit,
                        tick_labels={value: label for label, value in categories.items()}),
        y_axis=PlotAxis(label=figure.y_axis_label, unit=figure.y_axis_unit), datasets=datasets)


class ProjectPlotService:
    """The same JSON document can be edited by any host or an Agent."""

    def __init__(self, files: ProjectFileStore):
        self.files = files

    def load(self, path: str) -> tuple[ScientificPlot, str]:
        saved = self.files.get(path, format="json")
        return ScientificPlot.model_validate(saved["content"]), saved["hash"]

    def save(self, path: str, document: ScientificPlot, *, base_sha256: str | None = None) -> dict[str, Any]:
        result = self.files.save(path, {"type": "file", "format": "text",
            "content": json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            "base_sha256": base_sha256})
        return {"path": path, "sha256": result["hash"], "figure_id": document.figure_id,
                "figure_identity": document.identity()}

    def from_result(self, result: dict[str, Any], *, task_id: str, engine: str) -> ScientificPlot:
        spectrum = (result.get("analysis_result") or {}).get("ir_spectrum") or {}
        if spectrum.get("status") != "available":
            raise ValueError("analyzed_ir_spectrum_required")
        source = PlotSource(engine=engine, task_id=task_id, calculation_id=result.get("calculation_id"),
            analysis_id=result.get("analysis_id"), output_identity=result.get("output_identity") or {},
            parser_contract=result.get("parser_contract"), segment_index=spectrum.get("segment_index"))
        return ScientificPlot(figure_id=f"{engine}.{task_id}.ir", title=f"{engine.upper()} · {task_id} · IR",
            kind="spectrum", x_axis=PlotAxis(label="Wavenumber (cm⁻¹)", unit=spectrum["x_axis_unit"], reverse=True),
            y_axis=PlotAxis(label="IR intensity density", unit=spectrum["y_axis_unit"]),
            datasets=[PlotDataset(dataset_id="ir", label=engine.upper(), source=source,
                x_unit=spectrum["x_axis_unit"], y_unit=spectrum["y_axis_unit"],
                points=[PlotPoint(**point) for point in spectrum["points"]],
                raw_sticks=[PlotStick(mode_index=stick["mode_index"], frequency_cm1=stick["x"],
                                     intensity_km_mol=stick["y"]) for stick in spectrum["sticks"]])])

    def process(self, document: ScientificPlot, dataset_id: str, processing: SpectrumProcessing) -> ScientificPlot:
        output = document.model_copy(deep=True)
        dataset = next((item for item in output.datasets if item.dataset_id == dataset_id), None)
        if dataset is None or not dataset.raw_sticks:
            raise ValueError("raw_spectrum_dataset_required")
        if len(output.datasets) > 1 and processing.normalize != (dataset.y_unit == "relative"):
            raise ValueError("normalize_all_overlay_datasets_to_matching_units")
        dataset.points, dataset.processing_id = process_ir(dataset.raw_sticks, processing)
        dataset.processing = processing
        dataset.y_unit = "relative" if processing.normalize else "(km/mol)/(cm⁻¹)"
        output.y_axis.unit = dataset.y_unit
        return ScientificPlot.model_validate(output.model_dump())

    def export(self, document: ScientificPlot, *, output_stem: str, preview: bool = False,
        formats: list[str] | None = None) -> dict[str, Any]:
        if PurePosixPath(output_stem).name in {"", ".", ".."}:
            raise ValueError("plot_export_stem_required")
        artifacts = []
        for format in (("png",) if preview else formats or ("png", "pdf")):
            data = render_plot(document, format=format, dpi=120 if preview else 600)
            digest = hashlib.sha256(data).hexdigest()
            path = output_stem + (".preview" if preview else "") + "." + format
            try:
                existing = self.files.get(path, content=False)
            except ProjectFileError as exc:
                if exc.status_code != 404:
                    raise
                existing = None
            reused = bool(existing and existing.get("hash") == digest)
            if not reused:
                self.files.save(path, {"type": "file", "format": "base64",
                    "content": base64.b64encode(data).decode("ascii")})
            artifacts.append({"path": path, "sha256": digest, "bytes": len(data), "reused": reused})
        return {"figure_identity": document.identity(), "artifacts": artifacts,
                "page_mm": [document.style.page.width_mm, document.style.page.height_mm]}
