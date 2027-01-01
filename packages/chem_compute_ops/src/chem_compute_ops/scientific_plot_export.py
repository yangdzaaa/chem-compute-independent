"""Spreadsheet views of the raw samples in an existing, validated figure."""

from __future__ import annotations

import json
from typing import Any

from chem_compute_core.scientific_plot import ScientificPlot


def plot_workbook(document: dict[str, Any]) -> Any:
    import openpyxl  # type: ignore[import-untyped]

    plot = ScientificPlot.model_validate(document)
    identity = plot.identity()
    # Avoid retaining a cell object for every coordinate in long trajectories.
    book = openpyxl.Workbook(write_only=True)

    def append(sheet: Any, *values: Any) -> None:
        cells = []
        for value in values:
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False) if value else None
            cell = openpyxl.cell.WriteOnlyCell(sheet, value=value)
            if isinstance(value, str):
                # Plot labels and source identifiers are data, not formulas or Excel errors.
                cell.data_type = "s"
            cells.append(cell)
        sheet.append(cells)

    def table(title: str, columns: list[str]) -> Any:
        sheet = book.create_sheet(title)
        sheet.freeze_panes = "C2"
        for i, name in enumerate(columns, 1):
            sheet.column_dimensions[openpyxl.utils.get_column_letter(i)].width = max(17, len(name) + 3)
        append(sheet, *columns)
        return sheet

    points = table("Plot points", [
        "Dataset", "Legend", "Series", "Point ID", "Raw x", "X unit", "Raw y", "Y unit",
        "Error", "Error low", "Error high", "X tick label", "Point source",
    ])
    sources = table("Plot sources", [
        "Dataset", "Legend", "Visible", "Engine", "Task", "File", "Source SHA-256",
        "Calculation", "Analysis", "Task analysis", "Task IDs", "Source reference", "Output identity",
        "Data status", "Data note", "X scale", "X offset", "Y scale", "Y offset", "X axis", "Y axis",
        "Figure ID", "Title", "Figure identity",
    ])
    for dataset in plot.datasets:
        source, style = dataset.source, dataset.style
        append(sources, dataset.dataset_id, dataset.label, style.visible, source.engine, source.task_id,
               source.source_ref.get("file"), source.source_sha256, source.calculation_id, source.analysis_id,
               source.task_analysis_id, source.task_ids, source.source_ref, source.output_identity,
               source.data_status, source.data_note, style.x_scale, style.x_offset, style.y_scale, style.y_offset,
               plot.x_axis.label, plot.y_axis.label, plot.figure_id, plot.title, identity)
        # Keep grids independent. No interpolation, spin mirroring, display offsets or gap filling.
        for kind, samples, unit in (("points", dataset.points, dataset.y_unit),
                                    ("sticks", dataset.sticks, dataset.stick_unit)):
            for point in samples:
                detail = source.point_sources.get(point.point_id) if kind == "points" and point.point_id else None
                append(points, dataset.dataset_id, dataset.label, kind, point.point_id, point.x, dataset.x_unit,
                       point.y, unit, point.error, point.error_low, point.error_high,
                       plot.x_axis.tick_labels.get(point.x), detail)
    return book
