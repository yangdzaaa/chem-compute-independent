from __future__ import annotations

import hashlib
import json
from io import BytesIO

import openpyxl
import pytest
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_plot_xlsx_keeps_native_samples_and_sources_separate(application):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    service = ProjectAnalysisService(files)
    document = {
        "schema_version": "chem.compute.scientific-plot.v1", "figure_id": "msd", "title": "MSD",
        "x_axis": {"label": "Lag", "unit": "ps"}, "y_axis": {"label": "MSD", "unit": "nm²"},
        "datasets": [
            {"dataset_id": "A", "label": "=2+2", "x_unit": "ps", "y_unit": "nm²",
             "source": {"task_id": "run-a", "source_sha256": "a" * 64, "source_ref": {"file": "msd.csv"},
                        "point_sources": {"p": {"task_ids": ["old"]}}},
             "points": [{"x": 0, "y": 0}, {"point_id": "p", "x": 2, "y": None}]},
            {"dataset_id": "B", "label": "#N/A", "x_unit": "ps", "y_unit": "nm²",
             "style": {"visible": False, "y_scale": -1}, "points": [{"x": 3, "y": 0.05, "error": 0.002}]},
        ],
    }
    version = ScientificPlot.model_validate(document).identity()
    request = {"operation": "export_data", "format": "xlsx", "document": document, "output_path": "plot.xlsx"}
    result = service.execute(request)
    raw = (root / "plot.xlsx").read_bytes()
    assert result["result"]["sha256"] == hashlib.sha256(raw).hexdigest()
    book = openpyxl.load_workbook(BytesIO(raw))
    assert "Scientific data" in book.sheetnames

    def rows(name):
        fields, *values = book[name].values
        return [dict(zip(fields, row, strict=True)) for row in values]

    points = rows("Plot points")
    assert [(p["Dataset"], p["Raw x"], p["Raw y"]) for p in points] == [
        ("A", 0, 0), ("A", 2, None), ("B", 3, 0.05)]
    assert points[2]["Error"] == 0.002
    assert json.loads(points[1]["Point source"]) == {"task_ids": ["old"]}
    assert all(p["X unit"] == "ps" and p["Y unit"] == "nm²" for p in points)
    a, b = rows("Plot sources")
    assert (a["Task"], a["File"], a["Source SHA-256"]) == ("run-a", "msd.csv", "a" * 64)
    assert a["Figure identity"] == b["Figure identity"] == version
    assert a["Legend"] == "=2+2" and b["Legend"] == "#N/A"
    assert b["Visible"] is False and b["Y scale"] == -1
    assert not any(cell.data_type in ("f", "e") for sheet in book for row in sheet for cell in row)
    document["datasets"][0]["x_unit"] = "fs"
    with pytest.raises(ValueError, match="matching_units"):
        service.execute({**request, "output_path": "invalid.xlsx"})
    assert not (root / "invalid.xlsx").exists()
