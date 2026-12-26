from __future__ import annotations

import json

import pytest
from chem_compute_core.molecular_spectroscopy import build_infrared_spectrum
from chem_compute_core.scientific_plot import ScientificPlot, SpectrumProcessing
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore
from chem_compute_ops.project_plots import ProjectPlotService, plot_from_figure
from chem_compute_ops.workbench_projection_models import WorkbenchFigure

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_workbench_multiple_sources_survive_round_trip():
    figure = WorkbenchFigure(
        figure_id="curves", figure_type="comparison", chart_type="line", title="Series",
        x_axis_label="Step", y_axis_label="Energy", y_axis_unit="eV",
        task_ids=["a", "b", "c"], calculation_id="parent", analysis_id="analysis.1",
        analysis_input_identity={"selection": {"sha256": "a" * 64}}, data_note="Sampled for preview",
        series=[dict(series_id="combined", label="Both", task_ids=["a", "b"],
                     calculation_id="series", points=[
                         dict(point_id="p1", x=0, y=0, task_ids=["a"], calculation_id="first"),
                         dict(point_id="p2", x=1, y=None, task_ids=["b"], status="missing",
                              source_ref={"ref_id": "ref.b", "ref_type": "output"})])],
    )
    plot = plot_from_figure(figure)
    dataset = ScientificPlot.model_validate_json(plot.model_dump_json()).datasets[0]
    assert dataset.source.task_id is None and dataset.source.task_ids == ["a", "b"]
    assert dataset.source.calculation_id == "series"
    assert dataset.source.analysis_input_identity == figure.analysis_input_identity
    assert dataset.source.data_note == "Sampled for preview"
    assert dataset.points[1].y is None
    assert dataset.source.point_sources["p1"]["calculation_id"] == "first"
    assert dataset.source.point_sources["p2"]["source_ref"]["ref_id"] == "ref.b"
    assert dataset.source.point_sources["p2"]["status"] == "missing"
    figure.series[0].points[1].task_ids = ["a"]
    assert plot_from_figure(figure).identity() != plot.identity()


def test_ir_input_identity_and_sticks_follow_the_processing():
    service = ProjectPlotService(None)
    spectrum = build_infrared_spectrum({"vibfreqs": [1000, 1400], "vibirs": [2, 0]},
        source_sha256="a" * 64, segment_index=1, processing={"frequency_scale_factor": .99})
    result = dict(analysis_result={"ir_spectrum": spectrum},
                  input_identity={"water.inp": {"sha256": "f"*64}},
                  output_identity={"water.out": {"sha256": "a"*64}})
    document = service.from_result(result, task_id="water", engine="orca")
    dataset = document.datasets[0]
    assert dataset.source.input_identity == result["input_identity"]
    assert dataset.stick_unit == "km/mol" and dataset.sticks[0].x == 990
    assert dataset.sticks[1].y == 0 and dataset.raw_sticks[0].frequency_cm1 == 1000
    revised = service.process(document, "ir", SpectrumProcessing(frequency_scale=.98, normalize=True))
    assert revised.datasets[0].sticks[0].x == 980
    assert revised.datasets[0].sticks[0].y == 2
    assert revised.datasets[0].y_unit == "relative"
    result["output_identity"]["water.out"]["sha256"] = "b"*64
    with pytest.raises(ValueError, match="identity"):
        service.from_result(result, task_id="water", engine="orca")


@pytest.mark.parametrize("mismatch", [
    {"current_segment": {"segment_index": 0}}, {"log_scope": {"segment_index": 0}},
    {"source_sha256": "b" * 64}, {"engine": "gaussian"},
])
def test_ir_envelope_requires_the_same_segment_and_source(mismatch):
    spectrum = build_infrared_spectrum({"vibfreqs": [1000], "vibirs": [2]},
                                       source_sha256="a" * 64, segment_index=1)
    result = {"analysis_result": {"ir_spectrum": spectrum, **mismatch}}
    with pytest.raises(ValueError, match="identity"):
        ProjectPlotService(None).from_result(result, task_id="water", engine="orca")


def test_dense_plot_reopens_with_explicit_missing_and_zero(application):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store, max_file_bytes=56000)
    plots = ProjectPlotService(files)
    figure = WorkbenchFigure(
        figure_id="dense", figure_type="sampled", chart_type="line", title="Trajectory",
        x_axis_label="Step", y_axis_label="Energy", y_axis_unit="eV",
        task_ids=["water"], source_ref={"ref_id": "sha256:" + "b"*64, "ref_type": "output"},
        series=[dict(series_id="potential", label="Potential", points=[
            dict(point_id=str(i), x=i, y=None if i == 1 else i, task_ids=["water"],
                 source_ref={"ref_id": "sha256:" + "b"*64, "ref_type": "output"}) for i in range(1000)
        ])],
    )
    document = plot_from_figure(figure)
    saved = plots.save("dense.plot.json", document)
    stored = json.loads((root / saved["path"]).read_bytes())["datasets"][0]
    assert stored["points"][0]["y"] == 0 and stored["points"][1]["y"] is None
    assert stored["source"]["source_ref"]["ref_id"].endswith("b"*64)
    reloaded, digest = plots.load(saved["path"])
    assert digest == saved["sha256"] and reloaded.identity() == document.identity()


def test_gromacs_unit_only_axis_keeps_the_column_and_unit():
    figure = WorkbenchFigure(
        figure_id="energy", figure_type="md_timeseries", title="GROMACS Energies", chart_type="line",
        x_axis_label="Time (ps)", y_axis_label="(kJ/mol)",
        series=[dict(series_id="energy", label="Potential", points=[dict(point_id="0", x=0, y=-.3)])],
    )
    plot = plot_from_figure(figure)
    assert plot.y_axis.label == "Potential" and plot.y_axis.unit == "kJ/mol"
    assert plot.datasets[0].y_unit == "kJ/mol" and plot.datasets[0].x_unit == "ps"
    figure.y_axis_label = "Potential"
    assert plot_from_figure(figure).datasets[0].y_unit is None


def test_task_and_imported_document_keep_distinct_analysis_ids(application):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    parsed = {"source_sha256": "a"*64, "log_scope": {"segment_index": 2},
              "cclib": {"data": {"atomcoords": [[[0, 0, 0]]], "vibfreqs": [1000], "vibirs": [3]}}}
    record = {"context": {"engine": "gaussian"}, "analysis_id": "analysis.parent",
              "calculation_id": "calc.h", "operation_results": {"analyze": {
                  "analysis_result": parsed, "output_identity": {"m.log": {"sha256": "a"*64}},
                  "parser_contract": "test.v1"}}}
    service = ProjectAnalysisService(files, read_task=lambda task_id: record)
    doc = service.execute(dict(operation="from_task", task_id="water"))["result"]
    plot = service.execute(dict(operation="ir", document=doc, parameters={"fwhm": 16},
                                plot_path="ir.plot.json"))["result"]["plot"]
    restored, _ = ProjectPlotService(files).load(plot["path"])
    source = restored.datasets[0].source
    assert source.task_analysis_id == "analysis.parent" and source.analysis_id == doc["analysis_id"]
    assert source.task_id == "water" and source.segment_index == 2 and source.calculation_id == "calc.h"
    assert source.source_sha256 == source.output_identity["m.log"]["sha256"]
