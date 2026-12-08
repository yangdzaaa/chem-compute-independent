from __future__ import annotations

import pytest
from chem_compute_core.molecular_spectroscopy import build_infrared_spectrum
from chem_compute_core.scientific_plot import PlotAnnotation, SpectrumProcessing
from chem_compute_ops.project_file_store import ProjectFileError, ProjectFileStore
from chem_compute_ops.project_plots import ProjectPlotService

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_shared_plot_document_human_agent_revision_and_export(application):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    plots = ProjectPlotService(files)
    spectrum = build_infrared_spectrum({"vibfreqs": [1000, 1500], "vibirs": [10, 20]},
                                       source_sha256="a" * 64, segment_index=0)
    document = plots.from_result({"analysis_id": "analysis.test", "parser_contract": "test.v1",
        "output_identity": {"water.out": {"sha256": "a" * 64, "bytes": 100}},
        "analysis_result": {"ir_spectrum": spectrum}}, task_id="water", engine="orca")
    first = plots.save("water.plot.json", document)
    human, revision = plots.load("water.plot.json")
    assert revision == first["sha256"] and human.identity() == document.identity()
    human.annotations.append(PlotAnnotation(annotation_id="peak", text="Mode 2", x=1500, y=0.8))
    human.datasets[0].style.color = "#249972"
    plots.save("water.plot.json", human, base_sha256=revision)
    with pytest.raises(ProjectFileError):
        plots.save("water.plot.json", document, base_sha256=revision)
    agent, revised = plots.load("water.plot.json")
    assert revised != revision and agent.annotations[0].text == "Mode 2"
    assert agent.datasets[0].source.analysis_id == "analysis.test"
    processed = plots.process(agent, "ir", SpectrumProcessing(fwhm_cm1=20, normalize=True))
    assert processed.datasets[0].raw_sticks == document.datasets[0].raw_sticks
    assert processed.y_axis.unit == "relative"
    assert max(point.y for point in processed.datasets[0].points) == 1
    exported = plots.export(agent, output_stem="water")
    assert {item["path"] for item in exported["artifacts"]} == {"water.png", "water.pdf"}
    assert all(item["bytes"] > 1000 for item in exported["artifacts"])
    again = plots.export(agent, output_stem="water")
    assert all(item["reused"] for item in again["artifacts"])
