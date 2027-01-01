import json

import pytest
from _mcp_router_helpers import load_mcp_module


def test_decimal_spectrum_grid_preserves_endpoint_and_spacing():
    broaden = load_mcp_module("servers.spectroscopy").spectroscopy_broaden_ir
    params = {"peaks": [{"frequency": 0.3, "intensity": 9}], "step": 0.1, "x_max": 0.3}
    result = broaden(params)
    assert [row[0] for row in result["xy"]] == [0, 0.1, 0.2, 0.3]
    assert result["xy"][-1][1] == 9
    assert broaden(dict(params, x_max=0.299))["point_count"] == 3
    fine = broaden(dict(params, x_max=1e-6, step=1e-7))
    assert len(set(row[0] for row in fine["xy"])) == 11
    assert broaden(dict(params, x_min=1e16, x_max=1e16 + 2, step=1))["status"] == "BLOCK"


def test_preview_marks_missing_heights_and_centers_beyond_last_sample():
    broaden = load_mcp_module("servers.spectroscopy").spectroscopy_broaden_ir
    params = dict(x_min=0, x_max=11, step=5, fwhm=1)
    peaks = [dict(frequency=0, intensity=0), dict(frequency=5), dict(frequency=11, intensity=2)]
    row = broaden(dict(params, peaks=peaks))
    assert row["status"] == "ok" and row["xy"][1][1] == pytest.approx(1)
    assert row["missing_intensity_unit_height_preview"]["first_indices_zero_based"] == [1]
    assert row["peak_center_outside_sampled_grid"]["first_indices_zero_based"] == [2]
    assert not broaden(dict(params, peaks=peaks[:1]))["warnings"]


@pytest.mark.parametrize("row", [[1], [1, 2, 3], [None, 1], ["x", 1], [1, float("nan")]])
def test_xy_rejects_incomplete_or_extra_values_before_writing(tmp_path, row):
    export = load_mcp_module("servers.spectroscopy").spectroscopy_export_xy
    path = tmp_path / "ir.csv"
    arguments = {"xy": [[1, 2], row], "output_path": str(path)}
    assert export(arguments)["status"] == "BLOCK"
    assert not path.exists()
    assert export(dict(arguments, xy=[[0.1, 2]]))["status"] == "ok"
    assert path.read_text() == "x,y\n0.1,2\n"


def test_clean_preserves_noncode_cells_and_source(tmp_path):
    module = load_mcp_module("servers.notebook_experiment")
    source, target = tmp_path / "example.ipynb", tmp_path / "clean.ipynb"
    cells = [
        {"cell_type": "markdown", "source": ["IR"], "metadata": {}},
        {"cell_type": "raw", "source": ["A"], "metadata": {}},
        {"cell_type": "code", "source": ["print(1)"], "outputs": [{}], "execution_count": 2},
    ]
    source.write_text(json.dumps({"nbformat": 4, "cells": cells}))
    result = module.notebook_clean_outputs({"input_path": str(source), "output_path": str(target)})
    assert result["cell_count"] == 3
    assert json.loads(source.read_text())["cells"] == cells
    assert json.loads(target.read_text())["cells"] == [
        *cells[:2], dict(cells[-1], outputs=[], execution_count=None)
    ]


def test_report_inventory_distinguishes_missing_and_nonfile(tmp_path):
    module = load_mcp_module("servers.report_render")
    file = tmp_path / "ir.csv"
    file.write_text("x,y\n1,2\n")
    missing = tmp_path / "absent.pdf"
    for index, paths in enumerate(([file, missing, tmp_path], [file], [])):
        output = tmp_path / f"report-{index}.json"
        result = module.report_render_bundle_manifest(
            {"output_path": str(output), "files": [str(p) for p in paths]}
        )
        inventory = json.loads(output.read_text())
        assert result["complete"] == inventory["complete"] == (index == 1)
        assert result["missing_files"] == [str(p.resolve()) for p in paths if p != file]


def test_notebook_executes_beside_reviewed_input_when_requested(tmp_path):
    nbf = pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    module = load_mcp_module("servers.notebook_experiment")
    source, output = tmp_path / "input.ipynb", tmp_path / "stage" / "executed.ipynb"
    output.parent.mkdir()
    (tmp_path / "ir.csv").write_text("x,y\n1,2\n")
    nb = nbf.v4.new_notebook(cells=[nbf.v4.new_code_cell("print(open('ir.csv').read())")])
    nbf.write(nb, source)
    result = module.notebook_execute(
        {"input_path": str(source), "output_path": str(output), "use_notebook_directory": True}
    )
    assert result["status"] == "completed", result.get("stderr")
    assert "1,2" in nbf.read(output, as_version=4).cells[0].outputs[0].text
    assert not nbf.read(source, as_version=4).cells[0].outputs
