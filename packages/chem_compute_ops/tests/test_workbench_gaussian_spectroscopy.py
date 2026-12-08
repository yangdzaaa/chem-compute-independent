import json
from copy import deepcopy
from pathlib import Path

from chem_compute_gaussian.toolkit import parse_gaussian_file
from chem_compute_ops.workbench_projection import record_project_operation_result

ARCHIVE = (
    Path(__file__).resolve().parents[2]
    / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
)


def record(root, parsed):
    result = {
        "status": "analyzed",
        "output_parsed": True,
        "calculation_id": "calculation." + "a" * 64,
        "current_calculation_id": "calculation." + "a" * 64,
        "analysis_id": "analysis." + "b" * 64,
        "parser_contract": "gaussian.toolkit.native.v2",
        "output_origin": "local_import",
        "output_identity": {"h2.log": {"sha256": parsed["source_sha256"], "bytes": 70068}},
        "analysis_result": parsed,
    }
    path = record_project_operation_result(
        project_root=root, task_id="h2", engine="gaussian", action="analyze", result=result
    )
    return json.loads(path.read_text())


def test_real_ir_projection_shares_analysis_identity_and_replaces_samples(tmp_path):
    parsed = parse_gaussian_file({"path": str(ARCHIVE), "use_cclib": True})["parsed"]
    view = record(tmp_path, parsed)
    figure = next(item for item in view["figures"] if item["figure_type"] == "spectrum")
    assert figure["analysis_id"] == "analysis." + "b" * 64
    assert figure["output_identity"]["h2.log"]["sha256"] == parsed["source_sha256"]
    assert len(figure["series"][0]["points"]) == 1001
    assert all(point["y"] == 0.0 for point in figure["series"][0]["points"])
    assert "16 cm⁻¹" in figure["data_note"]
    updated = deepcopy(parsed)
    updated["ir_spectrum"]["points"] = [{"x": 1000.0, "y": 2.0}]
    updated_view = record(tmp_path, updated)
    figures = [item for item in updated_view["figures"] if item["figure_type"] == "spectrum"]
    assert len(figures) == 1 and figures[0]["figure_id"] == figure["figure_id"]
    assert [point["y"] for point in figures[0]["series"][0]["points"]] == [2.0]
    updated["ir_spectrum"].update(status="unavailable", points=[], sticks=[])
    cleared = record(tmp_path, updated)
    assert (
        next(item for item in cleared["figures"] if item["figure_type"] == "spectrum")["series"]
        == []
    )


def test_ir_projection_rejects_spectrum_from_a_different_output(tmp_path):
    parsed = parse_gaussian_file({"path": str(ARCHIVE), "use_cclib": True})["parsed"]
    parsed["ir_spectrum"]["source_sha256"] = "c" * 64
    assert not any(
        item["figure_type"] == "spectrum" for item in record(tmp_path, parsed)["figures"]
    )
