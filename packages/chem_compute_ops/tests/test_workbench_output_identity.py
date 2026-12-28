"""Byte sources survive the fixed projection and offline data exports."""

import json

from chem_compute_ops.workbench_projection import record_project_operation_result
from chem_compute_ops.workbench_report import _figure_rows


def test_orca_final_energy_is_not_labeled_as_scf_in_legacy_or_new_results(tmp_path):
    for scope in ("molecular", "qmmm"):
        path = record_project_operation_result(
            project_root=tmp_path, task_id=scope, engine="orca", action="analyze",
            result={"status": "ok", "analysis_result": {
                "last_scf_energy_hartree": -75.2, "energy_scope": scope,
            }},
        )
        payload = json.loads(path.read_text())
        row = next(r for r in payload["raw_results"] if r["type"] == "last_scf_energy_hartree"
                   and scope in r["label"])
        figure = next(f for f in payload["figures"] if scope in f["title"])
        for label in (row["label"], figure["title"], figure["y_axis_label"]):
            assert "FINAL SINGLE POINT ENERGY" in label and "SCF" not in label
            assert ("QM/MM" in label) == (scope == "qmmm")
        assert figure["series"][0]["points"][0]["y"] == -75.2
        assert figure["y_axis_unit"] == "Hartree"


def test_output_sources_reach_numeric_rows_figures_and_export_without_paths(tmp_path):
    outputs = {
        "OUTCAR": {"sha256": "a" * 64, "bytes": 17, "path": "/secret/location"},
        "../private": {"sha256": "b" * 64, "bytes": 2},
    }
    path = record_project_operation_result(
        project_root=tmp_path,
        task_id="one",
        engine="vasp",
        action="analyze",
        result={
            "status": "ok",
            "calculation_id": "calculation." + "c" * 64,
            "analysis_id": "analysis." + "d" * 64,
            "output_identity": outputs,
            "output_origin": "collected",
            "analysis_result": {"energy_ev": -12.5},
        },
    )
    payload = json.loads(path.read_text())
    assert "/secret" not in path.read_text()
    row = next(row for row in payload["raw_results"] if row["type"] == "energy_ev")
    assert row["output_identity"] == {"OUTCAR": {"sha256": "a" * 64, "bytes": 17}}
    assert row["source"] == "analysis." + "d" * 64
    assert payload["figures"][0]["output_identity"] == row["output_identity"]
    exported = _figure_rows(payload)
    assert exported[0]["output_identity"] == row["output_identity"]
    assert exported[0]["analysis_id"] == row["analysis_id"]


def test_status_does_not_rebind_prior_numeric_output_identity(tmp_path):
    options = dict(project_root=tmp_path, task_id="one", engine="vasp")
    path = record_project_operation_result(
        **options,
        action="analyze",
        result={
            "status": "ok",
            "output_identity": {"OUTCAR": {"sha256": "a" * 64, "bytes": 17}},
            "analysis_result": {"energy_ev": -12.5},
        },
    )
    previous = json.loads(path.read_text())["figures"][0]
    record_project_operation_result(**options, action="status", result={"status": "running"})
    assert json.loads(path.read_text())["figures"][0] == previous
