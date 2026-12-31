"""Exercise the real read-only MCP route without a SISSO++ installation."""

import csv
import hashlib
import io
import json
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke

_TOOL = "ml_train_evaluate_predictions"


def _request(root: Path, offset: int = 0) -> JsonDict:
    args = skill_example("chem-ml-real-compute-runbook", _TOOL, case="sissopp-grouped-fit")
    request: JsonDict = args["request"]
    request["features"].insert(0, dict(name="constant", source="fixture", unit="1"))
    path = root / "physical.csv"
    content = [
        "sample_id,parent_id,material_id,rotation_group,species,element,split,"
        "distance,force,energy,constant,distance_unit,force_unit,energy_unit"
    ]
    for i, split in enumerate(["train"] * 8 + ["calibration"] * 2 + ["test"] * 2):
        f, d = i + 1, (i + 1) ** 2
        y = f * d * 2.75 + (offset if split != "train" else 0)
        content.append(f"r{i},p{i // 2},m{i},rot{i},Fe,Fe,{split},{d},{f},{y},20,Å,eV/Å,eV")
    path.write_text("\n".join(content))
    request.update(select_k=2, coverage=0.5, rows=dict(
        csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    ))
    return request


def _inspect(root: Path, route: Invoke, request: JsonDict, **options: object) -> JsonDict:
    return route(dict(server="ml-train", tool=_TOOL, arguments=dict(
        project_root=str(root), request=request, sissopp_inspection=options,
    )))


def test_preview_bound_to_grouped_fit_not_holdout(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    root, _, _, route = workflow
    request = _request(root)
    response = _inspect(root, route, request)
    assert response["status"] == "ok", str(response)[:240]
    assert not response["training_executed"] and not response["evaluation_executed"]
    brief = response["receipt"]
    assert "files" not in brief and "row_map" not in brief
    assert brief["table_audit"]["rows"] == 12 and brief["training_rows"] == 8
    assert brief["columns"]["x0"]["name"] == "distance" and brief["columns"]["x0"]["request_index"] == 2
    assert brief["columns"]["x1"]["name"] == "force" and brief["columns"]["x1"]["unit"] == "eV/Å"
    full = _inspect(root, route, request, include_inputs=True)["receipt"]
    assert brief["input_sha256"] == full["input_sha256"]
    assert json.loads(full["files"]["sisso.json"]) == brief["native_settings"]
    for name, text in full["files"].items():
        assert hashlib.sha256(text.encode()).hexdigest() == brief["file_sha256"][name]
    header, *records = csv.reader(io.StringIO(full["files"]["training.csv"]))
    assert header == ["# Material", "y (eV^1)", "x0 (Angstrom^1)", "x1 (eV^1*Angstrom^-1)"]
    assert len(records) == 8
    for i, (row, origin) in enumerate(zip(records, full["row_map"], strict=True)):
        assert row[0] == origin["native_id"] == f"sample{i}"
        assert origin["request_index"] == i and origin["sample_id"] == f"r{i}"
        assert list(map(float, row[1:])) == [2.75 * (i + 1)**3, (i + 1)**2, i + 1]
    folds = [_inspect(root, route, request, partition=i, include_inputs=True)["receipt"] for i in range(2)]
    parents = [{row["parent_id"] for row in f["row_map"]} for f in folds]
    assert not parents[0] & parents[1] and parents[0] | parents[1] == {"p0", "p1", "p2", "p3"}
    assert "invalid_sissopp_partition" in _inspect(root, route, request, partition=-1)["message"]
    changed = _inspect(root, route, _request(root, offset=1000))["receipt"]
    assert changed["dataset_version"]["sha256"] != brief["dataset_version"]["sha256"]
    assert changed["input_sha256"] == brief["input_sha256"]


def test_synthetic_report_replay_rejects_misbound_or_inconsistent_formula(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    root, _, _, route = workflow
    request = _request(root, offset=5)
    preview = _inspect(root, route, request, include_inputs=True)["receipt"]
    path = root / "train_dim_1_model_0.dat"
    # A minimal synthetic report in the parser's existing dialect, not a native run.
    records = list(csv.reader(io.StringIO(preview["files"]["training.csv"])))[1:]
    text = "\n".join([
        "# Feature Rung, Units, and Expressions", "# 1; 1; eV; 1; (x0*x1)",
        "# Coefficients", "# Task, c0,", "# all, 2.75,", "# Sample ID, Actual, Predicted, Error",
        *(f"{key}, {value}, {value}, 0" for key, value, *_ in records),
    ])
    path.write_text(text)
    report: JsonDict = dict(report_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            expected_input_sha256=preview["input_sha256"])
    compact = _inspect(root, route, request, report=report)
    assert compact["status"] == "ok", str(compact)[:380]
    assert not compact["training_executed"] and compact["evaluation_executed"]
    assert "withheld" not in compact["receipt"] and "predictions" not in compact["receipt"]["training"]
    checked = _inspect(root, route, request, report=dict(report, evaluate_withheld=True, include_predictions=True))
    result = checked["receipt"]
    assert result["training"]["metrics"] == dict(count=8, mae=0.0, rmse=0.0)
    assert not result["external_run_verified"] and not result["independent_validation"]
    assert result["native_report_sha256"] == report["expected_file_sha256"]
    test = result["withheld"]
    assert test["partition"] == "test" and test["metrics"] == dict(count=2, mae=5.0, rmse=5.0)
    assert test["training_median"] == (4**3 + 5**3) * 2.75 / 2
    assert test["grouped"]["status"] == "single_group_descriptive_only"
    assert [r["sample_id"] for r in test["predictions"]] == ["r10", "r11"]
    assert [r["request_index"] for r in test["predictions"]] == [10, 11]
    assert all(r["residual"] == -5 for r in test["predictions"])
    assert "sissopp_input_digest_mismatch" in _inspect(root, route, request, partition=0, report=report)["message"]
    path.write_text(text + "\n")
    assert "sissopp_report_digest_mismatch" in _inspect(root, route, request, report=report)["message"]
    for before, after, error in [
        ("sample0", "sample1", "identity_mismatch"),
        ("sample0, 2.75", "sample0, 1", "label_mismatch"),
        ("# all, 2.75", "# all, 2", "native_prediction_mismatch"),
        ("x0*x1", "x0*x0", "target_dimension_mismatch"),
        ("x0*x1", "x0*x2", "unsupported_symbolic_expression"),
        ("x0*x1", "abs(x0*x1)", "unsupported_symbolic_expression"),
    ]:
        path.write_text(text.replace(before, after))
        report["expected_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert error in _inspect(root, route, request, report=report)["message"]

    fold = _inspect(root, route, request, partition=0, include_inputs=True)["receipt"]
    fit_rows = list(csv.reader(io.StringIO(fold["files"]["training.csv"])))[1:]
    path.write_text(text.split("sample0,")[0] + "\n".join(
        f"{key}, {value}, {value}, 0" for key, value, *_ in fit_rows
    ))
    report.update(expected_input_sha256=fold["input_sha256"], evaluate_withheld=True, include_predictions=True,
                  expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    checked = _inspect(root, route, request, partition=0, report=report)["receipt"]
    assert checked["withheld"]["partition"] == "validation_fold"
    assert checked["withheld"]["metrics"] == dict(count=4, mae=0.0, rmse=0.0)
    held = {row["sample_id"] for row in checked["withheld"]["predictions"]}
    trained = {row["sample_id"] for row in fold["row_map"]}
    assert not held & trained and held | trained == {f"r{i}" for i in range(8)}


def test_saved_formula_display_cannot_disagree_with_executed_tree(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    from chem_compute_ml.matrix_regression import digest
    from chem_compute_ml.portable_forest import versions

    _, ml, _, _ = workflow
    features = [dict(name=k, unit="Å", source="synthetic") for k in ("a", "b")]

    def replay(family: str, report: JsonDict) -> JsonDict:
        # A synthetic data-only artifact, including the old 16-digit SISSO++ display.
        artifact = dict(format=f"grouped_{family}_formula_v1", preprocessing="ordered_numeric",
                        model_family=family, versions=versions(), features=features, selected_features=["a", "b"],
                        target=dict(name="length", unit="Å", source="synthetic"), matrix_spec=None, symbolic=report)
        return ml(dict(operation="predict_grouped_v1", artifact=artifact, expected_sha256=digest(artifact),
                       features=features, candidates=[dict(sample_id="new", values=[3, 8])]))

    for family in ("sissopp", "pysr"):
        report = dict(formula=["product", ["constant", 2.0], ["column", 0]],
                      expression="2 * (x0)", selected_columns=["a", "b"], unit="Å")
        assert replay(family, report)["receipt"]["predictions"][0]["prediction"] == 6
        for change in (dict(expression="2 * (x1)"), dict(selected_columns=["b", "a"]), dict(unit="eV")):
            result = replay(family, dict(report, **change))
            assert result["status"] == "BLOCK", str(result)[:420]
            assert "symbolic_report_mismatch" in result["message"]
    coefficient = -1.2345678901234567
    legacy = dict(report, formula=["product", ["constant", coefficient], ["column", 0]],
                  expression=f"{coefficient:.16g} * (x0)")
    assert replay("sissopp", legacy)["receipt"]["predictions"][0]["prediction"] == 3 * coefficient
