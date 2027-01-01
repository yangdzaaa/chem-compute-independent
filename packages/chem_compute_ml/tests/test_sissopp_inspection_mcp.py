"""Exercise the real read-only MCP route without a SISSO++ installation."""

import csv
import hashlib
import io
import json
from pathlib import Path
from xml.etree import ElementTree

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
    root, ml, _, route = workflow
    request = _request(root, offset=5)
    table = Path(request["rows"]["csv_path"])
    header, *lines = table.read_text().splitlines()
    original = "\n".join([
        header + ",task_id,source_sha256,reference,settings_hash",
        *(f"{line},job-{i},{i:064x},clean,method-a" for i, line in enumerate(lines)),
    ])

    def use_table(content: str) -> None:
        table.write_text(content)
        request["rows"]["expected_file_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()

    use_table(original)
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
    assert "artifact" not in compact["receipt"]
    assert preview["row_map"][0]["task_id"] == "job-0"
    assert preview["row_map"][0]["source_sha256"] == "0"*64
    assert "row_map" not in compact["receipt"]
    for old, new in (("job-0,", "rerun,"), ("0"*64, "f"*64), ("method-a", "method-b")):
        use_table(original.replace(old, new))
        assert _inspect(root, route, request)["receipt"]["file_sha256"] == preview["file_sha256"]
        assert "sissopp_input_digest_mismatch" in _inspect(root, route, request, report=report)["message"]
    use_table(original.replace("job-10,", "test-rerun,"))
    assert _inspect(root, route, request, report=report)["status"] == "ok"
    use_table(original)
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

    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    stored = _inspect(root, route, request, report=dict(report, evaluate_withheld=True, include_predictions=True,
                                                        export_formula=True))
    query = dict(
        operation="grouped_parity_v1", scope="independent_test", export_format="csv",
        expected_formula_sha256=stored["receipt"]["artifact_sha256"], source_table=request["rows"],
        **_save(root / "withheld.json", stored),
    )
    replay = ml(query)
    assert "receipt" in replay, str(replay)[:350]
    assert replay["prediction_executed"] and not replay["training_executed"]
    parity = replay["receipt"]
    assert parity["overall"]["status"] == "single_group_descriptive_only"
    assert parity["overall"]["model"]["row_mae"] == 5
    assert parity["inference_executed"] and not parity["refitted"]
    points = list(csv.DictReader(io.StringIO(parity["export"]["content"])))
    assert [r["sample_id"] for r in points] == ["r10", "r11"]
    for i, point in enumerate(points, 10):
        assert float(point["prediction"]) == 2.75 * (i + 1)**3
        assert float(point["prediction_minus_label"]) == -5 and point["unit"] == "eV"
        assert int(point["csv_record_number"]) == i+2 and point["prediction_origin"] == "formula_replay"
    figure = ml(dict(query, export_format="svg"))["receipt"]
    doc = ElementTree.fromstring(figure["export"]["content"])
    assert "Final formula replay" in "".join(doc.itertext())
    assert doc.findtext("{*}metadata") == parity["points_sha256"]
    without_pin = {k: v for k, v in query.items() if k != "expected_formula_sha256"}
    assert "saved_final_formula_requires_independent_test_and_expected_formula_sha256" in ml(without_pin)["message"]
    assert "formula_parity_requires" in ml(dict(query, scope="out_of_fold"))["message"]
    assert "artifact_digest_mismatch" in ml(dict(query, expected_formula_sha256="f"*64))["message"]
    stored["receipt"]["withheld"]["predictions"][1]["prediction"] += 1
    changed = ml(dict(query, **_save(root / "drift.json", stored)))
    assert "saved_formula_test_prediction_mismatch:r11" in changed["message"]
    # Use each alternative preview's own pin. The product is numerically
    # correct but cannot belong to either of these declared search spaces.
    conflicts: list[tuple[JsonDict, str]] = [
        (dict(operators=["+"]), "descriptor_operator_mismatch"),
        (dict(max_rung=0), "descriptor_exceeds_rung_capacity"),
    ]
    for settings, reason in conflicts:
        other = dict(request, sissopp={**request["sissopp"], **settings})
        pin = _inspect(root, route, other)["receipt"]["input_sha256"]
        invalid = dict(report, expected_input_sha256=pin, export_formula=True)
        assert reason in _inspect(root, route, other, report=invalid)["message"]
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
    blocked = _inspect(root, route, request, partition=0, report=dict(report, export_formula=True))
    assert "sissopp_export_requires_final_partition" in blocked["message"]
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


def test_checked_final_formula_reopens_against_reordered_csv(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    root, ml, _, route = workflow
    request = _request(root, offset=9)
    pool = root / "external.csv"

    def reopen(request: JsonDict, descriptor: str, coefficients: str, candidate_csv: str) -> JsonDict:
        preview = _inspect(root, route, request, include_inputs=True)["receipt"]
        rows = list(csv.reader(io.StringIO(preview["files"]["training.csv"])))[1:]
        native = root / "synthetic.dat"
        native.write_text("\n".join([
            "# Feature Rung, Units, and Expressions", f"# 1; 1; {request['target']['unit']}; 1; {descriptor}",
            "# Coefficients", "# Task, c0,", f"# all, {coefficients},", "# Sample ID, Actual, Predicted, Error",
            *(f"{key}, {value}, {value}, 0" for key, value, *_ in rows),
        ]))
        report = dict(report_path=str(native), expected_file_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                      expected_input_sha256=preview["input_sha256"], export_formula=True)
        response = _inspect(root, route, request, report=report)
        assert "receipt" in response, str(response)[:400]
        receipt = response["receipt"]
        assert "withheld" not in receipt and "export_check" not in receipt
        assert not response["training_executed"] and not receipt["external_run_verified"]
        saved = root / "checked.json"
        saved.write_text(json.dumps(response))
        # Reopening must not need the native output, original CSV or executable.
        native.write_text("not a report")
        Path(request["rows"]["csv_path"]).write_text("not the original table")
        pool.write_text(candidate_csv)
        query = dict(
            operation="predict_grouped_v1", expected_sha256=receipt["artifact_sha256"],
            artifact=dict(receipt_path=str(saved), expected_file_sha256=hashlib.sha256(saved.read_bytes()).hexdigest()),
            features=request["features"], candidates=dict(
                csv_path=str(pool), expected_file_sha256=hashlib.sha256(pool.read_bytes()).hexdigest(),
                target=request["target"], export_format="csv",
            ),
        )
        checked = ml(query)
        assert "receipt" in checked, str(checked)[:450]
        assert not checked["training_executed"] and checked["prediction_executed"]
        result = checked["receipt"]
        assert result["reopened_training"]["training_rows_checked"] == 8
        assert result["symbolic"]["native_report_sha256"] == report["expected_file_sha256"]
        assert result["symbolic"]["input_sha256"] == preview["input_sha256"]
        # The compact archive never scored its test rows. Compute them
        # explicitly without the original table, executable or report.
        parity = ml(dict(operation="grouped_parity_v1", scope="independent_test", export_format="csv",
                         **query["artifact"], expected_formula_sha256=receipt["artifact_sha256"]))
        assert "receipt" in parity, str(parity)[:350]
        return dict(query=query, result=result, test=parity["receipt"])

    product = reopen(request, "(x0*x1)", "2.75",
                     "distance_unit,force,sample_id,distance,force_unit,constant,constant_unit\nÅ,1.25,p1,3,eV/Å,20,1\nÅ,10,p2,5,eV/Å,20,1\n")
    assert [r["prediction"] for r in product["result"]["predictions"]] == [2.75*1.25*3, 2.75*10*5]
    assert product["result"]["domain"][1]["outside_features"] == ["force"]
    assert product["test"]["overall"]["model"]["row_mae"] == 9
    exported = list(csv.DictReader(io.StringIO(product["result"]["candidate_table"]["export"]["content"])))
    assert [float(r["prediction"]) for r in exported] == [10.3125, 137.5]
    assert {r["unit"] for r in exported} == {"unit:eV"}
    query = product["query"]
    short = dict(query)
    features = short.pop("features")
    restored = ml(short)["receipt"]
    assert restored["predictions"] == product["result"]["predictions"]
    assert restored["candidate_table"]["export"] == product["result"]["candidate_table"]["export"]
    aliases = restored["candidate_table"]["formula_columns"]
    assert aliases["x0"] == dict(features[2], request_index=2, used_in_formula=True)
    assert aliases["x1"] == dict(features[1], request_index=1, used_in_formula=True)
    mismatch = ml(dict(query, features=features[::-1]))
    assert "candidate_csv_feature_or_target_mismatch" in mismatch["message"]
    source = pool.read_text()
    for field, role in (("force", "formula_and_domain"), ("constant", "domain_only")):
        pool.write_text(source.replace(field + ",", "other,", 1))
        updated = dict(short["candidates"], expected_file_sha256=hashlib.sha256(pool.read_bytes()).hexdigest())
        assert f"missing_column:{field}:required_for_{role}" in ml(dict(short, candidates=updated))["message"]
    pool.write_text(source.replace("eV/Å", "Ha/bohr"))
    query["candidates"]["expected_file_sha256"] = hashlib.sha256(pool.read_bytes()).hexdigest()
    assert "grouped_csv_unit_mismatch:force_unit" in ml(query)["message"]
    assert "grouped_csv_unit_mismatch:force_unit" in ml(short)["message"]

    linear = _request(root)
    linear.update(features=[dict(name="u", source="fixture", unit="1")],
                  target=dict(name="response", source="fixture", unit="1"), select_k=1)
    linear["sissopp"].update(fit_intercept=True, operators=["+"])
    path = Path(linear["rows"]["csv_path"])
    text = ["sample_id,parent_id,material_id,rotation_group,species,element,split,u,response"]
    for i, split in enumerate(["train"] * 8 + ["calibration"] * 2 + ["test"] * 2):
        text.append(f"l{i},p{i//2},m{i},rot{i},Fe,Fe,{split},{i},{.625 - 1.25*i}")
    path.write_text("\n".join(text))
    linear["rows"]["expected_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    # The slope multiplies the descriptor but is not a search operator.
    candidates = "u,sample_id,u_unit\n3.5,a,1\n-2,b,1\n"
    summed = reopen(linear, "(x0+x0)", "-0.625, 0.625", candidates)
    path.write_text("\n".join(text))
    out = reopen(linear, "x0", "-1.25, 0.625", candidates)
    assert summed["result"]["predictions"] == out["result"]["predictions"]
    assert [r["prediction"] for r in out["result"]["predictions"]] == [.625 - 1.25 * 3.5, .625 + 2.5]

    assert out["test"]["overall"]["model"]["row_mae"] == 0
    query = out["query"]
    archive = Path(query["artifact"]["receipt_path"])
    changed = json.loads(archive.read_text())
    changed["receipt"]["expression"] = "0.625 + 1.25 * (x0)"
    archive.write_text(json.dumps(changed))
    query["artifact"]["expected_file_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert "saved_regression_formula_mismatch" in ml(query)["message"]


def test_retained_fold_predictions_are_not_the_final_sissopp_formula(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    from collections.abc import Callable
    from types import SimpleNamespace
    from unittest.mock import patch

    from chem_compute_ml.grouped_csv import GroupedCsv, expand_csv
    from chem_compute_ml.grouped_regression import grouped_regression
    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    from chem_compute_core import local_process
    from chem_compute_ml import sissopp_regression as sis

    root, ml, _, _ = workflow
    request = dict(_request(root, offset=11), export_model=True)
    table = GroupedCsv.model_validate(request["rows"])
    raw, _ = expand_csv(request, table, Path(table.csv_path).read_bytes())
    slopes = iter((2., 3., 2.75))

    def synthetic_outputs(command: list[str], *, cwd: Path, **options: object) -> SimpleNamespace:
        slope = next(slopes)
        _, *rows = csv.reader((cwd / "training.csv").read_text().splitlines())
        output = cwd / "models"
        output.mkdir()
        lines = [
            "# Feature Rung, Units, and Expressions", "# 1; 1; eV; 1; (x0*x1)",
            "# Coefficients", "# Task, c0,", f"# all, {slope},", "# Sample ID, Actual, Predicted, Error",
        ]
        for key, label, x, y in rows:
            value = float(x) * float(y) * slope
            lines.append(f"{key}, {label}, {value}, {value - float(label)}")
        (output / "train_dim_1_model_0.dat").write_text("\n".join(lines))
        return SimpleNamespace(returncode=0, stdout="Commit: " + sis.SISSOPP_COMMIT)

    # Simulate only the external solver, not the partitioning, evaluation,
    # serialized regression receipt, or the cold stdio consumer.
    runtime = (root / "no-executable", root, dict(sissopp="synthetic-not-run"))
    fit: Callable[..., JsonDict] = grouped_regression
    with patch.object(sis, "_configured_runtime", return_value=runtime), patch.object(
        local_process, "run_local_process", synthetic_outputs,
    ):
        receipt = fit(raw)
    path = root / "synthetic-fit.json"
    query = dict(operation="grouped_parity_v1", export_format="csv", **_save(path, receipt))
    for scope, count, mae in (("out_of_fold", 8, 99.625), ("independent_test", 2, 11.)):
        result = ml(dict(query, scope=scope))
        assert not result["training_executed"] and not result["receipt"]["inference_executed"]
        report = result["receipt"]
        assert report["overall"]["model"]["row_mae"] == mae
        rows = list(csv.DictReader(io.StringIO(report["export"]["content"])))
        assert len(rows) == count
        for row in rows:
            x = int(row["sample_id"][1:]) + 1
            if scope == "out_of_fold":
                assert x <= 8 and row["prediction_origin"] == "stored_fold_prediction"
                assert float(row["prediction"]) == (2 + int(row["fold"])) * x**3
            else:
                assert x > 10 and row["prediction_origin"] == "stored_test_prediction"
                assert float(row["prediction"]) == 2.75 * x**3
    receipt["predictions"].pop()
    assert "evaluation_membership_mismatch" in ml(dict(
        query, scope="out_of_fold", **_save(path, receipt),
    ))["message"]
