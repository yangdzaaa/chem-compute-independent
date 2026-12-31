"""Synthetic XML + POSCAR → electronic descriptors → grouped ML via compute stdio."""

import csv
import hashlib
import io
import json
from importlib import import_module
from pathlib import Path

import pytest
from packages.chem_compute_ml.tests.test_acquisition_continuation import (
    Invoke,
)
from packages.chem_compute_ml.tests.test_acquisition_continuation import (
    workflow as workflow,
)


def test_structure_aliases_cannot_define_independent_groups(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, render, _ = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    args = synthetic.inputs(root)
    del args["dataset"]["study"]
    for spec in args["dataset"]["files"].values():
        del spec["energy"]
    # Alternate electronic calculation of the first geometry under a new task.
    (root / "4.pos").write_bytes((root / "1.pos").read_bytes())
    source = root / "4.xml"
    source.write_text(synthetic.xml(["Fe", "H"], -16, 4))
    args["dos_batch"]["samples"][-1]["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    inputs = render(args)
    labels = [
        dict(sample_id=s["id"], source_sha256=s["source_sha256"], task_id=s["task_id"],
             material_id=s["id"], parent_id=inputs["dataset"]["sample_metadata"][s["id"]]["parent_id"],
             rotation_group=s["id"], label=3.0 * int(s["id"]))
        for s in inputs["feature_matrix"]["provenance"]
    ]
    train = dict(operation="matrix_regression_v1", export_model=True, seed=9, trees=8, folds=3,
                 labels=labels, target=dict(name="gap", unit="eV", source="synthetic"), **inputs)
    response = ml(train)
    fit = response["receipt"]
    rows = fit["request"]["rows"]
    assert len(rows) == 4
    assert rows[0]["structure_sha256"] == rows[3]["structure_sha256"] == hashlib.sha256(
        (root / "1.pos").read_bytes()
    ).hexdigest()
    points = {row["sample_id"]: row for row in fit["predictions"]}
    assert len({p["group"] for p in points.values()}) == 3
    assert points["1"]["fold"] == points["4"]["fold"]
    assert points["1"]["label"] != points["4"]["label"]
    path = root / "fit.json"
    path.write_text(json.dumps(fit))
    saved = dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    parity = ml(dict(operation="grouped_parity_v1", scope="out_of_fold", **saved, export_format="csv",
                     linear_feature=fit["request"]["features"][0]["name"]))["receipt"]
    table = list(csv.DictReader(io.StringIO(parity["export"]["content"])))
    assert len(table) == 4 and parity["overall"]["linear"]["groups"] == 3
    for record in table:
        origin = rows[int(record["request_index"])]
        for field in ("sample_id", "task_id", "source_sha256", "structure_sha256"):
            assert record[field] == origin[field]
    assert "structure_sha256" in ml(dict(train, leave_out_by="parent_id", folds=4))["message"]
    for row, split in zip(labels, ["train", "train", "calibration", "test"], strict=True):
        row.update(split=split, element="Fe", species="H")
    assert "leakage" in ml(dict(train, coverage=0.8))["message"]
