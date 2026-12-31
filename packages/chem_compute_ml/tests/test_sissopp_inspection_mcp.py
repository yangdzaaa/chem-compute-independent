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
