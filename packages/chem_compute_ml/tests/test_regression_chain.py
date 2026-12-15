"""Extend the actual 945907b1 synthetic fixture into independent candidate families."""

import csv
import hashlib
import io
import json
from copy import deepcopy
from pathlib import Path

import pytest


def matrix(start, count):
    m = json.loads((Path(__file__).parent / "fixtures/dos_matrix_945907b1.json").read_text())
    src = m["provenance"][0]
    m.update(provenance=[], samples=[], values=[], missing_reasons=[])
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    export = m["ml_export"]
    writer.writerow(export["excluded_columns"] + export["feature_columns"])
    for i in range(start, start + count):
        k = f"s{i}"
        sha = hashlib.sha256(k.encode()).hexdigest()
        m["samples"].append(k)
        m["values"].append([float(i + 1), 0.0, 1.0, 0.5])
        m["missing_reasons"].append([None] * 4)
        m["provenance"].append(
            dict(deepcopy(src), id=k, source_sha256=sha, task_id="job" + k, path=k + ".xml")
        )
        writer.writerow([k, "job" + k, sha, *m["values"][-1]])
    export.update(
        csv=output.getvalue(), sha256=hashlib.sha256(output.getvalue().encode()).hexdigest()
    )
    return m


def training():
    m = matrix(0, 9)
    labels = []
    for i, src in enumerate(m["provenance"]):
        k = src["id"]
        labels.append(
            dict(
                sample_id=k,
                source_sha256=src["source_sha256"],
                task_id=src["task_id"],
                material_id=k,
                parent_id=k,
                rotation_group=k,
                element=["Fe", "Fe", "Ni", "Ni", "Ag", "Ag", "Ag", "Cu", "Cu"][i],
                species="O",
                split="train" if i < 4 else "calibration" if i < 7 else "test",
                label=float(i),
                settings_hash="pbe-450",
                reference="clean+O",
            )
        )
    return dict(
        operation="matrix_regression_v1",
        feature_matrix=m,
        labels=labels,
        target=dict(name="delta_E", unit="eV", source="dft"),
        coverage=0.75,
        leave_out_by="element",
        export_model=True,
        seed=7,
        trees=8,
    )


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    def invoke(req):
        response = load_chem_mcp_server().chem_compute_call_tool(
            dict(
                server="ml-train",
                tool="ml_train_evaluate_predictions",
                arguments=dict(project_root=str(tmp_path), request=req),
                execution_mode="assist",
            )
        )
        assert response.get("result"), response
        return response["result"]

    return invoke


def test_calibrated_artifact(call):
    receipt = call(training())["receipt"]
    s = receipt["test_strata"][0]
    assert (s["element"], s["independent_groups"], s["baseline"]["mae"]) == ("Cu", 2, 6)
    assert receipt["artifact"]["calibration"]["radius"] == receipt["calibration"]["radius"]
    assert receipt["artifact"]["label_context"]["reference"] == "clean+O"
    assert len(receipt["oof_strata"]) == 2
    replay = call(
        dict(
            operation="predict_grouped_v1",
            artifact=receipt["artifact"],
            expected_sha256=receipt["artifact_sha256"],
            feature_matrix=matrix(10, 2),
        )
    )["receipt"]
    assert replay["predictions"][0]["upper"] == pytest.approx(
        replay["predictions"][0]["prediction"] + receipt["calibration"]["radius"]
    )


@pytest.mark.parametrize("field", ["reference", "settings_hash", "task_id"])
def test_binding(call, field):
    req = training()
    req["labels"][1][field] = "other"
    assert call(req)["status"] == "BLOCK"
