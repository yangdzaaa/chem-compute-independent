from pathlib import Path

import pytest


def case():
    ids = [str(i) for i in range(6)]
    matrix = dict(
        samples=ids,
        columns=[
            dict(
                site="metal",
                orbital="s",
                spin="combined",
                metric=m,
                unit="eV" if m.endswith("_ev") else "states",
            )
            for m in ["states", "center_ev", "width_ev", "near_fermi_states"]
        ],
        values=[[i, 0, 1, 2] for i in range(6)],
        missing_reasons=[[None] * 4 for _ in ids],
        provenance=[
            dict(
                id=k,
                path=k + ".xml",
                source_sha256=k * 64,
                source_verified=True,
                source_error=None,
                fermi_ev=-2,
                method=dict(ISPIN=1, ENCUT=450),
                matrix_channel="unpolarized",
                resolved_sites=[dict(site="metal", orbital="s", atoms=[1], species=["Cu"])],
            )
            for k in ids
        ],
        imputed=False,
        method_compatibility_verified=False,
        reference="E-E_F per sample",
        normalization="cell or sum of selected atoms",
        width="weighted standard deviation",
        selections=[dict(site="metal", orbital="s", mapped=True)],
        window_ev=[-1, 1],
        near_fermi_ev=[-0.2, 0.2],
    )
    return dict(
        operation="matrix_regression_v1",
        feature_matrix=matrix,
        labels=[
            dict(
                sample_id=k,
                source_sha256=k * 64,
                label=int(k) * 2,
                material_id=k,
                parent_id=k,
                rotation_group=k,
            )
            for k in reversed(ids)
        ],
        target=dict(name="gap", source="experiment:v1", unit="eV"),
        seed=7,
        trees=5,
        folds=2,
    )


def route(tmp_path, monkeypatch, request):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    return load_chem_mcp_server().chem_compute_call_tool(
        dict(
            server="ml-train",
            tool="ml_train_evaluate_predictions",
            arguments=dict(project_root=str(tmp_path), request=request),
            execution_mode="assist",
        )
    )


def electronic_case():
    """Actual feature_matrix emitted by 945907b1 test_mixed_materials, synthetic Fe/Ni DOS."""
    import json

    matrix = json.loads((Path(__file__).parent / "fixtures/dos_matrix_945907b1.json").read_text())
    data = case()
    data["feature_matrix"] = matrix
    data["labels"] = [
        dict(
            sample_id=r["id"],
            source_sha256=r["source_sha256"],
            material_id=r["id"],
            parent_id=r["id"],
            rotation_group=r["id"],
            label=float(r["id"]),
        )
        for r in matrix["provenance"]
    ]
    return data


@pytest.mark.parametrize("factory", [case, electronic_case])
def test_portable(tmp_path, monkeypatch, factory):
    import json
    import subprocess
    import sys

    data = dict(factory(), export_model=True)
    receipt = route(tmp_path, monkeypatch, data)["result"]["receipt"]
    request = dict(
        operation="predict_grouped_v1",
        artifact=receipt["artifact"],
        expected_sha256=receipt["artifact_sha256"],
        feature_matrix=data["feature_matrix"],
    )
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(request))
    code = """
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/"packages/chem_compute_core/tests"))
from _mcp_router_helpers import load_chem_mcp_server
path=Path(sys.argv[1])
response=load_chem_mcp_server().chem_compute_call_tool(dict(server="ml-train",tool="ml_train_evaluate_predictions",
    arguments=dict(project_root=str(path.parent),request=json.loads(path.read_text())),execution_mode="assist"))
print(json.dumps(response["result"]))
"""
    loaded = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", code, str(path)], cwd=Path(__file__).resolve().parents[3]
        )
    )
    assert not loaded["training_executed"]
    assert loaded["receipt"]["predictions"] == receipt["export_check"]
    if factory is electronic_case:
        assert receipt["matrix"]["method_compatibility_verified"]
        assert not receipt["matrix"]["task_identity_verified"]
    request["feature_matrix"]["window_ev"] = [-2, 2]
    assert route(tmp_path, monkeypatch, request)["result_status"] != "ok"
    request["feature_matrix"]["window_ev"] = [-1, 1]
    request["artifact"]["versions"]["numpy"] = "0"
    assert route(tmp_path, monkeypatch, request)["result_status"] != "ok"
    from chem_compute_ml.matrix_regression import digest

    request["expected_sha256"] = digest(request["artifact"])
    assert "dependency" in route(tmp_path, monkeypatch, request)["result"]["message"]


def test_upstream_evidence_required_on_both_routes(tmp_path, monkeypatch):
    data = dict(electronic_case(), export_model=True)
    receipt = route(tmp_path, monkeypatch, data)["result"]["receipt"]
    assert receipt["matrix"]["duplicate_feature_values"]
    for change in [
        lambda m: m["ml_export"].update(status="blocked"),
        lambda m: m["ml_export"].update(blockers=["incomplete_features"]),
        lambda m: m["ml_export"].update(sha256="a" * 64),
        lambda m: m["compatibility"].update(issues={"1": ["parameter_conflict"]}),
        lambda m: m["compatibility"].update(status="unknown"),
        lambda m: m["provenance"][0].update(task_id="task-2"),
        lambda m: m["provenance"][0].update(ionic_converged=None),
        lambda m: m["provenance"][1].update(electronic_converged=False),
        lambda m: m["provenance"][1]["method"].update(ENCUT=500),
        lambda m: [s["method"].pop("kpoints") for s in m["provenance"]],
        lambda m: m["values"][0].__setitem__(0, 9),
        lambda m: m.pop("ml_export"),
        lambda m: m.update(unknown_export=True),
    ]:
        data = electronic_case()
        change(data["feature_matrix"])
        for request in (
            data,
            dict(
                operation="predict_grouped_v1",
                feature_matrix=data["feature_matrix"],
                artifact=receipt["artifact"],
                expected_sha256=receipt["artifact_sha256"],
            ),
        ):
            response = route(tmp_path, monkeypatch, request)
            assert response.get("result_status") != "ok"
            assert not (response.get("result") or {}).get("training_executed")


def test_isolated_reference_conflict_identifies_substrate_before_fitting():
    import json

    from chem_compute_ml.matrix_regression import _study_request

    data = json.loads((Path(__file__).parent / "fixtures/adsorption_24924209.json").read_text())
    obs = data["adsorption_study"]["observations"][0]
    obs["isolated"]["source_sha256"] = "b" * 64
    with pytest.raises(ValueError) as error:
        _study_request(data)
    assert str(error.value) == (
        f"adsorption_evidence_mismatch:{obs['sample_id']}:isolated_reference:{obs['substrate_id']}"
    )


def test_adsorption_study(tmp_path, monkeypatch):
    import json

    data = json.loads((Path(__file__).parent / "fixtures/adsorption_24924209.json").read_text())
    data.update(
        operation="matrix_regression_v1", seed=7, trees=6, folds=2, select_k=2, export_model=True
    )
    receipt = route(tmp_path, monkeypatch, data)["result"]["receipt"]
    assert receipt["matrix"]["study_scope"]["parent_verified"] is False
    assert receipt["metrics"]["mae"] == receipt["baseline"]["mae"] == 1
    study = data["adsorption_study"]
    from chem_compute_ml.matrix_regression import _study_request

    one_label = study["ml_handoff"]["labels"][:1]
    partial = _study_request(dict(data, labels=one_label), partial_labels=True)
    assert partial["labels"] == one_label
    removed = study["observations"].pop()
    message = route(tmp_path, monkeypatch, data)["result"]["message"]
    assert "adsorption_sample_mismatch observations" in message and removed["sample_id"] in message
    study["observations"].append(removed)
    study["summary"]["ml_blockers"] = ["missing_evidence"]
    assert "blocked_or_invalid" in route(tmp_path, monkeypatch, data)["result"]["message"]
    study["summary"]["ml_blockers"] = []
    study["observations"][0]["terms_ev"][0] += 1
    assert "adsorption_evidence_mismatch" in route(tmp_path, monkeypatch, data)["result"]["message"]
    study["ml_handoff"]["blockers"].append("mixed_reference")
    assert "blocked_or_invalid" in route(tmp_path, monkeypatch, data)["result"]["message"]


def test_electronic_dataset(tmp_path, monkeypatch):
    import hashlib
    import json

    data = electronic_case()
    dataset = json.loads((Path(__file__).parent / "fixtures/electronic_f25371c2.json").read_text())
    data.update(dataset=dataset, export_model=True)
    for label in data["labels"]:
        label["task_id"] = "task-" + label["sample_id"]

    def run(req):
        return route(tmp_path, monkeypatch, req)["result"]

    receipt = run(data)["receipt"]
    assert len(receipt["request"]["features"]) == 9
    assert receipt["matrix"]["trainable_samples"] == ["1", "2"]
    replay = dict(
        operation="predict_grouped_v1",
        artifact=receipt["artifact"],
        expected_sha256=receipt["artifact_sha256"],
        feature_matrix=data["feature_matrix"],
        dataset=dataset,
    )
    assert run(replay)["receipt"]["predictions"] == receipt["export_check"]
    dataset["missing_reasons"][0][6] = "unmapped_basin"
    for req in (data, replay):
        assert "unmapped_basin" in run(req)["message"]
    dataset["missing_reasons"][0][6] = None
    units = dataset["feature_units"]
    col = dataset["feature_columns"][0]
    old = units[col]
    units[col] = "wrong"
    assert "unit_mismatch" in run(data)["message"]
    units[col] = old
    # Resealing the observation CSV cannot swap hashes between the XML,
    # local potential and charge analysis for the same task.
    original = dataset["observations_csv"]
    audit = dataset["sources"]["1"]
    for replaced in (audit["source_sha256"], audit["hashes"]["ACF.dat"]):
        altered = original.replace(replaced, audit["hashes"]["LOCPOT"], 1)
        assert altered != original
        dataset.update(observations_csv=altered, observations_sha256=hashlib.sha256(altered.encode()).hexdigest())
        assert "dataset_observation_mismatch:1" in run(data)["message"]
    dataset.update(observations_csv=original, observations_sha256=hashlib.sha256(original.encode()).hexdigest())
    dataset["sample_metadata"]["1"]["parent_id"] = "different"
    assert "parent" in run(data)["message"]


def test_alignment(tmp_path, monkeypatch):
    result = route(tmp_path, monkeypatch, case())
    assert result["result_status"] == "ok", result
    assert [r["label"] for r in result["result"]["receipt"]["predictions"]] == list(range(0, 12, 2))


@pytest.mark.parametrize("field", ["element", "material_class"])
def test_leave_out(tmp_path, monkeypatch, field):
    data = case()
    data.pop("folds")
    data["leave_out_by"] = field
    for row in data["labels"]:
        row[field] = ["Ag", "Cu", "Ni"][int(row["sample_id"]) // 2]
    response = route(tmp_path, monkeypatch, data)
    assert response["result_status"] == "ok", response
    receipt = response["result"]["receipt"]
    assert [f["held_out"] for f in receipt["folds"]] == ["Ag", "Cu", "Ni"]
    fold = receipt["folds"][0]
    assert (fold["train_groups"], fold["test_groups"]) == (4, 2)
    assert fold["baseline"]["value"] == 7
    assert fold["baseline"]["mae"] == 6
    assert fold["baseline"]["rmse"] == pytest.approx(37**0.5)
    assert all(p["held_out"] == "Ag" for p in receipt["predictions"][:2])
    data["labels"][0]["rotation_group"] = data["labels"][1]["rotation_group"]
    blocked = route(tmp_path, monkeypatch, data)["result"]
    assert "insufficient" in blocked["message"] and "Ni" in blocked["message"]
    assert "receipt" not in blocked


@pytest.mark.parametrize("field", ["parent_id", "rotation_group", "material_id"])
def test_leave_out_conflict(tmp_path, monkeypatch, field):
    data = case()
    data.update(leave_out_by="element", folds=2)
    for row in data["labels"]:
        row["element"] = "Cu" if int(row["sample_id"]) < 3 else "Ag"
    data["labels"][0][field] = data["labels"][-1][field]
    result = route(tmp_path, monkeypatch, data)["result"]
    assert all(word in result["message"] for word in [field, "Ag", "Cu", "5", "0"])


@pytest.mark.parametrize(
    "problem",
    ["source", "missing", "order", "method", "unit", "label", "duplicate", "reference", "leak"],
)
def test_matrix_errors(problem, tmp_path, monkeypatch):
    data = case()
    m = data["feature_matrix"]
    if problem == "source":
        data["labels"][0]["source_sha256"] = "c" * 64
    if problem == "missing":
        m["values"][0][0] = None
        m["missing_reasons"][0][0] = "site_map_missing"
    if problem == "order":
        m["provenance"].reverse()
    if problem == "method":
        m["provenance"][0]["method"]["ENCUT"] = 500
    if problem == "unit":
        m["columns"][0]["unit"] = "eV"
    if problem == "label":
        data["labels"].pop()
    if problem == "duplicate":
        m["provenance"][1]["source_sha256"] = data["labels"][-2]["source_sha256"] = "0" * 64
    if problem == "reference":
        m["reference"] = "vacuum"
    if problem == "leak":
        m["values"][1] = m["values"][0]
    assert route(tmp_path, monkeypatch, data).get("result_status") != "ok"
