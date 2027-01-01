from pathlib import Path

import pytest


def batch():
    return dict(
        operation="grouped_regression_v1",
        seed=5,
        folds=3,
        features=[dict(name="volume", unit="A^3", source="cell:v1")],
        target=dict(name="bulk_modulus", unit="GPa", source="EOS:v2"),
        rows=[
            dict(
                sample_id=str(i),
                material_id=str(i // 2),
                parent_id=str((i + 1) // 2) if i < 3 else str(i),
                values=[i],
                label=10 + i,
            )
            for i in range(10)
        ],
        candidates=[dict(sample_id="unknown", values=[40])],
    )


def test_grouped_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers import ml_train

    import chem_compute_ml

    assert (
        Path(chem_compute_ml.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])
    )
    args = dict(project_root=str(tmp_path), request=batch())
    result = ml_train.ml_train_evaluate_predictions(args)
    assert result["training_executed"], result
    assert result == ml_train.ml_train_evaluate_predictions(args)
    receipt = result["receipt"]
    assert len({r["fold"] for r in receipt["predictions"][:4]}) == 1
    assert receipt["candidates"][0]["outside_features"] == ["volume"]
    assert receipt["metrics"]["count"] == 10
    assert receipt["candidates"][0]["tree_std"] >= 0
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    response = load_chem_mcp_server().chem_compute_call_tool(
        dict(
            server="ml-train",
            tool="ml_train_evaluate_predictions",
            arguments=args,
            execution_mode="assist",
        )
    )
    assert response["result_status"] == "ok", response
    assert response["result"]["receipt"] == receipt


@pytest.mark.parametrize("bad", ["unit", "label", "duplicate", "groups", "target"])
def test_invalid_batch(bad):
    from chem_compute_ml.grouped_regression import grouped_regression

    data = batch()
    if bad == "unit":
        data["features"][0]["unit"] = " "
    if bad == "label":
        data["rows"][0]["label"] = float("nan")
    if bad == "duplicate":
        data["rows"][0]["sample_id"] = "unknown"
    if bad == "groups":
        for row in data["rows"]:
            row["parent_id"] = "all"
    if bad == "target":
        data["features"][0]["name"] = "bulk_modulus"
    with pytest.raises(ValueError):
        grouped_regression(data)


def test_electronic_alias_requires_one_component():
    from chem_compute_ml.grouped_regression import grouped_regression

    data = batch()
    for i in (0, 9):
        data["rows"][i].update(electronic_observation_sha256="a" * 64, values=[0], label=10)
    with pytest.raises(ValueError, match="electronic_observation_group_leakage"):
        grouped_regression(data)

    # An existing link is sufficient, even through another member of the family.
    data["rows"][9]["parent_id"] = data["rows"][3]["parent_id"]
    predictions = grouped_regression(data)["predictions"]
    assert predictions[0]["group"] == predictions[9]["group"]
    assert predictions[0]["fold"] == predictions[9]["fold"]


def test_independent_regression(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    data = batch()
    data.update(coverage=0.75, verify_reload=True, trees=8)
    for i, row in enumerate(data["rows"]):
        row.update(
            material_id=str(i),
            parent_id=str(i),
            rotation_group=str(i),
            species="bulk",
            element="Ag" if i >= 8 else "Cu",
            split="train" if i < 5 else "calibration" if i < 8 else "test",
        )

    def run():
        return load_chem_mcp_server().chem_compute_call_tool(
            dict(
                server="ml-train",
                tool="ml_train_evaluate_predictions",
                execution_mode="assist",
                arguments=dict(project_root=str(tmp_path), request=data),
            )
        )

    result = run()
    assert result["result_status"] == "ok", result
    receipt = result["result"]["receipt"]
    assert receipt["reload"]["identical_predictions"]
    assert receipt["metrics"]["count"] == 5
    assert receipt["test_metrics"]["count"] == 2
    assert receipt["calibration"]["strata"][0]["unseen_element"]
    assert receipt["candidates"][0]["prediction"] <= 14
    data["rows"][-1]["label"] = 1000
    again = run()["result"]["receipt"]
    assert again["calibration"]["radius"] == receipt["calibration"]["radius"]
    assert again["candidates"] == receipt["candidates"]
    # An alias with no structure hash must not masquerade as a blind sample.
    data["rows"][0]["electronic_observation_sha256"] = "a" * 64
    data["rows"][-1].update(electronic_observation_sha256="a" * 64, values=[0], label=10)
    assert "electronic_observation_group_leakage" in run()["result"]["message"]
    data["rows"][-1].pop("electronic_observation_sha256")
    data["rows"][-1]["rotation_group"] = "0"
    assert "leakage" in run()["result"]["message"]


def test_element_holdout_with_external_splits(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    data = batch()
    data.update(leave_out_by="element", folds=2, coverage=0.75, trees=4)
    for i, row in enumerate(data["rows"]):
        row.update(
            material_id=str(i),
            parent_id=str(i),
            rotation_group=str(i),
            source_sha256=f"{i:064x}",
            element=["Cu", "Cu", "Ag", "Ag", "Ni", "Ni", "Ni", "Fe", "Fe", "Fe"][i],
            species="bulk",
            split="train" if i < 4 else "calibration" if i < 7 else "test",
        )

    def run():
        return load_chem_mcp_server().chem_compute_call_tool(
            dict(
                server="ml-train",
                tool="ml_train_evaluate_predictions",
                execution_mode="assist",
                arguments=dict(project_root=str(tmp_path), request=data),
            )
        )["result"]

    receipt = run()["receipt"]
    assert [f["held_out"] for f in receipt["folds"]] == ["Ag", "Cu"]
    assert receipt["metrics"]["count"] == 4 and receipt["test_metrics"]["count"] == 3
    data["rows"][-1]["element"] = "Cu"
    assert "element=Cu split leakage" in run()["message"]
    data["rows"][-1]["source_sha256"] = data["rows"][0]["source_sha256"]
    assert "duplicate_source" in run()["message"]
