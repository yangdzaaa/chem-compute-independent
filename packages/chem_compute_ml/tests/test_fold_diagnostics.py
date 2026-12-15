import pytest
from chem_compute_ml.grouped_regression import grouped_regression
from chem_compute_ml.portable_forest import predict


def data():
    return dict(
        operation="grouped_regression_v1",
        seed=23,
        folds=3,
        trees=12,
        select_k=1,
        permutation_repeats=4,
        export_model=True,
        target=dict(name="binding", unit="eV", source="DFT"),
        features=[dict(name=n, unit="eV", source="DOS") for n in ("noise", "signal")],
        rows=[
            dict(
                sample_id=str(i),
                material_id=str(i // 2),
                parent_id=str(i // 2),
                label=float((i // 2) ** 2),
                values=[i % 2, i // 2],
            )
            for i in range(24)
        ],
        candidates=[dict(sample_id="new", values=[0, 40])],
    )


def test_selection_permutation_and_reload():
    d = data()
    r = grouped_regression(d)
    assert r["selected_features"] == ["signal"]
    assert r["importance"][1]["folds_selected"] == 3
    assert r["importance"][1]["mean_delta_group_mae"] > 0
    assert r["folds"][0]["test_groups"] == 4
    for p in r["predictions"]:
        if p["fold"] == 0:
            d["rows"][int(p["sample_id"])]["label"] += 999
    rerun = grouped_regression(d)
    assert rerun["folds"][0]["selected_features"] == r["folds"][0]["selected_features"]
    assert [p["prediction"] for p in rerun["predictions"] if p["fold"] == 0] == [
        p["prediction"] for p in r["predictions"] if p["fold"] == 0
    ]
    new = predict(
        dict(
            operation="predict_grouped_v1",
            artifact=r["artifact"],
            expected_sha256=r["artifact_sha256"],
            features=d["features"],
            candidates=d["candidates"],
        )
    )
    assert new["predictions"][0]["prediction"] == r["candidates"][0]["prediction"]
    assert new["domain"][0]["outside_features"] == ["signal"]


def test_label_copy_and_small_groups():
    d = data()
    for row in d["rows"]:
        row["values"][0] = row["label"]
    with pytest.raises(ValueError, match="label_copy"):
        grouped_regression(d)
    d = data()
    d.update(rows=d["rows"][:6])
    r = grouped_regression(d)
    assert r["importance"][1]["status"] == "insufficient_support"
    assert not r["generalization_verified"]


@pytest.mark.parametrize("field", ["parent_id", "material_id"])
def test_parent_holdout(field):
    import hashlib

    d = data()
    d.pop("folds")
    d["leave_out_by"] = field
    for row in d["rows"]:
        row.update(
            rotation_group=row["parent_id"],
            source_sha256=hashlib.sha256(row["sample_id"].encode()).hexdigest(),
        )
    r = grouped_regression(d)
    assert len(r["folds"]) == 12
    assert r["fold_comparison"]["folds"] == 12
    assert all(f["support"] == "insufficient_support" for f in r["folds"])
    d["rows"][2]["rotation_group"] = "0"
    with pytest.raises(ValueError, match="rotation_group"):
        grouped_regression(d)
