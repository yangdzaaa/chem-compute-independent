from pathlib import Path

import pytest


def call(monkeypatch, args):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    response = load_chem_mcp_server().chem_compute_call_tool(
        dict(
            server="mlip",
            tool="mlip_compare_model_agreement",
            arguments=dict(result_rows=[], **args),
            execution_mode="assist",
        )
    )
    assert response.get("result"), response
    return response["result"]


def plan():
    rows = []
    for i, split in enumerate(
        ["train", "calibration", "calibration", "calibration", "test", "test"]
    ):
        rows.append(
            dict(
                sample_id=str(i),
                parent_id=str(i),
                material_id=str(i),
                rotation_group=str(i),
                split=split,
                element="Ag" if i >= 4 else "Cu",
                species="NO",
                model_ref="m-v1",
                settings_hash="s",
                domain_ref="card",
                predicted_delta_ev=0,
                dft_delta_ev=[1, 1, 2, 3, 2, 4][i],
            )
        )
    return dict(coverage=0.75, rows=rows)


def test_quantile(monkeypatch):
    result = call(monkeypatch, dict(calibration=plan()))
    report = result["calibration"]["models"][0]
    assert report["radius"] == 3
    assert report["strata"] == [
        dict(
            element="Ag",
            species="NO",
            count=2,
            independent_groups=2,
            coverage=0.5,
            group_coverage=0.5,
            mean_width=6,
            unseen_element=True,
        )
    ]
    assert report["tested"] == 2
    ci = report["group_coverage_interval"]
    assert ci["covered"] == 1 and ci["groups"] == 2
    assert ci["lower"] == pytest.approx(0.01257911709)
    assert ci["upper"] == pytest.approx(0.98742088291)


def test_facet_holdout_and_source_leakage(monkeypatch):
    p = plan()
    p["holdout_by"] = ["element", "facet", "species"]
    for row in p["rows"]:
        row["element"] = "Ag"
        row["facet"] = "100" if row["split"] == "test" else "111"
    report = call(monkeypatch, dict(calibration=p))["calibration"]["models"][0]
    assert report["facet_strata"][0]["facet"] == "100"
    p["rows"][-1]["facet"] = "111"
    assert (
        "calibration_holdout_category_leakage" in call(monkeypatch, dict(calibration=p))["blockers"]
    )
    p["rows"][-1]["facet"] = "100"
    p["rows"][-1]["source_sha256"] = p["rows"][0]["source_sha256"] = "1" * 64
    assert call(monkeypatch, dict(calibration=p))["status"] == "blocked"


@pytest.mark.parametrize("field", ["material_id", "parent_id", "rotation_group"])
def test_overlap(monkeypatch, field):
    p = plan()
    p["rows"][-1][field] = "0"
    assert call(monkeypatch, dict(calibration=p))["status"] == "blocked"


def test_multi_metal_holdout_counts_parents_and_rejects_shared_rotation(monkeypatch):
    p = plan()
    p["holdout_by"] = ["element", "facet", "species"]
    for row in p["rows"]:
        row["facet"] = "111"
    p["rows"][-1]["element"] = "Pt"
    ag = p["rows"][-2]
    p["rows"].append(dict(ag, sample_id="ag-rotation", dft_delta_ev=5))
    report = call(monkeypatch, dict(calibration=p))["calibration"]
    strata = report["models"][0]["strata"]
    assert [(row["element"], row["count"], row["independent_groups"]) for row in strata] == [
        ("Ag", 2, 1), ("Pt", 1, 1),
    ]
    assert not report["independence_verified"]
    p["rows"][-1]["rotation_group"] = p["rows"][0]["rotation_group"]
    assert call(monkeypatch, dict(calibration=p))["status"] == "blocked"


def test_screen(monkeypatch):
    data = dict(
        validity_rule="intact",
        composition="Si",
        dft_settings_hash="s",
        model_version="m",
        k=1,
        degeneracy_ev=0.01,
        sampling="stratified_srswor",
        candidates=[
            dict(
                candidate_id=str(i),
                kept=i == 0,
                valid=v,
                stratum="a" if i < 5 else "b",
                inclusion_probability=0.5 if 0 < i < 5 else 1,
            )
            for i, v in enumerate([True, True, False, None, None, True])
        ],
    )
    result = call(monkeypatch, dict(screens=[data]))["screens"][0]
    assert result["false_elimination_rate"] == pytest.approx(0.75)
    assert result["standard_error"] == pytest.approx(2**0.5 / 16)
    for i, row in enumerate(data["candidates"]):
        row.update(valid=True, dft_ev=i * 0.009)
        row.pop("inclusion_probability")
    assert call(monkeypatch, dict(screens=[data]))["screens"][0]["top_k_recall"] == 0.5
    for row in data["candidates"][1:]:
        row["valid"] = None
    data["draw"] = dict(seed=10, rejected_per_stratum=2)
    pending = call(monkeypatch, dict(screens=[data]))["screens"][0]
    assert "kept_only_no_rejected_validation" in pending["limitations"]
    assert pending["false_elimination_rate"] is None
    assert len(pending["draw"]) == 3
    data["candidates"].reverse()
    assert pending["draw"] == call(monkeypatch, dict(screens=[data]))["screens"][0]["draw"]


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("domain_ref", None, "applicability_unverified"),
        ("settings_hash", "other", "mixed_or_missing_settings"),
        ("dft_delta_ev", None, "missing_reference"),
    ],
)
def test_limits(monkeypatch, field, value, reason):
    p = plan()
    p["rows"][-1][field] = value
    result = call(monkeypatch, dict(calibration=p))
    assert result["status"] == "partial"
    assert reason in result["calibration"]["models"][0]["limitations"]


def test_versions_and_rotations(monkeypatch):
    p = plan()
    p["rows"].extend([dict(r, model_ref="m-v2", predicted_delta_ev=1.0) for r in p["rows"]])
    p["rows"].append(dict(p["rows"][1], sample_id="rot", dft_delta_ev=8))
    a, b = call(monkeypatch, dict(calibration=p))["calibration"]["models"]
    assert (a["calibration_groups"], a["radius"], b["radius"]) == (3, 8, 2)
