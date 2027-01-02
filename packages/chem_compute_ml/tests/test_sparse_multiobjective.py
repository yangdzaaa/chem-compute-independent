"""Sparse panels keep the split and the measured membership of each response."""

from copy import deepcopy
from pathlib import Path
from statistics import median

import numpy as np
import pytest
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.sparse_multiobjective import fit_sparse_multiobjective
from packages.chem_compute_ml.tests.test_regression_chain import call as call
from packages.chem_compute_ml.tests.test_regression_chain import matrix, training


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import skill_example

    return skill_example(
        "chem-ml-real-compute-runbook",
        "ml_train_evaluate_predictions",
        case="sparse-layers",
        reference="sparse-multiobjective.md",
    )["request"]


def test_preserve_sparse_observations_and_predict(call, panel):
    response = call(panel)
    assert response["status"] == "ok" and response["training_executed"]
    receipt = response["receipt"]
    assert digest({k: v for k, v in receipt.items() if k != "receipt_sha256"}) == receipt["receipt_sha256"]
    assert receipt["observation_count"] == 14
    layers = receipt["layers"]
    for layer in panel["layers"]:
        assert layers[layer["key"]]["observations"] == layer["observations"]
    assert layers["low"]["observations"][0]["label"] == 0
    assert layers["saddle"]["status"] == "not_evaluable"
    assert layers["saddle"]["reasons"] == ["insufficient_training_groups"]
    assert not {"artifact", "oof", "test"} & layers["saddle"].keys()
    assert receipt["expansion"]["decision"] == "hold"
    assert receipt["observed_pareto_ranks"] == {"s4": 0, "s1": 1}
    assert len(receipt["needs_labels"]) == 6
    assert {"sample_id": "s0", "missing_layers": ["saddle"]} in receipt["needs_labels"]
    high = layers["high"]
    assert high["oof"]["paired"]["baseline_mae"] == pytest.approx((.1 + .05 + .17 + .09) / 4)
    for layer in (high, layers["low"]):
        for row in layer["oof_predictions"]:
            assert row["fold"] == receipt["folds"][row["sample_id"]]
    for key in ("subjects", "layers"):
        panel[key].reverse()
    for layer in panel["layers"]:
        layer["observations"].reverse()
    assert call(panel)["receipt"] == receipt
    replay = dict(
        operation="predict_grouped_v1", artifact=high["artifact"],
        expected_sha256=high["artifact_sha256"], features=receipt["features"],
        candidates=[dict(sample_id="new", values=[0.82])],
    )
    assert np.isfinite(call(replay)["receipt"]["predictions"][0]["prediction"])
    replay["artifact"]["training_median"] += 1
    assert call(replay)["status"] == "BLOCK"


@pytest.mark.parametrize("field", ["objectives", "key", "paired_baseline"])
def test_sparse_layer_references_must_be_exact(call, panel, field):
    if field == "objectives":
        # Trimming would overwrite both directions and reverse the measured front.
        panel["objectives"].update({"high ": "maximize", "saddle ": "maximize"})
    else:
        high = panel["layers"][1]
        high[field] += " "
    result = call(panel)
    assert result["status"] == "BLOCK"
    assert field in result["message"]
    assert not result.get("receipt")


def test_unobserved_bridge_and_test_labels_never_fit(panel):
    # s2 has no expensive label. It still joins s0 and s1 in the high layer.
    panel["subjects"][0]["parent_id"] = panel["subjects"][2]["parent_id"]
    panel["subjects"][1]["rotation_group"] = panel["subjects"][2]["rotation_group"]
    panel["subjects"][7]["split"] = "test"
    first = fit_sparse_multiobjective(panel)
    assert first["groups"]["s0"] == first["groups"]["s1"] == first["groups"]["s2"]
    assert first["layers"]["high"]["training_groups"] == 3
    for r in first["layers"]["high"]["oof_predictions"]:
        if r["sample_id"] in {"s0", "s1"}:
            assert r["baseline_prediction"] == pytest.approx(median([-.93, -.51]))
    panel["layers"][0]["observations"][7]["label"] += 80
    second = fit_sparse_multiobjective(panel)
    low = first["layers"]["low"]
    assert low["artifact_sha256"] == second["layers"]["low"]["artifact_sha256"]
    assert low["oof"] == second["layers"]["low"]["oof"]
    assert low["test"] != second["layers"]["low"]["test"]
    assert "s7" not in first["observed_pareto_ranks"]
    assert all(v["sample_id"] != "s7" for v in first["needs_labels"])
    panel["subjects"][0]["split"] = "test"
    with pytest.raises(ValueError, match="material_parent_or_rotation_leakage"):
        fit_sparse_multiobjective(panel)


def test_no_label_and_single_family_do_not_train_or_rank(panel, call):
    for s in panel["subjects"]:
        s["parent_id"] = "shared"
    panel["layers"][2]["observations"].clear()
    result = call(panel)
    assert not result["training_executed"] and not result["evaluation_executed"]
    report = result["receipt"]
    assert report["observation_count"] == 12 and not report["fitted_layers"]
    assert report["observed_pareto_ranks"] == {}
    assert len(report["needs_labels"]) == 8
    assert report["layers"]["saddle"]["reasons"] == ["no_training_labels"]
    assert report["layers"]["high"]["observed_pairs"]["train"]["count"] == 4
    assert "oof" not in report["layers"]["low"]


def test_descriptor_matrix_replay_and_legacy_alignment(panel, call):
    old = training()
    old["feature_matrix"] = matrix(0, 8)
    old["labels"] = old["labels"][:8]
    old.pop("coverage")
    old.pop("leave_out_by")
    old["folds"] = 3
    for row in old["labels"]:
        row.pop("split")
    other = deepcopy(old)
    other["target"]["name"] = "charge"
    request = dict(operation="multiobjective_matrix_v1", targets=[old, other])
    assert call(request)["status"] == "ok"
    other["labels"] = other["labels"][:4]
    assert "matrix_label_id_mismatch" in call(request)["message"]
    panel.pop("features")
    panel["feature_matrix"] = old["feature_matrix"]
    for subject, source in zip(panel["subjects"], old["feature_matrix"]["provenance"], strict=True):
        subject.pop("values")
        subject.update(task_id=source["task_id"], source_sha256=source["source_sha256"])
    report = call(panel)["receipt"]
    high = report["layers"]["high"]
    result = call(dict(
        operation="predict_grouped_v1", artifact=high["artifact"],
        expected_sha256=high["artifact_sha256"], feature_matrix=matrix(12, 3, offset=12),
    ))
    assert len(result["receipt"]["predictions"]) == 3
    panel["subjects"][2]["task_id"] = "other"
    assert "sparse_matrix_source_mismatch" in call(panel)["message"]


@pytest.mark.parametrize(("target", "change", "reason"), [
    ("subject", {"sample_id": "s1"}, "duplicate_subject_sample_id"),
    ("subject", {"rotation_group": "unknown"}, "incomplete_subject_identity"),
    ("subject", {"task_id": "desc-1"}, "duplicate_subject_task_id"),
    ("subject", {"values": None}, "sparse_feature_width_or_missing"),
    ("observation", {"sample_id": "s1"}, "sparse_duplicate_or_unknown_sample"),
    ("observation", {"sample_id": "absent"}, "sparse_duplicate_or_unknown_sample"),
    ("evidence", {"unit": "Ha"}, "sparse_inconsistent_label_method_or_unit"),
    ("evidence", {"method": "different"}, "sparse_inconsistent_label_method_or_unit"),
    ("evidence", {"observation_id": "row-1"}, "sparse_reused_observation"),
    ("layer", {"reference": "other"}, "incompatible_paired_baseline"),
    ("layer", {"settings_hash": "unknown"}, "sparse_missing_layer_context"),
    ("layer", {"fidelity": "n/a"}, "sparse_missing_layer_context"),
    ("evidence", {"observation_id": "?"}, "sparse_missing_observation_identity"),
    ("layer", {"fidelity": "screen"}, "duplicate_layer_or_target_fidelity"),
    ("layer", {"paired_baseline": "absent"}, "incompatible_paired_baseline"),
    ("feature", {"name": "binding"}, "sparse_identity_or_target_in_features"),
    ("feature", {"name": "parent_id"}, "sparse_identity_or_target_in_features"),
])
def test_invalid_panel_cannot_silently_change_the_cohort(panel, target, change, reason):
    high = panel["layers"][1]
    row = high["observations"][0]
    {"subject": panel["subjects"][0], "observation": row, "evidence": row["label_evidence"],
     "layer": high, "feature": panel["features"][0]}[target].update(change)
    with pytest.raises(ValueError, match=reason):
        fit_sparse_multiobjective(panel)


def test_median_ridge_and_group_error_recompute_on_unequal_families(panel):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    panel["subjects"][0]["parent_id"] = panel["subjects"][1]["parent_id"]
    panel["subjects"][7]["split"] = "test"
    low = panel["layers"][0]
    low["max_group_mae"] = 0
    report = fit_sparse_multiobjective(panel)
    layer = report["layers"]["low"]
    data = np.array([s["values"] for s in panel["subjects"][:-1]])
    y = np.array([r["label"] for r in low["observations"][:-1]])
    errors = {}
    for j, row in enumerate(layer["oof_predictions"]):
        same = np.array([r["group"] == row["group"] for r in layer["oof_predictions"]])
        scaler = StandardScaler().fit(data[~same])
        model = Ridge(alpha=1).fit(scaler.transform(data[~same]), y[~same])
        assert row["baseline_prediction"] == pytest.approx(np.median(y[~same]))
        assert row["ridge_prediction"] == pytest.approx(model.predict(scaler.transform(data[[j]]))[0])
        errors.setdefault(row["group"], []).append(abs(row["prediction"] - row["label"]))
    assert layer["oof"]["macro_mae"] == pytest.approx(np.mean([np.mean(e) for e in errors.values()]))
    assert "group_error_above_tolerance" in layer["reasons"]
    assert "insufficient_independent_test_groups" in layer["reasons"]


def test_element_transfer_uses_only_fold_labels(panel, call):
    # Cu has a second training facet, but only in the low layer.
    for subject, element in zip(panel["subjects"], ["Cu", "Ag", "Cu", "Fe", "Ni", "Zn", "Cu", "Pt"], strict=True):
        subject["element"] = element
    for subject in panel["subjects"][6:]:
        subject["split"] = "test"
    layers = call(panel)["receipt"]["layers"]
    low, high = layers["low"], layers["high"]
    assert low["oof"]["element_transfer"]["seen"] == dict(rows=2, elements=["Cu"])
    assert high["oof"]["element_transfer"]["seen"]["rows"] == 0
    assert low["test"]["element_transfer"]["seen"] == dict(rows=1, elements=["Cu"])
    assert low["test"]["element_transfer"]["unseen"] == dict(rows=1, elements=["Pt"])
    assert high["test_predictions"][0]["training_element_status"] == "seen"
    # Missing declarations cannot establish novelty.
    panel["subjects"][0].pop("element")
    low = call(panel)["receipt"]["layers"]["low"]
    assert low["test"]["element_transfer"]["unknown"] == dict(rows=1, elements=["Pt"])


def test_calibration_uses_only_reserved_groups_and_replays(panel, call):
    for i, subject in enumerate(panel["subjects"]):
        subject.update(element="Cu", species="O")
        if i >= 4:
            subject["split"] = "calibration" if i < 7 else "test"
    panel["subjects"][5]["material_id"] = panel["subjects"][4]["material_id"]
    low = panel["layers"][0]
    low["coverage"] = 0.60
    panel["objectives"] = {"low": "minimize", "saddle": "minimize"}
    result = call(panel)["receipt"]
    assert result["calibration_subjects"] == ["s4", "s5", "s6"]
    assert result["test_subjects"] == ["s7"]
    assert result["observed_pareto_ranks"] == {"s1": 0}
    layer = result["layers"]["low"]
    intervals = layer["calibration"]
    assert intervals["status"] == "empirical"
    assert intervals["calibration_groups"] == 2
    replay = call(dict(
        operation="predict_grouped_v1", artifact=layer["artifact"],
        expected_sha256=layer["artifact_sha256"], features=panel["features"],
        candidates=[dict(sample_id=f"probe{i}", values=s["values"])
                    for i, s in enumerate(panel["subjects"][4:], 4)],
    ))["receipt"]["predictions"]
    residuals = [abs(low["observations"][i]["label"] - r["prediction"])
                 for i, r in enumerate(replay[:3], 4)]
    assert intervals["radius"] == pytest.approx(max(residuals))
    assert layer["test_predictions"][0]["prediction"] == pytest.approx(replay[3]["prediction"])
    low["observations"][-1]["label"] += 100
    changed = call(panel)["receipt"]["layers"]["low"]
    assert changed["calibration"]["radius"] == intervals["radius"]
    assert changed["calibration"]["group_coverage"] == 0
    assert "test_coverage_below_requested" in changed["reasons"]
    low["coverage"] = .95
    insufficient = call(panel)["receipt"]["layers"]["low"]
    assert insufficient["calibration"]["status"] == "insufficient_calibration_groups"
    assert "radius" not in insufficient["calibration"]
    assert "lower" not in insufficient["test_predictions"][0]


def nonlinear_panel(panel):
    """Two cheap-to-check plateaus and a central well, with independent tests."""
    data = []
    panel.update(objectives={"low": "minimize", "high": "minimize"}, layers=panel["layers"][:2])
    for layer in panel["layers"]:
        layer["max_group_mae"] = 1.0
        layer["observations"] = []
    for i, value in enumerate([-3., -2.9, -2.8, -2.7, -.1, 0., .1, .2, 2.7, 2.8, 2.9, 3., .05, 2.95]):
        sid = f"x{i:02}"
        data.append(dict(
            sample_id=sid, task_id=sid, parent_id=sid, rotation_group=sid,
            material_id=sid, source_sha256=digest(sid), values=[value],
            split="train" if i < 12 else "test",
        ))
        for j, layer in enumerate(panel["layers"]):
            label = float(abs(value) > 1) + j
            layer["observations"].append(dict(
                sample_id=sid, label=label,
                label_evidence=dict(
                    artifact_sha256=digest([sid, j]), observation_id=sid,
                    method=layer["key"], kind="dft", unit="eV",
                ),
            ))
    return dict(panel, subjects=data)


def test_expansion_needs_blind_pairs_tolerance_and_complete_subjects(panel):
    x = nonlinear_panel(panel)
    receipt = fit_sparse_multiobjective(x)
    assert receipt["expansion"]["decision"] == "review"
    assert not receipt["expansion"]["generalization_verified"]
    assert receipt["layers"]["high"]["test"]["paired"]["macro_baseline_mae"] == 1
    low, high = x["layers"]
    low["observations"].pop()
    partial = fit_sparse_multiobjective(x)
    assert "incomplete_test_pairs" in partial["expansion"]["reasons"]["high"]
    high.pop("paired_baseline")
    low["observations"] = low["observations"][::2]
    high["observations"] = high["observations"][1::2]
    result = fit_sparse_multiobjective(x)
    assert len(result["fitted_layers"]) == 2
    assert len(result["needs_labels"]) == 12 and not result["observed_pareto_ranks"]
    assert "no_complete_measured_subject" in result["expansion"]["panel_reasons"]


def test_sparse_blind_front_checks_shared_rows_without_reordering_measurements(panel):
    x = nonlinear_panel(panel)
    initial = fit_sparse_multiobjective(x)
    front = initial["joint_test"]["blind_front"]
    assert front["predicted_front"] == front["measured_front"] == ["x12"]
    assert front["baseline_precision"] == 0.5
    for layer in x["layers"]:
        a, b = layer["observations"][-2:]
        a["label"], b["label"] = b["label"], a["label"]
    # An incomplete test subject must not leak into the shared front.
    x["subjects"].append(dict(
        x["subjects"][-1], sample_id="extra", task_id="extra", source_sha256=digest("extra"),
    ))
    rows = x["layers"][0]["observations"]
    rows.append(dict(rows[-1], sample_id="extra", label=-20.0,
                     label_evidence=dict(rows[-1]["label_evidence"], observation_id="extra")))
    result = fit_sparse_multiobjective(x)
    assert result["observed_pareto_ranks"] == initial["observed_pareto_ranks"]
    front = result["joint_test"]["blind_front"]
    assert front["rows"] == 2 and front["predicted_front"] == ["x12"]
    assert front["measured_front"] == ["x13"] and front["recall"] == 0
    assert "no_measured_front_hit_on_joint_test" in result["expansion"]["panel_reasons"]


def test_disjoint_test_subjects_do_not_validate_joint_decisions(panel):
    x = nonlinear_panel(panel)
    high = x["layers"][1]
    high.pop("paired_baseline")
    for i in (12, 13):
        sid = f"extra{i}"
        x["subjects"].append(dict(
            x["subjects"][i], sample_id=sid, task_id=sid, source_sha256=digest(sid),
            parent_id=sid, rotation_group=sid, material_id=sid,
        ))
        high["observations"][i]["sample_id"] = sid
    result = fit_sparse_multiobjective(x)
    assert all(len(layer["test"]["groups"]) == 2 for layer in result["layers"].values())
    assert result["expansion"]["reasons"] == {}
    assert result["expansion"]["decision"] == "hold"
    assert result["expansion"]["panel_reasons"] == ["insufficient_joint_test_groups"]
    assert result["joint_test"] == {"complete_subjects": [], "independent_groups": 0}


def test_three_fidelities_and_same_value_labels(panel):
    low, high, third = panel["layers"]
    third.update(
        fidelity="converged", reference=high["reference"],
        target=high["target"], paired_baseline="high",
    )
    for row in low["observations"]:
        row["label"] = 0.0
    receipt = fit_sparse_multiobjective(panel)
    assert receipt["observation_count"] == 14
    assert receipt["layers"]["low"]["oof"]["macro_mae"] == 0.0
    assert "no_grouped_gain_over_simple_baselines" in receipt["layers"]["low"]["reasons"]
    assert receipt["layers"]["saddle"]["observed_pairs"]["train"]["count"] == 2
    assert "test" not in receipt["layers"]["saddle"]


def test_requested_intervals_require_both_partitions_and_context(panel):
    panel["layers"][0]["coverage"] = 0.8
    for reason in ("missing_calibration_labels", "missing_test_labels", "missing_interval_context"):
        result = fit_sparse_multiobjective(panel)
        report = result["layers"]["low"]
        assert report["calibration"] == {"status": reason} and reason in report["reasons"]
        if reason == "missing_calibration_labels":
            panel["subjects"][6]["split"] = "calibration"
        else:
            panel["subjects"][7]["split"] = "test"


def test_reject_unsafe_float_range_before_fitting(panel):
    panel["subjects"][3]["values"] = [1e42]
    with pytest.raises(ValueError, match="sparse_descriptor_exceeds_forest_range"):
        fit_sparse_multiobjective(panel)
    panel["subjects"][3]["values"] = [1.0]
    panel["layers"][-1]["observations"][-1]["label"] = 1e250
    with pytest.raises(ValueError, match="sparse_label_exceeds_metric_range"):
        fit_sparse_multiobjective(panel)


def test_screen_cannot_recycle_held_measurements_or_unlabelled_relatives(panel, call):
    panel.pop("features")
    panel["feature_matrix"] = matrix(0, 8)
    for s, src in zip(panel["subjects"], panel["feature_matrix"]["provenance"], strict=True):
        s.pop("values")
        s.update(task_id=src["task_id"], source_sha256=src["source_sha256"])
    panel["subjects"][4]["split"] = "test"
    panel["subjects"][2]["parent_id"] = panel["subjects"][0]["parent_id"]
    high = call(panel)["receipt"]["layers"]["high"]
    assert "s2" in high["artifact"]["seen"]["sample_id"]
    assert "s3" not in high["artifact"]["seen"]["sample_id"]
    held = next(r["label_evidence"] for r in high["observations"] if r["sample_id"] == "s4")
    m = matrix(10, 3, offset=10)
    rows = []
    for i, src in enumerate(m["provenance"]):
        sid = src["id"]
        rows.append(dict(
            sample_id=sid, task_id=src["task_id"], source_sha256=src["source_sha256"],
            parent_id=sid, rotation_group=sid, material_id=sid, comparison_group="A",
            composition="CuO", element="Cu", species="O", settings_hash=high["settings_hash"],
            reference=high["reference"], valid=True, converged=True, dft_ev=0.5 * i,
            label_evidence=dict(held, artifact_sha256=digest(sid)),
        ))
    request = dict(
        operation="predict_grouped_v1", artifact=high["artifact"],
        expected_sha256=high["artifact_sha256"], feature_matrix=m,
        screen=dict(rows=rows, k=1, degeneracy_ev=0.01, validity_rule="intact"),
    )
    assert call(request)["receipt"]["screens"][0]["validated_groups"] == 3
    rows[0]["label_evidence"] = held
    assert "screen_label_observation_reused" in call(request).get("message", "")


def test_paired_comparison_gives_each_family_equal_weight(panel):
    x = nonlinear_panel(panel)
    extra = dict(x["subjects"][-1], sample_id="z", task_id="z", source_sha256=digest("z"))
    x["subjects"].append(extra)
    for layer in x["layers"]:
        r = deepcopy(layer["observations"][-1])
        r.update(sample_id="z")
        r["label_evidence"]["observation_id"] = "z"
        layer["observations"].append(r)
    x["layers"][0]["observations"][-1]["label"] += 5
    result = fit_sparse_multiobjective(x)
    pair = result["layers"]["high"]["test"]["paired"]
    assert pair["count"] == 3 and pair["group_count"] == 2
    assert pair["macro_baseline_mae"] == (1 + (1 + 4) / 2) / 2
    assert pair["baseline_mae"] == 2


def test_interval_support_requires_matching_training_and_calibration_context(panel):
    for i, subject in enumerate(panel["subjects"]):
        subject.update(element="Cu", species="O" if i < 7 else "OH")
        if i >= 4:
            subject["split"] = "calibration" if i < 7 else "test"
    panel["layers"][0]["coverage"] = .5
    low = fit_sparse_multiobjective(panel)["layers"]["low"]
    assert low["calibration"]["unsupported_test_subjects"] == ["s7"]
    assert "unsupported_test_context" in low["reasons"]


def test_forest_and_ridge_agreement_does_not_certify_accuracy(panel):
    panel["subjects"][-1]["split"] = "test"
    low = panel["layers"][0]
    low["max_group_mae"] = 0.02
    for row in low["observations"]:
        row["label"] = 1.0 if row["sample_id"] == "s7" else 0.0
    result = fit_sparse_multiobjective(panel)
    layer = result["layers"]["low"]
    assert layer["test"]["agreement"]["both_above_tolerance"] == ["s7"]
    assert layer["test"]["groups"]["s7"]["forest_ridge_gap"] == 0
    assert "group_error_above_tolerance" in layer["reasons"]
    assert result["expansion"]["decision"] == "hold"


def test_internal_shared_map_cannot_separate_known_relatives_or_join_splits(panel):
    from chem_compute_ml.grouped_regression import grouped_regression

    layer = panel["layers"][0]
    rows = [
        dict(s, label=r["label"], reference=layer["reference"], settings_hash=layer["settings_hash"],
             label_evidence=r["label_evidence"], element="Cu", species="O")
        for s, r in zip(panel["subjects"], layer["observations"], strict=True)
    ]
    rows[6]["split"], rows[7]["split"] = "calibration", "test"
    groups = {r["sample_id"]: i for i, r in enumerate(rows)}
    batch = dict(
        operation="grouped_regression_v1", rows=rows, target=layer["target"], features=panel["features"],
        seed=7, coverage=.5, trees=4,
    )
    rows[1]["parent_id"] = rows[0]["parent_id"]
    with pytest.raises(ValueError, match="inconsistent_shared_component"):
        grouped_regression(batch, shared_groups=groups)
    groups.update(s1=0, s6=0)
    with pytest.raises(ValueError, match="material_parent_or_rotation_leakage"):
        grouped_regression(batch, shared_groups=groups)


def test_sparse_completion_reopens_only_selected_missing_labels(panel, call, tmp_path):
    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    panel["completion"] = dict(
        budget=dict(cost_unit="credits", total=14, spent=1, reserved=1),
        layer_costs=dict(high=4, saddle=6), max_parents=2,
    )
    context = dict(facet="100", site="top", conditions="clean-A", stoichiometric_basis="one-per-cell")
    for subject in panel["subjects"]:
        if subject["sample_id"] == "s0":
            subject["reaction_context"] = context
    for layer in panel["layers"]:
        for obs in layer["observations"]:
            if obs["sample_id"] == "s0":
                obs["reaction_context"] = context
    old = call(panel)
    first = old["receipt"]
    plan = first["completion"]
    assert [r["sample_id"] for r in plan["selected"]] == ["s0", "s6"]
    assert plan["planned_cost"] == 12 and not plan["remaining_after_plan"]
    assert first["expansion"]["decision"] == "hold"
    panel["previous_panel"] = _save(tmp_path / "panel.json", old)
    for layer in panel["layers"]:
        layer["observations"] = []
    rows = panel["layers"][2]["observations"]
    for row, label in zip(plan["selected"], [.53, .31], strict=True):
        rows.append(dict(
            sample_id=row["sample_id"], label=label, completion_key=row["completion_keys"]["saddle"],
            label_evidence=dict(kind="dft", method="fixture-path", unit="eV",
                                artifact_sha256=digest([row, label]), observation_id=row["sample_id"]),
        ))
    assert plan["selected"][0]["reaction_context"] == context
    assert "reaction_context" not in plan["selected"][1]
    for wrong in (None, dict(context, facet="111"), dict(context, conditions="clean-B")):
        rows[0]["reaction_context"] = wrong
        assert "sparse_subject_reaction_context_mismatch:s0:saddle" in call(panel)["message"]
    rows[0]["reaction_context"] = context
    new = call(panel)["receipt"]
    assert new["observation_count"] == 16 and new["layers"]["saddle"]["status"] == "evaluated"
    assert new["completion"]["status"] == "budget_exhausted" and not new["completion"]["selected"]
    assert new["layers"]["low"]["observations"] == first["layers"]["low"]["observations"]
    assert set(new["observed_pareto_ranks"]) == {"s0", "s1", "s4", "s6"}
    rows[0]["label_evidence"]["kind"] = "mlp"
    assert "inconsistent_label_method" in call(panel)["message"]
    rows[0]["completion_key"] = rows[1]["completion_key"]
    assert "mismatched_label" in call(panel)["message"]
    panel["subjects"][0]["values"] = [.51]
    assert "previous_panel_mismatch" in call(panel)["message"]


def test_sparse_static_preview_skips_claimed_work_and_matches_pinned_slab(panel, call, tmp_path):
    pytest.importorskip("pymatgen")
    from ase import Atoms
    from ase.build import fcc100
    from chem_compute_vasp.modeling.adapters import snapshot_from_ase
    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    slab = snapshot_from_ase(
        fcc100("Ag", size=(2, 2, 3), vacuum=9, periodic=True), structure_id="surface",
        constraints=((0, 1, 2, 3),),
    )
    guest = snapshot_from_ase(
        Atoms("OH", positions=[[0, 0, 0], [0, 0, .97]], cell=[10] * 3), structure_id="Eads-OH",
    )
    panel["completion"] = dict(
        budget=dict(cost_unit="single_points", total=2, spent=0, reserved=0),
        layer_costs=dict(high=1, saddle=1), max_parents=2,
    )
    context = dict(facet="100", site="atop", conditions="fixture", stoichiometric_basis="one adsorbate per cell")
    panel["subjects"][0].update(source_sha256=slab.content_sha256, element="Ag", reaction_context=context)
    panel["layers"][2]["target"]["name"] = "Eads-OH"
    for layer in panel["layers"]:
        for obs in layer["observations"]:
            if obs["sample_id"] == "s0":
                obs["reaction_context"] = context
    old = call(panel)
    panel["previous_panel"] = _save(tmp_path / "panel.json", old)
    panel["completion_preview"] = dict(
        slabs=[slab.model_dump(mode="json")], adsorbates=[guest.model_dump(mode="json")],
        existing={}, distance_angstrom=1.8, kpoints=[3, 3, 1],
    )
    response = call(panel)
    assert not response["training_executed"] and not response["side_effects_executed"]
    first, second = response["receipt"]["items"]
    assert [first["status"], second["status"]] == ["preview", "missing_substrate"]
    assert first["anchor_species"] == "O" and first["fixed_indices_zero_based"] == [0, 1, 2, 3]
    coverage = first["ase_emt_coverage"]
    assert not coverage["screening_executed"] and not coverage["missing_parameters"]
    assert coverage["nonstandard_elements"] == ["H", "O"]
    args = first["preview_call"]["arguments"]
    assert not args["write"] and args["task_family"] == "static" and not Path(args["workdir"]).exists()
    # The same missing target can have several *alternative* seeds. Keep the
    # common budget key but never collide in a downstream screening manifest.
    tilted = snapshot_from_ase(
        Atoms("OH", positions=[[0, 0, 0], [.6, 0, .76]], cell=[10] * 3), structure_id="Eads-OH",
    )
    panel["completion_preview"]["adsorbates"] = [tilted.model_dump(mode="json")]
    other = call(panel)["receipt"]["items"][0]
    assert first["completion_key"] == other["completion_key"]
    assert first["candidate"]["candidate_id"] != other["candidate"]["candidate_id"]
    assert first["anchor_site"] == other["anchor_site"]
    assert first["anchor_site"]["kind"] == "ontop"
    assert [first["anchor_site"]["site_id"]] == first["candidate"]["metadata"]["site_ids"]
    from _mcp_router_helpers import load_chem_mcp_server

    opts = panel["completion_preview"]
    opts["adsorbates"].append(guest.model_dump(mode="json"))
    opts["emt_screen"] = []
    pending, missing = call(panel)["receipt"]["items"]
    assert missing["status"] == "missing_substrate" and "preview_call" not in pending
    command = pending["screening_call"]
    assert command["arguments"]["top_k"] == 1
    scores = load_chem_mcp_server().chem_compute_call_tool(dict(**command, execution_mode="assist"))["result"]
    opts["adsorbates"].reverse()
    opts["emt_screen"] = [_save(tmp_path / "poses.json", scores)]
    picked = call(panel)["receipt"]["items"][0]
    assert picked["receipt_checked"] and "screening_call" not in picked
    assert picked["completion_key"] == first["completion_key"]
    assert picked["selected_candidate_id"] == scores["ranking"][0]["candidate_id"]
    assert sorted(p["status"] for p in picked["poses"]) == ["alternative", "selected"]
    expected = next(v for v in (first, other) if v["candidate"]["candidate_id"] == picked["selected_candidate_id"])
    assert picked["preview_call"] == expected["preview_call"]
    # A copied summary, even carrying a valid slot and candidate ID, is
    # not a source request. It must not consume the slot or lose the seeds.
    opts["adsorption_return"] = _save(tmp_path / "declared.json", dict(
        sample_id="s0", candidate_id=picked["selected_candidate_id"], completion_key=first["completion_key"],
        delta_e_ev=scores["ranking"][0]["score"],
    ))
    review = call(panel)["receipt"]
    assert review["completion_return"]["status"] == "review_only"
    assert review["completion_return"]["request"] is None
    assert review["static_preview_count"] == 0 and review["items"][0]["poses"] == picked["poses"]
    del opts["adsorption_return"]
    # Keep the pinned plan; the cumulative balance only narrows it. A
    # previously scored slot can close without discarding the geometry.
    opts["current_budget"] = dict(panel["completion"]["budget"], reserved=1)
    opts["existing"] = {first["completion_key"]: "in_flight"}
    reconciled = call(panel)["receipt"]
    assert reconciled["current_ceiling"] == reconciled["pending_bundle_cost"] == 1
    held = reconciled["items"][0]
    assert held["status"] == "in_flight" and held["screening"] == picked["screening"]
    assert "preview_call" not in held and "screening_call" not in held
    opts["existing"] = {}
    opts["current_budget"]["total"] = 1
    deferred = call(panel)["receipt"]
    assert deferred["static_preview_count"] == deferred["current_ceiling"] == 0
    assert deferred["items"][0]["status"] == "budget_deferred"
    assert deferred["items"][0]["poses"] == picked["poses"]
    del opts["current_budget"]
    opts["emt_screen"] = [_save(tmp_path / "misranked.json", dict(scores, ranking=scores["ranking"][::-1]))]
    assert "receipt_mismatch" in call(panel)["message"]
    opts["emt_screen"] = []
    panel["completion_preview"]["existing"] = {first["completion_key"]: "in_flight", second["completion_key"]: "receipt"}
    skipped = call(panel)["receipt"]["items"]
    assert [r["status"] for r in skipped] == ["in_flight", "receipt"]
    assert not any("preview_call" in r for r in skipped)
    panel["completion"]["budget"]["total"] += 1
    assert call(panel)["status"] == "BLOCK"


def test_reopen_sparse_inventory_when_router_cannot_report_a_model(panel, call, tmp_path):
    from _mcp_router_helpers import load_chem_mcp_server
    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    panel.update(
        layers=[panel["layers"][2]], objectives={"saddle": "minimize"},
        completion=dict(budget=dict(total=1, spent=0, reserved=0, cost_unit="single_points"),
                        max_parents=1, layer_costs=dict(saddle=1)),
    )
    saved = load_chem_mcp_server().chem_compute_call_tool(dict(
        server="ml-train", tool="ml_train_evaluate_predictions", execution_mode="assist",
        arguments=dict(project_root=str(tmp_path), request=panel),
    ))
    assert saved["call_status"] == "ok" and saved["result_status"] == "blocked"
    review = dict(operation=panel["operation"], review_only=True, previous_panel=_save(tmp_path / "saved.json", saved))
    response = call(review)
    assert not response["training_executed"] and not response["evaluation_executed"]
    report = response["receipt"]
    assert report["label_inventory"]["saddle"]["status"] == "not_evaluable"
    assert report["expansion"]["decision"] == "hold"
    assert report["retained_plan"]["planned_cost"] == 1
    assert call(dict(review, previous_panel=_save(tmp_path / "failed.json", dict(saved, call_status="error"))))["status"] == "BLOCK"


def test_sparse_reexport_of_same_pinned_measurement_is_not_an_independent_row(panel):
    rows = panel["layers"][0]["observations"]
    rows[0]["observation_sha256"] = rows[-1]["observation_sha256"] = "e" * 64
    rows[-1]["label_evidence"]["artifact_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="sparse_reused_observation_pin"):
        fit_sparse_multiobjective(panel)


def test_sparse_selected_extxyz_against_held_out_geometry(tmp_path, call):
    from hashlib import sha256

    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    paths, subjects = {}, []
    for sid, z in (("known", 3), ("alias", 4), ("reserved", 4), ("other", 14)):
        path = tmp_path / (sid + ".extxyz")
        coords = f"B 0 0 1\nH 1 0 {z}\n" if sid != "alias" else "H 6 0 4\nB 0 0 1\n"
        path.write_text('2\nLattice="5 0 0 0 5 0 0 0 10" pbc="T T F" Properties=species:S:1:pos:R:3\n' + coords)
        paths[sid] = str(path)
        subjects.append(dict(sample_id=sid, parent_id=sid, material_id=sid, rotation_group=sid, task_id=sid,
                             source_sha256=sha256(path.read_bytes()).hexdigest(), values=[z],
                             split="test" if sid == "reserved" else "train"))
    layer = dict(
        key="E", target=dict(name="total", unit="eV", source="fixture"), fidelity="fixture",
        reference="fixture", settings_hash="fixture",
        observations=[dict(sample_id="known", label=-1., label_evidence=dict(
            method="fixture", kind="dft", unit="eV", artifact_sha256="a" * 64, observation_id="known",
        ))],
    )
    panel = dict(
        operation="sparse_multiobjective_v1", seed=1, trees=4, subjects=subjects,
        layers=[layer], objectives={"E": "minimize"}, features=[dict(name="z", unit="A", source="structure")],
        completion=dict(budget=dict(cost_unit="tasks", total=2, spent=0, reserved=0),
                        max_parents=2, layer_costs={"E": 1}),
    )
    previous = call(panel)
    panel.update(previous_panel=_save(tmp_path / "old.json", previous), completion_extxyz=paths)
    result = call(panel)
    assert not result["training_executed"]
    review = result["receipt"]
    assert review["conflicts"] == [dict(sample_id="alias", matches=["reserved"], reason="reserved_geometry")]
    # A shift along the surface normal is not periodic.
    assert [r["sample_id"] for r in review["eligible_for_review"]] == ["other"]
    paths["reserved"] = paths["known"]
    assert call(panel)["message"] == "completion_extxyz_source_mismatch:reserved"
