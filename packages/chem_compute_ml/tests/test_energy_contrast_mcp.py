"""Paired branch energies are diagnostics, not an electrochemical activity ranking."""

import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from statistics import fmean

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke


def _panel() -> JsonDict:
    subjects: list[JsonDict] = []
    layers: list[JsonDict] = []
    for i in range(12):
        key = f"s{i:02}"
        subjects.append(dict(
            sample_id=key, material_id=f"m{i}", task_id=key, rotation_group=key, parent_id=f"p{i//2}",
            source_sha256=digest(key), values=[0.1 * i], split="train" if i < 6 else
            "calibration" if i < 8 else "test",
        ))
    for j, branch in enumerate(("A", "B")):
        records = []
        for i, subject in enumerate(subjects):
            if i == 10 and j:
                continue
            sid = subject["sample_id"]
            records.append(dict(
                sample_id=sid, label=(0.4, 0.3)[j] if i == 8 else 0.7 + i * .03 + j * (i * .02 - .15),
                reaction_context=dict(facet="111", site="top" if j and i == 7 else "bridge",
                                      conditions="fixture-condition-1", stoichiometric_basis="fixture-per-event"),
                label_evidence=dict(kind="dft", method="fixture", unit="eV", artifact_sha256=digest([sid, branch]),
                                    observation_id=branch + sid),
            ))
        layers.append(dict(
            key=branch, fidelity="fixture", settings_hash="fixture-setup", reference="common-initial-state",
            target=dict(name="path"+branch, unit="eV", source="synthetic"), energy_kind="activation_energy",
            observations=list(reversed(records)) if j else records,
        ))
    return dict(operation="sparse_multiobjective_v1", subjects=subjects, seed=4, trees=4,
                features=[dict(name="site_distance", source="synthetic", unit="Å")], layers=layers,
                energy_contrast=dict(left="A", right="B", degeneracy_ev=.1))


def test_shared_material_oof_and_test_energy_contrast(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    _, ml, _, _ = workflow
    data = _panel()
    response = ml(data)
    assert response["status"] == "ok", str(response)[:400]
    receipt = response["receipt"]
    assert receipt["observed_pareto_ranks"] == {} and receipt["expansion"]["decision"] == "hold"
    result = receipt["energy_contrast"]
    assert result["excluded"] == {"s07": ["site_mismatch"], "s10": ["missing:B"]}
    rows = result["rows"]
    assert rows["s06"]["unscored"] == "reserved_calibration"
    assert rows["s08"]["label"] == .1
    assert rows["s08"]["observed_direction"] == "unresolved"
    assert rows["s11"]["label"] == pytest.approx(-.07)
    assert rows["s00"]["observed_direction"] == "right_lower"
    assert rows["s00"]["fold"] == rows["s01"]["fold"]
    assert result["oof"]["count"] == 6 and result["test"]["count"] == 3
    for part in ("oof", "test"):
        a, b = [{r["sample_id"]: r for r in receipt["layers"][k][part + "_predictions"]} for k in ("A", "B")]
        for sid in a.keys() & b.keys():
            point = rows[sid]
            for field in ("prediction", "ridge_prediction", "baseline_prediction", "label"):
                assert point[field] == pytest.approx(a[sid][field] - b[sid][field])
            assert point["residual"] == pytest.approx(point["prediction"] - point["label"])
    errors = [abs(rows[s]["residual"]) for s in ("s08", "s09", "s11")]
    assert result["test"]["macro_mae"] == pytest.approx(fmean([fmean(errors[:2]), errors[2]]))
    data["layers"][0]["observations"][8]["label"] += 3
    changed = ml(data)["receipt"]["energy_contrast"]
    assert changed["oof"] == result["oof"] and changed["test"] != result["test"]
    assert changed["rows"]["s08"]["prediction"] == rows["s08"]["prediction"]


def test_review_pairs_only_distinct_facets_with_common_context(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    _, ml, _, _ = workflow
    panel = _panel()
    for i in (8, 9):
        panel["subjects"][i].update(material_id="Pt", element="Pt")
    for layer in panel["layers"]:
        records = {r["sample_id"]: r for r in layer["observations"]}
        records["s09"]["reaction_context"]["facet"] = "100"
        records["s09"]["label"] = 0.2 if layer["key"] == "A" else 0.6
    panel["energy_contrast"]["degeneracy_ev"] = .05
    comparison = ml(panel)["receipt"]["energy_contrast"]
    review, = comparison["facet_review"]
    assert review["observed"] == "switch" and review["material_id"] == "Pt"
    assert review["facet_sample_ids"] == {"111": ["s08"], "100": ["s09"]}
    assert comparison["rows"]["s09"]["reaction_context"]["facet"] == "100"
    for layer in panel["layers"]:
        next(r for r in layer["observations"] if r["sample_id"] == "s09")["reaction_context"]["site"] = "top"
    assert not ml(panel)["receipt"]["energy_contrast"]["facet_review"]


def test_budget_review_only_checks_complete_training_pairs(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    project, ml, _, _ = workflow
    panel = _panel()
    for i in (0, 1, 8, 9):
        panel["subjects"][i].update(material_id="Pt" if i >= 8 else "Ni")
        for j, layer in enumerate(panel["layers"]):
            row = next(r for r in layer["observations"] if r["sample_id"] == f"s{i:02}")
            row["reaction_context"]["facet"] = "111" if i % 2 else "100"
            row["label"] = float(j if i % 2 else 1 - j)
    panel["layers"][0]["observations"].pop(2)
    path = project / "contrast.json"
    path.write_text(json.dumps(ml(panel)))
    request = dict(
        operation=panel["operation"], review_only=True,
        previous_panel=dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        contrast_review_budget=dict(cost_unit="covered_states", total=7, spent=1, reserved=2),
    )
    result = ml(request)["receipt"]
    assert result["needs_labels"] == [dict(sample_id="s02", missing_layers=["A"])]
    assert result["contrast_baselines"]["test"]["excess_over_mean_ev"] == {"forest": None, "ridge": None}
    plan = result["contrast_review"]
    assert plan["eligible_bundles"] == 1 and plan["planned_cost"] == 4
    bundle, = plan["selected"]
    assert bundle["material_id"] == "Ni" and bundle["split"] == "train"
    assert {s["label_evidence"]["observation_id"] for s in bundle["states"]} == {"As00", "As01", "Bs00", "Bs01"}
    request["contrast_review_budget"]["reserved"] += 1
    short = ml(request)["receipt"]["contrast_review"]
    assert not short["selected"] and short["status"] == "insufficient_budget" and short["planned_cost"] == 0


def test_incompatible_reference_and_incomplete_context_cannot_pair(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    _, ml, _, _ = workflow
    panel = _panel()
    a, b = panel["layers"]
    b.update(reference="different", energy_kind="reaction_energy")
    receipt = ml(panel)["receipt"]
    assert receipt["joint_test"]["independent_groups"] == 0
    result = receipt["energy_contrast"]
    assert result["status"] == "no_compatible_pairs"
    assert not result["rows"] and result["test"]["count"] == 0
    assert set(result["incompatibilities"]) == {"reference_mismatch", "missing_or_different_energy_kind"}
    b.update(reference=a["reference"], energy_kind=a["energy_kind"])
    a["observations"][0].pop("reaction_context")
    a["observations"][1]["reaction_context"]["stoichiometric_basis"] = "two-events"
    a["observations"][2]["reaction_context"]["conditions"] = "fixture-condition-2"
    result = ml(panel)["receipt"]["energy_contrast"]
    for key, reason in zip(["s00", "s01", "s02"],
                           ["missing_reaction_context", "stoichiometric_basis_mismatch", "conditions_mismatch"],
                           strict=True):
        assert result["excluded"][key] == [reason] and key not in result["rows"]


def test_ridge_contrast_uses_layer_specific_fold_scales_and_physical_units(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    project, ml, _, _ = workflow
    panel = _panel()
    panel["energy_contrast"]["include_ridge_equations"] = True
    # Only one side sees s00. Its centering and scale must not be reused on side B.
    panel["layers"][1]["observations"].pop()
    result = ml(panel)["receipt"]
    contrast = result["energy_contrast"]
    formulas = contrast["ridge_equations"]
    assert formulas["columns"] == [dict(name="site_distance", input_unit="Å", slope_unit="eV/(Å)")]
    values = {s["sample_id"]: s["values"][0] for s in panel["subjects"]}
    for key, equation in formulas["partitions"].items():
        assert equation["status"] == "checked"
        for name in ("A", "B"):
            layer = result["layers"][name]
            fit = layer["ridge_equations"][key]
            pts = [r for r in layer["oof_predictions"] if key != f"fold:{r['fold']}"]
            assert fit["training_count"] == len(pts)
            x = [values[r["sample_id"]] for r in pts]
            assert equation["training_bounds"][name] == [[min(x)], [max(x)]]
            avg_x, avg_y = fmean(x), fmean(r["label"] for r in pts)
            # Closed-form ridge with one standardized column and alpha=1.
            cov = sum((v - avg_x) * (r["label"] - avg_y) for v, r in zip(x, pts, strict=True))
            expected = cov / (sum((v - avg_x)**2 for v in x) * (1 + 1 / len(x)))
            assert fit["slopes"][0] == pytest.approx(expected)
            assert fit["intercept"] == pytest.approx(avg_y - avg_x * expected)
    assert set(formulas["partitions"]) == {"fold:0", "fold:1", "fold:2", "test"}
    for sid, point in contrast["rows"].items():
        if "ridge_prediction" in point:
            key = f"fold:{point['fold']}" if point["split"] == "train" else "test"
            equation = formulas["partitions"][key]
            value = equation["intercept"] + equation["slopes"][0] * values[sid]
            assert point["ridge_prediction"] == pytest.approx(value)
            assert point["ridge_inputs"] == [values[sid]]
            assert point["training_element_status"] == {"A": "unknown", "B": "unknown"}
            paired_train = [r["label"] for r in contrast["rows"].values()
                            if r["split"] == "train" and r["group"] != point["group"]]
            assert point["training_mean_prediction"] == pytest.approx(fmean(paired_train))
    assert contrast["test"]["macro_training_mean_mae"] >= 0
    path = project / "paired.json"
    path.write_text(json.dumps(result))
    reviewed = ml(dict(
        operation=panel["operation"], review_only=True,
        previous_panel=dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
    ))
    assert not reviewed["training_executed"] and not reviewed["evaluation_executed"]
    for part in ("oof", "test"):
        summary = reviewed["receipt"]["contrast_baselines"][part]
        original = contrast[part]
        assert summary["groups"] == len(original["groups"]) and summary["pairs"] == original["count"]
        assert summary["excess_over_mean_ev"] == {
            "forest": original["macro_mae"] - original["macro_training_mean_mae"],
            "ridge": original["macro_ridge_mae"] - original["macro_training_mean_mae"],
        }


def test_ridge_design_is_per_layer_per_fold_not_a_replay_gate(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    _, ml, _, _ = workflow
    panel = _panel()
    panel["energy_contrast"]["include_ridge_equations"] = True
    panel["features"].append(dict(name="distance_copy", source="synthetic", unit="Å"))
    for i, row in enumerate(panel["subjects"]):
        # Independent variation only on s00 (excluded from B) and held rows.
        row["values"].append(2 * row["values"][0] + (1 if i == 0 or i >= 6 else 0))
    panel["layers"][1]["observations"].pop()
    receipt = ml(panel)["receipt"]
    formula = receipt["energy_contrast"]["ridge_equations"]["partitions"]
    assert formula["test"]["status"] == "checked"
    assert formula["test"]["design_status"] == {"A": "full_column_rank", "B": "rank_deficient"}
    held = f"fold:{receipt['folds']['s00']}"
    assert formula[held]["design_status"]["A"] == "rank_deficient"
    design = receipt["layers"]["B"]["ridge_equations"]["test"]["training_design"]
    assert (design["rows"], design["columns"], design["rank"]) == (5, 2, 1)
    assert design["singular_values"][1] <= design["tolerance"]
    assert design["condition_number"] is None


def test_fidelity_comparison_does_not_mix_reaction_sites_or_quantities(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    _, ml, _, _ = workflow
    panel = _panel()
    target = panel["layers"][0]
    fast = deepcopy(target)
    panel["layers"].append(fast)
    fast.update(key="fast", fidelity="screen", settings_hash="screen")
    for row in fast["observations"]:
        row["label_evidence"].update(artifact_sha256=digest(["fast", row["sample_id"]]), method="screen")
        row["label"] += .04
    target["paired_baseline"] = "fast"
    fast["observations"][8]["reaction_context"]["site"] = "top"
    fast["observations"][8]["label"] = 42.4
    fast["observations"][0].pop("reaction_context")
    fast["observations"][6]["reaction_context"]["conditions"] = "other-condition"
    for part in (target, fast):
        part["observations"][7].pop("reaction_context")
    fast["observations"].reverse()
    report = ml(panel)["receipt"]
    assert "s08" in report["energy_contrast"]["rows"]
    assert report["layers"]["fast"]["count"] == 12
    layer = report["layers"]["A"]
    assert layer["excluded_pairs"] == {
        "s00": ["missing_reaction_context"], "s06": ["conditions_mismatch"],
        "s07": ["missing_reaction_context"], "s08": ["site_mismatch"],
    }
    assert layer["observed_pairs"]["calibration"]["count"] == 0
    assert layer["oof"]["paired"]["count"] == layer["observed_pairs"]["train"]["count"] == 5
    assert layer["test"]["count"] == 4 and "incomplete_test_pairs" in layer["reasons"]
    assert layer["test"]["paired"]["sample_ids"] == ["s09", "s10", "s11"]
    assert layer["test"]["paired"]["baseline_mae"] == pytest.approx(.04)
    assert layer["observed_pairs"]["test"]["mae"] == pytest.approx(.04)

    fast["energy_kind"] = "reaction_energy"
    changed = ml(panel)["receipt"]["layers"]["A"]
    assert changed["test"]["paired"]["count"] == 0 and changed["test"]["paired"]["baseline_mae"] is None
    assert changed["excluded_pairs"]["s09"] == ["missing_or_different_energy_kind"]


def test_archived_sparse_layer_parity_keeps_only_measured_fold_or_test_rows(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    import csv
    import io
    from xml.etree import ElementTree

    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    root, ml, _, _ = workflow
    panel = _panel()
    for subject in panel["subjects"]:
        subject.update(element="Au" if subject["sample_id"] == "s09" else "Cu", species="O")
    panel["layers"][1]["coverage"] = 0.5
    result = ml(panel)
    receipt = result["receipt"]
    layer = receipt["layers"]["B"]
    query = dict(operation="grouped_parity_v1", **_save(root / "panel.json", result), layer="B",
                 scope="independent_test", export_format="csv")
    response = ml(query)
    assert response["status"] == "ok", str(response)[:500]
    report = response["receipt"]
    assert not response["training_executed"] and not report["inference_executed"]
    assert report["missing_labels"] == ["s10"]
    assert report["intervals"]["status"] == "empirical"
    assert report["intervals"]["unsupported_test_subjects"] == ["s09"]
    assert report["overall"]["model"]["group_mae"] == pytest.approx(layer["test"]["macro_mae"])
    rows = list(csv.DictReader(io.StringIO(report["export"]["content"])))
    by_id = {row["sample_id"]: row for row in layer["test_predictions"]}
    assert {r["sample_id"] for r in rows} == set(by_id) == {"s08", "s09", "s11"}
    worst = report["worst_samples"][0]
    assert worst["sample_id"] == max(by_id, key=lambda k: abs(by_id[k]["prediction"] - by_id[k]["label"]))
    for row in rows:
        point = by_id[row["sample_id"]]
        source = layer["observations"][int(row["observation_index"])]
        assert row["observation_id"] == source["label_evidence"]["observation_id"]
        assert float(row["label"]) == source["label"] == point["label"]
        assert row["unit"] == "eV" and row["target"] == "pathB" and row["layer"] == "B"
        assert float(row["prediction_minus_label"]) == pytest.approx(point["prediction"] - point["label"])
        assert float(row["interval_lower"]) == point["lower"]
        assert row["interval_context_supported"] == str(row["sample_id"] != "s09")
    for plot in ("parity", "absolute_error"):
        figure = ml(dict(query, plot=plot, export_format="svg"))["receipt"]
        doc = ElementTree.fromstring(figure["export"]["content"])
        assert doc.findtext("{*}metadata") == report["points_sha256"] == rows[0]["points_sha256"]
        assert {str(el.text).split(" ·")[0] for el in doc.findall(".//{*}title")} == set(by_id)
        assert "pathB (eV)" in "".join(doc.itertext())
        assert any(str(el.text).startswith("s09 ·") and "unsupported element/species" in str(el.text)
                   for el in doc.findall(".//{*}title"))
    oof = ml(dict(query, scope="out_of_fold"))["receipt"]
    assert oof["points_sha256"] != report["points_sha256"]
    assert {r["sample_id"] for r in oof["worst_samples"]} == set(receipt["folds"])
    assert "intervals" not in oof and oof["missing_labels"] == []
    # Dropping a hard case is invalid even if the file and panel hashes were recomputed.
    layer["test_predictions"].pop()
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = digest(receipt)
    query.update(_save(root / "partial.json", result))
    assert "prediction_membership_mismatch" in ml(query)["message"]


def test_sparse_skill_reopens_only_named_evaluated_layer(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
    from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save

    root, ml, _, _ = workflow
    panel = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions",
        case="sparse-layers", reference="sparse-multiobjective.md",
    )["request"]
    fit = ml(panel)
    receipt = fit["receipt"]
    layer = receipt["layers"]["high"]
    envelope = dict(call_status="ok", result_status="partial", result=fit)
    path = root / "sparse.json"
    ref = _save(path, envelope)
    parity = ml(dict(operation="grouped_parity_v1", **ref, layer="high", scope="out_of_fold", export_format="csv"))
    assert parity["receipt"]["overall"]["model"]["rows"] == 4
    request = dict(operation="predict_grouped_v1", expected_sha256=layer["artifact_sha256"],
                   features=receipt["features"], candidates=[dict(sample_id="new", values=[.82])])
    direct = ml(dict(request, artifact=layer["artifact"]))["receipt"]
    assert "saved_sparse_specify_layer" in ml(dict(request, artifact=ref))["message"]
    request["artifact"] = dict(ref, layer="high")
    replay = ml(request)
    assert replay["status"] == "ok" and not replay["training_executed"]
    report = replay["receipt"]
    context = report.pop("reopened_training")
    assert report == direct
    assert context["layer"] == "high" and context["fidelity"] == "refined"
    assert context["unevaluated_layers"] == ["saddle"] and context["expansion_decision"] == "hold"
    assert context["label_provenance"]["method"] == "fixture-refined"
    assert "layer_not_evaluable" in ml(dict(request, artifact=dict(ref, layer="saddle")))["message"]
    assert "artifact_digest_mismatch" in ml(dict(request, artifact=dict(ref, layer="low")))["message"]
    no_export = ml(dict(panel, export_model=False))
    assert "requires_export_model" in ml(dict(request, artifact=dict(_save(path, no_export), layer="high")))["message"]
    for key, reason in [("target", "model_layer_mismatch"), ("method", "label_evidence_mismatch")]:
        changed = deepcopy(receipt)
        altered = changed["layers"]["high"]
        if key == "target":
            altered["target"]["name"] = "other energy"
        else:
            altered["observations"][0]["label_evidence"]["method"] = "other method"
        del changed["receipt_sha256"]
        changed["receipt_sha256"] = digest(changed)
        assert reason in ml(dict(request, artifact=dict(_save(path, changed), layer="high")))["message"]


def test_paired_csv_keeps_ids_missing_and_common_holdout(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    project, ml, _, _ = workflow
    path = project / "paired.csv"
    rows = [
        dict(sample_id=f"s{i}", parent_id=f"p{i}", rotation_group=f"r{i}", material_id=metal,
             element=metal, task_id=f"t{i}", source_sha256=digest(i), split="train" if i < 6 else "test",
             facet="100" if i % 2 else "111", site="atop", conditions="fixed", stoichiometric_basis="one",
             x=i, x_unit="1", NHO="" if i == 1 else i / 2, NHO_unit="eV", NOH=i + 1, NOH_unit="eV")
        for i, metal in enumerate(("Fe", "Fe", "Ni", "Ni", "Cu", "Cu", "Pt", "Pt", "Ag", "Ag"))
    ]

    features = [dict(name="x", unit="1", source="fixture")]

    def csv_pin() -> JsonDict:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    method="fixture", reference="shared", settings_hash="same", fidelity="fixture",
                    kind="electronic_structure", energy_kind="reaction_energy")

    def invoke(**extra: object) -> JsonDict:
        return ml(dict(
            operation="sparse_multiobjective_v1", seed=1, trees=4,
            energy_contrast=dict(left="NOH", right="NHO", degeneracy_ev=.01),
            features=features,
            contrast_csv=csv_pin(),
            **extra,
        ))

    output = invoke()
    receipt = output["receipt"]
    saved = project / "paired.json"
    saved.write_text(json.dumps(output))
    query = dict(
        operation="sparse_multiobjective_v1", review_only=True, contrast_material_id="Ni",
        previous_panel=dict(receipt_path=str(saved), expected_file_sha256=hashlib.sha256(saved.read_bytes()).hexdigest()),
    )
    source = dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    trace = ml(dict(query, source_table=source))["receipt"]["contrast_trace"]
    assert trace["degeneracy_ev"] == .01 and trace["reference"] == "shared"
    assert [r["csv_record_number"] for r in trace["rows"]] == [4, 5]
    assert trace["rows"][0]["label_columns"] == {"NHO": 1, "NOH": 3}
    assert trace["rows"][0]["source_record"]["facet"] == "111"
    handoff = dict(
        operation=query["operation"], previous_panel=query["previous_panel"], review_only=True, source_table=source,
        contrast_completion_budget=dict(cost_unit="covered_states", total=1, reserved=0, spent=0),
    )
    result = ml(handoff)
    assert not result["training_executed"]
    binding = result["receipt"]["contrast_completion"]["selected_sources"]
    assert binding["csv_sha256"] == source["expected_file_sha256"] and not binding["structures_verified"]
    selected, = binding["selected_records"]
    assert (selected["sample_id"], selected["element"], selected["parent_id"]) == ("s1", "Fe", "p1")
    assert selected["known_labels_ev"] == {"NOH": 2} and selected["to_calculate"] == ["NHO"]
    paired = receipt["energy_contrast"]
    assert paired["rows"]["s0"]["label"] == 1 and paired["excluded"] == {"s1": ["missing:NHO"]}
    assert receipt["folds"]["s0"] == receipt["folds"]["s1"]
    assert receipt["joint_test"]["independent_groups"] == 2
    assert receipt["table_audit"]["source_verified"] is False
    rows.reverse()
    assert invoke()["receipt"]["energy_contrast"] == paired
    assert "grouped_csv_digest_mismatch" in ml(dict(query, source_table=source))["message"]
    assert "grouped_csv_digest_mismatch" in ml(handoff)["message"]
    archived = ml(query)["receipt"]["contrast_trace"]
    assert not archived["source_table_checked"] and archived["csv_sha256"] == source["expected_file_sha256"]
    rows[0]["NHO_unit"] = "meV"
    assert "grouped_csv_unit_mismatch" in invoke()["message"]

    rows[0]["NHO_unit"] = "eV"
    previous = query["previous_panel"]
    gap, = receipt["table_audit"]["missing_branches"]
    assert gap["sample_id"] == "s1" and gap["missing_layers"] == ["NHO"]
    budget: JsonDict = dict(cost_unit="covered_states", total=3, reserved=1, spent=1)
    plan = ml(dict(operation=query["operation"], previous_panel=previous, review_only=True,
                   contrast_completion_budget=budget))["receipt"]["contrast_completion"]
    assert plan["potential_new_pairs"] == plan["potential_completed_facets"] == 1
    assert plan["selected"] == [dict(gap, cost=1)]
    rows[-2]["NHO"] = 0.0
    filled = invoke(previous_panel=previous)["receipt"]
    assert filled["table_audit"]["added"] == [{"layer": "NHO", "sample_id": "s1"}]
    assert filled["table_audit"]["retained_count"] == 19
    assert filled["layers"]["NOH"]["observations"] == receipt["layers"]["NOH"]["observations"]
    assert filled["folds"] == receipt["folds"] and filled["test_subjects"] == receipt["test_subjects"]
    assert filled["energy_contrast"]["rows"]["s1"]["label"] == 2.0
    updated = project / "filled.json"
    updated.write_text(json.dumps(filled))
    done = ml(dict(operation=query["operation"], review_only=True, contrast_completion_budget=budget,
                   previous_panel=dict(receipt_path=str(updated), expected_file_sha256=hashlib.sha256(updated.read_bytes()).hexdigest())))
    assert done["receipt"]["contrast_completion"]["status"] == "complete"
    rows[-2]["NOH"] = 0.5
    assert "contrast_csv_existing_label_changed" in invoke(previous_panel=previous)["message"]

    rows[-2]["NOH"] = 2
    for metal, split in (("Au", "train"), ("Rh", "test")):
        rows.append(dict(rows[0], sample_id=metal, task_id=metal, source_sha256=digest(metal),
                         rotation_group=metal, parent_id=metal, material_id=metal, element=metal, split=split,
                         NOH="", NHO="", x=20))
    fresh = invoke()["receipt"]
    contrast = fresh["energy_contrast"]
    assert fresh["observation_count"] == 20
    assert contrast["unlabelled_predictions"]["Rh"] == {"unscored": "reserved_test"}
    estimate = contrast["unlabelled_predictions"]["Au"]
    assert "Au" not in contrast["rows"] and "label" not in estimate
    assert estimate["branches"]["NHO"]["outside_features"] == ["x"]
    assert estimate["branches"]["NOH"]["training_element_status"] == "unseen"
    assert estimate["prediction"] == pytest.approx(
        estimate["branches"]["NOH"]["prediction"] - estimate["branches"]["NHO"]["prediction"]
    )
    assert estimate["training_mean_prediction"] == pytest.approx(fmean(
        row["label"] for row in contrast["rows"].values() if row["split"] == "train"
    ))

    # Same prospective and measured subjects, reversed order, one new synthetic descriptor.
    saved.write_text(json.dumps(fresh))
    previous = dict(receipt_path=str(saved), expected_file_sha256=hashlib.sha256(saved.read_bytes()).hexdigest())
    single = ml(dict(operation=query["operation"], previous_panel=previous, review_only=True,
                     contrast_completion_budget=budget))["receipt"]["contrast_completion"]
    evidence = single["direction_review"]
    assert list(evidence["unlabelled"]) == ["Au"] and not single["selected"]
    proposal = evidence["unlabelled"]["Au"]
    assert not proposal["affordable_alone"] and proposal["cost"] == 2
    assert proposal["ridge"]["margin_ev"] == pytest.approx(abs(estimate["ridge_prediction"]) - .01)
    assert evidence["ridge_test_group_mae_ev"] == pytest.approx(contrast["test"]["macro_ridge_mae"])
    rows.reverse()
    for i, record in enumerate(rows):
        record.update(d=-i / 10, d_unit="eV")
    features.append(dict(name="d", unit="eV", source="fixture"))
    extended = project / "extended.json"

    def compare(*, refresh: bool = False) -> JsonDict:
        if refresh:
            extended.write_text(json.dumps(invoke()))
        return ml(dict(
            operation=query["operation"], review_only=True, compare_to=previous, contrast_completion_budget=budget,
            previous_panel=dict(receipt_path=str(extended), expected_file_sha256=hashlib.sha256(extended.read_bytes()).hexdigest()),
        ))

    reviewed = compare(refresh=True)
    assert not reviewed["training_executed"]
    comparison = reviewed["receipt"]["contrast_comparison"]
    assert list(comparison["unlabelled"]) == ["Au"]
    candidate = comparison["unlabelled"]["Au"]
    assert candidate["baseline"]["prediction"] == estimate["prediction"]
    assert candidate["cost"] == 2 and not candidate["affordable_alone"]
    assert not reviewed["receipt"]["contrast_completion"]["selected"]
    for scope in ("oof", "test"):
        stats = comparison[scope]
        assert stats["macro_mae_change"] == pytest.approx(stats["extended"]["macro_mae"] - contrast[scope]["macro_mae"])
        for group in stats["groups"].values():
            for row in group["rows"]:
                assert row["baseline"] == contrast["rows"][row["sample_id"]]["prediction"]
    # One actual reservation accounts for one of the two unobserved states.
    task = dict(sample_id="Au", layer="NOH", task_id="sim-1", status="running", accounting="reserved",
                panel_receipt_sha256=reviewed["receipt"]["source_receipt_sha256"])
    budget.update(task_receipts=[task])
    live = compare()["receipt"]
    plan = live["contrast_completion"]
    assert plan["selected"][0]["missing_layers"] == ["NHO"]
    assert plan["remaining_before_plan"] == plan["planned_cost"] == 1
    assert live["contrast_comparison"]["unlabelled"]["Au"]["affordable_alone"]
    task.update(status="failed", accounting="spent")
    failed = compare()["receipt"]
    assert not failed["contrast_completion"]["selected"]
    assert failed["contrast_completion"]["task_review"]["Au"]["status"] == "failed_requires_review"
    assert not failed["contrast_comparison"]["unlabelled"]["Au"]["affordable_alone"]
    task.update(status="running", accounting="reserved")
    budget.update(reserved=0)
    assert "contrast_tasks_not_in_balance" in compare()["message"]
    budget.update(reserved=1)
    budget.pop("task_receipts")
    # Compare the frozen predictions, not any post-return fold predictions.
    frozen = dict(operation=query["operation"], review_only=True, compare_to=previous,
                  previous_panel=dict(receipt_path=str(extended),
                                      expected_file_sha256=hashlib.sha256(extended.read_bytes()).hexdigest()))
    assert rows[1]["sample_id"] == "Au"
    rows[1]["NOH"] = 0.4
    partial = ml(dict(frozen, contrast_csv=csv_pin()))["receipt"]["contrast_comparison"]["returns"]
    assert partial["rows"]["Au"]["status"] == "incomplete_pair"
    rows[1]["NHO"] = 0.39
    returned = ml(dict(frozen, contrast_csv=csv_pin()))
    assert not returned["training_executed"] and not returned["independent_validation"]
    point = returned["receipt"]["contrast_comparison"]["returns"]["rows"]["Au"]
    assert point["observed"] == 0.01 and point["observed_direction"] == "unresolved"
    for key in ("baseline", "extended"):
        assert point[key]["prediction"] == candidate[key]["prediction"]
        assert point[key]["direction_check"] == "unresolved"
    # A complete synthetic receipt is a parser fixture, not a claim of real DFT.
    def endpoint(layer: str, owner: int, *, lost: bool = False) -> JsonDict:
        initial, final = digest([layer, "initial"]), digest([layer, lost])
        spec = dict(
            sample_id="Au", layer=layer, facet=rows[1]["facet"], site="atop", initial_sha256=initial,
            final_sha256=final, contact_pairs_1based=[[3, 1]], hydrogen_owners_1based=[[5, owner]],
        )
        record = dict(
            stage="relax", status="accepted", blockers=[], numerical_convergence=dict(electronic=True, ionic=True),
            project_original_species_metric_eligible=True, original_species_metric_eligible=True,
            retain_original_label=not lost,
            endpoint_identity=dict(
                classification="desorbed" if lost else "intact", changes=[], evidence_gaps=[], geometry_blockers=[],
                original_species_status="declared_checks_passed", retain_original_label=not lost,
                reference_sha256=initial, source_poscar_sha256=final,
            ),
            endpoint_structure=dict(sha256=final, matches_output_frame=True),
            geometry=dict(
                surface_contact=dict(state="desorbed" if lost else "retained", internal_graph_connected=True,
                                     initial_pairs_1based=[[3, 1]], final_pairs_1based=[] if lost else [[3, 1]]),
                hydrogen_assignments=[dict(h_1based=5, initial_owner_1based=owner, owner_1based=owner, state="retained")],
            ),
        )
        f = project / (final + ".json")
        f.write_text(json.dumps(record))
        return dict(spec, receipt_path=str(f), expected_file_sha256=hashlib.sha256(f.read_bytes()).hexdigest())

    def screen(*refs: JsonDict) -> JsonDict:
        output = ml(dict(frozen, contrast_csv=csv_pin(), contrast_endpoints=list(refs)))
        assert not output["training_executed"]
        return output["receipt"]["contrast_comparison"]["returns"]["rows"]["Au"]

    left, right = endpoint("NOH", 4), endpoint("NHO", 3)
    assert screen(right, left)["status"] == "compared"
    # A single panel also has two stored directions. Never require another fit to check H ownership.
    single_panel = {k: v for k, v in frozen.items() if k != "compare_to"}
    for expected, owner in (("compared", 3), ("endpoint_conflict", 4)):
        result = ml(dict(single_panel, contrast_csv=csv_pin(),
                         contrast_endpoints=[left, dict(right, hydrogen_owners_1based=[[5, owner]])]))
        assert not result["training_executed"]
        check = result["receipt"]["contrast_returns"]["rows"]["Au"]
        assert check["status"] == expected
        if owner == 3:
            assert check["forest"]["prediction"] == candidate["extended"]["prediction"]
        else:
            assert check["eligible_layers"] == ["NOH"] and check["excluded_layers"] == ["NHO"]
            assert "observed" not in check and "ridge" not in check
    lost = endpoint("NHO", 3, lost=True)
    rejected = screen(left, lost)
    assert rejected["identity_conflicts"] == ["NHO"] and "observed" not in rejected
    before = path.read_bytes()
    refit = dict(previous_panel=frozen["previous_panel"])
    denied = invoke(**refit, contrast_endpoints=[lost, left])
    assert denied["status"] == "blocked" and not denied["training_executed"] and "receipt" not in denied
    gate = denied["endpoint_review"]["rows"]["Au"]
    assert gate["endpoint_checks"] == rejected["endpoint_checks"]
    assert gate["eligible_layers"] == ["NOH"] and gate["excluded_layers"] == ["NHO"]
    assert path.read_bytes() == before
    missing = invoke(**refit, contrast_endpoints=[left])
    assert missing["endpoint_review"]["rows"]["Au"]["identity_conflicts"] == ["NHO"]
    accepted = invoke(**refit, contrast_endpoints=[left, right])["receipt"]
    assert accepted["table_audit"]["endpoint_review"]["all_eligible"]
    assert accepted["table_audit"]["retained_count"] == 20
    assert accepted["test_subjects"] == fresh["test_subjects"]

    # Return one branch now and the other in a later session. The previous
    # endpoint check must carry over without needing to re-send the first pin.
    rows[1]["NHO"] = ""
    first_branch = invoke(**refit, contrast_endpoints=[left])["receipt"]
    saved_branch = project / "first-branch.json"
    saved_branch.write_text(json.dumps(first_branch))
    pin = dict(receipt_path=str(saved_branch), expected_file_sha256=hashlib.sha256(saved_branch.read_bytes()).hexdigest())
    rows[1]["NHO"] = 0.39
    unchecked = invoke(previous_panel=pin)
    assert unchecked["status"] == "blocked" and not unchecked["training_executed"]
    check = unchecked["endpoint_review"]["rows"]["Au"]
    assert check["excluded_layers"] == ["NHO"]
    assert check["endpoint_checks"]["NHO"]["identity_blockers"] == ["missing_endpoint_receipt"]
    reviewed = ml(dict(single_panel, previous_panel=pin, contrast_csv=csv_pin()))
    blocked = reviewed["receipt"]["contrast_returns"]["rows"]["Au"]
    assert blocked["excluded_layers"] == ["NHO"] and "observed" not in blocked
    assert invoke(previous_panel=pin, contrast_endpoints=[lost])["status"] == "blocked"
    resumed = invoke(previous_panel=pin, contrast_endpoints=[right])["receipt"]
    assert resumed["table_audit"]["added"] == [dict(sample_id="Au", layer="NHO")]
    assert resumed["table_audit"]["retained_count"] == 21
    assert resumed["layers"]["NOH"]["observations"] == first_branch["layers"]["NOH"]["observations"]
    assert resumed["test_subjects"] == fresh["test_subjects"]

    assert screen(left)["status"] == "endpoint_conflict"
    assert screen(left, dict(right, site="bridge"))["status"] == "endpoint_conflict"
    assert screen(left, dict(right, final_sha256="0"*64))["status"] == "endpoint_conflict"
    assert screen(left, dict(right, hydrogen_owners_1based=[[5, 4]]))["status"] == "endpoint_conflict"
    rows[0]["NOH"] = 0.3
    assert "contrast_csv_cannot_extend_holdout" in ml(dict(frozen, contrast_csv=csv_pin()))["message"]
    rows[0]["NOH"] = rows[1]["NOH"] = rows[1]["NHO"] = ""
    rows[2]["NHO"] = ""
    assert "contrast_comparison_unpaired" in compare(refresh=True)["message"]


def test_surface_split_audit_does_not_guess_alloy_or_reassign_rows(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    project, ml, _, _ = workflow
    table = project / "faces.csv"
    table.write_text(
        "formula,facet,material_id,site,split,element,OH\n"
        "Au16,111,a,top,test,Au,-1\nAu24,100,b,bridge,train,Au,-2\n"
        "AuPt,111,c,top,test,Au,-1\n?,111,d,top,train,,\nFe,111,e,top,train,Co,\n"
    )
    raw = table.read_bytes()
    response = ml(dict(
        operation="sparse_multiobjective_v1",
        metal_split_csv=dict(csv_path=str(table), expected_file_sha256=hashlib.sha256(raw).hexdigest()),
    ))
    assert not response["training_executed"] and table.read_bytes() == raw
    audit = response["receipt"]
    assert audit["split_overlap"] == {"Au": ["test", "train"]}
    assert audit["fragmented_material_ids"] == {"Au": ["a", "b"]}
    assert audit["elements_by_split"]["test"] == ["Au"]
    assert [r["issue"] for r in audit["records"]] == [
        None, None, "unknown_or_nonunary_formula", "unknown_or_nonunary_formula", "element_formula_conflict",
    ]
    assert audit["records"][1]["split"] == "train" and "OH" not in audit["records"][1]


def test_adsorption_csv_joins_by_site_without_subtracting_distinct_species(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    project, ml, _, _ = workflow
    rows: list[JsonDict] = [
        dict(sample_id=f"s{i}", parent_id=f"p{i}", rotation_group=f"r{i}", material_id=metal,
             element=metal, task_id=f"t{i}", source_sha256=digest(i), split="train" if i < 6 else "test",
             facet="100" if i % 2 else "111", site="atop", conditions="fixed", stoichiometric_basis="one",
             OH=i / 2, OH_unit="eV", OOH="" if i == 1 else i + 1, OOH_unit="eV")
        for i, metal in enumerate(("Fe", "Fe", "Ni", "Ni", "Cu", "Cu", "Pt", "Pt"))
    ]
    descriptors = [dict(sample_id=f"s{i}", x=i * .3, x_unit="1") for i in reversed(range(8))]

    def pin(name: str, data: list[JsonDict]) -> JsonDict:
        path = project / name
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        return dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def invoke(**options: object) -> JsonDict:
        return ml(dict(
            operation="sparse_multiobjective_v1", seed=1, trees=4,
            features=[dict(name="x", unit="1", source="fixture")],
            **options,
            objectives=dict(OH="minimize", OOH="minimize"),
            adsorption_csv=dict(
                **pin("labels.csv", rows), kind="electronic_structure", method="fixture",
                settings_hash="same", fidelity="fixture", references=dict(OH="ref-OH", OOH="ref-OOH"),
                descriptor_tables=[dict(**pin("x.csv", descriptors), source="fixture", columns=dict(x="x"))],
            ),
        ))

    r = invoke()["receipt"]
    assert "energy_contrast" not in r and r["layers"]["OH"]["observations"][0]["label"] == 0
    assert r["layers"]["OOH"]["reference"] == "ref-OOH"
    assert r["needs_labels"] == [dict(sample_id="s1", missing_layers=["OOH"])]
    assert r["folds"]["s1"] == r["folds"]["s0"] and r["test_subjects"] == ["s6", "s7"]
    assert r["layers"]["OH"]["test"]["element_transfer"]["unseen"] == dict(rows=2, elements=["Pt"])
    audit = r["adsorption_audit"]
    assert audit["descriptor_tables"][0]["record_numbers_in_primary_order"] == list(range(9, 1, -1))
    assert not audit["source_verified"] and audit["missing_targets"][0]["csv_record_number"] == 3
    rows[3]["OH"] = rows[6]["OH"] = ""  # training Ni and reserved Pt
    costs = dict(
        layer_costs=dict(OH=1, OOH=2), max_parents=3,
        budget=dict(total=5, spent=1, reserved=1, cost_unit="credits"),
    )
    planned = invoke(completion=costs)["receipt"]
    plan = planned["completion"]
    assert [(s["sample_id"], s["cost"]) for s in plan["selected"]] == [("s3", 1), ("s1", 2)]
    assert plan["remaining_after_plan"] == 0
    sources = plan["adsorption_sources"]
    assert sources["selected_records"] == {"s3": 5, "s1": 3}
    assert sources["references"] == {"OH": "ref-OH", "OOH": "ref-OOH"}
    assert sources["csv_sha256"] == planned["adsorption_audit"]["file_sha256"]
    saved = project / "prior.json"
    saved.write_text(json.dumps(planned))
    locator = dict(receipt_path=str(saved), expected_file_sha256=hashlib.sha256(saved.read_bytes()).hexdigest())
    rows[3]["OH"] = 1.5
    partial = invoke(completion=costs, previous_panel=locator)
    delta = partial["receipt"]["completion_return"]
    assert not partial["training_executed"] and delta["remaining_after_returns"] == delta["pending_cost"] == 2
    assert delta["pending"] == [dict(sample_id="s1", layer="OOH")]
    rows[6]["OH"] = 3
    assert "unplanned_observation" in invoke(completion=costs, previous_panel=locator)["message"]
    rows[6]["OH"], rows[1]["OOH"] = "", 2
    updated = invoke(completion=costs, previous_panel=locator)["receipt"]
    assert updated["test_subjects"] == planned["test_subjects"] and updated["folds"] == planned["folds"]
    assert updated["completion"]["remaining_before_plan"] == 0 and not updated["completion"]["selected"]
    assert planned["layers"]["OH"]["observations"][0] == updated["layers"]["OH"]["observations"][0]
    child = project / "updated.json"
    child.write_text(json.dumps(updated))
    review = ml(dict(
        operation="sparse_multiobjective_v1", review_only=True, compare_to=locator,
        previous_panel=dict(receipt_path=str(child), expected_file_sha256=hashlib.sha256(child.read_bytes()).hexdigest()),
    ))
    paired = review["receipt"]["adsorption_comparison"]
    assert not review["training_executed"] and paired["returned_cost"] == 3
    oh = paired["layers"]["OH"]
    assert oh["missing_labels"] == ["s6"] and [r["sample_id"] for r in oh["rows"]] == ["s7"]
    assert oh["group_mae_before"] == planned["layers"]["OH"]["test"]["macro_mae"]
    assert oh["group_mae_after"] == updated["layers"]["OH"]["test"]["macro_mae"]
    rows[0]["material_id"] = "Fe-111"
    assert "requires_one_material_id_per_element" in invoke()["message"]
    descriptors.pop()
    assert "descriptor_missing_sample" in invoke()["message"]


def test_opposite_budget_uses_intact_training_pairs_without_refit() -> None:
    from chem_compute_ml.sparse_multiobjective import ContrastCompletionBudget, _contrast_completion

    keys = ["NOH", "NHO"]
    context = dict(facet="111", site="atop")
    gap = dict(sample_id="a", material_id="Nb", split="train", reaction_context=context, missing_layers=keys)
    branches = {k: dict(sample_id="a", prediction=value, ridge_prediction=-value,
                        training_element_status="unseen", outside_features=[]) for k, value in zip(keys, [.1, 0], strict=True)}
    forecast = dict(split="train", material_id="Nb", reaction_context=context, branches=branches,
                    prediction=.1, ridge_prediction=-.1)
    panel: JsonDict = dict(
        table_audit=dict(column_keys=keys, missing_branches=[gap], file_sha256=digest("fixture")),
        layers={k: dict(observations=[]) for k in keys}, groups={"a": "g"}, folds={"a": 0},
        energy_contrast=dict(left="NOH", right="NHO", degeneracy_ev=.03, unlabelled_predictions={"a": forecast}),
    )
    budget = ContrastCompletionBudget(cost_unit="covered_states", total=2, spent=0, reserved=0, priority="opposite_only")
    row, = _contrast_completion(panel, budget)["selected"]
    assert row["direction_check"] == "opposite" and row["group"] == "g" and row["cost"] == 2
    assert not _contrast_completion(panel, budget.model_copy(update={"reserved": 1}))["selected"]
    panel["energy_contrast"]["degeneracy_ev"] = .1
    assert _contrast_completion(panel, budget)["status"] == "no_opposite_pairs"
    branches["NHO"]["sample_id"] = "other-site"
    with pytest.raises(ValueError, match="branch_mismatch"):
        _contrast_completion(panel, budget)


def test_pinned_preflight_maps_h_owner_but_is_not_a_relaxation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.ml_reopen import contrast_endpoints

    # Intentionally reorder H, N and O. Only the measured graph binds H to O.
    start = dict(
        status="review", problems=[], review_reasons=["adsorbate_bond_pairs_not_provided"],
        source_poscar_sha256=digest("initial"), symbols=["Nb", "H", "N", "O"], counts=[2, 1, 1, 1],
        atom_count=5, adsorbate_indices=[2, 3, 4], slab_indices=[0, 1], unassigned_indices=[],
        adsorption=dict(incomplete=[], unknown_pairs=[], short=[], bonds=[[3, 4], [2, 4]], contacts=[[3, 0]]),
    )
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(start))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = dict(
        sample_id="n", layer="NOH", facet="111", site="atop", initial_sha256=digest("initial"),
        final_sha256=digest("final"), initial_preflight_path=str(path), initial_preflight_sha256=sha,
        receipt_path=str(path), expected_file_sha256=sha,
    )
    check = contrast_endpoints(tmp_path, [spec])["n", "NOH"]
    assert check["hydrogen_owners_1based"] == [[3, 5]] and check["contact_pairs_1based"] == [[4, 1]]
    assert "endpoint_frame_mismatch" in check["identity_blockers"] and not check["qualification_passed"]
    with pytest.raises(ValueError, match="contact_or_hydrogen_mismatch"):
        contrast_endpoints(tmp_path, [dict(spec, layer="NHO")])
    with pytest.raises(ValueError, match="initial_frame_mismatch"):
        contrast_endpoints(tmp_path, [dict(spec, initial_sha256=digest("other"))])
