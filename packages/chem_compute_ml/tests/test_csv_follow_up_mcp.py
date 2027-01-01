"""Grouped mixed-table follow-up through a saved MCP result, not an electronic plan."""

from hashlib import sha256
from pathlib import Path

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_acquisition_continuation import Invoke
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_grouped_csv_mcp import _write
from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save


def test_same_fold_controls_and_family_budget(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    tmp_path, ml, _, route = workflow
    request: JsonDict = dict(
        operation="grouped_regression_v1", seed=31, trees=64, folds=5, coverage=.8,
        compare_baselines=True, export_model=True,
        features=[dict(name="strain", unit="1", source="synthetic")],
        target=dict(name="energy", unit="eV", source="synthetic"),
        rows=dict(csv_path=str(tmp_path / "mixed.csv"), include_candidates=True),
    )
    rows: list[JsonDict] = []
    for i in range(65):
        key = f"s{i}"
        split = ("train", "calibration", "test", "candidate", "train")[i % 5]
        path = tmp_path / f"POSCAR.{key}"
        path.write_text(f"Cu\n{3+i/100}\n1 0 0\n0 1 0\n0 0 1\nCu\n1\nDirect\n0 0 0\n")
        rows.append(dict(
            poscar_path=path.name, structure_sha256=sha256(path.read_bytes()).hexdigest(),
            sample_id=key, material_id=key, task_id=key, parent_id=key, rotation_group=key, source_sha256=digest(i),
            element="Cu", species="Cu", split=split, strain=i/100, strain_unit="1", energy_unit="eV",
            energy="" if split == "candidate" else (i-29)**2/100,
        ))
    for row in rows:
        row["material_class"] = "bulk"
    rows[0].update(element="Ni", material_class="film")
    rows[3]["material_class"] = "film"  # Cu and film seen separately, never together.
    rows[8]["element"] = "Au"
    rows[13]["material_class"] = ""
    rows[28]["parent_id"] = rows[33]["parent_id"]
    rows[23]["rotation_group"] = rows[22]["rotation_group"]
    for linear in (False, True):
        if linear:
            for i, row in enumerate(rows):
                if row["split"] != "candidate":
                    row["energy"] = 1 + i/100
        _write(request, rows)
        result = ml(request)
        assert "receipt" in result, str(result)[:500]
        fit = result["receipt"]
        comparison = fit["group_validation"]
        assert set(comparison["baseline_group_mae_by_method"]) == {"training_median", "nearest", "ridge"}
        assert fit["test_group_validation"]["groups"] == 13
        folds = {r["sample_id"]: r["fold"] for r in fit["predictions"]}
        assert all(folds[r["nearest_sample_id"]] != r["fold"] for r in fit["predictions"])
        query = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="reopen-mixed-csv",
        )["request"]
        query.update(artifact=_save(tmp_path/"model.json", result), expected_sha256=fit["artifact_sha256"])
        query["candidates"].update(
            csv_path=request["rows"]["csv_path"], expected_file_sha256=request["rows"]["expected_file_sha256"],
            target=request["target"], follow_up=dict(objective="minimize", budget=2, outside="explore"),
        )
        replay = ml(query)
        assert "receipt" in replay, str(replay)[:500]
        plan = replay["receipt"]["candidate_table"]["follow_up"]
        if linear:
            # For y = 1+x, z-scored x, alpha 1, the fitted slope is n/(n+1).
            first = fit["predictions"][0]
            train = [r["label"] for r in fit["predictions"] if r["fold"] != first["fold"]]
            expected = (len(train)*first["label"] + sum(train)/len(train))/(len(train)+1)
            assert first["ridge_prediction"] == pytest.approx(expected)
            assert comparison["best_baseline"] == "ridge"
            assert plan["status"] == "stop_baseline_not_improved" and not plan["selected"]
            continue
        assert plan["status"] == "review_only" and plan["eligible_families"] == 11
        assert len({row["parent_id"] for row in plan["selected"]}) == 2
        assert "s23" not in plan["review_sample_ids"]
        assert {"s28", "s33"}.intersection(plan["review_sample_ids"])
        _check_mixed_preview(tmp_path, route, query, plan)
        options = query["candidates"]["follow_up"]
        strict = dict(query, candidates=dict(query["candidates"], follow_up=dict(options, require_training_context=True)))
        checked = ml(strict)["receipt"]["candidate_table"]
        summary = checked["training_context_summary"]
        assert summary["excluded_by_context"] == ["s3", "s8", "s13"]
        assert checked["records"][0]["training_context"]["reasons"] == ["training_element_class_pair_unseen"]
        assert len(checked["follow_up"]["selected"]) == 2
        assert checked["follow_up"]["plan_sha256"] != plan["plan_sha256"]
        assert all(r["status"] == "observed" for r in summary["selected"].values())
        options.update(exclude_sample_ids=plan["review_sample_ids"], objective=0.)
        retry = ml(query)["receipt"]["candidate_table"]["follow_up"]
        assert not {"s28", "s33"}.intersection(retry["review_sample_ids"])
        options["budget"] = 0
        assert ml(query)["receipt"]["candidate_table"]["follow_up"]["status"] == "budget_exhausted"
        assert "full_mixed" in ml(dict(query, page_size=1))["message"]

def _check_mixed_preview(project: Path, route: Invoke, query: JsonDict, plan: JsonDict) -> None:
    args = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="selection-structures",
    )
    args.update(project_root=str(project), request=query)
    opts = args["selection_structures"]
    opts.update(workdir=str(project), samples="mixed_csv", expected_plan_sha256=plan["plan_sha256"])
    body = dict(server="ml-train", tool="ml_train_evaluate_predictions", arguments=args)
    result = route(body)
    assert "receipt" in result, str(result)[:500]
    batch = result["receipt"]["selection_structures"]
    assert not batch["blocked"] and not batch["submission_requested"] and batch["preview_only"]
    first, second = plan["review_sample_ids"]
    assert set(batch["items"]) == {first, second}
    item = batch["items"][first]
    assert item["selection"] == plan["selected"][0]
    assert not item["descriptor_task_verified"] and batch["artifact_sha256"] == query["expected_sha256"]
    canonical = route(item["canonical_call"])["structure_package"]
    assert canonical["canonical_object"]["structure_hash"] == "sha256:" + item["structure_sha256"]
    preview = route(item["preview_call"])
    assert preview["status"] == "preview" and not preview["submit_handoff"]
    assert not Path(preview["workdir"]).exists()
    source = project / item["selection"]["poscar_path"]
    before = source.read_bytes()
    try:
        source.write_bytes(before + b"\n")
        assert "structure_identity_changed" in route(item["preview_call"])["blockers"]
        partial = route(body)["receipt"]["selection_structures"]
        assert partial["blocked"] == {first: "structure_digest_mismatch"}
        assert set(partial["items"]) == {second}
    finally:
        source.write_bytes(before)
    opts["expected_plan_sha256"] = "f"*64
    assert "selected_structure_plan_mismatch" in route(body)["message"]
    del opts["expected_plan_sha256"]
    assert "mixed_csv_requires_expected_plan_sha256" in route(body)["message"]


def test_emt_receipt_feedback_by_sample_not_result_order(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.io import write

    project, ml, _, route = workflow
    profile = route(dict(server="vasp", tool="vasp_modeling_profile", arguments={}))["local_emt"]
    request: JsonDict = dict(
        operation="grouped_regression_v1", seed=31, trees=64, folds=5, coverage=.8,
        compare_baselines=True, export_model=True, features=[dict(name="a", unit="Angstrom", source="fcc")],
        target=dict(name="energy", unit="eV", source="ASE_EMT"),
        rows=dict(csv_path=str(project / "bulk.csv"), include_candidates=True),
    )
    rows: list[JsonDict] = []
    for i in range(65):
        a = round(3.3+i/100, 3)
        atoms = bulk("Cu", "fcc", a=a)
        atoms.calc = EMT()
        key = f"Cu{i}"
        path = project / f"{key}.poscar"
        write(path, atoms, format="vasp", direct=True)
        split = ("train", "calibration", "test", "candidate", "train")[i % 5]
        rows.append(dict(
            sample_id=key, parent_id=key, material_id=key, task_id=key, rotation_group=key, element="Cu", species="Cu",
            source_sha256=digest([key, a]), structure_sha256=sha256(path.read_bytes()).hexdigest(), poscar_path=path.name,
            reference="ASE_EMT_neutral_periodic_no_medium_v1", settings_hash=digest(profile),
            split=split, a=a, a_unit="Angstrom", energy_unit="eV",
            energy="" if split == "candidate" else atoms.get_potential_energy(),
        ))

    def prepare() -> JsonDict:
        _write(request, rows)
        fit = ml(request)
        query = dict(
            operation="predict_grouped_v1", artifact=_save(project / "emt-fit.json", fit),
            expected_sha256=fit["receipt"]["artifact_sha256"],
            candidates=dict(csv_path=request["rows"]["csv_path"], expected_file_sha256=request["rows"]["expected_file_sha256"],
                            target=request["target"], from_training_table=True, follow_up=dict(objective="minimize", budget=2)),
        )
        plan = ml(query)["receipt"]["candidate_table"]["follow_up"]
        options = dict(task_family="static", kpoints=[8]*3, periodic_boundary_flags=[True]*3, samples="mixed_csv",
                       expected_plan_sha256=plan["plan_sha256"], workdir=str(project), emt_feedback="prepare")
        return dict(server="ml-train", tool="ml_train_evaluate_predictions",
                    arguments=dict(project_root=str(project), request=query, selection_structures=options))

    body = prepare()
    calls = route(body)["receipt"]["emt_feedback"]["calls"]
    first, second = calls
    complete = {key: route(call) for key, call in reversed(list(calls.items()))}

    def submit(data: JsonDict) -> JsonDict:
        body["arguments"]["selection_structures"]["emt_feedback"] = _save(project / "emt.json", data)
        return route(body)

    assert "exact_selected_results" in submit({first: complete[first]})["message"]
    assert "receipt_mismatch" in submit({first: complete[second], second: complete[first]})["message"]
    assert "successful_local" in submit({**complete, first: dict(complete[first], backend="local_mlip")})["message"]
    assert "successful_local" in submit({**complete, first: dict(complete[first], unit="eV/atom")})["message"]
    assert "successful_local" in submit({**complete, first: dict(complete[first], backend_version="unknown")})["message"]
    assert "receipt_mismatch" in submit({**complete, first: dict(complete[first], ranking=[])})["message"]
    returned = submit(complete)
    result = returned["receipt"]["emt_feedback"]
    assert not result["files_written"] and not result["retrained"]
    changed = result["csv_preview"]
    path = project / "next.csv"
    path.write_bytes(changed["content"].encode())
    again = ml(dict(request, rows=dict(changed["rows"], csv_path=str(path))))["receipt"]
    labels = {r["sample_id"]: r["label"] for r in again["request"]["rows"]}
    assert len(labels) == 54 and again["test_group_validation"]["groups"] == 13
    for key, response in complete.items():
        assert labels[key] == response["prescreen_receipt"]["candidate_scores"][0]["score"]
    record = dict(plan=returned["receipt"]["candidate_table"]["follow_up"], feedback=result)
    original = _save(project / "original-round.json", record)
    direct = dict(operation="grouped_regression_v1", before=body["arguments"]["request"]["artifact"],
                  emt_feedback=_save(project / "accepted.json", returned))
    refit = ml(direct)
    assert refit.get("training_executed"), str(refit)[:500]
    updated = refit["receipt"]
    assert updated["artifact_sha256"] == again["artifact_sha256"]
    assert updated["feedback_round"]["error_direction"] == "higher"
    assert updated["budget_guidance"]["model_driven_expansion"] == "pause_no_fixed_test_improvement"
    pool = updated["remaining_pool"]
    assert pool["new_calculations"] == 0 and not pool["automatic_budget_granted"]
    expected = sorted((row["prediction"], row["sample_id"]) for row in again["candidates"])
    assert [(row["prediction"], row["sample_id"]) for row in pool["prediction_order"]] == expected
    assert len(expected) == 11 and not {first, second}.intersection(k for _, k in expected)
    wrong = dict(result, csv_preview=dict(changed, content=changed["content"] + " "))
    corrupted = _save(project / "bad-preview.json", dict(record, feedback=wrong))
    refused = ml(dict(direct, emt_feedback=corrupted))
    assert not refused["training_executed"] and "csv_digest_mismatch" in refused["message"]
    # Admit one current result; no replacement or second budget for a delayed sibling.
    selection = body["arguments"]["selection_structures"]
    selection["emt_feedback"] = dict(results=_save(project / "one.json", {first: complete[first]}),
                                     deferred={second: "missing"})
    partial = route(body)
    accepted = _save(project / "partial.json", partial)
    partial_fit = ml(dict(direct, emt_feedback=accepted))
    partial_receipt = partial_fit["receipt"]
    check = partial_receipt["feedback_round"]
    assert check["prior_plan_count"] == check["prior_plan_budget"] == 2
    assert check["completed"] == [first] and check["deferred"] == {second: "missing"}
    assert second not in {p["sample_id"] for p in partial_receipt["remaining_pool"]["prediction_order"]}
    assert second in {p["sample_id"] for p in partial_receipt["candidates"]}
    bad = _save(project / "bad-unit.json", {**complete, second: dict(complete[second], unit="eV/atom")})
    selection["emt_feedback"] = dict(results=bad, deferred={second: "missing"})
    assert route(body)["status"] == "BLOCK"
    selection["emt_feedback"]["deferred"][second] = "quarantined"
    assert set(route(body)["receipt"]["emt_feedback"]["observations"]) == {first}
    prior = dict(before=direct["before"], after=_save(project / "partial-fit.json", partial_fit), feedback=accepted)
    selection["emt_feedback"] = dict(results=bad, partial_round=prior)
    assert "only_deferred_results" in route(body)["message"]
    selection["emt_feedback"]["results"] = _save(project / "late.json", {second: complete[second]})
    resumed = route(body)
    final = ml(dict(direct, emt_feedback=_save(project / "resumed.json", resumed)))["receipt"]
    assert final["artifact_sha256"] == updated["artifact_sha256"]
    assert final["feedback_round"]["reused_sample_ids"] == [first]
    assert final["feedback_round"]["prior_plan_count"] == 2
    _check_round(ml, project, body["arguments"]["request"]["artifact"], record, again)
    # A smaller budget: only one of the two previously admitted labels is wanted.
    archive = dict(
        before=body["arguments"]["request"]["artifact"], after=_save(project / "refit.json", again),
        feedback=original,
    )
    query = body["arguments"]["request"]
    query["candidates"]["follow_up"]["budget"] = 1
    plan = ml(query)["receipt"]["candidate_table"]["follow_up"]
    opts = body["arguments"]["selection_structures"]
    opts.update(expected_plan_sha256=plan["plan_sha256"], emt_feedback=dict(reuse_round=archive))
    reused = route(body)["receipt"]["emt_feedback"]
    assert reused["reused_sample_ids"] == [first]
    assert reused["observations"][first]["energy_ev"] == labels[first]
    assert reused["csv_preview"]["remaining_candidates"] == 12
    archive["feedback"] = _save(project / "corrupt.json", record)
    assert "evidence_mismatch" in route(body)["message"]
    # Tensile extrapolation: the forest wins OOF but loses to nearest on the fixed test.
    for row in rows:
        if row["split"] != "candidate":
            row["split"] = "test" if row["a"] >= 3.8 else ("calibration" if row["split"] == "calibration" else "train")
    extrapolation = prepare()
    report = ml(extrapolation["arguments"]["request"])["receipt"]["candidate_table"]
    guide = report["budget_guidance"]
    assert guide["training_fold_guidance"] == "requires_independent_evidence"
    assert guide["model_driven_expansion"] == "stop_test_baseline_not_improved"
    assert guide["test_baseline_group_mae"]["nearest"] < guide["test_group_mae"]
    assert not guide["automatic_budget_granted"] and len(report["follow_up"]["selected"]) == 2
    for row in rows:
        row["reference"] = "aqueous"
    assert "matching_neutral_periodic" in route(prepare())["message"]


def _check_round(ml: Invoke, project: Path, prior: JsonDict, feedback: JsonDict, current: JsonDict) -> None:
    evidence = project / "round.json"
    query = dict(
        operation="grouped_parity_v1", scope="independent_test", feedback_round=True, compare_to=prior,
        feedback_evidence=_save(evidence, feedback), **_save(project / "after.json", current),
    )
    response = ml(query)
    assert "receipt" in response, str(response)[:500]
    report = response["receipt"]
    assert not response["training_executed"] and not report["inference_executed"]
    result = report["feedback_round"]
    assert result["fixed_test_groups"] == 13
    assert result["group_mae_after"] == pytest.approx(current["test_group_validation"]["group_mae"])
    assert result["group_mae_before"] < result["group_mae_after"]
    assert result["training_fold_guidance"] == "requires_independent_evidence"
    assert not result["observed_improvement"] and result["error_direction"] == "higher"
    assert result["model_driven_expansion"] == "pause_no_fixed_test_improvement"
    assert report["budget_guidance"]["model_driven_expansion"] == result["model_driven_expansion"]
    assert "requires_independent_test" in ml(dict(query, scope="out_of_fold"))["message"]
    wrong = _save(project / "wrong-parent.json", current)
    assert "evidence_mismatch" in ml(dict(query, compare_to=wrong))["message"]
    feedback["feedback"]["observations"][result["completed"][0]]["energy_ev"] += .1
    assert "evidence_mismatch" in ml(dict(query, feedback_evidence=_save(evidence, feedback)))["message"]
