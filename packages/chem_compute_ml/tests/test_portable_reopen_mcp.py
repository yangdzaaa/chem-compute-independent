"""Reopen actual fitted tree receipts through the public prediction route."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from itertools import count
from pathlib import Path

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from packages.chem_compute_ml.tests.test_acquisition_continuation import _same_pool
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke, training

Reopened = tuple[Path, Invoke, JsonDict]


@contextmanager
def _server(project: Path, *, queries: tuple[str, ...] = ()) -> Iterator[Invoke]:
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(project / "evidence"),
    })
    seq = count(2)
    name = "ml_train_evaluate_predictions"

    def invoke(request: JsonDict) -> JsonDict:
        result = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "ml-train", "tool": name, "execution_mode": "assist",
            "arguments": {"project_root": str(project), "request": request},
        }, next(seq))["result"]
        assert isinstance(result, dict)
        assert not result["runner_dispatch_permitted"] and not result["side_effects_executed"]
        return result

    try:
        initialize_mcp(process)
        assert "ml-train" in call_mcp_tool(process, "chem_compute_list_servers", {
            "compact": True,
        }, next(seq))["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "ml-train", "tool": name, "detail": "full",
        }, next(seq))["tools"][0]["inputSchema"]
        assert "receipt_path" in str(schema) and "expected_file_sha256" in str(schema)
        for query in queries:
            rows = call_mcp_tool(process, "chem_compute_list_tools", {
                "server": "ml-train", "query": query, "detail": "index",
            }, next(seq))["tools"]
            assert name in [r["name"] for r in rows]
            if query == "已有模型":
                summary = next(r["description"] for r in rows if r["name"] == name)
                assert all(field in summary for field in ("predict_grouped_v1", "receipt_path", "grouped_parity_v1"))
        yield invoke
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="module")
def reopened(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Reopened]:
    project = tmp_path_factory.mktemp("forest")
    with _server(project) as train:
        fit = train(_training())
        assert "receipt" in fit, str(fit)[:500]
    with _server(project) as replay:
        yield project, replay, fit["receipt"]


def _training() -> JsonDict:
    source = training()
    rows = []
    for i, label in enumerate(source["labels"]):
        row = dict(label, values=[1.0, float(i), float(i % 2)], label=float(i + 3 * (i % 2)))
        row["label_evidence"] = dict(
            kind="dft", method="synthetic-PBE", unit="eV", artifact_sha256=digest(i), observation_id=f"obs.{i}",
        )
        rows.append(row)
    columns = [dict(name=name, unit="1", source="synthetic") for name in ("constant", "index", "odd")]
    return dict(
        operation="grouped_regression_v1", rows=rows, features=columns, target=source["target"],
        select_k=2, leave_out_by="element", coverage=0.75, seed=7, trees=12, export_model=True,
    )


def _query(receipt: JsonDict) -> JsonDict:
    return dict(
        operation="predict_grouped_v1", expected_sha256=receipt["artifact_sha256"], artifact=receipt["artifact"],
        expected_dataset_sha256=receipt["dataset_version"]["sha256"], features=receipt["request"]["features"],
        candidates=[dict(sample_id="near", values=[1.0, 1.50000001, 1.0]),
                    dict(sample_id="far", values=[1.0, 32.0, 0.0])],
        local_sample_ids=["far", "near"], interval_policy="supported_only",
        interval_contexts={key: dict(element="Cu", species="O", reference="clean+O", settings_hash="pbe-450")
                           for key in ("near", "far")},
    )


def test_forest_local_replay_matches_independent_paths(reopened: Reopened) -> None:
    _, ml, receipt = reopened
    request = _training()
    query = _query(receipt)
    result = ml(query)
    assert "receipt" in result, str(result)[:850]
    report = result["receipt"]
    contexts = report["local_model_context"]
    assert contexts["training_request_sha256"] == receipt["request_sha256"]
    assert contexts["dataset_sha256"] == query["expected_dataset_sha256"]
    assert contexts["label_context"] == receipt["artifact"]["label_context"]
    assert report["training_label_provenance"]["method"] == "synthetic-PBE"
    assert [r["sample_id"] for r in report["local_attribution"]] == ["far", "near"]
    first, second = report["local_attribution"]
    assert first["domain"]["status"] == "outside" and second["domain"]["status"] == "inside"
    assert second["held_out_category"] == "Cu"
    assert first["interval_evidence"]["status"] == second["interval_evidence"]["status"] == "withheld"
    _check_paths(request, query, report, contexts["selected_features"])
    paged = ml(dict(query, page_size=1, compact=True))["receipt"]
    assert paged["local_attribution"] == report["local_attribution"]
    for ids in (["near", "near"], ["missing"]):
        assert "invalid_local_prediction_sample_ids" in ml(dict(query, local_sample_ids=ids))["message"]
    wrong = deepcopy(query)
    wrong["artifact"]["selected_features"] = ["constant"]
    wrong["expected_sha256"] = digest(wrong["artifact"])
    assert "forest_split_outside_selected_features" in ml(wrong)["message"]
    wrong = deepcopy(query)
    wrong["features"][1]["unit"] = "eV"
    assert "preprocessing_mismatch" in ml(wrong)["message"]


def _check_paths(request: JsonDict, query: JsonDict, report: JsonDict, selected: list[str]) -> None:
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    names = [f["name"] for f in request["features"]]
    assert set(selected) == {"index", "odd"}
    fit = [row for row in request["rows"] if row["split"] == "train"]
    cols = [names.index(key) for key in selected]
    ref = RandomForestRegressor(n_estimators=request["trees"], random_state=request["seed"], n_jobs=1)
    ref.fit(np.array([row["values"] for row in fit])[:, cols], [row["label"] for row in fit])
    rows = {row["sample_id"]: row["values"] for row in query["candidates"]}
    for item in report["local_attribution"]:
        x = np.array([rows[item["sample_id"]]])[:, cols]
        expected = dict.fromkeys(names, 0.0)
        roots = []
        for estimator in ref.estimators_:
            path = estimator.decision_path(x).indices
            outputs = estimator.tree_.value[path, 0, 0]
            roots.append(outputs[0])
            for i, delta in zip(path[:-1], np.diff(outputs), strict=True):
                expected[selected[estimator.tree_.feature[i]]] += delta / request["trees"]
        assert item["method"] == "tree_path"
        assert item["feature_values"] == dict(zip(names, rows[item["sample_id"]], strict=True))
        assert item["baseline"] == pytest.approx(np.mean(roots))
        assert item["contributions"] == pytest.approx(expected)
        assert item["reconstructed"] == pytest.approx(ref.predict(x)[0])
        assert abs(item["additivity_residual"]) <= item["additivity_tolerance"]


def test_project_receipt_after_restart_rechecks_file_rows_and_model(reopened: Reopened) -> None:
    project, ml, fit = reopened
    original = _query(fit)
    direct = ml(original)["receipt"]
    query = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="reopen-forest",
    )["request"]
    path = project / "forest.json"
    path.write_text(json.dumps(fit))
    content = path.read_bytes()
    saved = query["artifact"]
    saved.update(receipt_path=str(path), expected_file_sha256=hashlib.sha256(content).hexdigest())
    query.update(expected_sha256=fit["artifact_sha256"], expected_dataset_sha256=fit["dataset_version"]["sha256"])
    assert len(json.dumps(query)) < len(json.dumps(original))
    result = ml(query)
    assert "receipt" in result, str(result)[:500]
    assert not result["training_executed"] and result["prediction_executed"]
    loaded = result["receipt"]
    evidence = loaded.pop("reopened_training")
    assert evidence["labelled_rows_checked"] == len(fit["request"]["rows"])
    assert evidence["training_rows_checked"] == 4
    assert evidence["partitions"] == fit["dataset_version"]["partitions"]
    assert not evidence["refitted"] and not evidence["original_label_sources_reread"]
    assert loaded == direct and path.read_bytes() == content
    simple = ml({k: v for k, v in query.items() if k != "local_sample_ids"})
    assert simple["prediction_executed"] and not simple["training_executed"]
    assert "local_attribution" not in simple["receipt"]
    assert "local_model_context" not in simple["receipt"]
    for field in ("predictions", "domain", "target"):
        assert simple["receipt"][field] == loaded[field]
    wrong = deepcopy(query)
    wrong["features"][0]["unit"] = "eV"
    assert "preprocessing_mismatch" in ml(wrong)["message"]
    assert "artifact_digest_mismatch" in ml(dict(query, expected_sha256="0" * 64))["message"]
    assert "prediction_dataset_version_mismatch" in ml(dict(query, expected_dataset_sha256="0" * 64))["message"]
    link = project / "link.json"
    link.symlink_to(path)
    blocked = ml(dict(query, artifact=dict(saved, receipt_path=str(link))))
    assert blocked["status"] == "BLOCK" and not blocked.get("prediction_executed")
    query["cache_policy"] = "use"
    for policy, status in (("use", "miss"), ("use", "hit"), ("refresh", "refreshed"),
                           ("discard", "discarded"), ("use", "miss")):
        checked = ml(dict(query, cache_policy=policy))["receipt"]
        assert checked["reopened_training"]["snapshot_cache_status"] == status
        for field in ("predictions", "domain", "local_attribution"):
            assert checked[field] == direct[field]
    assert "artifact_digest_mismatch" in ml(dict(query, expected_sha256="0" * 64))["message"]
    second = project / "copy.json"
    second.write_bytes(content)
    copied = ml(dict(query, artifact=dict(saved, receipt_path=str(second))))["receipt"]
    assert copied["reopened_training"]["snapshot_cache_status"] == "miss"
    assert ml(dict(query, artifact=dict(saved, receipt_path=str(link))))["status"] == "BLOCK"
    changed = deepcopy(fit)
    changed["request"]["rows"][0]["label"] += 1
    path.write_text(json.dumps(changed))
    assert "saved_regression_file_digest_mismatch" in ml(query)["message"]
    saved["expected_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert "saved_regression_training_request_mismatch" in ml(query)["message"]
    path.write_bytes(content[:-1] + b', "request": {}}')
    saved["expected_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert "invalid_saved_regression_json" in ml(query)["message"]


def test_reopen_after_partial_matrix_feedback_preserves_selected_and_held_out(reopened: Reopened) -> None:
    project, ml, _ = reopened
    training_input, query, previous = _same_pool(ml)
    result = ml(training_input)
    updated = result["receipt"]
    options = dict(updated["next_round"]["parameters"], rows=query["acquisition"]["rows"])
    request = dict(query, artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"],
                   acquisition=options, local_sample_ids=["s17", "s18"])
    baseline = ml(request)["receipt"]
    path = project / "after-feedback.json"
    path.write_text(json.dumps(result))
    request["artifact"] = dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    replay = ml(request)["receipt"]
    meta = replay.pop("reopened_training")
    assert meta["partitions"]["train"]["count"] == 5
    assert replay == baseline
    local = {row["sample_id"]: row for row in replay["local_attribution"]}
    assert local["s18"]["held_out_category"] == "Cu"
    assert "held_out_category" not in local["s17"]
    assert replay["acquisition"]["excluded"]["linked_to_seen_or_holdout_family"] == 1
    assert local["s17"]["acquisition_decision"]["linked_sample_id"] == "s18"
    assert local["s17"]["acquisition_decision"]["reason"] == "linked_to_seen_or_holdout_family"
    assert local["s18"]["acquisition_decision"]["reason"] == "holdout_category_or_missing"
    assert not any("score" in r["acquisition_decision"] for r in local.values())
    selected = {row["sample_id"] for row in replay["acquisition"]["selected"]}
    assert selected and selected.isdisjoint(row["sample_id"] for row in previous["selected"])
    updated["dataset_version"]["partitions"]["train"]["count"] += 1
    path.write_text(json.dumps(result))
    request["artifact"]["expected_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert "saved_regression_dataset_version_mismatch" in ml(request)["message"]


def test_local_selection_decisions_match_actual_batch_not_training_contributions(reopened: Reopened) -> None:
    _, ml, _ = reopened
    _, query, plan = _same_pool(ml)
    ids = list(reversed(query["feature_matrix"]["samples"]))

    def inspect(settings: JsonDict) -> tuple[JsonDict, JsonDict]:
        report = ml(dict(query, acquisition=settings, local_sample_ids=ids, compact=True))
        assert "receipt" in report and not report["training_executed"]
        receipt = report["receipt"]
        return receipt["acquisition"], {r["sample_id"]: r["acquisition_decision"] for r in receipt["local_attribution"]}

    settings = query["acquisition"]
    replay, trace = inspect(settings)
    assert replay == plan
    assert list(trace) == ids
    assert trace["s16"]["reason"] == "excluded_candidate"
    remaining, = [key for key in ids if trace[key]["reason"] == "count_reached"]
    assert trace[remaining]["chosen_sample_id"] == plan["selected"][-1]["sample_id"]
    for step, selected in enumerate(plan["selected"], 1):
        decision = trace[selected["sample_id"]]
        assert decision["status"] == "selected" and decision["step"] == step
        assert decision["budget_before"] == settings["budget"] - step + 1
        weight = decision["diversity_weight"]
        priority = decision["tree_std"] / decision["spread_normalizer"]
        assert selected["acquisition_score"] == decision["score"]
        assert decision["score"] == pytest.approx((1-weight)*priority + weight*decision["diversity"])
    _, manual = inspect(dict(settings, manual_sample_ids=[remaining]))
    assert manual[remaining]["reason"] == "manual_choice" and "score" not in manual[remaining]
    assert manual[plan["selected"][0]["sample_id"]]["reason"] == "not_requested"
    pareto, traced = inspect(dict(settings, selection_mode="pareto", budget=1,
                                  objectives={"prediction": "minimize", "tree_std": "maximize"}))
    chosen, = pareto["selected"]
    assert traced[chosen["sample_id"]]["pareto_rank"] == chosen["pareto_rank"]
    assert any(r["reason"] == "remaining_budget" for r in traced.values())


def test_project_candidate_table_checks_complete_pool_before_paging(reopened: Reopened) -> None:
    import csv

    project, ml, fit = reopened
    original = _query(fit)
    training = fit["request"]["rows"]
    parent = next(r["parent_id"] for r in training if r["split"] == "train")
    test = next(r["parent_id"] for r in training if r["split"] == "test")
    rows = [
        dict(sample_id=key, parent_id=p, material_id=material, rotation_group=f"new-rot-{i}",
             constant=1., index=value, odd=1., constant_unit="1", index_unit="1", odd_unit="1")
        for i, (key, p, material, value) in enumerate((
            ("near", parent, "material-near", 1.),
            ("far", "new-parent", "material-far", 32.),
            ("unknown-origin", "", "", 2.),
            ("bridged", "new-bridge", "material-near", 3.),
            ("test-relative", test, "material-test", 1.),
        ))
    ]
    saved = project / "candidate-model.json"
    saved.write_text(json.dumps(fit))
    path = project / "pool.csv"
    query = dict(
        original, page_size=3, cache_policy="use",
        artifact=dict(receipt_path=str(saved), expected_file_sha256=hashlib.sha256(saved.read_bytes()).hexdigest()),
        candidates=dict(csv_path=str(path), target=fit["request"]["target"]),
    )

    def write() -> None:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(rows[0], reverse=True))
            writer.writeheader()
            writer.writerows(rows)
        query["candidates"]["expected_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    write()
    direct = ml(dict(original, candidates=[
        dict(sample_id=row["sample_id"], values=[row["constant"], row["index"], row["odd"]]) for row in rows
    ]))["receipt"]
    result = ml(query)
    assert "receipt" in result, str(result)[:500]
    assert result["prediction_executed"] and not result["training_executed"]
    report = result["receipt"]
    assert report["predictions"] == direct["predictions"][:3]
    assert report["domain"] == direct["domain"][:3]
    assert report["local_attribution"] == direct["local_attribution"]
    first, second, unknown = report["candidate_table"]["records"]
    assert first["parent_scope"] == "training_parent" and first["training_family_overlap"]
    assert second["parent_scope"] == "unseen_parent" and second["training_family_overlap"] is False
    assert unknown["parent_scope"] == "unknown" and unknown["training_family_overlap"] is None
    tail = ml(dict(query, page_offset=3, expected_pool_sha256=report["page"]["pool_sha256"]))["receipt"]
    assert tail["predictions"] == direct["predictions"][3:]
    bridged, held = tail["candidate_table"]["records"]
    assert bridged["parent_scope"] == "unseen_parent" and bridged["training_family_overlap"]
    assert held["parent_scope"] == "held_out_parent" and held["linked_partitions"] == ["test"]
    assert report["candidate_table"]["records_sha256"] == digest([first, second, unknown, bridged, held])
    exported = ml(dict(
        query, page_offset=3, candidates=dict(query["candidates"], export_format="csv"),
    ))["receipt"]["candidate_table"]["export"]
    entries = list(csv.DictReader(exported["content"].splitlines()))
    assert [(r["sample_id"], r["csv_record_number"]) for r in entries] == [
        ("id:bridged", "5"), ("id:test-relative", "6"),
    ]
    assert entries[-1]["parent_scope"] == "held_out_parent"
    # An off-page family change can alter eligibility without moving a single prediction.
    old = report["page"]
    rows[-1]["parent_id"] = "replacement-family"
    write()
    for policy in ("use", "bypass"):
        stale = ml(dict(query, page_offset=3, expected_pool_sha256=old["pool_sha256"], cache_policy=policy))
        assert "prediction_pool_digest_mismatch" in stale.get("message", ""), str(stale)[:200]
    refreshed = ml(query)["receipt"]["page"]
    assert refreshed["pool_sha256"] != old["pool_sha256"]
    assert refreshed["analysis_sha256"] != old["analysis_sha256"]
    assert refreshed["prediction_sha256"] == old["prediction_sha256"]
    bad = deepcopy(query)
    bad["candidates"]["target"]["unit"] = "kJ/mol"
    assert "candidate_csv_feature_or_target_mismatch" in ml(bad)["message"]
    bad = deepcopy(query)
    bad["features"][0]["source"] = "other"
    assert "candidate_csv_feature_or_target_mismatch" in ml(bad)["message"]
    path.write_bytes(path.read_bytes() + b"\n")
    assert "grouped_csv_digest_mismatch" in ml(query)["message"]
    rows[-1]["index_unit"] = "eV"
    write()
    assert "grouped_csv_unit_mismatch" in ml(query)["message"]
    rows[-1].update(index_unit="1", sample_id=training[0]["sample_id"])
    write()
    assert "candidate_csv_repeated_identity" in ml(query)["message"]


def test_saved_feedback_round_error_change_on_fixed_test_without_refitting(reopened: Reopened) -> None:
    import csv
    import io

    project, ml, _ = reopened
    prior: JsonDict = {}

    def record(request: JsonDict) -> JsonDict:
        response = ml(request)
        if request["operation"] == "matrix_regression_v1":
            prior.update(response["receipt"])
        return response

    def save(name: str, data: JsonDict) -> JsonDict:
        path = project / f"{name}.json"
        path.write_text(json.dumps(data))
        return dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    training_input, _, plan = _same_pool(record)
    current = ml(training_input)["receipt"]
    options = dict(operation="grouped_parity_v1", scope="independent_test", export_format="csv",
                   compare_to=save("before", prior), **save("after", current))
    assert "parity_incompatible" in ml(options)["message"]
    options.update(feedback_round=True)
    output = ml(options)
    assert output["status"] == "ok", str(output)[:400]
    result = output["receipt"]
    assert not output["training_executed"] and not result["inference_executed"]
    comparison = result["feedback_round"]
    assert comparison["plan_sha256"] == plan["plan_sha256"]
    assert comparison["completed"] == [plan["selected"][0]["sample_id"]]
    assert (comparison["training_rows_before"], comparison["training_rows_after"]) == (4, 5)
    assert comparison["group_mae_change"] == pytest.approx(
        current["test_group_validation"]["group_mae"] - prior["test_group_validation"]["group_mae"]
    )
    table = list(csv.DictReader(io.StringIO(result["export"]["content"])))
    assert {r["sample_id"] for r in table} == {"s7", "s8"}
    assert all(float(r["training_median"]) != float(r["comparison_training_median"]) for r in table)
    assert "requires_independent_test" in ml(dict(options, scope="out_of_fold"))["message"]
    bad = deepcopy(current)
    bad["matrix"]["feedback"]["previous_artifact_sha256"] = "f" * 64
    assert "wrong_parent" in ml(dict(options, **save("stale", bad)))["message"]
    bad = deepcopy(current)
    bad["next_round"]["previous_plan_sha256"] = "b" * 64
    assert "wrong_plan" in ml(dict(options, **save("old-plan", bad)))["message"]
    bad = deepcopy(current)
    bad["matrix"]["feedback"]["completed"].append(plan["selected"][1]["sample_id"])
    assert "not_training_append" in ml(dict(options, **save("pending", bad)))["message"]
    bad = deepcopy(prior)
    bad["artifact"]["training_median"] += 10
    assert "requires_bound" in ml(dict(options, compare_to=save("other-model", bad)))["message"]


def test_review_candidate_sources_and_training_neighbors_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv
    import io

    root = tmp_path
    data = _training()
    paths = []
    for i in (1, 2, 3):
        path = root / f"local-path-{i}.vasp"
        path.write_text(
            f"example\n1\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\nSelective dynamics\nDirect\n0 0 0 F F F\n.{i} .2 .3 T T T\n"
        )
        paths.append(path)
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    data["rows"][0]["structure_sha256"] = hashes[0]
    # Independent check against the geometry key used by the static-XML table.
    metric = [[16., 0., 0.], [0., 16., 0.], [0., 0., 16.]]
    payload = dict(cell_metric=metric, sites=[["Fe", 0., 0., 0.], ["O", .2, .2, .3]])
    data["rows"][-1]["structure_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    table = root / "inspect.csv"
    rows = [dict(
        sample_id=f"00{i}", parent_id=f"p{i}", material_id=f"m{i}", rotation_group=f"r{i}",
        poscar_path=path.name, poscar_sha256=hashes[i], reference="clean+O", settings_hash="pbe-450",
        constant=1., constant_unit="1", index=idx, index_unit="1", odd=1., odd_unit="1",
    ) for i, (path, idx) in enumerate(zip(paths, (1., 7., 2.), strict=True))]
    with _server(root) as ml:
        fit = ml(data)["receipt"]
        saved = root / "forest.json"
        saved.write_text(json.dumps(fit))
        pool: JsonDict = dict(csv_path=str(table), target=data["target"], export_format="csv")
        query = dict(
            operation="predict_grouped_v1", artifact=dict(
                receipt_path=str(saved), expected_file_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
            ), expected_sha256=fit["artifact_sha256"], features=data["features"], candidates=pool, cache_policy="use",
            interval_policy="supported_only",
        )

        def write() -> None:
            with table.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            pool["expected_file_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()

        write()
        before = ml(query)
        assert "receipt" in before, str(before.get("message"))[:350]
        pool["review_sample_ids"] = ["001", "000"]
        out = ml(query)
        assert before["prediction_executed"] and not out["training_executed"]
        assert not out["prediction_executed"] and out["receipt"]["cache_status"] == "hit"
        report = out["receipt"]
        assert report["predictions"] == before["receipt"]["predictions"]
        table_data = report["candidate_table"]
        assert [r["linked_partitions"] for r in table_data["records"]] == [["train"], ["test"], []]
        assert "known_structure" in report["predictions"][1]["interval_evidence"]["reasons"]
        assert table_data["records"][0]["training_family_overlap"]
        exported = table_data["export"]["content"]
        assert "local-path" not in exported and str(root) not in exported
        exported_row = list(csv.DictReader(io.StringIO(exported)))[1]
        assert exported_row["poscar_sha256"] == "sha256:" + hashes[1]
        assert exported_row["structure_fingerprint"] == "sha256:" + data["rows"][-1]["structure_sha256"]
        held, near = table_data["review"]
        assert held["sample_id"] == "001" and held["values"] == [1., 7., 1.]
        assert held["structure"]["poscar_path"] == paths[1].name and held["structure"]["fixed_atoms_1based"] == [1]
        assert held["nearest_distance"] == pytest.approx(report["domain"][1]["nearest_distance"])
        assert held["nearest_training"][0]["sample_id"] == data["rows"][3]["sample_id"]
        assert held["nearest_training"][0]["label"] == 6.
        assert near["nearest_distance"] == 0 and near["nearest_training"][0]["label"] == 4.
        assert near["training_median"] == 3.
        page = ml(dict(query, page_size=1))["receipt"]["candidate_table"]
        assert page["review"] == table_data["review"] and len(page["records"]) == 1
        pool["review_sample_ids"] = ["missing"]
        assert "review_sample" in ml(query)["message"]
        # Many records can reuse an attachment. Check each distinct
        # file, including off-page aliases, but parse each only once.
        from unittest.mock import patch

        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
        from servers.ml_train import ml_train_evaluate_predictions
        from servers.structure_poscar import parse_poscar

        alias = root / "renamed.vasp"
        alias.write_text(paths[0].read_text().replace("example", "different title"))
        rows.append(dict(rows[0], sample_id="other", poscar_path=alias.name, parent_id="another",
                         material_id="alt", rotation_group="alt", poscar_sha256=hashlib.sha256(alias.read_bytes()).hexdigest()))
        rows.extend(dict(rows[0], sample_id=f"site-{i}", poscar_path=str(paths[0])) for i in range(48))
        pool.update(review_sample_ids=["other", "site-47"], review_only=True)
        write()
        with patch("servers.structure_poscar.parse_poscar", wraps=parse_poscar) as reader:
            direct = ml_train_evaluate_predictions(dict(project_root=str(root), request=query))
            assert reader.call_count == len(paths) + 1
        repeated = ml(query)["receipt"]["candidate_table"]
        assert repeated == direct["receipt"]["candidate_table"]
        assert [r["structure_partitions"] for r in repeated["records"]] == [["train"], ["train"]]
        assert repeated["review"][1]["structure"]["poscar_path"] == str(paths[0])
        rows[9]["poscar_sha256"] = hashes[1]
        write()
        assert "poscar_digest_mismatch" in ml(query)["message"]
        del rows[3:]
        pool["review_sample_ids"] = ["001"]
        rows[0]["settings_hash"] = "other-method"
        write()
        assert "context_mismatch" in ml(query)["message"]
        rows[0]["settings_hash"] = "pbe-450"
        write()
        paths[1].write_text(paths[2].read_text())
        assert "poscar_digest_mismatch" in ml(query)["message"]


def test_find_saved_candidate_review_and_return_only_requested_ids(tmp_path: Path) -> None:
    import csv
    import io

    queries = ("稀疏多目标", "区间", "已有模型", "重开模型", "保存的随机森林", "已保存模型 候选预测", "分组留出 最差样本", "候选 结构 复核")
    with _server(tmp_path, queries=queries) as ml:
        fit = ml(_training())["receipt"]
        path = tmp_path / "forest.json"
        path.write_text(json.dumps(fit))
        table = tmp_path / "candidates.csv"
        table.write_text(
            "sample_id,index,index_unit,constant,constant_unit,odd,odd_unit,parent_id,material_id,rotation_group\n"
            + "".join(f"{i:04d},{i*.03},1,1,1,{i%2},1,p{i},m{i},r{i}\n" for i in range(500))
        )
        query = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions",
            case="review-saved-candidates", reference="workflows.md",
        )["request"]
        query.update(
            expected_sha256=fit["artifact_sha256"],
            artifact=dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        )
        pool = query["candidates"]
        pool.update(csv_path=str(table), expected_file_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
        default = dict(query, candidates=dict(pool, review_only=False))
        full = ml(default)["receipt"]
        first = ml(dict(default, page_size=2))["receipt"]
        query["expected_pool_sha256"] = first["page"]["pool_sha256"]
        reviewed = ml(query)
        assert not reviewed["prediction_executed"] and not reviewed["training_executed"]
        short = reviewed["receipt"]
        assert short["cache_status"] == "hit"
        assert len(json.dumps(short)) * 20 < len(json.dumps(full))
        assert [r["sample_id"] for r in short["candidate_table"]["records"]] == ["0499", "0003"]
        for field in ("predictions", "domain"):
            assert short[field] == [full[field][499], full[field][3]]
        assert short["candidate_table"]["review"] == full["candidate_table"]["review"]
        assert short["candidate_table"]["records_sha256"] == full["candidate_table"]["records_sha256"]
        table_data = ml(dict(query, candidates=dict(pool, export_format="csv")))["receipt"]["candidate_table"]
        compact = ml(dict(query, compact=True, candidates=dict(pool, export_format="csv")))
        assert not compact["prediction_executed"] and compact["receipt"]["cache_status"] == "hit"
        small = compact["receipt"]["candidate_table"]
        assert small["review"] == table_data["review"] and small["export"] == dict(table_data["export"], rows=2)
        records = list(csv.DictReader(io.StringIO(table_data["export"]["content"])))
        assert [(r["sample_id"], r["csv_record_number"]) for r in records] == [("id:0499", "501"), ("id:0003", "5")]


def test_discover_sparse_adsorption_completion_without_server(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_router_helpers import load_chem_mcp_server

    router = load_chem_mcp_server()

    def find(query):
        result = router.chem_compute_list_tools(dict(query=query, detail="index", execution_mode="assist"))
        assert result["status"] == "ok"
        return {row["name"]: row["description"] for row in result["tools"]}

    tool = "ml_train_evaluate_predictions"
    for query in ("陌生金属先测哪些吸附能?", "中间体缺数据,晶面怎么补算?"):
        summary = find(query)[tool]
        assert "sparse_multiobjective_v1" in summary and "预算" in summary
    for query in ("吸附能模型换个新金属还能用吗?", "留一金属交叉验证", "同种金属不同晶面算不算独立验证?"):
        found = find(query)
        assert next(iter(found)) == tool
        assert all(x in found[tool] for x in ("按金属分组", "element_transfer", "sparse_multiobjective_v1"))
    assert next(iter(find("VASP 吸附能预测 留出金属"))) == tool
    assert tool not in find("金属材料的声子频率怎么求?")
