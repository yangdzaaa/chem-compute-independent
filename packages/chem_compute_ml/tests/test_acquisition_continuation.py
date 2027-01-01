"""Next-round handoff through ml_train_evaluate_predictions, without submitting work."""

import csv
import hashlib
import io
import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from importlib import import_module
from itertools import count
from pathlib import Path
from unittest import mock

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from packages.chem_compute_ml.tests import test_multiobjective_support as joint
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke, _query, matrix
from packages.chem_compute_ml.tests.test_regression_chain import call as call

from chem_compute_ml import matrix_regression

_inputs: Callable[..., JsonDict] = joint._inputs
_selection: Callable[..., JsonDict] = joint._selection


def _same_pool(call: Invoke) -> tuple[JsonDict, JsonDict, JsonDict]:
    fit, query = _query(call)
    pool = query["feature_matrix"] = matrix(10, 9, 10)
    rows = [
        dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key,
             element="Fe", species="O", cost=1)
        for key in pool["samples"]
    ]
    rows[-1].update(element="Cu", parent_id=rows[-2]["parent_id"])
    query["acquisition"].update(rows=rows, count=5, budget=8, exclude_candidates=["s16"])
    plan = call(query)["receipt"]["acquisition"]
    completed, failed, running, disputed, _ = plan["selected"]
    label = {k: completed[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    fit["additional_batches"] = [dict(feature_matrix=pool, labels=[dict(fit["labels"][0], **label)])]
    fit["feedback"] = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"], next_round={},
        outcomes=[
            dict(sample_id=row["sample_id"], status=status)
            for row, status in ((failed, "failed"), (running, "running"), (disputed, "disputed"))
        ],
    )
    return fit, query, plan


def test_carry_statuses_and_cost_through_same_pool_reentry(call: Invoke) -> None:
    fit, query, plan = _same_pool(call)
    updated = call(fit)["receipt"]
    handoff = updated["next_round"]
    assert handoff == call(fit)["receipt"]["next_round"]
    assert handoff["status"] == "ready"
    assert handoff["remaining_budget"] == 3 and handoff["previous_planned_cost"] == 5
    assert handoff["open_by_plan"] == {plan["plan_sha256"]: {"delta_E": {
        "running": [plan["selected"][2]["sample_id"]],
        "disputed": [plan["selected"][3]["sample_id"]],
        "unreported": [plan["selected"][4]["sample_id"]],
    }}}
    assert handoff["model_sha256"] != query["expected_sha256"]
    selected = {row["sample_id"] for row in plan["selected"]}
    params = handoff["parameters"]
    assert set(params["exclude_candidates"]) == selected | {"s16"}
    retry = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]))
    assert "continuation_model_pool_or_parameters_mismatch" in call(retry)["message"]
    retry.update(artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"])
    second = call(retry)["receipt"]["acquisition"]
    expected = set(query["feature_matrix"]["samples"]) - selected - {"s16", "s17", "s18"}
    assert len(expected) == second["cost"] == 1
    assert {row["sample_id"] for row in second["selected"]} == set(second["random_baseline"]["selected"]) == expected
    assert second["excluded"]["holdout_category_or_missing"] == 1
    assert second["excluded"]["linked_to_seen_or_holdout_family"] == 1
    changes: tuple[JsonDict, ...] = ({"budget": 4}, {"exclude_candidates": []})
    for patch in changes:
        changed = dict(retry["acquisition"], **patch)
        assert "continuation_model_pool_or_parameters_mismatch" in call(dict(retry, acquisition=changed))["message"]
    row = retry["acquisition"]["rows"][-1]
    row["cost"] = 2
    assert "continuation_model_pool_or_parameters_mismatch" in call(retry)["message"]
    row["cost"] = 1

    last = dict(
        previous=fit["feedback"], plan=second, expected_plan_sha256=second["plan_sha256"], new_batches=0,
        outcomes=[dict(sample_id=next(iter(expected)), status="running")],
        next_round={"retry_failed": handoff["retryable_failed"], "count": 1},
    )
    continued = call(dict(fit, feedback=last))["receipt"]
    result = continued["next_round"]
    assert result["remaining_budget"] == 2
    assert result["released"] == [plan["selected"][1]["sample_id"]]
    again = dict(retry, acquisition=dict(result["parameters"], rows=query["acquisition"]["rows"]))
    third = call(again)["receipt"]["acquisition"]
    assert [row["sample_id"] for row in third["selected"]] == result["released"]
    altered = deepcopy(last)
    altered["previous"]["outcomes"][0]["status"] = "running"
    assert "previous_feedback_mismatch" in call(dict(fit, feedback=altered))["message"]

    # Repartition the initial training rows, then replay a partial label, a
    # status-only round and a completed retry. Never skip the old bindings.
    choice = third["selected"][0]
    identity = {key: choice[key] for key in (
        "sample_id", "task_id", "source_sha256", "material_id", "parent_id", "rotation_group",
    )}
    label = dict(fit["labels"][0], **identity)
    fit.update(
        feedback=dict(plan=third, expected_plan_sha256=third["plan_sha256"], previous=last),
        feature_matrix=matrix(0, 4, 0), labels=fit["labels"][:4],
        additional_batches=[
            dict(feature_matrix=matrix(4, 5, 0), labels=fit["labels"][4:]),
            *fit["additional_batches"], dict(feature_matrix=query["feature_matrix"], labels=[label]),
        ],
    )
    with mock.patch.object(matrix_regression, "electronic_features", wraps=matrix_regression.electronic_features) as read:
        full = call(fit)["receipt"]
    replay = full["matrix"]
    assert read.call_count == len(fit["additional_batches"]) + 1
    assert replay["feedback"]["partial_from"] == 1
    assert replay["feedback"]["completed"] == [choice["sample_id"]]
    assert len(replay["trainable_samples"]) == 11
    reuse = updated["matrix"]["feedback"]["descriptor_inputs"]["0"]
    batches = fit["additional_batches"]
    batches[-1] = dict(reuse, labels=[label])
    assert call(fit)["receipt"] == full
    explanation = call(dict(
        operation="feature_explanation_v1", regression=fit, regression_receipt=full,
        expected_regression_receipt_sha256=digest(full), expected_artifact_sha256=full["artifact_sha256"],
        scope="training", replay_model=True,
    ))
    assert explanation["receipt"]["portable_replay"]["rows"] == 11
    batches[1]["feature_matrix"]["provenance"][0]["path"] = "changed.xml"
    assert "missing_prior_feedback_descriptors_for_target" in call(fit)["message"]
    batches[1]["feature_matrix"]["provenance"][0]["path"] = "s10.xml"
    fit["additional_batches"][1]["labels"][0]["parent_id"] = "wrong"
    assert "acquisition_feedback_source_or_split_mismatch" in call(fit)["message"]


def test_refresh_is_inclusive_and_invalid_retry_does_not_discard_labels(call: Invoke) -> None:
    fit, query, plan = _same_pool(call)
    options = fit["feedback"]["next_round"]
    ledger = options["budget"] = {"cost_unit": "job", "total": 11, "spent": 6, "reserved": 3}
    updated = call(fit)["receipt"]
    assert updated["next_round"]["remaining_budget"] == 2
    completed, failed, running, disputed, pending = plan["selected"]
    for row in (completed, running, disputed, pending):
        options["retry_failed"] = [row["sample_id"]]
        blocked = call(fit)["receipt"]
        assert blocked["artifact_sha256"] == updated["artifact_sha256"]
        assert blocked["next_round"]["parameters"] is None
        assert blocked["next_round"]["reason"] == "retry_requires_all_failed"
    options.update(retry_failed=[failed["sample_id"]], count=2)
    next_input = call(fit)["receipt"]["next_round"]
    assert next_input["remaining_budget"] == 2
    params = next_input["parameters"]
    assert params["count"] == params["budget"] == 2
    retry = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]),
                 artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"])
    assert call(retry)["receipt"]["acquisition"]["cost"] == 2
    ledger["cost_unit"] = "GPU-minute"
    assert call(fit)["receipt"]["next_round"]["reason"] == "cost_unit_mismatch"
    ledger.update(cost_unit="job", reserved=6)
    stop = call(fit)["receipt"]["next_round"]
    assert stop["status"] == "budget_exhausted" and stop["parameters"] is None


@pytest.fixture(scope="module")
def workflow(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Invoke, Invoke, Invoke]]:
    project = str(tmp_path_factory.mktemp("same-pool"))
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": project, "CHEM_COMPUTE_EVIDENCE_ROOT": project,
    })
    seq = count(2)
    tool = "ml_train_evaluate_predictions"

    def route(body: JsonDict) -> JsonDict:
        response = call_mcp_tool(server, "chem_compute_call_tool", dict(body, execution_mode="assist"), next(seq))
        assert isinstance(response.get("result"), dict), str(response)[:500]
        result: JsonDict = response["result"]
        return result

    def invoke(request: JsonDict) -> JsonDict:
        result = route({
            "server": "ml-train", "tool": tool, "execution_mode": "assist",
            "arguments": {"project_root": project, "request": request},
        })
        assert not result["runner_dispatch_permitted"] and not result["side_effects_executed"]
        return result

    def descriptors(request: JsonDict) -> JsonDict:
        output = route({
            "server": "electronic-post", "tool": "sumo_band_dos_render", "execution_mode": "assist",
            "arguments": request,
        })
        assert "feature_matrix" in output, str(output)[:300]
        return {k: output[k] for k in ("feature_matrix", "dataset", "adsorption_study") if k in output}

    try:
        initialize_mcp(server)
        assert {"ml-train", "electronic-post", "structure", "vasp"} <= set(call_mcp_tool(
            server, "chem_compute_list_servers", {"compact": True}, next(seq),
        )["servers"])
        post = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, next(seq))
        assert "dos_batch" in str(post["tools"])
        previews = call_mcp_tool(server, "chem_compute_list_tools", {
            "selections": {"structure": ["structure_prepare_canonical_package"],
                           "vasp": ["vasp_input_bundle_compile"]}, "detail": "full",
        }, next(seq))
        assert "expected_structure_sha256" in str(previews["tools"])
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "ml-train", "tool": tool, "detail": "full",
        }, next(seq))["tools"][0]["inputSchema"]
        assert "selection_structures" in schema["properties"]
        assert "additional_sources" in schema["properties"]["selection_structures"]["properties"]
        assert "SelectionSource" in schema["$defs"]
        assert "sissopp_inspection" in schema["properties"]
        assert "energy_contrast" in str(schema["properties"]["request"])
        assert "SavedElectronicRegression" in str(schema["properties"]["request"])
        schema = schema["$defs"]
        assert "review_csv" in str(schema["Acquisition"]["properties"]["rows"])
        assert "SavedPrediction" in str(schema["AcquisitionFeedback"]["properties"]["plan"])
        for name in ("AcquisitionFeedback", "MultiobjectiveFeedback"):
            assert "next_round" in schema[name]["properties"]
        assert "completed_from_study" in str(schema["MatrixDescriptorBatch"]["properties"]["labels"])
        assert "reuse_descriptors_sha256" in schema["ReusedMatrixBatch"]["properties"]
        for name in ("Acquisition", "MultiobjectiveSelection"):
            assert "continuation" in schema[name]["properties"]
            assert schema[name]["properties"]["manual_sample_ids"]["minItems"] == 1
        yield Path(project), invoke, descriptors, route
    finally:
        server.terminate()
        server.wait(timeout=10)


@pytest.fixture
def rpc(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> Invoke:
    return workflow[1]


def test_same_pool_example_against_real_schema(rpc: Invoke) -> None:
    sample = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="matrix-next-round",
    )["request"]
    fit, query = _query(rpc)
    plan = rpc(query)["receipt"]["acquisition"]
    sample.update(feature_matrix=fit["feature_matrix"], labels=fit["labels"])
    feedback = sample["feedback"]
    feedback.update(plan=plan, expected_plan_sha256=plan["plan_sha256"])
    for outcome, row in zip(feedback["outcomes"], plan["selected"], strict=True):
        outcome["sample_id"] = row["sample_id"]
    updated = rpc(sample)["receipt"]
    assert updated["artifact_sha256"] == query["expected_sha256"]
    handoff = updated["next_round"]
    assert handoff["remaining_budget"] == 2 and handoff["status"] == "ready"
    params = handoff["parameters"]
    assert params["budget"] == 2 and params["count"] == 1
    again = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]))
    next_plan = rpc(again)["receipt"]["acquisition"]
    assert len(next_plan["selected"]) == 1
    assert next_plan["selected"][0]["sample_id"] not in params["exclude_candidates"]
    feedback["next_round"] = {}
    stop = rpc(sample)["receipt"]["next_round"]
    assert stop["open_by_plan"] == {plan["plan_sha256"]: {
        "delta_E": {"running": [plan["selected"][0]["sample_id"]]},
    }}
    assert stop["status"] == "budget_exhausted" and stop["parameters"] is None


def test_joint_failures_charge_once_and_retry_only_unobserved_failed_candidates(rpc: Invoke) -> None:
    fit = _inputs(small=False)
    initial = rpc(fit)["receipt"]
    query = _selection(initial, offset=0)
    query["selection"].update(count=3, budget=9)
    plan = rpc(query)["receipt"]["plan"]
    complete, failed, running = plan["selected"]
    charge = fit["targets"][1]
    identity = {k: complete[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    charge["additional_batches"] = [dict(
        feature_matrix=query["feature_matrix"], labels=[dict(charge["labels"][0], **identity)],
    )]
    options = {"retry_failed": [failed["sample_id"]]}
    fit["feedback"] = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches={"charge_transfer": 1},
        outcomes=dict(
            energy=[dict(sample_id=r["sample_id"], status="failed") for r in plan["selected"]],
            charge_transfer=[dict(sample_id=failed["sample_id"], status="failed"),
                             dict(sample_id=running["sample_id"], status="running")],
        ), next_round=options,
    )
    updated = rpc(fit)["receipt"]
    assert updated["bundle"]["holdout_sha256"] == initial["bundle"]["holdout_sha256"]
    handoff = updated["next_round"]
    assert handoff["remaining_budget"] == 3 and handoff["previous_planned_cost"] == 6
    assert handoff["retryable_failed"] == [failed["sample_id"]]
    params = handoff["parameters"]
    assert set(params["exclude_candidates"]) == {complete["sample_id"], running["sample_id"]}
    retry = dict(query, bundle=updated["bundle"], expected_bundle_sha256=updated["bundle_sha256"],
                 selection=dict(params, rows=query["selection"]["rows"]))
    second = rpc(retry)["receipt"]["plan"]
    assert second["cost"] == 2
    assert set(second["pareto_front_ids"]).isdisjoint(params["exclude_candidates"])
    feedback = dict(
        previous=fit["feedback"], plan=second, expected_plan_sha256=second["plan_sha256"],
        outcomes={key: [dict(sample_id=second["selected"][0]["sample_id"], status="disputed")]
                  for key in second["targets"]}, next_round={},
    )
    again = rpc(dict(fit, feedback=feedback))["receipt"]
    assert again["next_round"]["remaining_budget"] == 1
    reuse = updated["targets"]["charge_transfer"]["feedback"]["descriptor_inputs"]["0"]
    # The same sample was in flight only for charge. Never discharge energy as well.
    late = deepcopy(dict(fit, feedback=feedback))
    report = dict(sample_id=running["sample_id"], status="completed")
    late["feedback"]["outcomes"]["charge_transfer"].append(report)
    late["feedback"]["new_batches"] = {"charge_transfer": 1}
    old = dict(charge["labels"][0], **{k: running[k] for k in identity})
    late["targets"][1]["additional_batches"].append(dict(reuse, labels=[old]))
    returned = rpc(late)["receipt"]
    assert returned["next_round"]["remaining_budget"] == 1
    assert returned["next_round"]["open_by_plan"] == {second["plan_sha256"]: {
        key: {"disputed": [second["selected"][0]["sample_id"]]} for key in second["targets"]
    }}
    assert returned["targets"]["charge_transfer"]["feedback"]["late_from_plan"] == {
        running["sample_id"]: plan["plan_sha256"],
    }
    audit = returned["targets"]["charge_transfer"]["feedback"]["forecast_review"]
    observation, = audit["rows"]
    assert audit["unit"] == "1" and observation["plan_sha256"] == plan["plan_sha256"]
    assert observation["primary"]["artifact_sha256"] == initial["bundle"]["models"]["charge_transfer"]["sha256"]
    assert observation["primary"]["prediction"] == plan["selected_predictions"][running["sample_id"]]["charge_transfer"]["prediction"]
    assert "alternative" not in observation and observation["observed"] == old["label"]
    late["feedback"]["outcomes"]["energy"].append(report)
    assert "multiobjective_invalid_target_feedback:energy" in rpc(late)["message"]

    # If the late charge calculation failed instead, both targets are now
    # terminal failures. A fresh retry is still opt-in and incurs a new cost.
    attempt = running["sample_id"]
    settled = deepcopy(feedback)
    settled["outcomes"]["charge_transfer"].append(dict(sample_id=attempt, status="disputed"))
    settled["next_round"] = dict(retry_failed=[attempt], budget=dict(
        total=13, spent=8, reserved=0, cost_unit=plan["cost_unit"],
    ))
    assert rpc(dict(fit, feedback=settled))["receipt"]["next_round"]["reason"] == "retry_requires_all_failed"
    settled["outcomes"]["charge_transfer"][-1]["status"] = "failed"
    recovery = rpc(dict(fit, feedback=settled))["receipt"]["next_round"]
    assert recovery["released"] == [attempt] and recovery["remaining_budget"] == 5
    resubmit = dict(retry, selection=dict(recovery["parameters"], rows=query["selection"]["rows"]))
    third = rpc(resubmit)["receipt"]["plan"]
    assert attempt in [r["sample_id"] for r in third["selected"]]
    in_flight = dict(
        previous=settled, plan=third, expected_plan_sha256=third["plan_sha256"],
        outcomes={key: [dict(sample_id=attempt, status="running")] for key in third["targets"]},
        next_round=dict(retry_failed=[attempt]),
    )
    protected = rpc(dict(fit, feedback=in_flight))["receipt"]["next_round"]
    assert protected["remaining_budget"] == 5 - third["cost"]
    assert protected["reason"] == "retry_requires_all_failed"

    row = second["selected"][0]
    label = dict(charge["labels"][0], **{k: row[k] for k in identity})
    rest = deepcopy(fit)
    rest["feedback"] = dict(
        feedback, new_batches={"charge_transfer": 1}, outcomes={"energy": feedback["outcomes"]["energy"]},
        next_round={"budget": dict(cost_unit=plan["cost_unit"], total=15, spent=6, reserved=2)},
    )
    batches = rest["targets"][1]["additional_batches"]
    batches.append(dict(feature_matrix=query["feature_matrix"], labels=[label]))
    inline = rpc(rest)["receipt"]
    size = len(json.dumps(rest))
    batches[-1] = dict(reuse, labels=[label])
    assert len(json.dumps(rest)) < size
    resumed = rpc(rest)["receipt"]
    assert resumed == inline
    next_query = dict(query, bundle=resumed["bundle"], expected_bundle_sha256=resumed["bundle_sha256"],
                      selection=dict(resumed["next_round"]["parameters"], rows=query["selection"]["rows"]))
    assert rpc(next_query)["receipt"]["plan"]["cost"] <= 7
    batches[-1]["reuse_descriptors_sha256"] = "0" * 64
    assert "missing_prior_feedback_descriptors_for_target" in rpc(rest)["message"]
    for row in (complete, running):
        options["retry_failed"] = [row["sample_id"]]
        assert rpc(fit)["receipt"]["next_round"]["reason"] == "retry_requires_all_failed"


def test_reentry_requires_fresh_time_after_the_appended_measurement(rpc: Invoke) -> None:
    call = rpc
    fit, query = _query(call)
    for label in fit["labels"]:
        label["reference_available_at"] = "2025-07-01T10:00:00Z"
    original = call(fit)["receipt"]
    query.update(artifact=original["artifact"], expected_sha256=original["artifact_sha256"])
    query["acquisition"].update(budget=6, predicted_at="2025-07-03T00:00:00Z", manual_sample_ids=["s12", "s13"])
    plan = call(query)["receipt"]["acquisition"]
    complete = plan["selected"][0]
    identity = {k: complete[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    label = dict(fit["labels"][0], **identity)
    label["reference_available_at"] = "2025-07-05T00:00:00Z"
    fit["additional_batches"] = [dict(feature_matrix=query["feature_matrix"], labels=[label])]
    options: JsonDict = {}
    fit["feedback"] = dict(plan=plan, expected_plan_sha256=plan["plan_sha256"], next_round=options)
    assert call(fit)["receipt"]["next_round"]["reason"] == "fresh_prediction_time_required"
    options.update(predicted_at="2025-07-04T00:00:00Z")
    handoff = call(fit)["receipt"]["next_round"]
    assert handoff["reason"] == "prediction_time_before_training_or_unverified"
    options.update(predicted_at="2025-07-06T00:00:00Z")
    updated = call(fit)["receipt"]
    params = updated["next_round"]["parameters"]
    assert params["predicted_at"] == options["predicted_at"]
    again = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]),
                 artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"])
    second = call(again)["receipt"]["acquisition"]
    assert second["cost"] <= params["budget"]
    # A result may finish before the next selection but reach the project
    # afterwards. It is not a label for a forecast made on the sixth.
    late = plan["selected"][1]
    late_label = dict(label, **{k: late[k] for k in identity})
    fit["feedback"] = dict(previous=fit["feedback"], plan=second, expected_plan_sha256=second["plan_sha256"],
                           outcomes=[dict(sample_id=late["sample_id"], status="completed")])
    fit["additional_batches"].append(dict(feature_matrix=query["feature_matrix"], labels=[late_label]))
    audit = call(fit)["receipt"]["matrix"]["feedback"]["forecast_review"]
    observation, = audit["rows"]
    assert observation["plan_sha256"] == plan["plan_sha256"]
    assert observation["predicted_at"] == "2025-07-03T00:00:00Z"
    late_label["reference_available_at"] = observation["predicted_at"]
    assert "acquisition_feedback_reference_predates_prediction:s13" in call(fit)["message"]


def _review(root: Path, ml: Invoke, fit: JsonDict, query: JsonDict, plan: JsonDict) -> JsonDict:
    path = root / "fit-review.json"
    path.write_text(json.dumps(fit))
    request = deepcopy(query)
    request["artifact"] = dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    settings = request["acquisition"]
    prices = {r["sample_id"]: r for r in settings["rows"]}
    ordered = settings.pop("manual_sample_ids")
    settings["rows"] = "review_csv"
    export = ml(request)
    assert "receipt" in export, str(export)[:500]
    receipt = export["receipt"]
    assert "acquisition" not in receipt
    rows = list(csv.DictReader(io.StringIO(receipt["selection_sheet"]["csv"])))
    sheet = {r["sample_id"][3:]: r for r in rows}
    assert len(sheet) == len(rows) == len(prices)
    for sid, row in sheet.items():
        assert not row["pick"] and row["task_id"] == "id:task" + sid
        row.update(cost="1", prediction=format(float(row["prediction"]), ".12e"))
        for key, value in prices[sid].items():
            if not row[key]:
                row[key] = "id:" + value
    rows = [sheet[key] for key in [*ordered, "5"]]
    for row in rows[:-1]:
        row["pick"] = "X"

    def save() -> None:
        path = root / "review.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=list(reversed(rows[0])))
            writer.writeheader()
            writer.writerows(rows)
        settings["rows"] = dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    save()
    result = ml(request)
    assert "receipt" in result, str(result)[:500]
    picked = result["receipt"]
    assert picked["selection_sheet"]["selected"] == ordered
    assert not picked["selection_sheet"]["submission_requested"]
    assert picked["acquisition"] == plan
    settings["budget"] += 1
    assert "manual_csv_original_record_mismatch" in ml(request)["message"]
    settings["budget"] -= 1
    task = rows[-1]["task_id"]
    rows[-1]["task_id"] = rows[0]["task_id"]
    save()
    assert "manual_csv_original_record_mismatch" in ml(request)["message"]
    rows[-1]["task_id"] = task
    prediction = rows[-1]["prediction"]
    rows[-1]["prediction"] = "1e-400"
    save()
    assert "manual_csv_original_record_mismatch" in ml(request)["message"]
    rows[-1]["prediction"] = prediction
    rows.append(rows[-1])
    save()
    assert "manual_csv_duplicate" in ml(request)["message"]
    rows.pop()
    save()
    return request


@pytest.mark.parametrize("manual", [False, True])
def test_backfill_completed_adsorption_only(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch, manual: bool,
) -> None:
    root, ml, render, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    train = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="adsorption-completed",
    )["request"]
    feedback = train.pop("feedback")
    (back,) = train.pop("additional_batches")
    train.update(render(synthetic.inputs(root)))
    fit = ml(train)["receipt"]
    pool = root / ("manual_pool" if manual else "pool")
    pool.mkdir()
    args = synthetic.inputs(pool)
    rows = []

    def source(key: str, symbols: list[str], energy: int, density: int = 1) -> JsonDict:
        path = pool / (key + ".xml")
        path.write_text(synthetic.xml(symbols, energy, density))
        return dict(id=key, path=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    samples = args["dos_batch"]["samples"]
    for i, (sample, metal) in enumerate(zip(samples, ["Ru", "Rh", "Pd", "Ag"], strict=True), 5):
        key = str(i)
        spec = args["dataset"]["files"].pop(sample["id"])
        pos = pool / sample["evidence"]["structure"]["path"]
        text = pos.read_text().replace(spec["energy"]["material_id"], metal)
        pos.write_text(text.replace(
            "Direct\n0 0 0\n.5 .5 .5", "Selective dynamics\nDirect\n0 0 0 F F F\n.5 .5 .5 T T T",
        ))
        sample.update(source(key, [metal, "H"], -12 - i, i), task_id="task" + key, site_atoms={"unused": [1]})
        spec["adsorption"].update(parent_id=metal, substrate_id=metal)
        spec["energy"].update(clean=source(metal, [metal], -10), material_id=metal,
                              configuration_id="top" + key, rotation_group="rot" + key)
        args["dataset"]["files"][key] = spec
        rows.append(dict(sample_id=key, parent_id=metal, material_id=metal, rotation_group="rot" + key,
                         species="H", cost=1))

    # Candidate DOS already exists. Do not expose clean/reference energies at selection.
    preview = deepcopy(args)
    del preview["dataset"]["study"]
    for spec in preview["dataset"]["files"].values():
        del spec["energy"]
    query = dict(operation="predict_grouped_v1", artifact=fit["artifact"],
                 expected_sha256=fit["artifact_sha256"], **render(preview),
                 acquisition=dict(rows=rows, count=3, diversity_weight=0.5, budget=4, cost_unit="job", outside="explore"))
    if manual:
        # The reviewed prediction page is pinned separately from the priced plan.
        predicted = ml({**{k: v for k, v in query.items() if k != "acquisition"}, "page_size": 4})["receipt"]
        query["expected_pool_sha256"] = predicted["page"]["pool_sha256"]
        query["acquisition"].update(manual_sample_ids=["8", "6", "7"], count=4)
    result = ml(query)
    assert "receipt" in result, str(result)[:500]
    plan = result["receipt"]["acquisition"]
    joint_query = query
    if manual:
        assert plan["method"] == "manual_selection_v1" and plan["cost"] == 3
        assert [r["sample_id"] for r in plan["selected"]] == ["8", "6", "7"]
        assert not any("acquisition_score" in r for r in plan["selected"])
        assert all("tree_std" in r for r in plan["selected_predictions"].values())
        query = _review(root, ml, fit, query, plan)
        review = ml(query)["receipt"]
        plan = review["acquisition"]
        rows = review["selection_sheet"]["priced_rows"]
        assert rows == joint_query["acquisition"]["rows"]
    done, failed, running = [s["sample_id"] for s in plan["selected"]]
    _check_previews(route, root, preview, query, plan, train, joint_query)
    back.update(render(args))
    feedback.update(plan=plan, expected_plan_sha256=plan["plan_sha256"])
    for outcome, row in zip(feedback["outcomes"], plan["selected"], strict=True):
        outcome["sample_id"] = row["sample_id"]
    train.update(additional_batches=[back], feedback=feedback)
    mode = back.pop("labels")
    assert "acquisition_feedback_sample_mismatch" in ml(train)["message"]
    back["labels"] = mode
    refit = ml(train)
    assert "receipt" in refit, str(refit)[:500]
    receipt = refit["receipt"]
    assert receipt["matrix"]["feedback"]["appended"] == [done]
    query.pop("expected_pool_sha256", None)  # A new fit changes this prediction pin.
    assert "manual_sample_ids" not in receipt["next_round"]["parameters"]
    query.update(artifact=receipt["artifact"], expected_sha256=receipt["artifact_sha256"],
                 acquisition=dict(receipt["next_round"]["parameters"], rows=rows))
    next_plan = ml(query)["receipt"]["acquisition"]
    assert {r["sample_id"] for r in next_plan["selected"]} == set("5678") - {done, failed, running}
    _check_late_study(ml, train, query, next_plan)
    study = back["adsorption_study"]
    label = next(r for r in study["ml_handoff"]["labels"] if r["sample_id"] == done)
    back["labels"] = [dict(label, species="H")]
    assert ml(train)["receipt"]["artifact_sha256"] == receipt["artifact_sha256"]
    back["labels"] = mode
    meta = back["dataset"]["sample_metadata"][done]
    observed = meta.pop("ordered_elements")
    assert "missing_adsorption_species_evidence" in ml(train)["message"]
    meta["ordered_elements"] = observed
    next(r for r in study["observations"] if r["sample_id"] == running)["terms_ev"][0] += 1
    assert "adsorption_evidence_mismatch" in ml(train)["message"]


def _check_late_study(ml: Invoke, train: JsonDict, query: JsonDict, plan: JsonDict) -> None:
    original = train["feedback"]
    (study,) = train["additional_batches"]
    first_sha = original["expected_plan_sha256"]
    done, failed, running = [r["sample_id"] for r in original["outcomes"]]
    new = plan["selected"][0]["sample_id"]

    def complete(key: str) -> JsonDict:
        return dict(sample_id=key, status="completed")

    def request(key: str) -> JsonDict:
        outcomes = [complete(key)]
        if key != new:
            outcomes.append(dict(sample_id=new, status="pending"))
        return dict(train, additional_batches=[study, study], feedback=dict(
            plan=plan, expected_plan_sha256=plan["plan_sha256"], previous=original,
            outcomes=outcomes, next_round=dict(
                budget=dict(total=6, spent=3, reserved=1, cost_unit="job"), retry_failed=[failed],
            ),
        ))

    assert "acquisition_feedback_sample_mismatch" in ml(request(failed))["message"]
    committed = []
    for early, late in ((running, new), (new, running)):
        req = request(early)
        second = ml(req)["receipt"]
        info = second["matrix"]["feedback"]
        assert info["appended"] == [early]
        if early == running:
            assert info["late_from_plan"] == {running: first_sha}
        params = second["next_round"]["parameters"]
        assert params["budget"] == 2 and {done, running, new} <= set(params["exclude_candidates"])
        retry = ml(dict(query, artifact=second["artifact"], expected_sha256=second["artifact_sha256"],
                        acquisition=dict(params, rows=query["acquisition"]["rows"])))["receipt"]["acquisition"]
        assert [r["sample_id"] for r in retry["selected"]] == [failed]
        req["feedback"] = dict(plan=retry, expected_plan_sha256=retry["plan_sha256"], previous=req["feedback"],
                               outcomes=[complete(late), dict(sample_id=failed, status="failed")], next_round={})
        req["additional_batches"].append(study)
        third = ml(req)["receipt"]
        assert third["next_round"]["remaining_budget"] == 1
        assert third["next_round"]["open_by_plan"] == {}
        assert third["matrix"]["feedback"]["late_from_plan"] == {
            late: first_sha if late == running else plan["plan_sha256"],
        }
        rows = {r["sample_id"]: r for r in third["request"]["rows"]}
        assert set(rows) == {"1", "2", "3", "4", done, running, new}
        committed.append(rows)
        req["feedback"]["outcomes"][0] = complete(early)
        assert "acquisition_feedback_sample_mismatch" in ml(req)["message"]
    assert committed[0] == committed[1]


def _saved_first_choice(
    project: Path, route: Invoke, dos: JsonDict, body: JsonDict, plan: JsonDict,
) -> JsonDict:
    # The actual electronic result retains POSCAR hashes, not its path map.
    source = dict(server="electronic-post", tool="sumo_band_dos_render", arguments=dos)
    result = route(source)
    saved = project / "candidate-result.json"
    saved.write_text(json.dumps(result))
    path = project / "candidate-request.json"
    path.write_text(json.dumps(source))
    request_bytes = path.read_bytes()
    light = deepcopy(body)
    inputs = light["arguments"]["request"]
    inputs["feature_matrix"] = dict(
        receipt_path=str(saved), expected_file_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
    )
    del inputs["dataset"]
    options = light["arguments"]["selection_structures"]
    options["samples"] = dict(request_path=str(path))
    assert len(json.dumps(light)) < len(json.dumps(body))
    response = route(light)["receipt"]
    assert response["acquisition"] == plan
    selected = plan["selected"]
    first = selected[0]["sample_id"]
    handoff = response["selection_structures"]
    assert not handoff["blocked"] and handoff["source_xml_reread"]
    item: JsonDict = handoff["items"][first]
    origin = item["descriptor_origin"]
    assert not origin["request_digest_checked"]
    assert origin["xml_sha256"] == selected[0]["source_sha256"]
    assert item["structure_sha256"] == selected[0]["structure_sha256"]
    options["samples"] = origin["samples"]
    assert options["samples"]["expected_file_sha256"] == hashlib.sha256(request_bytes).hexdigest()
    checked = route(light)["receipt"]["selection_structures"]["items"][first]
    assert checked["descriptor_origin"]["request_digest_checked"]
    assert checked["preview_call"] == item["preview_call"]

    xml = Path(dos["workdir"]) / origin["xml_path"]
    before = xml.read_bytes()
    try:
        xml.write_bytes(before + b"\n")
        blocked = route(light)["receipt"]["selection_structures"]
        assert blocked["blocked"] == {first: "descriptor_xml_digest_mismatch"}
        assert set(blocked["items"]) == {r["sample_id"] for r in selected[1:]}
    finally:
        xml.write_bytes(before)
    path.write_bytes(request_bytes + b"\n")
    assert "saved_dos_request_digest_mismatch" in route(light)["message"]
    moved = path.rename(project / "moved-request.json")
    assert "check request_path" in route(light)["message"]
    moved.write_bytes(request_bytes)
    options["samples"]["request_path"] = str(moved)
    assert route(light)["receipt"]["selection_structures"]["items"][first]["preview_call"] == item["preview_call"]
    options.pop("expected_plan_sha256")
    assert "requires_expected_plan_sha256" in route(light)["message"]
    return item


def _check_previews(
    route: Invoke, project: Path, dos: JsonDict, query: JsonDict, plan: JsonDict, train: JsonDict, joint_query: JsonDict,
) -> None:
    options = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="selection-structures",
    )["selection_structures"]
    options.update(workdir=dos["workdir"], samples=list(reversed(deepcopy(dos["dos_batch"]["samples"]))),
                   expected_plan_sha256=plan["plan_sha256"])
    body: JsonDict = dict(server="ml-train", tool="ml_train_evaluate_predictions",
                arguments=dict(project_root=str(project), request=query, selection_structures=options))
    response = route(body)
    assert "receipt" in response, str(response)[:500]
    receipt = response["receipt"]
    assert receipt["acquisition"] == plan
    batch = receipt["selection_structures"]
    assert not batch["blocked"] and batch["plan_sha256"] == plan["plan_sha256"]
    assert not batch["source_xml_reread"]
    assert not batch["submission_requested"] and batch["preview_only"]
    selected = [r["sample_id"] for r in plan["selected"]]
    assert set(batch["items"]) == set(selected)
    item = batch["items"][selected[0]]
    if "selection_sheet" in receipt:
        saved_item = _saved_first_choice(project, route, dos, body, plan)
        assert all(saved_item[k] == item[k] for k in ("selection", "canonical_call", "preview_call"))
        item = saved_item
    assert item["selection"] == plan["selected"][0] and item["metadata"]["atoms"] == [2]
    assert item["selective_dynamics"] and not item["descriptor_task_verified"]
    assert item["site_atoms"] == {}  # Unused sample maps are not verified site selections.
    assert item["atom_order_sha256"] == digest([item["selection"]["material_id"], "H"])
    source = Path(item["canonical_call"]["arguments"]["structure_path"])
    before = source.read_bytes()
    package = route(item["canonical_call"])["structure_package"]
    assert package["task_family_structure_gate"]["status"] == "PASS"
    assert package["canonical_object"]["structure_hash"] == "sha256:" + item["structure_sha256"]
    compiled = route(item["preview_call"])
    assert compiled["status"] == "preview" and not compiled["submit_handoff"], str(compiled)[:400]
    assert compiled["structure_identity"]["source_sha256"] == item["structure_sha256"]
    assert compiled["structure_identity"]["planned_sha256"] == item["structure_sha256"]
    assert "475" in compiled["files"]["INCAR"]["content"]
    assert "2 2 1" in compiled["files"]["KPOINTS"]["content"]
    assert not Path(compiled["workdir"]).exists() and source.read_bytes() == before

    try:
        source.write_bytes(before + b"\n")
        assert "structure_identity_changed" in route(item["preview_call"])["blockers"]
        partial = route(body)["receipt"]["selection_structures"]
        assert partial["blocked"] == {selected[0]: "structure_digest_mismatch"}
        assert set(partial["items"]) == set(selected[1:])
    finally:
        source.write_bytes(before)
    _check_joint_previews(route, project, train, joint_query, options)
    wrong_atoms = deepcopy(body)
    wrong_atoms["arguments"]["request"]["dataset"]["sample_metadata"][selected[0]]["atoms"] = [1]
    if "expected_pool_sha256" in query:
        assert "prediction_pool_digest_mismatch" in route(wrong_atoms)["message"]
    else:
        assert route(wrong_atoms)["receipt"]["selection_structures"]["blocked"] == {
            selected[0]: "adsorbate_atom_mismatch",
        }
    samples = {sample["id"]: sample for sample in options["samples"]}
    samples[selected[0]]["task_id"] = "different"
    samples[selected[1]]["evidence"]["structure"]["path"] = "../1.pos"
    partial = route(body)["receipt"]["selection_structures"]
    assert set(partial["items"]) == {selected[2]}
    assert partial["blocked"] == {
        selected[0]: "descriptor_identity_mismatch", selected[1]: "structure_path_unavailable",
    }
    options["expected_plan_sha256"] = "0" * 64
    assert "selected_structure_plan_mismatch" in route(body)["message"]


def _check_joint_previews(
    route: Invoke, project: Path, train: JsonDict, query: JsonDict, options: JsonDict,
) -> None:
    # An independent synthetic second objective, not a second reference energy.
    energy = dict(train)
    handoff = energy.pop("adsorption_study")["ml_handoff"]
    energy.update(labels=handoff["labels"], target=handoff["target"])
    score = dict(energy, target=dict(name="score", unit="1", source="synthetic"),
                 labels=[dict(row, label=i / 10) for i, row in enumerate(energy["labels"])])
    fit = dict(operation="multiobjective_matrix_v1", targets=[energy, score])
    body: JsonDict = dict(server="ml-train", tool="ml_train_evaluate_predictions")
    joined = route(dict(body, arguments=dict(project_root=str(project), request=fit)))["receipt"]
    selection = dict(query["acquisition"], objectives={
        "score": dict(direction="maximize"), energy["target"]["name"]: dict(direction="minimize"),
    })
    request = dict(operation="predict_multiobjective_v1", selection=selection,
                   bundle=joined["bundle"], expected_bundle_sha256=joined["bundle_sha256"],
                   feature_matrix=query["feature_matrix"], dataset=query["dataset"])
    config = {k: v for k, v in options.items() if k != "expected_plan_sha256"}
    response = route(dict(body, arguments=dict(project_root=str(project), request=request,
                                               selection_structures=config)))
    assert "receipt" in response, str(response)[:500]
    result = response["receipt"]
    batch = result["selection_structures"]
    assert batch["items"] and not batch["blocked"]
    assert batch["plan_sha256"] == result["plan"]["plan_sha256"]
    assert set(batch["items"]) == {r["sample_id"] for r in result["plan"]["selected"]}
    if "manual_sample_ids" in selection:
        assert result["plan"]["method"] == "multiobjective_manual_selection_v1"
        assert result["plan"]["selection_shortfall"] == 0
        assert set(batch["items"]) == set(selection["manual_sample_ids"])
        plan = result["plan"]
        feedback = dict(
            plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches={}, next_round={},
            outcomes={name: [dict(sample_id="6", status="running")] for name in plan["targets"]},
        )
        updated = route(dict(body, arguments=dict(
            project_root=str(project), request=dict(fit, feedback=feedback),
        )))["receipt"]
        params = updated["next_round"]["parameters"]
        assert "manual_sample_ids" not in params and params["budget"] == 1
        assert set(params["exclude_candidates"]) == {"8", "6", "7"}


def test_manual_subset_is_one_round_only_and_cannot_override_a_hold(call: Invoke) -> None:
    fit, query = _query(call)
    request = query["acquisition"]
    request.update(manual_sample_ids=["s12"], exclude_candidates=["s14"])
    plan = call(query)["receipt"]["acquisition"]
    assert [row["sample_id"] for row in plan["selected"]] == ["s12"]
    assert plan["excluded"] == {"excluded_candidate": 1}
    feedback = dict(plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches=0,
                    outcomes=[dict(sample_id="s12", status="running")], next_round={})
    changed = deepcopy(plan)
    changed["parameters"]["manual_sample_ids"] = ["s11"]
    del changed["plan_sha256"]
    changed["plan_sha256"] = digest(changed)
    rejected = call(dict(fit, feedback=dict(feedback, plan=changed, expected_plan_sha256=changed["plan_sha256"])))
    assert "manual_selection_feedback_mismatch" in rejected["message"]
    params = call(dict(fit, feedback=feedback))["receipt"]["next_round"]["parameters"]
    assert params["budget"] == 1 and params["exclude_candidates"] == ["s12", "s14"]
    assert "manual_sample_ids" not in params
    follow = dict(params, rows=request["rows"])
    auto = call(dict(query, acquisition=follow))["receipt"]["acquisition"]
    assert auto["cost"] == 1 and "acquisition_score" in auto["selected"][0]
    for key in ("s12", "s14"):
        denied = call(dict(query, acquisition=dict(follow, manual_sample_ids=[key])))
        assert f"{key}:excluded_candidate" in denied["message"]
    other = dict(query, acquisition=dict(follow, manual_sample_ids=["s11"]))
    second = call(other)["receipt"]["acquisition"]
    assert second["cost"] == 1
    retry = dict(feedback, previous=feedback, plan=second, expected_plan_sha256=second["plan_sha256"],
                 outcomes=[dict(sample_id="s11", status="pending")])
    assert call(dict(fit, feedback=retry))["receipt"]["next_round"]["status"] == "budget_exhausted"
    for keys, reason in [
        (["s10"], "over_budget"), (["s11", "s11"], "duplicate_or_over_count"),
        (["not-in-pool"], "unknown"), (["s11", "s12", "s13"], "duplicate_or_over_count"),
    ]:
        bad = call(dict(query, acquisition=dict(request, manual_sample_ids=keys)))
        assert "manual_selection_" + reason in bad["message"]
    request["rows"][1]["parent_id"] = "s12"
    assert "linked_candidates" in call(dict(query, acquisition=dict(
        request, manual_sample_ids=["s11", "s12"],
    )))["message"]


def test_late_result_for_unreported_choice_requires_unlabelled_attempt(rpc: Invoke) -> None:
    call = rpc
    fit, query, first = _same_pool(call)
    old, late = first["selected"][0], first["selected"][4]
    updated = call(fit)["receipt"]
    handoff = updated["next_round"]
    assert handoff["open_by_plan"][first["plan_sha256"]]["delta_E"]["unreported"] == [late["sample_id"]]
    q = dict(query, artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"],
             acquisition=dict(handoff["parameters"], rows=query["acquisition"]["rows"]))
    second = call(q)["receipt"]["acquisition"]
    feedback = dict(
        plan=second, expected_plan_sha256=second["plan_sha256"], previous=fit["feedback"],
        outcomes=[dict(sample_id=late["sample_id"], status="completed")], next_round={},
    )
    reuse = updated["matrix"]["feedback"]["descriptor_inputs"]["0"]
    identity = {key: late[key] for key in (
        "sample_id", "task_id", "source_sha256", "material_id", "parent_id", "rotation_group",
    )}
    label = dict(fit["labels"][0], **identity)
    req = dict(fit, feedback=feedback,
               additional_batches=[*fit["additional_batches"], dict(reuse, labels=[label])])
    response = call(req)
    assert "receipt" in response, response.get("message")
    result = response["receipt"]
    assert result["matrix"]["feedback"]["late_from_plan"] == {late["sample_id"]: first["plan_sha256"]}
    assert result["next_round"]["remaining_budget"] == handoff["remaining_budget"] - second["cost"]
    assert "unreported" not in result["next_round"]["open_by_plan"][first["plan_sha256"]]["delta_E"]
    label["task_id"] = "different"
    assert "label_task_mismatch" in call(req)["message"]
    # No outcome entry was needed for the first appended label. Its absence
    # does not make it permissible to mark this sample failed and retry it.
    feedback.update(new_batches=0, outcomes=[dict(sample_id=old["sample_id"], status="failed")])
    assert "already_labelled" in call(dict(fit, feedback=feedback))["message"]
    feedback["outcomes"][0]["sample_id"] = late["sample_id"]
    checked = call(dict(fit, feedback=feedback))["receipt"]["next_round"]
    assert late["sample_id"] in checked["retryable_failed"]
    assert "unreported" not in checked["open_by_plan"][first["plan_sha256"]]["delta_E"]


def test_manual_review_preserves_text_ids_after_sort(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    root, ml, _, _ = workflow
    _, query = _query(ml)
    matrix = query["feature_matrix"]
    export = matrix["ml_export"]
    for index, key in enumerate(("001", "1E4")):
        old = matrix["samples"][index]
        matrix["samples"][index] = key
        matrix["provenance"][index].update(id=key, task_id="job" + key)
        export["csv"] = export["csv"].replace(old, key)
    export["sha256"] = hashlib.sha256(export["csv"].encode()).hexdigest()
    query["acquisition"]["rows"] = "review_csv"
    query["cache_policy"] = "use"
    result = ml(query)
    assert "receipt" in result, str(result)[:500]
    compact = ml(dict(query, compact=True))
    assert not compact["prediction_executed"]
    assert compact["receipt"]["selection_sheet"] == result["receipt"]["selection_sheet"]
    assert compact["receipt"]["page"] == result["receipt"]["page"]
    assert not {"input_links", "predictions", "domain", "acquisition"} & compact["receipt"].keys()
    qualified = ml(dict(query, compact=True, interval_policy="supported_only"))["receipt"]
    assert len(qualified["predictions"]) == len(matrix["samples"])
    assert all("interval_evidence" in row for row in qualified["predictions"])
    sheet = list(csv.DictReader(io.StringIO(result["receipt"]["selection_sheet"]["csv"])))
    sheet.sort(key=lambda row: (float(row["prediction"]), row["sample_id"]), reverse=True)
    for row in sheet:
        key = row["sample_id"]
        row.update(material_id=key, parent_id=key, rotation_group=key, species="O", element="Fe", cost="1")
        if key in ("id:001", "id:1E4"):
            row["pick"] = "x"
    path = root / "text-ids.csv"
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    query["acquisition"]["rows"] = dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result = ml(query)
    assert "receipt" in result, str(result)[:500]
    compact = ml(dict(query, compact=True))
    assert not compact["prediction_executed"]
    for key in ("selection_sheet", "acquisition"):
        assert compact["receipt"][key] == result["receipt"][key]
    selected = result["receipt"]["acquisition"]["selected"]
    assert [r["sample_id"] for r in selected] == [r["sample_id"][3:] for r in sheet if r["pick"]]
    assert {r["parent_id"] for r in selected} == {"001", "1E4"}
    path.write_text(path.read_text().replace("id:001", "1"))
    assert "digest_mismatch" in ml(query)["message"]


def test_reopen_each_acquisition_without_using_predictions_as_labels(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    root, ml, _, _ = workflow

    def save(name: str, data: JsonDict) -> JsonDict:
        path = root / (name + ".json")
        content = json.dumps(data).encode()
        path.write_bytes(content)
        return dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(content).hexdigest())

    request, pool, plan = _same_pool(ml)
    base = {k: v for k, v in request.items() if k not in ("feedback", "additional_batches")}
    before = save("fit", ml(base))
    prediction = ml(dict(pool, artifact=before))
    assert prediction["receipt"]["acquisition"] == plan
    label = request["additional_batches"][0]["labels"][0]
    label["label"] = -2.37  # separate synthetic observation, not the forecast
    inline = ml(request)["receipt"]
    feedback = request["feedback"]
    feedback["plan"] = save("selected", prediction)
    assert len(json.dumps(feedback)) < len(json.dumps(plan)) / 3
    update = ml(request)
    current = update["receipt"]
    assert current["artifact_sha256"] == inline["artifact_sha256"]
    assert current["next_round"] == inline["next_round"]
    assert current["matrix"]["feedback"]["appended"] == [label["sample_id"]]
    assert current["request"]["rows"][-1]["label"] == -2.37
    after = save("updated", update)
    comparison = ml(dict(operation="grouped_parity_v1", **after, compare_to=before,
                         feedback_round=True, scope="independent_test"))
    assert comparison["receipt"]["overall"]["model"]["rows"] == 2 and not comparison["training_executed"]
    selection = dict(current["next_round"]["parameters"], rows=pool["acquisition"]["rows"])
    second = ml(dict(pool, artifact=after, expected_sha256=current["artifact_sha256"], acquisition=selection))
    plan2 = second["receipt"]["acquisition"]
    assert not {r["sample_id"] for r in plan2["selected"]}.intersection(r["sample_id"] for r in plan["selected"])
    next_feedback = dict(
        previous=feedback, plan=save("next", second), expected_plan_sha256=plan2["plan_sha256"], new_batches=0,
        outcomes=[dict(sample_id=plan2["selected"][0]["sample_id"], status="running")], next_round={},
    )
    status = dict(request, feedback=next_feedback)
    refitted = ml(status)["receipt"]
    assert refitted["artifact_sha256"] == current["artifact_sha256"]
    reused = ml(dict(status, status_model=after))
    assert reused["status"] == "ok", str(reused.get("message"))
    assert not reused["training_executed"] and not reused["evaluation_executed"] and not reused["prediction_executed"]
    short = reused["receipt"]
    assert short["status_only"] and "artifact" not in short and "test_metrics" not in short
    assert short["matrix"]["feedback"] == refitted["matrix"]["feedback"]
    assert short["next_round"] == refitted["next_round"] and short["artifact_sha256"] == current["artifact_sha256"]
    assert "artifact_digest_mismatch" in ml(dict(status, status_model=before))["message"]
    assert "requires_zero_new_batches" in ml(dict(request, status_model=before))["message"]
    status["status_model"] = after
    old = feedback["plan"]
    feedback["plan"] = next_feedback["plan"]
    assert "saved_prediction_plan_mismatch" in ml(status)["message"]
    feedback["plan"] = old
    Path(old["receipt_path"]).write_text("{}")
    assert "saved_prediction_file_digest_mismatch" in ml(status)["message"]


def test_manual_joint_forecasts_are_compared_only_with_appended_labels(rpc: Invoke) -> None:
    fit = _inputs(small=False)
    alt = deepcopy(fit)
    alt["targets"][0]["seed"] = 934
    initial = rpc(fit)["receipt"]
    alternate = rpc(alt)["receipt"]
    query = _selection(initial, offset=0)
    other = alternate["bundle"]["models"]["energy"]
    query["disagreement"] = dict(target="energy", comparison=other)
    query["selection"].update(manual_sample_ids=["s14", "s10"])
    plan = rpc(query)["receipt"]["plan"]
    complete, missing = plan["selected"]
    key = complete["sample_id"]
    first = plan["selected_predictions"][key]["energy"]
    second = plan["disagreement"]["selected_predictions"][key]
    check = rpc(_selection(alternate, offset=0))["receipt"]["candidates"]
    assert second == next(row["predictions"]["energy"] for row in check if row["sample_id"] == key)
    assert complete["model_disagreement"] == abs(first["prediction"] - second["prediction"])
    identity = {k: complete[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    energy = fit["targets"][0]
    energy["additional_batches"] = [dict(
        feature_matrix=query["feature_matrix"], labels=[dict(energy["labels"][0], **identity, label=-1.22)],
    )]
    fit["feedback"] = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches={"energy": 1},
        outcomes=dict(
            energy=[dict(sample_id=missing["sample_id"], status="running")],
            charge_transfer=[dict(sample_id=key, status="failed")],
        ),
    )
    result = rpc(fit)["receipt"]
    assert "forecast_review" not in result["targets"]["charge_transfer"]["feedback"]
    review = result["targets"]["energy"]["feedback"]["forecast_review"]
    assert review["unit"] == "eV" and review["target"] == "energy"
    row, = review["rows"]
    assert row["observed"] == -1.22 and row["sample_id"] == key and row["plan_sha256"] == plan["plan_sha256"]
    assert row["model_disagreement"] == complete["model_disagreement"]
    assert row["primary"]["artifact_sha256"] == initial["bundle"]["models"]["energy"]["sha256"]
    assert row["alternative"]["artifact_sha256"] == other["sha256"]
    for field, point in (("primary", first), ("alternative", second)):
        assert row[field]["error"] == pytest.approx(point["prediction"] + 1.22)
        assert row[field]["absolute_error"] == abs(row[field]["error"])
        assert row[field]["interval_evidence"]["status"] == "withheld" and "lower" not in row[field]

    # An older checksum-bound plan only kept an unsigned gap. Neither
    # possible alternative point can be reconstructed from that information.
    legacy = deepcopy(plan)
    legacy["disagreement"].pop("selected_predictions")
    legacy.pop("plan_sha256")
    legacy["plan_sha256"] = digest(legacy)
    fit["feedback"].update(plan=legacy, expected_plan_sha256=legacy["plan_sha256"])
    previous = rpc(fit)["receipt"]["targets"]["energy"]["feedback"]["forecast_review"]
    assert previous["unavailable"] == {key: "alternative_prediction_not_retained"}
    assert "alternative" not in previous["rows"][0]


def test_manual_tree_spread_is_not_a_confidence_interval(rpc: Invoke) -> None:
    fit, query = _query(rpc)
    query["acquisition"].update(manual_sample_ids=["s12"])
    plan = rpc(query)["receipt"]["acquisition"]
    predicted = plan["selected_predictions"]["s12"]
    identity = {k: plan["selected"][0][k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    label = dict(fit["labels"][0], **identity, label=.015)
    fit.update(
        feedback=dict(plan=plan, expected_plan_sha256=plan["plan_sha256"]),
        additional_batches=[dict(feature_matrix=query["feature_matrix"], labels=[label])],
    )
    result = rpc(fit)["receipt"]
    audit = result["matrix"]["feedback"]["forecast_review"]
    item, = audit["rows"]
    point = item["primary"]
    assert point["tree_std"] == predicted["tree_std"]
    assert point["error"] == pytest.approx(predicted["prediction"] - .015)
    assert point["interval_evidence"]["status"] == "diagnostic_only"
    assert point["upper"] == predicted["upper"] and point["lower"] == predicted["lower"]
    assert point["artifact_sha256"] == query["expected_sha256"] != result["artifact_sha256"]
    predicted.update(prediction=.015)
    assert "acquisition_plan_digest_mismatch" in rpc(fit)["message"]


def test_zero_new_charges_can_reconcile_one_late_target(rpc: Invoke) -> None:
    fit = _inputs(small=False)
    initial = rpc(fit)["receipt"]
    query = _selection(initial, offset=0)
    query["selection"].update(count=2, budget=5)
    first = rpc(query)["receipt"]["plan"]
    complete, other = first["selected"]
    sample = complete["sample_id"]
    identity = {k: complete[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    energy, charge = fit["targets"]
    energy["additional_batches"] = [dict(
        feature_matrix=query["feature_matrix"], labels=[dict(energy["labels"][0], **identity, label=2.15)],
    )]
    original = fit["feedback"] = dict(
        plan=first, expected_plan_sha256=first["plan_sha256"], new_batches={"energy": 1},
        outcomes=dict(charge_transfer=[dict(sample_id=row["sample_id"], status="running")
                                       for row in first["selected"]]), next_round={},
    )
    prior = rpc(fit)["receipt"]
    follow = dict(query, bundle=prior["bundle"], expected_bundle_sha256=prior["bundle_sha256"],
                  selection=dict(prior["next_round"]["parameters"], rows=query["selection"]["rows"]))
    empty = rpc(follow)["receipt"]["plan"]
    assert not empty["selected"] and empty["cost"] == 0 and first["cost"] == 4
    charge["additional_batches"] = [dict(
        feature_matrix=query["feature_matrix"], labels=[dict(charge["labels"][0], **identity, label=0.12)],
    )]
    late = fit["feedback"] = dict(
        plan=empty, expected_plan_sha256=empty["plan_sha256"], previous=original,
        outcomes=dict(charge_transfer=[dict(sample_id=sample, status="completed")]),
        new_batches={"charge_transfer": 1}, next_round={},
    )
    final = rpc(fit)["receipt"]
    assert final["bundle"]["models"]["energy"] == prior["bundle"]["models"]["energy"]
    info = final["targets"]["charge_transfer"]["feedback"]
    assert info["late_from_plan"] == {sample: first["plan_sha256"]}
    assert info["forecast_review"]["rows"][0]["observed"] == 0.12
    assert final["next_round"]["remaining_budget"] == 1
    assert final["next_round"]["open_by_plan"] == {first["plan_sha256"]: {
        "charge_transfer": {"running": [other["sample_id"]]}, "energy": {"unreported": [other["sample_id"]]},
    }}
    assert final == rpc(fit)["receipt"]
    assert "previous_feedback_mismatch" in rpc(dict(fit, feedback=dict(late, previous=None)))["message"]
    assert "requires_labels_or_outcomes" in rpc(dict(fit, feedback=dict(late, outcomes={})))["message"]
    invalid = dict(empty, cost=1)
    invalid.pop("plan_sha256")
    invalid["plan_sha256"] = digest(invalid)
    forged = dict(late, plan=invalid, expected_plan_sha256=invalid["plan_sha256"])
    assert "feedback_budget_mismatch" in rpc(dict(fit, feedback=forged))["message"]


def test_zero_new_single_target_reconciles_prior_failure_only(call: Invoke) -> None:
    fit, query = _query(call)
    query["acquisition"].update(count=4, budget=5, constraints={"max_cost": 1})
    first = call(query)["receipt"]["acquisition"]
    assert first["cost"] == 4
    rows = [dict(sample_id=row["sample_id"], status="running") for row in first["selected"]]
    fit["feedback"] = dict(plan=first, expected_plan_sha256=first["plan_sha256"],
                           outcomes=rows, new_batches=0, next_round={})
    prior = call(fit)["receipt"]
    query["acquisition"].update(prior["next_round"]["parameters"])
    empty = call(query)["receipt"]["acquisition"]
    assert empty["selected"] == [] and empty["cost"] == 0
    fit["feedback"] = dict(plan=empty, expected_plan_sha256=empty["plan_sha256"], previous=fit["feedback"],
                           outcomes=[dict(rows[0], status="failed")], new_batches=0, next_round={})
    result = call(fit)["receipt"]["next_round"]
    assert result["remaining_budget"] == 1 and result["retryable_failed"] == [rows[0]["sample_id"]]
    assert result["open_by_plan"][first["plan_sha256"]]["delta_E"]["running"] == sorted(
        row["sample_id"] for row in rows[1:]
    )


def test_review_to_response_csv_replays_the_same_plan(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    root, ml, _, _ = workflow
    request, pool, _ = _same_pool(ml)
    request.pop("feedback")
    request.pop("additional_batches")
    prices = pool["acquisition"].pop("rows")
    pool["acquisition"]["rows"] = "review_csv"
    sheet = ml(pool)["receipt"]["selection_sheet"]
    rows = list(csv.DictReader(io.StringIO(sheet["csv"])))
    for row, price in zip(rows, prices, strict=True):
        for key, value in price.items():
            if not row[key]:
                row[key] = str(value) if key == "cost" else "id:" + value
    for row in rows[:4]:
        row["pick"] = "x"

    def save(name: str, records: list[dict[str, str]]) -> JsonDict:
        path = root / name
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(reversed(records[0])))
            writer.writeheader()
            writer.writerows(records)
        return dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    pool["acquisition"]["rows"] = save("prices.csv", rows)
    prediction = ml(pool)
    assert "receipt" in prediction, str(prediction)[:300]
    plan = prediction["receipt"]["acquisition"]
    path = root / "selection.json"
    path.write_text(json.dumps(prediction))
    ref = dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    template = prediction["receipt"]["selection_sheet"]["response_sheet"]
    answer = list(csv.DictReader(io.StringIO(template["csv"])))
    assert len(answer) == 4 and not any(r["measured_value"] or "prediction" in r for r in answer)
    for row, value in zip(answer[:2], ["0", "-2.73"], strict=True):
        row.update(status="completed", measured_value=value, measured_unit="eV", reference="clean+O",
                   settings_hash="pbe-450")
    answer[2].update(status="running")
    request.update(additional_batches=[dict(feature_matrix=pool["feature_matrix"])], feedback=dict(
        plan=ref, expected_plan_sha256=plan["plan_sha256"], next_round={},
    ))

    def feed(records: list[dict[str, str]]) -> JsonDict:
        request["feedback"]["outcomes"] = save("responses.csv", records)
        return ml(request)

    answer.reverse()
    result = feed(answer)
    assert "receipt" in result, str(result)[:500]
    fit = result["receipt"]
    feedback = fit["matrix"]["feedback"]
    assert feedback["appended"] == ["s10", "s11"]
    assert feedback["running"] == ["s12"] and feedback["pending"] == ["s12", "s13"]
    assert [r["label"] for r in fit["request"]["rows"][-2:]] == [0, -2.73]
    assert fit["response_sheets"][0]["record_order"] == ["s13", "s12", "s11", "s10"]
    assert fit["artifact_sha256"] == feed(answer[::-1])["receipt"]["artifact_sha256"]
    handoff = fit["next_round"]
    assert handoff["remaining_budget"] == 4
    next_query = dict(pool, artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"],
                      acquisition=dict(handoff["parameters"], rows=prediction["receipt"]["selection_sheet"]["priced_rows"]))
    direct = ml(next_query)["receipt"]["acquisition"]
    assert handoff["previous_plan_sha256"] == plan["plan_sha256"]
    assert not direct["parameters"].get("manual_sample_ids") and direct["parameters"]["budget"] == 4
    pins = dict(ref, expected_plan_sha256=handoff["previous_plan_sha256"])
    next_query["acquisition"]["rows"] = pins
    reused = ml(next_query)
    assert "receipt" in reused, str(reused)[:350]
    assert reused["receipt"]["acquisition"] == direct
    selected = direct["selected"]
    assert selected and {r["sample_id"] for r in selected}.isdisjoint({"s10", "s11", "s12", "s13"})
    assert "duplicate_or_excess_rows" in feed([*answer, answer[0]])["message"]
    assert "membership_mismatch" in feed(answer[1:])["message"]
    assert "membership_mismatch" in feed([dict(answer[0], sample_id="id:not_selected"), *answer[1:]])["message"]
    for field, value, reason in (("measured_unit", "meV", "unit_mismatch"), ("measured_value", "", "invalid_measurement"),
                                 ("task_id", answer[0]["task_id"], "original_record_mismatch")):
        assert reason in feed([*answer[:-1], dict(answer[-1], **{field: value})])["message"]
    status_only = list(csv.DictReader(io.StringIO(template["csv"])))
    status_only[0]["status"] = "pending"
    del request["additional_batches"]
    request["feedback"]["new_batches"] = 0
    out = feed(status_only)["receipt"]
    assert not out["matrix"]["feedback"]["appended"] and out["next_round"]["remaining_budget"] == 4
    pins["expected_plan_sha256"] = "0"*64
    assert "saved_prediction_plan_mismatch" in ml(next_query)["message"]
    pins["expected_plan_sha256"] = plan["plan_sha256"]
    prediction["receipt"]["selection_sheet"]["priced_rows"][-1]["cost"] += 1
    path.write_text(json.dumps(prediction))
    assert "file_digest_mismatch" in ml(next_query)["message"]
    pins["expected_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert "continuation_model_pool_or_parameters_mismatch" in ml(next_query)["message"]


def test_three_response_sheets_share_prices_but_not_plans(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    root, ml, _, _ = workflow

    def table(name: str, rows: list[dict[str, str]]) -> JsonDict:
        path = root / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def saved(name: str, result: JsonDict) -> JsonDict:
        path = root / name
        path.write_text(json.dumps(result))
        return dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    train, pool = _query(ml)
    pool.pop("feature_matrix")
    sources = [matrix(start, 8, 10) for start in (10, 18)]
    pins = [saved(f"matrix-{i}.json", dict(status="ok", feature_matrix=m)) for i, m in enumerate(sources)]
    pool.update(feature_matrices=pins)
    pool["acquisition"].update(rows="review_csv", count=4, budget=10)
    sheet = ml(pool)["receipt"]["selection_sheet"]
    rows = list(csv.DictReader(io.StringIO(sheet["csv"])))
    for i, row in enumerate(rows):
        sid = row["sample_id"]
        row.update(pick="x" if i in (0, 1, 9, 10) else "", cost="1", element="Fe", species="O",
                   material_id=sid, parent_id=sid, rotation_group=sid)
    pool["acquisition"]["rows"] = table("priced.csv", rows)
    train["additional_batches"] = []
    previous: JsonDict | None = None
    price_pin: JsonDict = {}
    forbidden: set[str] = set()
    measured: dict[str, float] = {}
    held = {r["sample_id"]: r["split"] for r in train["labels"] if r["split"] != "train"}
    for i, remaining in enumerate((6, 2, 0)):
        result = ml(pool)
        receipt = result["receipt"]
        plan = receipt["acquisition"]
        ref = saved(f"batch-{i}.json", result)
        binding = dict(ref, expected_plan_sha256=plan["plan_sha256"])
        sheet = receipt["selection_sheet"]
        if i == 0:
            price_pin = binding
        else:
            assert sheet["price_binding"] == {k: v for k, v in price_pin.items() if k != "receipt_path"}
            assert "priced_rows" not in sheet and not plan["parameters"].get("manual_sample_ids")
        answers = list(csv.DictReader(io.StringIO(sheet["response_sheet"]["csv"])))
        assert len(answers) == plan["cost"] == (2 if i == 2 else 4)
        assert {r["plan_sha256"] for r in answers} == {"sha256:" + plan["plan_sha256"]}
        assert [r["sample_id"] for r in answers] == ["id:" + key for key in sheet["selected"]]
        assert not forbidden.intersection(sheet["selected"])
        assert all(not row["measured_value"] and row["unit"] == "unit:eV" for row in answers)
        forbidden.update(sheet["selected"])
        answers[0].update(status="completed", measured_value=str(-i), measured_unit="eV",
                          reference="clean+O", settings_hash="pbe-450")
        measured[sheet["selected"][0]] = -i
        answers[1].update(status="running")
        if not i:
            answers[2].update(status="failed")
            answers[3].update(status="completed", measured_value="1.12", measured_unit="eV",
                              reference="clean+O", settings_hash="pbe-450")
            measured["s20"] = 1.12
        completed = {row["sample_id"][3:] for row in answers if row["status"] == "completed"}
        batches = [dict(feature_matrix=pin) for m, pin in zip(sources, pins, strict=True)
                   if completed.intersection(m["samples"])]
        train["additional_batches"].extend(batches[::-1])
        feedback = dict(plan=ref, expected_plan_sha256=plan["plan_sha256"], previous=previous,
                        new_batches=len(batches), next_round={})
        if previous:
            wrong = dict(feedback, outcomes=previous["outcomes"])
            assert "feedback_csv_plan_membership_mismatch" in ml(dict(train, feedback=wrong))["message"]
        if i == 1:
            for field, value, reason in (
                ("plan_sha256", "sha256:" + price_pin["expected_plan_sha256"], "original_record_mismatch"),
                ("measured_unit", "meV", "measurement_unit_mismatch"),
            ):
                altered = [dict(answers[0], **{field: value}), *answers[1:]]
                wrong = dict(feedback, outcomes=table("wrong-rows.csv", altered))
                assert reason in ml(dict(train, feedback=wrong))["message"]
        feedback["outcomes"] = table(f"results-{i}.csv", answers[::-1])
        if not i:
            for bad, reason in (
                (batches[:1] * 2, "feedback_csv_ambiguous_sample:s10"),
                (batches[1:], "feedback_csv_missing_sample:s10"),
            ):
                invalid = dict(train, additional_batches=bad, feedback=dict(feedback, new_batches=len(bad)))
                assert reason in ml(invalid)["message"]
        fit_result = ml(dict(train, feedback=feedback))
        fit = fit_result["receipt"]
        assert {r["sample_id"]: r["split"] for r in fit["request"]["rows"] if r["split"] != "train"} == held
        assert {r["sample_id"]: r["label"] for r in fit["request"]["rows"] if r["sample_id"] in measured} == measured
        next_round = fit["next_round"]
        assert next_round["remaining_budget"] == remaining and next_round["retryable_failed"] == ["s19"]
        assert len(next_round["open_by_plan"]) == i + 1
        previous = feedback
        if remaining:
            pool.update(artifact=saved(f"fit-{i}.json", fit_result), expected_sha256=fit["artifact_sha256"],
                        acquisition=dict(next_round["parameters"], rows=price_pin))
        else:
            assert next_round["status"] == "budget_exhausted" and next_round["parameters"] is None
