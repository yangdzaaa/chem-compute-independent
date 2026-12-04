"""A persisted recipe reservation or result must never execute twice on restart."""

from __future__ import annotations

import hashlib

import pytest
from chem_compute_campaign.queued_recipe import PROFILE, SCHEMA, RegisteredRecipeRunner
from chem_compute_campaign.workflow_recipe_registry import (
    WorkflowRecipe,
    WorkflowRecipeRegistry,
    WorkflowRecipeStage,
    WorkflowStepAdapter,
)
from chem_compute_core.durable_state import DurableStateKey, durable_state_payload_sha256
from chem_compute_core.runner_dispatcher import RunnerDispatchRequest, RunnerQueueState
from chem_compute_core.workflow_envelope import OutputRef, StageReceipt
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore


@pytest.mark.parametrize("crash_after_commit", (False, True))
def test_recipe_restart_preserves_interrupted_or_completed_stage_without_reexecution(
    tmp_path, crash_after_commit
):
    stage = WorkflowRecipeStage(
        stage_id="prepare", tool_name="chem_compute_project_prepare",
        backend="fixture.checkpoint-restart.v1", stage_kind="prepare", side_effect_level="local_write",
    )
    recipe = WorkflowRecipe(recipe_id="vasp.checkpoint-restart.v1", stages=(stage,))
    plan = {
        "plan_id": "plan.checkpoint-restart", "recipe_id": recipe.recipe_id,
        "recipe_inputs": {}, "plan_content_sha256": "a" * 64,
        "resource_scope": {"project_root": str(tmp_path)},
    }
    marker = tmp_path / "stage-output.txt"
    calls = []

    def handler(invocation, _invoke):
        calls.append(invocation.stage.stage_id)
        marker.write_bytes(b"one original stage result\n")
        if not crash_after_commit:
            raise SystemExit("injected process exit after stage side effect")
        ref = OutputRef(
            workflow_id=invocation.workflow_id, recipe_id=invocation.recipe_id,
            stage_id=stage.stage_id, attempt_id=invocation.attempt_id,
            ref_id="artifact:stage-output", sha256=hashlib.sha256(marker.read_bytes()).hexdigest(),
        )
        return StageReceipt(
            workflow_id=invocation.workflow_id, recipe_id=invocation.recipe_id,
            stage_id=stage.stage_id, attempt_id=invocation.attempt_id,
            state="completed", side_effect_level="local_write", source_mode="mcp.handler",
            backend="local", output_refs=(ref,), execution_requested=True,
            execution_performed=True, files_written=True, output_collected=True,
            integrity_passed=True,
        )

    registry = WorkflowRecipeRegistry(
        recipes=(recipe,), adapters=(WorkflowStepAdapter(stage.tool_name, stage.backend, handler),),
    )
    database = tmp_path / "durable.sqlite3"
    store = SqliteDurableStateStore(database_path=database)

    class LostAcknowledgement:
        def __getattr__(self, name):
            return getattr(store, name)

        def compare_and_set(self, request):
            result = store.compare_and_set(request)
            if request.schema_ref == SCHEMA and request.payload.get("result"):
                raise SystemExit("injected process exit after checkpoint commit")
            return result

    def forbidden(*_args):
        pytest.fail("recovery must not execute a stage or scientific tool")

    runner = RegisteredRecipeRunner(
        plan=plan, registry=registry, queue=None,
        state_store=LostAcknowledgement() if crash_after_commit else store,
        invoke_tool=forbidden,
    )
    request = RunnerDispatchRequest(
        task_id=plan["plan_id"] + ".prepare", campaign_id=plan["plan_id"],
        engine_family="vasp", runner_profile_ref=PROFILE, task_payload={"stage_id": "prepare"},
    )
    with pytest.raises(SystemExit, match="injected process exit"):
        runner.submit_dispatch(request)
    run_id = "recipe-run." + durable_state_payload_sha256({"task": request.task_id})[:32]
    key = DurableStateKey(scope="campaign.recipe_stage", entity_id=run_id)
    saved, history = store.read(key), store.read_history(key)
    original, timestamp = marker.read_bytes(), marker.stat().st_mtime_ns
    assert saved.payload["state"] == ("observed" if crash_after_commit else "executing")
    restarted = RegisteredRecipeRunner(
        plan=plan,
        registry=WorkflowRecipeRegistry(
            recipes=(recipe,),
            adapters=(WorkflowStepAdapter(stage.tool_name, stage.backend, forbidden),),
        ),
        queue=None, state_store=SqliteDurableStateStore(database_path=database, initialize=False),
        invoke_tool=forbidden,
    )
    recovered = restarted.recover_accepted_submission(request)
    assert recovered is not None and recovered.run_id == run_id
    assert (recovered.initial_state == RunnerQueueState.COMPLETED) is crash_after_commit
    if crash_after_commit:
        refs = restarted.collect_artifacts(run_id)
        assert refs[1:] == ("artifact:stage-output",)
        assert restarted.collect_artifacts(run_id) == refs
        assert restarted.result(run_id) == saved.payload["result"]
    else:
        assert restarted.result(run_id) is None
        with pytest.raises(ValueError, match="workflow_queue_output_unavailable"):
            restarted.collect_artifacts(run_id)
    with pytest.raises(ValueError, match="workflow_queue_stage_already_reserved"):
        restarted.submit_dispatch(request)
    assert store.read(key) == saved
    assert store.read_history(key) == history
    assert calls == ["prepare"]
    assert marker.read_bytes() == original and marker.stat().st_mtime_ns == timestamp
