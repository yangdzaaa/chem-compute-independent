"""A successful probe must not attach another allocation's usage to this task."""
import hashlib
from pathlib import Path

import pytest
from chem_compute_ops.project_execution import ProjectExecutionRuntime
from chem_compute_ops.remote_slurm_monitor import _allocation_epoch

from chem_compute_ops import project_execution, project_task_store

from .test_project_application import application as application
from .test_project_remote_receipts import _collection


@pytest.mark.parametrize("context", [{"openmm_seeds": [2]}, {"aimd_run_id": "run"}])
def test_unconfirmed_submit_precedes_engine_specific_next_action(context):
    result = project_task_store.task_recovery_card(dict(
        task_id="x", project_root="/offline", submission_uncertain=True,
        lifecycle_stage="prepared", context=context,
    ))
    assert result["next_action"] == "reconcile"
    assert result["next_call"]["tool"] == "chem_compute_project_reconcile"
    assert not result["history_is_authorization"]


def test_lease_update_preserves_history_but_cannot_match_conflicting_job_ids(tmp_path):
    original = dict(engine="orca", target="cluster", lease_id="old", project_lease_path="/old")
    changed = project_task_store.merge_task_context(original, {"project_lease_path": "/new"})
    assert "lease_id" not in changed and original["lease_id"] == "old"
    record = dict(task_id="x", project_root=str(tmp_path), context=changed,
                  job_ids=["21"], lifecycle_stage="submitted", preparation_plan={"lease_id": "old"})
    assert "lease_id" not in project_task_store.task_recovery_card(record)["authorization_scope"]
    assert project_task_store._same_submission_request({"job_id": "21"}, record)
    assert not project_task_store._same_submission_request({"job_ids": ["21"], "job_id": "22"}, record)


@pytest.mark.parametrize("mismatch", ["start", "owner", "none"])
def test_disputed_resource_projection_is_not_attached_to_task(monkeypatch, mismatch):
    observed = dict(JobId="21", JobState="COMPLETED", User="me", WorkDir="/batch/x",
                    SubmitTime="2026-01-01T01:02:03", StartTime="2026-01-01T01:02:04",
                    AllocCPUS="8", ElapsedRaw="300", ExitCode="0:0", Requeue="0")
    identity = dict(job_id="21", owner="me", workdir=observed["WorkDir"],
                    submit_time=observed["SubmitTime"], allocation_epoch=_allocation_epoch(observed),
                    start_time=observed["StartTime"])
    if mismatch == "start":
        observed["StartTime"] = "2026-01-01T02:02:04"
    if mismatch == "owner":
        observed["User"] = "other"
    observed["allocation_epoch"] = _allocation_epoch(observed)
    monkeypatch.setattr(project_execution, "latest_task", lambda _: dict(
        scheduler_identity=identity, submission_uncertain=True))
    monkeypatch.setattr(project_execution, "remote_slurm_monitor_snapshot", lambda _: dict(
        jobs=dict(lookup_by_job={"21": observed}, errors_by_job={})))
    result = ProjectExecutionRuntime().observe(
        dict(target="cluster", remote_workdir="/batch/x", job_id="21", execute=True), [])
    if mismatch == "none":
        assert result["scheduler_terminal_confirmed"]
        assert result["scheduler_resources"]["21"]["allocated"]["cpus"] == "8"
    else:
        assert result["next_action"] == "reconcile"
        assert not result["scheduler_identity_verified"] and not result["scheduler_resources"]
        assert result["scheduler"]["jobs"]["lookup_by_job"]["21"]["ElapsedRaw"] == "300"


def test_partial_collection_charges_only_new_verified_payload(application, monkeypatch):
    runtime, args, output = _collection(application, monkeypatch)
    files = {"water.log": output, "stdout": b"job finished"}
    manifest = {k: (hashlib.sha256(v).hexdigest(), len(v)) for k, v in files.items()}
    submitted = []

    def transfer(**kw):
        paths = [Path(path) for path in kw["expected_outputs"]]
        submitted.append([p.name for p in paths])
        paths[0].write_bytes(files[paths[0].name])
        if len(submitted) == 1:
            paths[1].write_bytes(b"job")
            raise TimeoutError
        return {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(runtime, "_manifest", lambda args, names, *a, **kw: {k: manifest[k] for k in names})
    monkeypatch.setattr(runtime, "transfer", transfer)
    partial, completed, replay = [
        runtime.collect(args, list(files), require_terminal=False) for _ in range(3)
    ]
    assert [r["status"] for r in (partial, completed, replay)] == ["partial", "collected", "collected"]
    assert submitted == [["water.log", "stdout"], ["stdout"]]
    summaries = [r["transfer_summary"] for r in (partial, completed, replay)]
    assert [s["transferred_bytes"] for s in summaries] == [len(output), len(files["stdout"]), 0]
    assert [s["reused_files"] for s in summaries] == [0, 1, 2]
    assert all(s["scope"] == "verified_payload_this_call" for s in summaries)
    assert summaries[-1]["transfer_seconds"] == 0
    assert replay["output_identity"] == completed["output_identity"]
