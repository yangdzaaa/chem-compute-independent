"""Correctly checksummed payloads must also belong to the selected task."""

from copy import deepcopy

import pytest
from chem_compute_core.durable_state import DurableStateWriteRequest
from test_database_task_records import database_project as database_project

pytest_plugins = ["test_project_execution_flow"]


def _replace(tasks, args, *, payload=None, history_payload=None):
    backend = tasks._task_authority_store(args)
    key = tasks._task_authority_key(args)
    current = backend.read(key)
    result = backend.compare_and_set(
        DurableStateWriteRequest(
            key=key, expected_revision=current.revision,
            schema_ref=current.schema_ref, recorded_at=current.recorded_at,
            payload=payload or {**current.payload, "observation": "advanced"},
        ),
        history_payload=history_payload,
    )
    assert result.status.value == "updated"
    return current.payload


@pytest.mark.parametrize("field", ["task_id", "event_id", "recorded_at_ns", "project_root_sha256"])
def test_wrong_full_record_fails_all_current_views(database_project, field):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "55"})
    old = tasks.read_task_authority(args)["payload"]
    edited = deepcopy(old)
    edited["record"][field] = {
        "task_id": "another-task", "event_id": "f" * 32,
        "recorded_at_ns": 1, "project_root_sha256": "a" * 64,
    }[field]
    _replace(tasks, args, payload=edited)
    for read in (
        tasks.latest_task, tasks.read_task_authority, tasks.read_task_authority_scope,
        tasks.read_task_authority_page, tasks.selected_latest_tasks,
    ):
        with pytest.raises(ValueError, match="task_authority_event_identity_invalid"):
            read({**args, "task_ids": [args["task_id"]]})
    _replace(tasks, args, payload=old)
    assert tasks.latest_task(args)["job_ids"] == ["55"]


def test_misaddressed_task_write_cannot_replace_current(database_project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "33"})
    old = tasks.latest_task(args)
    with pytest.raises(ValueError, match="task_authority_event_identity_invalid"):
        tasks._persist_task_authority(args, {**old, "task_id": "other-task"})
    assert tasks.latest_task(args) == old


def test_missing_legacy_predecessor_does_not_recurse(database_project, monkeypatch):
    from chem_compute_ops.task_record_storage import task_event

    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    current = tasks.latest_task(args)
    old_id = "f" * 32
    ref = f"chem-task://{current['project_root_sha256']}/{current['task_id']}/{old_id}"
    _replace(tasks, args, history_payload=task_event(current, {**current, "event_id": old_id}))
    backend = tasks._task_authority_store(args)
    read_history = backend.read_history
    calls = []

    def only_delta(key):
        calls.append(key)
        assert len(calls) == 1
        return read_history(key)[-1:]

    monkeypatch.setattr(type(backend), "read_history", lambda self, key: only_delta(key))
    with pytest.raises(ValueError, match="task_record_missing"):
        tasks.read_task_record(ref, args)
    assert len(calls) == 1
