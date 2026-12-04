from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from chem_compute_ops.research_plan_store import ResearchPlanStore, ResearchPlanStoreError


def _plan() -> dict[str, object]:
    return {
        "plan_id": "research-plan.12345678abcdef12",
        "normalized_question": "surface_adsorption question",
        "resource_scope": {"project_root": "/tmp/project", "cluster": "short"},
        "steps": [
            {
                "step_id": "monitor",
                "tool_name": "chem_compute_project_status",
                "arguments": {
                    "task_id": "task-1",
                    "remote_workdir": "/cluster/private/task-1",
                    "resume_token": "safe-token",
                    "password": "secret",
                },
            }
        ],
    }


def test_plan_store_round_trips_and_redacts_sensitive_fields(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    path = store.write(_plan())

    assert path.is_file()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["store_schema"] == "chem_compute.ops.research_plan.v2"
    assert len(stored["plan_storage_sha256"]) == 64
    payload = store.read("research-plan.12345678abcdef12")
    assert payload is not None
    arguments = payload["steps"][0]["arguments"]
    assert arguments["remote_workdir"] == "[redacted]"
    assert "password" not in arguments
    assert arguments["resume_token"] == "safe-token"
    assert payload["redacted_step_ids"] == ["monitor"]


def test_plan_store_rejects_tampered_v2_payload_and_lists_it_as_unreadable(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    path = store.write(_plan())
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["normalized_question"] = "tampered question"
    path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(ResearchPlanStoreError, match="research_plan_integrity_mismatch"):
        store.read(_plan()["plan_id"])

    result = store.list_summaries()
    assert result["total"] == 0
    assert result["skipped_records"] == 1
    assert result["skipped_reasons"] == {"research_plan_integrity_mismatch": 1}


def test_plan_store_rejects_tampered_receipt_or_missing_storage_digest(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    path = store.write(_plan())
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["latest_receipt"] = {"plan_id": _plan()["plan_id"], "status": "completed"}
    path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(ResearchPlanStoreError, match="research_plan_integrity_mismatch"):
        store.read(_plan()["plan_id"])

    stored.pop("plan_storage_sha256")
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ResearchPlanStoreError, match="research_plan_integrity_mismatch"):
        store.read(_plan()["plan_id"])


def test_plan_store_reads_legacy_v1_record_for_compatibility(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    path = store.write(_plan())
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["store_schema"] = "chem_compute.ops.research_plan.v1"
    stored.pop("plan_storage_sha256")
    path.write_text(json.dumps(stored), encoding="utf-8")

    payload = store.read(_plan()["plan_id"])
    assert payload["store_schema"] == "chem_compute.ops.research_plan.v1"


def test_store_records_only_steps_whose_execution_context_was_redacted(tmp_path) -> None:
    plan = _plan()
    plan["steps"].append(
        {
            "step_id": "collect",
            "tool_name": "chem_compute_project_collect",
            "arguments": {"task_id": "task-1"},
        }
    )
    store = ResearchPlanStore(tmp_path)
    store.write(plan)
    saved = store.read(plan["plan_id"])
    assert saved["execution_context_redacted"] is True
    assert saved["redacted_step_ids"] == ["monitor"]


def test_plan_store_rejects_symlinked_plan(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    store.directory.mkdir(parents=True)
    target = store.directory / "target.json"
    target.write_text(json.dumps(_plan()), encoding="utf-8")
    link = store.path("research-plan.12345678abcdef12")
    link.symlink_to(target)

    with pytest.raises(ResearchPlanStoreError, match="research_plan_path_symlink"):
        store.read("research-plan.12345678abcdef12")


def test_plan_store_validates_resume_receipt_identity(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    store.write(_plan())
    receipt = {
        "status": "waiting",
        "plan_id": "research-plan.12345678abcdef12",
        "resume_token": "resume.abcdef1234567890",
    }
    store.write_receipt("research-plan.12345678abcdef12", receipt)

    payload = store.read("research-plan.12345678abcdef12")
    assert payload is not None
    assert payload["latest_receipt"]["resume_token"] == "resume.abcdef1234567890"

    with pytest.raises(ResearchPlanStoreError, match="research_plan_missing"):
        store.write_receipt(
            "research-plan.abcdef12345678", {**receipt, "plan_id": "research-plan.abcdef12345678"}
        )

    with pytest.raises(ResearchPlanStoreError, match="research_receipt_identity_mismatch"):
        store.write_receipt(
            "research-plan.12345678abcdef12", {**receipt, "plan_id": "research-plan.other123"}
        )


@pytest.mark.parametrize("parent", [".chem-compute", ".chem-compute/workbench"])
@pytest.mark.parametrize("broken", [False, True])
def test_parent_symlink_is_rejected_before_creating_directories(tmp_path, parent, broken):
    target = tmp_path / "outside"
    if not broken:
        target.mkdir()
    link = tmp_path / parent
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ResearchPlanStoreError, match="symlink"):
        ResearchPlanStore(tmp_path).write(_plan())
    assert not (target / "research-plans").exists()


def test_different_redacted_path_cannot_hide_content_conflict(tmp_path):
    store = ResearchPlanStore(tmp_path)
    store.write(_plan())
    changed = _plan()
    changed["steps"][0]["arguments"]["remote_workdir"] = "/different/job"
    with pytest.raises(ResearchPlanStoreError, match="research_plan_content_conflict"):
        store.write(changed)


@pytest.mark.parametrize(
    "data,error", [("{", "research_plan_invalid"), ("x" * 2_000_001, "research_plan_too_large")]
)
def test_invalid_or_oversized_record_is_rejected(tmp_path, data, error):
    store = ResearchPlanStore(tmp_path)
    path = store.write(_plan())
    path.write_text(data)
    with pytest.raises(ResearchPlanStoreError, match=error):
        store.read(_plan()["plan_id"])


def test_list_summaries_discovers_waiting_plan_without_step_arguments(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    plan = _plan()
    plan["research_task_kind"] = "surface_adsorption"
    plan["planning_status"] = "ready"
    store.write(plan)
    store.write_receipt(
        plan["plan_id"],
        {
            "plan_id": plan["plan_id"],
            "status": "waiting",
            "current_stage": "monitor",
            "waiting_stages": ["monitor"],
            "needs_continuation": True,
            "resume_token": "resume.abcdef1234567890",
            "qualification_ceiling": "engineering_validation",
        },
    )

    result = store.list_summaries(status="waiting", limit=10)

    assert result["total"] == 1
    assert result["has_more"] is False
    summary = result["plans"][0]
    assert summary["plan_id"] == plan["plan_id"]
    assert summary["status"] == "waiting"
    assert summary["resume_token"] == "resume.abcdef1234567890"
    assert summary["qualification_ceiling"] == "engineering_validation"
    assert "steps" not in summary
    assert "remote_workdir" not in str(summary)
    assert "safe-token" not in str(summary)


def test_list_summaries_is_deterministic_and_reports_corrupt_records(tmp_path) -> None:
    store = ResearchPlanStore(tmp_path)
    first = _plan()
    second = {**_plan(), "plan_id": "research-plan.abcdef1234567890"}
    store.write(first)
    store.write(second)
    corrupt = store.path("research-plan.1234567890abcdef")
    corrupt.write_text("{", encoding="utf-8")

    result = store.list_summaries(limit=1)

    assert result["total"] == 2
    assert result["has_more"] is True
    assert len(result["plans"]) == 1
    assert result["skipped_records"] == 1
    assert result["skipped_reasons"] == {"research_plan_invalid": 1}
    assert result["plans"][0]["plan_id"] in {
        first["plan_id"],
        second["plan_id"],
    }


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"status": "invalid"}, "research_plan_status_invalid"),
        ({"limit": 0}, "research_plan_limit_invalid"),
        ({"limit": 101}, "research_plan_limit_invalid"),
        ({"limit": True}, "research_plan_limit_invalid"),
    ],
)
def test_list_summaries_rejects_unsafe_filters(tmp_path, kwargs, error) -> None:
    with pytest.raises(ResearchPlanStoreError, match=error):
        ResearchPlanStore(tmp_path).list_summaries(**kwargs)


@pytest.fixture
def task_objective(tmp_path):
    store = ResearchPlanStore(tmp_path)
    objective = store.capture_objective(
        "Preserve task evidence through feedback retries without answering the research question.",
        scope_manifest={"branches": [{
            "branch_ref": "inputs", "research_question_ref": "question.inputs",
            "question": "Were the input preparation and later execution observed?",
        }]},
    )
    record = {
        "objective_ref": objective["objective_ref"],
        "branch_ref": "inputs", "research_question_ref": "question.inputs",
        "task_id": "task-1", "action": "status", "job_ids": ["123"],
    }
    return store, objective["objective_ref"], record


def test_duplicate_task_feedback_does_not_rewrite_the_objective(task_objective, monkeypatch):
    store, reference, record = task_objective
    record = {**record, "event_id": "event-1", "recorded_at_ns": 10, "status": "running"}
    record_ref = "chem-task://project/task-1/event-1"
    store.record_task_result(record, record_ref)
    before = store.path(reference).read_bytes()

    def unexpected_write(*_args):
        pytest.fail("duplicate feedback rewrote the canonical objective")

    monkeypatch.setattr(store, "_write", unexpected_write)
    store.record_task_result(record, record_ref)

    assert store.path(reference).read_bytes() == before


def test_delayed_task_feedback_cannot_replace_a_newer_event(task_objective):
    store, reference, record = task_objective
    running = {**record, "event_id": "event-1", "recorded_at_ns": 10, "status": "running"}
    completed = {**record, "event_id": "event-2", "recorded_at_ns": 20, "status": "completed",
                 "scheduler_terminal_confirmed": True}
    store.record_task_result(running, "chem-task://project/task-1/event-1")
    store.record_task_result(completed, "chem-task://project/task-1/event-2")
    before = store.path(reference).read_bytes()

    store.record_task_result(running, "chem-task://project/task-1/event-1")

    objective = ResearchPlanStore(store.project_root).read_objective(reference)
    assert objective["branch_states"]["inputs"]["task_evidence"]["task-1"]["status"] == "completed"
    assert store.path(reference).read_bytes() == before
    assert objective["objective_status"] == "active"
    assert objective["branch_states"]["inputs"]["status"] != "answered"


@pytest.mark.parametrize("failure", ["partial-write", "fsync", "replace"])
def test_receipt_write_failure_preserves_previous_record_and_can_retry(tmp_path, monkeypatch, failure):
    from chem_compute_ops import research_plan_store as module

    store = ResearchPlanStore(tmp_path)
    plan_id = _plan()["plan_id"]
    store.write(_plan())
    receipt = {"plan_id": plan_id, "status": "waiting", "resume_token": "resume.original"}
    store.write_receipt(plan_id, receipt)
    before = store.path(plan_id).read_bytes()
    create_temporary = module.tempfile.NamedTemporaryFile

    @contextmanager
    def partial_file(**kwargs):
        with create_temporary(**kwargs) as handle:
            class PartialWriter:
                name = handle.name

                def write(self, data):
                    handle.write(data[:len(data) // 2])
                    handle.flush()
                    raise OSError("partial write before publication")

            yield PartialWriter()

    def fail(*_args):
        raise OSError("interrupted durable publication")

    completed = {"plan_id": plan_id, "status": "completed"}
    with monkeypatch.context() as failing:
        if failure == "partial-write":
            failing.setattr(module.tempfile, "NamedTemporaryFile", partial_file)
        else:
            failing.setattr(module.os, failure, fail)
        with pytest.raises(ResearchPlanStoreError, match="research_plan_write_failed"):
            store.write_receipt(plan_id, completed)

    fresh = ResearchPlanStore(tmp_path)
    assert fresh.path(plan_id).read_bytes() == before
    assert fresh.read(plan_id)["latest_receipt"] == receipt
    assert not list(fresh.directory.glob(".plan.*.tmp"))
    fresh.write_receipt(plan_id, completed)
    assert ResearchPlanStore(tmp_path).read(plan_id)["latest_receipt"] == completed


@pytest.mark.parametrize("after_replace", [False, True])
def test_process_exit_during_receipt_publication_keeps_a_complete_record(tmp_path, after_replace):
    store = ResearchPlanStore(tmp_path)
    plan_id = _plan()["plan_id"]
    store.write(_plan())
    store.write_receipt(plan_id, {"plan_id": plan_id, "status": "waiting"})
    source_root = Path(__file__).resolve().parents[3]
    code = """
import os
import sys
from pathlib import Path

source_root = Path(sys.argv[1])
sys.path[:0] = [str(path) for path in sorted((source_root / "packages").glob("*/src"))]
from chem_compute_ops import research_plan_store as module

assert Path(module.__file__).is_relative_to(source_root)
replace = module.os.replace
def interrupted_replace(source, destination):
    if sys.argv[3] == "after":
        replace(source, destination)
    os._exit(23)
module.os.replace = interrupted_replace
module.ResearchPlanStore(sys.argv[2]).write_receipt(
    sys.argv[4], {"plan_id": sys.argv[4], "status": "completed"}
)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, str(source_root), str(tmp_path),
         "after" if after_replace else "before", plan_id],
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert completed.returncode == 23, completed.stderr
    fresh = ResearchPlanStore(tmp_path)
    assert fresh.read(plan_id)["latest_receipt"]["status"] == (
        "completed" if after_replace else "waiting"
    )
    assert fresh.list_summaries()["total"] == 1
    # A stranded private temporary file is never mistaken for an executable plan.
    fresh.write_receipt(plan_id, {"plan_id": plan_id, "status": "completed"})
    assert fresh.read(plan_id)["latest_receipt"]["status"] == "completed"
