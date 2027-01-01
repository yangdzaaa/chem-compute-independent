"""A collection receipt binds the whole verified group, not a series of stale hashes."""

import hashlib
import os
from pathlib import Path

import pytest
from chem_compute_ops.project_task_store import save_task_event

from chem_compute_ops import project_execution as execution

from .test_local_receipt_integrity import _receipts
from .test_local_receipt_integrity import case as case
from .test_project_application import application as application
from .test_project_application import prepare_gaussian


def _replace(path, payload):
    before = path.stat()
    other = path.with_suffix(".other")
    other.write_bytes(payload)
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    other.replace(path)


@pytest.mark.parametrize("same_bytes", [False, True])
def test_partial_remote_retry_and_same_size_replacement_during_reuse(application, monkeypatch, same_bytes):
    app, runtime, *_ = application
    prepare_gaussian(app)
    query = dict(task_id="water", execute=True)
    args, _ = app.hydrate(query)
    save_task_event(args, action="status", result=dict(status="completed", scheduler_terminal_confirmed=True, job_id="781"))
    root = Path(args["workdir"])
    large = root / "water.log"
    data = {"water.log": b"A" * 1048576, "water.chk": b"finish"}
    requests = []
    hashed = []
    identity = execution.file_identity

    def manifest(_args, names, *unused, **kwargs):
        return {name: (hashlib.sha256(blob).hexdigest(), len(blob))
                for name, blob in data.items() if name in names}

    def transfer(**kwargs):
        paths = [Path(path) for path in kwargs["expected_outputs"]]
        requests.append([path.name for path in paths])
        for path in paths:
            if len(requests) == 1 and path.name == "water.chk":
                continue
            path.write_bytes(data[path.name])
        return dict(status="completed", exit_code=0)

    def observe(path):
        if path == large:
            hashed.append(path.stat().st_size)
        if path == root / "water.chk" and swap:
            _replace(large, data["water.log"] if same_bytes else b"B" * 1048576)
        return identity(path)

    swap = False
    monkeypatch.setattr(runtime, "_manifest", manifest)
    monkeypatch.setattr(runtime, "transfer", transfer)
    monkeypatch.setattr(runtime, "observe", lambda *_: {"scheduler_terminal_confirmed": True})
    monkeypatch.setattr(execution, "local_command_path", lambda *_: "offline")
    assert app.call("collect", query)["status"] == "partial"
    monkeypatch.setattr(execution, "file_identity", observe)
    retry = app.call("collect", query)
    assert retry["status"] == "collected"
    assert requests == [["water.log", "water.chk"], ["water.chk"]]
    if os.name == "posix":
        assert hashed == [1048576]
    swap = True
    result = app.call("collect", query)
    assert len(requests) == 2
    record = app.task("water")
    if same_bytes:
        assert result["status"] == "collected"
        assert record["output_identity"]["water.log"] == identity(large)
    else:
        assert result["status"] == "partial"
        assert "collected_output_conflict:water.log" in result["blockers"]
        assert record["output_identity"] == {"water.chk": identity(root / "water.chk")}
        assert large.read_bytes() == b"B" * 1048576


@pytest.mark.parametrize("pinned", [True, False])
def test_local_group_rechecks_earlier_member(case, monkeypatch, pinned):
    args, directory, workdir = case
    receipt = _receipts(case) if pinned else None
    if receipt:
        from chem_compute_ops.project_local_run import _publish

        _publish(directory / "local-run-exit.json", receipt)
    else:
        (workdir / "water.out").write_bytes(b"synthetic output")
        (workdir / "stderr").touch()
    identity = execution.file_identity

    def read(path):
        if path.name == "stderr":
            _replace(workdir / "water.out", b"synthetic OUTPUT")
        return identity(path)

    monkeypatch.setattr(execution, "file_identity", read)
    blocked = execution.ProjectExecutionRuntime().collect(args, ["water.out", "stderr"])
    reason = "local_run_output_identity_changed:water.out" if pinned else "collection_local_file_changed"
    assert blocked["blockers"] == [reason] and not blocked.get("output_identity")


@pytest.mark.parametrize("replace", [False, True])
def test_new_output_changed_at_publication(application, monkeypatch, replace):
    app, runtime, *_ = application
    prepare_gaussian(app)
    query = dict(task_id="water", execute=True)
    args, _ = app.hydrate(query)
    save_task_event(args, action="status", result=dict(status="completed", scheduler_terminal_confirmed=True, job_id="781"))
    root = Path(args["workdir"])
    data = {"water.log": b"first", "water.chk": b"finish"}

    def transfer(**kwargs):
        for path in map(Path, kwargs["expected_outputs"]):
            path.write_bytes(data[path.name])
        return dict(status="completed", exit_code=0)

    publish = execution._publish_verified_output

    def update(staged, destination, identity):
        result = publish(staged, destination, identity)
        if destination.name == "water.log":
            if replace:
                _replace(destination, b"later")
            else:
                destination.write_bytes(b"later")
        return result

    manifest = {name: (hashlib.sha256(blob).hexdigest(), len(blob)) for name, blob in data.items()}
    monkeypatch.setattr(runtime, "_manifest", lambda *a, **kw: manifest)
    monkeypatch.setattr(runtime, "transfer", transfer)
    monkeypatch.setattr(runtime, "observe", lambda *_: {"scheduler_terminal_confirmed": True})
    monkeypatch.setattr(execution, "local_command_path", lambda *_: "offline")
    monkeypatch.setattr(execution, "_publish_verified_output", update)
    result = app.call("collect", query)
    assert result["status"] == "partial"
    assert "collected_output_conflict:water.log" in result["blockers"]
    assert app.task("water")["output_identity"] == {"water.chk": execution.file_identity(root / "water.chk")}
    assert (root / "water.log").read_bytes() == b"later"


@pytest.mark.parametrize("change", ["local", "moved", "remote"])
def test_reopen_collected_analysis_after_output_conflict(application, monkeypatch, change):
    app, runtime, *_ = application
    prepare_gaussian(app)
    call = dict(task_id="water", execute=True)
    args, _ = app.hydrate(call)
    save_task_event(args, action="status", result=dict(
        status="completed", scheduler_terminal_confirmed=True, scheduler_identity_verified=True, job_ids=["781"],
    ))
    root = Path(args["workdir"])
    log = root / "water.log"
    initial = b"SCF Done: E(RHF) = -75.0\nNormal termination of Gaussian\n"
    edited = initial.replace(b"75", b"77")
    data = {"water.log": initial, "water.chk": b"finish"}
    copied = []

    def manifest(_args, names, *unused, **kwargs):
        return {name: (hashlib.sha256(blob).hexdigest(), len(blob))
                for name, blob in data.items() if name in names}

    def transfer(**kwargs):
        for output in kwargs["expected_outputs"]:
            path = Path(output)
            path.write_bytes(data[path.name])
            copied.append(path.name)
        return dict(status="completed", exit_code=0)

    monkeypatch.setattr(runtime, "_manifest", manifest)
    monkeypatch.setattr(runtime, "transfer", transfer)
    monkeypatch.setattr(runtime, "observe", lambda *_: {"scheduler_terminal_confirmed": True})
    monkeypatch.setattr(execution, "local_command_path", lambda *_: "offline")
    assert app.call("collect", call)["status"] == "collected"
    assert app.call("analyze", call)["status"] == "analyzed"
    batch = dict(view="results", task_ids=["water", "not-yet-run"])
    before = app.call("tasks", batch)["tasks"][0]
    assert before["metrics"]["last_scf_energy_hartree"] == -75
    saved = root / "preserved.log"
    if change == "local":
        _replace(log, edited)
    elif change == "moved":
        log.rename(saved)
    else:
        data["water.log"] = edited
    blocked = app.call("analyze" if change == "moved" else "collect", call)
    assert blocked["status"] == "blocked"
    assert copied == ["water.log", "water.chk"]
    page = app.call("tasks", batch)
    assert page["missing_task_ids"] == ["not-yet-run"]
    row, = page["tasks"]
    if change == "remote":
        assert log.read_bytes() == initial and row["analysis_id"] == before["analysis_id"]
        assert row["metrics"] == before["metrics"] and row["source_rechecked"] is False
        return
    if change == "local":
        assert log.read_bytes() == edited
        log.rename(saved)
    assert row["stage"] == "completed" and row["next_action"] == "collect"
    assert row["analysis_status"] == "unavailable" and "metrics" not in row
    assert row["review"]["collection"]["expected_names"] == sorted(data)
    retry = app.call("tasks", dict(batch, review_filter={"findings": ["partial_collection"]}))
    assert retry["tasks"] == [row]
    assert "analyze" not in app.call("tasks", {"view": "full"})["tasks"][0]["available_actions"]
    old = app.call("tasks", dict(view="results", record_ref=before["task_record_ref"]))["task"]
    assert old["historical"] and old["metrics"] == before["metrics"]
    data.pop("water.log")
    assert app.call("collect", call)["blockers"] == ["artifact_missing_on_retry"]
    assert "partial_collection" in app.call("tasks", batch)["tasks"][0]["review"]["findings"]
    data["water.log"] = initial
    assert app.call("collect", call)["status"] == "collected"
    assert copied == ["water.log", "water.chk", "water.log"]
    assert app.call("analyze", call)["status"] == "analyzed"
    final = app.call("tasks", batch)["tasks"][0]
    assert final["metrics"] == before["metrics"] and "partial_collection" not in final["review"]["findings"]
    assert saved.read_bytes() == (edited if change == "local" else initial)


@pytest.mark.parametrize("status", ["failed", "timeout", "cancelled", "unverified"])
def test_collection_loss_does_not_assume_execution_success(application, status):
    app, *_ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    save_task_event(args, action="status", result=dict(
        job_ids=["781"], scheduler_terminal_confirmed=True, status="completed" if status == "unverified" else status,
    ))
    save_task_event(args, action="collect", result=dict(
        status="collected", output_origin="collected", output_identity={"water.log": {"sha256": "a"*64, "bytes": 6}},
    ))
    save_task_event(args, action="analyze", result=execution._invalidated_collection(
        "collected_output_identity_changed:water.log", app.task("water")["output_identity"],
    ))
    row = app.call("tasks", {"view": "results", "task_id": "water"})["task"]
    assert "partial_collection" in row["review"]["findings"]
    if status == "unverified":
        assert row["stage"] not in {"completed", "collected"}
    else:
        assert row["stage"] == row["scheduler_failure_stage"] == status
