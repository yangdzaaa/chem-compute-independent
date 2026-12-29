"""Regression checks for repeated user operations and content-bound reuse."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import chem_compute_ops.project_execution as execution
import pytest
from chem_compute_ops.project_task_store import latest_task, read_task_record, save_task_event
from packages.chem_compute_ops.tests.test_project_application import prepare_gaussian

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_failed_snapshot_cannot_erase_dispatch_or_rewrite_history(application):
    app, _, root, _ = application
    prepared = prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    source = root / "inputs/water.gjf"
    item = {**execution.file_identity(source), "snapshot_path": str(source)}
    wrong = {"water.gjf": {**item, "bytes": 1}}
    with pytest.raises(ValueError, match="input_snapshot_size_mismatch"):
        save_task_event(args, action="prepare", result={"status": "prepared", "input_identity": wrong})
    assert latest_task(args)["event_id"] == prepared["event_id"]
    reply = {"status": "submitted", "job_id": "123", "input_identity": wrong,
             "warnings": ["prior_warning"]}
    reference = save_task_event(args, action="submit", result=reply)
    record = latest_task(args)
    assert record["job_ids"] == ["123"] and record["status"] == "submitted"
    assert reply["warnings"] == ["prior_warning", "input_snapshot_unavailable"]
    assert record["warnings"] == reply["warnings"]
    details = record["input_identity"]["water.gjf"]
    assert details["sha256"] == item["sha256"] and details["snapshot_unavailable"]
    assert "snapshot_path" not in details and details["bytes"] == source.stat().st_size
    assert reply["input_identity"]["water.gjf"] == details
    save_task_event(args, action="status", result={"status": "running"})
    assert latest_task(args)["job_ids"] == ["123"]
    assert read_task_record(reference, args)["job_ids"] == ["123"]
    assert not app.call("tasks", {"view": "full"})["tasks"][0]["can_submit"]


def test_damaged_copy_does_not_stop_status_and_recovery_restores_binding(application):
    app, _, root, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    source = root / "inputs/water.gjf"
    item = {**execution.file_identity(source), "snapshot_path": str(source)}
    reference = save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "123", "input_identity": {"water.gjf": item},
    })
    original = latest_task(args)
    stored = Path(original["input_identity"]["water.gjf"]["snapshot_path"])
    stored.write_bytes(b"damaged")
    reply = {"status": "running"}
    save_task_event(args, action="status", result=reply)
    current = latest_task(args)
    assert "input_snapshot_unavailable" in reply["warnings"]
    assert "snapshot_path" not in current["input_identity"]["water.gjf"]
    assert current["calculation_id"] == original["calculation_id"]
    assert current["job_ids"] == ["123"]
    with pytest.raises(ValueError, match="retained_input_identity_mismatch"):
        save_task_event(args, action="submit_intent", result={"status": "planned"})
    assert read_task_record(reference, args)["input_identity"] == original["input_identity"]
    stored.write_bytes(source.read_bytes())
    save_task_event(args, action="status", result={"status": "running"})
    repaired = latest_task(args)
    assert repaired["input_identity"] == original["input_identity"]
    assert repaired["calculation_id"] == current["calculation_id"]
    assert "input_snapshot_unavailable" not in repaired["warnings"]


def test_status_cannot_adopt_new_files_after_dispatch(application):
    app, _, _, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    original = latest_task(args)
    (Path(args["workdir"]) / "POSCAR").write_bytes(b"unrelated later file")
    save_task_event(args, action="status", result={"status": "running"})
    current = latest_task(args)
    assert current["input_identity"] == original["input_identity"]
    assert current["calculation_id"] == original["calculation_id"]


@pytest.mark.parametrize("malformed", [
    ["bad receipt"], {"../water.gjf": {"snapshot_path": "/invalid"}}, {"water.gjf": None},
])
def test_malformed_snapshot_does_not_lose_uncertain_dispatch(application, malformed):
    app, _, _, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    receipt = {"status": "unknown", "submission_uncertain": True, "input_identity": malformed}
    save_task_event(args, action="submit", result=receipt)
    record = latest_task(args)
    assert record["submission_uncertain"] is True
    assert "input_snapshot_unavailable" in receipt["warnings"]
    assert "../water.gjf" not in record["input_identity"]
    assert all(isinstance(item, dict) for item in record["input_identity"].values())
    assert not app.call("tasks", {"view": "full"})["tasks"][0]["can_submit"]


def test_post_dispatch_failure_on_one_file_keeps_other_snapshot(application, monkeypatch):
    from chem_compute_ops import project_task_events as events

    app, _, root, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    source = root / "inputs/water.gjf"
    item = {**execution.file_identity(source), "snapshot_path": str(source)}
    publish = events.publish_new_bytes

    def fail_one(path, *args, **kwargs):
        if path.name == "second":
            raise OSError("injected disk fault")
        return publish(path, *args, **kwargs)

    monkeypatch.setattr(events, "publish_new_bytes", fail_one)
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_ids": ["123", "124"],
        "input_identity": {"water.gjf": item, "second": dict(item)},
    })
    record = latest_task(args)
    assert record["job_ids"] == ["123", "124"]
    details = record["input_identity"]
    assert Path(details["water.gjf"]["snapshot_path"]).read_bytes() == source.read_bytes()
    assert details["second"]["snapshot_unavailable"] and "snapshot_path" not in details["second"]
    assert record["warnings"].count("input_snapshot_unavailable") == 1


def test_listing_uses_version_signal_without_reading_input(application, monkeypatch):
    app, _, root, _ = application
    prepared = prepare_gaussian(app)
    source = root / "inputs/water.gjf"
    original_read = Path.read_bytes
    reads = []

    def read(path):
        if path == source:
            reads.append(path)
        return original_read(path)

    hashes = []
    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(execution, "file_identity", lambda path: hashes.append(path))
    listed = app.call("tasks", {"view": "summary"})["tasks"][0]
    assert listed["checked_version"] == prepared["check_id"]
    assert listed["checked_at"] and not listed["check_stale"]
    assert "operation_results" not in listed and listed["task_record_ref"]
    before = source.stat()
    source.write_bytes(original_read(source).replace(b"0.95", b"0.96"))
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert app.call("tasks", {"view": "full"})["tasks"][0]["check_stale"]
    assert not hashes and not reads


def analysis_fixture(application):
    app, runtime, _, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    output = Path(args["workdir"]) / "water.log"
    output.write_bytes(b"energy=-75.0 Hartree\n")
    identity = execution.file_identity(output)
    save_task_event(args, action="collect", result={"status": "collected",
        "output_identity": {output.name: identity}, "output_origin": "local_import",
        "output_collected": True, "integrity_passed": True})
    calls = []

    def parse(workdir, arguments):
        calls.append(arguments.get("parser_parameters"))
        return {"status": "analyzed", "output_parsed": True, "parser_contract": "test.energy.v1",
                "analysis_result": {"energy": -75.0, "unit": "Hartree", "source_sha256": identity["sha256"]}}

    return app, runtime, args, output, parse, calls


def test_repeated_analysis_reuses_result_but_options_method_and_bytes_invalidate(application):
    app, runtime, _args, output, parser, calls = analysis_fixture(application)
    app.actions["analyze"] = lambda values: runtime.analyze(values, parser)
    first = app.call("analyze", {"task_id": "water", "execute": True})
    second = app.call("analyze", {"task_id": "water", "execute": True})
    assert first["analysis_result"] == second["analysis_result"]
    assert second["analysis_reused"] and len(calls) == 1
    assert first["analysis_id"] == second["analysis_id"]
    changed = app.call("analyze", {"task_id": "water", "execute": True,
                                  "parser_parameters": {"reference_hartree": -74.0}})
    assert not changed["analysis_reused"] and len(calls) == 2
    assert changed["analysis_id"] != first["analysis_id"]
    versioned = app.call("analyze", {"task_id": "water", "execute": True,
                                    "analysis_method_version": "test.energy.v2"})
    assert not versioned["analysis_reused"] and len(calls) == 3
    before = output.stat()
    output.write_bytes(b"energy=-76.0 Hartree\n")
    os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))
    rejected = app.call("analyze", {"task_id": "water", "execute": True})
    assert "collected_output_identity_changed:water.log" in rejected["blockers"]
    assert len(calls) == 3


def test_analysis_detects_concurrent_rewrite_and_restore(application):
    _, runtime, args, output, parser, _ = analysis_fixture(application)
    data = output.read_bytes()
    before = output.stat()

    def concurrent(workdir, arguments):
        output.write_bytes(data.replace(b"75", b"76"))
        output.write_bytes(data)
        os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))
        return parser(workdir, arguments)

    result = runtime.analyze(args, concurrent)
    assert result["blockers"] == ["output_changed_during_analysis:water.log"]


def test_partial_batch_collection_keeps_verified_files_and_continues(application, monkeypatch):
    app, runtime, _, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    args["execute"] = True
    outputs = {"water.log": b"normal output", "stdout": b"stdout data"}
    manifest = {name: (hashlib.sha256(raw).hexdigest(), len(raw)) for name, raw in outputs.items()}
    monkeypatch.setattr(runtime, "_manifest", lambda _args, names, _maximum, **kwargs:
                        {name: manifest[name] for name in names if name in manifest})
    transfers = []

    def transfer(**values):
        transfers.append(values["command"])
        for destination in values["expected_outputs"]:
            if len(transfers) > 1 or Path(destination).name == "water.log":
                Path(destination).write_bytes(outputs[Path(destination).name])
        return {"status": "completed", "exit_code": 1 if len(transfers) == 1 else 0}

    runtime.transfer = transfer
    partial = runtime.collect(args, list(outputs), require_terminal=False)
    assert partial["collection_status"] == "partial"
    assert set(partial["output_identity"]) == {"water.log"}
    assert (Path(args["workdir"]) / "water.log").read_bytes() == outputs["water.log"]
    completed = runtime.collect(args, list(outputs), require_terminal=False)
    assert completed["collection_status"] == "completed"
    assert len(transfers) == 2 and len(transfers[0][2:-1]) == 2
    assert len(transfers[1][2:-1]) == 1
    assert completed["artifacts"][0]["reused"] is True
