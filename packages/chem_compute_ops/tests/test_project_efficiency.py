"""Regression checks for repeated user operations and content-bound reuse."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import chem_compute_ops.project_execution as execution
from chem_compute_ops.project_task_store import save_task_event
from packages.chem_compute_ops.tests.test_project_application import prepare_gaussian

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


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
