"""Task-bound local execution evidence, with no solver or scheduler access."""

import json
import os

import pytest

from chem_compute_ops import project_execution as execution
from chem_compute_ops import project_local_run as local


@pytest.fixture
def case(tmp_path, monkeypatch):
    project = tmp_path / "project"
    workdir = project / "water"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setattr(execution, "latest_task", lambda args: {})
    args = dict(backend="local", engine="orca", task_id="water", workdir=str(workdir),
                project_root=str(project), execute=True)
    directory, _ = local.task_directory(args)
    directory.mkdir(parents=True)
    return args, directory, workdir


def _receipts(case):
    args, directory, workdir = case
    identifier = "a" * 32
    info = workdir.stat()
    spec = dict(id=identifier, project=args["project_root"], workdir=str(workdir),
                workdir_identity=[info.st_dev, info.st_ino], input_file="water.inp",
                directory_claim=True, engine="orca", task_id=args["task_id"],
                outputs=["water.out", "stderr"])
    local._publish(workdir / ".chem-compute-local-run", {"id": identifier})
    local._publish(directory / "local-run.json", spec)
    (workdir / "water.out").write_bytes(b"synthetic output")
    (workdir / "stderr").touch()
    return dict(id=identifier, status="completed", exit_code=0,
                outputs={name: execution.file_identity(workdir / name) for name in spec["outputs"]})


@pytest.mark.parametrize("fault", ["other_task", "engine", "stderr_only", "empty", "bool", "float", "duplicate",
                                   "nan", "deep", "oversize", "unknown_id", "broken", "hash_type"])
def test_exit_receipt_must_belong_to_task_and_contain_primary_output(case, fault):
    args, directory, workdir = case
    receipt = _receipts(case)
    path = directory / "local-run-exit.json"
    if fault == "other_task":
        spec = directory / "local-run.json"
        spec.write_text(json.dumps({**json.loads(spec.read_bytes()), "task_id": "other"}))
    if fault == "engine":
        args["engine"] = "gaussian"
    if fault == "stderr_only":
        del receipt["outputs"]["water.out"]
    if fault == "empty":
        (workdir / "water.out").write_bytes(b"")
        receipt["outputs"]["water.out"] = execution.file_identity(workdir / "water.out")
    if fault == "unknown_id":
        args["_project_local_run_id"] = "b" * 32
    if fault == "hash_type":
        receipt["outputs"]["water.out"]["sha256"] = int("1" * 64)
    if fault in {"bool", "float"}:
        receipt["exit_code"] = False if fault == "bool" else 0.0
    raw = json.dumps(receipt)
    if fault == "duplicate":
        raw = '{"status":"failed",' + raw[1:]
    if fault == "nan":
        raw = '{"pid":NaN,' + raw[1:]
    if fault == "deep":
        raw = "[" * 20000 + "]" * 20000
    if fault == "oversize":
        raw += " " * (1024 * 1024)
    path.write_text(raw if fault != "broken" else "{")
    result = local.observe_local_run(args)
    assert result["status"] == "uncertain" and result["retry_permitted"] is False
    assert result["next_action"] == "reconcile" and "local_output_receipt" not in result
    blocked = execution.ProjectExecutionRuntime().collect(args, ["water.out", "stderr"])
    assert blocked["status"] == "blocked" and not blocked.get("output_identity")


@pytest.mark.parametrize("target", ["receipt", "output"])
def test_regular_file_replaced_by_device_before_open(case, monkeypatch, target):
    args, directory, workdir = case
    path = (directory / "local-run.json") if target == "receipt" else (workdir / "water.out")
    path.write_bytes(b"{}")
    original_open = os.open

    def swapped(filename, *positional, **kwargs):
        return original_open(os.devnull if filename == path else filename, *positional, **kwargs)

    runtime = execution.ProjectExecutionRuntime()
    with monkeypatch.context() as m:
        m.setattr(os, "open", swapped)
        if target == "receipt":
            with pytest.raises(ValueError, match="local_run_receipt_invalid"):
                local._read(path)
        else:
            with pytest.raises(ValueError, match="file_identity_requires_regular_file"):
                execution.file_identity(path)
            rejected = runtime.collect(args, ["water.out"])
            assert rejected["blockers"] == ["collection_local_file_changed"]
            assert rejected["next_action"] == "collect"
    if target == "output":
        assert runtime.collect(args, ["water.out"])["integrity_passed"]
        with pytest.raises(ValueError, match="file_identity_requires_regular_file"):
            execution.file_identity(workdir)


def test_valid_recovered_receipt_and_later_output_change(case):
    args, directory, workdir = case
    receipt = _receipts(case)
    runtime = execution.ProjectExecutionRuntime()
    assert runtime.observe(args, [])["status"] == "uncertain"
    local._publish(directory / "local-run-exit.json", receipt)
    observed = runtime.observe({**args, "include_logs": True}, ["water.out"])
    assert observed["status"] == "completed" and observed["logs"][0]["text"] == "synthetic output"
    assert runtime.collect(args, ["water.out"])["integrity_passed"] is True
    (workdir / "water.out").write_bytes(b"changed")
    assert runtime.collect(args, ["water.out"])["blockers"] == ["local_run_output_identity_changed:water.out"]


@pytest.mark.parametrize("fault", ["symlink", "absolute", "parent", "workdir", "internal_alias"])
def test_import_checks_scope_before_reading_bytes(case, monkeypatch, fault):
    args, _, workdir = case
    outside = workdir.parent / "sibling.out"
    outside.write_bytes(b"unrelated")
    name = "water.out"
    if fault in {"symlink", "workdir", "internal_alias"}:
        try:
            if fault == "workdir":
                alias = workdir.with_name("alias")
                alias.symlink_to(workdir, target_is_directory=True)
                args["workdir"] = str(alias)
                (workdir / name).touch()
            else:
                target = outside if fault == "symlink" else workdir / "other"
                target.touch()
                (workdir / name).symlink_to(target)
        except OSError:
            pytest.skip("symlinks unavailable")
    elif fault == "absolute":
        name = str(outside)
    else:
        name = "../sibling.out"
    monkeypatch.setattr(execution, "file_identity", lambda path: pytest.fail("read out of scope"))
    result = execution.ProjectExecutionRuntime().collect(args, [name])
    assert result["status"] == "blocked" and "output_identity" not in result


def test_log_tail_keeps_exactly_aligned_first_line(tmp_path):
    path = tmp_path / "case.log"
    data = b"ENERGY\n" + b"x" * (local._LOG_TAIL_BYTES - 8) + b"\n"
    path.write_bytes(b"first line\n" + data)
    log = local.local_log_tail(tmp_path, path.name)
    assert log["truncated"] and log["last_line_complete"]
    assert log["text"].encode() == data
    assert local.local_log_tail(tmp_path, "../case.log")["status"] == "unsafe"
    assert local.local_log_tail(tmp_path, "missing")["status"] == "missing"
