"""Source MCP and real subprocess recovery on a dedicated project authority."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from urllib.parse import urlsplit

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, mcp_notification, skill_example
from jsonschema import validate

REPO = Path(__file__).resolve().parents[3]
SUBMIT = "chem_compute_project_submit"
RECONCILE = "chem_compute_project_reconcile"
STATUS = "chem_compute_project_status"
COLLECT = "chem_compute_project_collect"
ANALYZE = "chem_compute_project_analyze"
RECOVER = "chem_compute_project_recover"
PREPARE = "chem_compute_project_prepare"
TASKS = "chem_compute_project_tasks"
MONITOR = "chem_compute_project_monitor"

_SERVER = """
import os, sys
sys.path.insert(0, sys.argv[1])
import chem_mcp_server, mcp_router_catalog
from chem_compute_ops import project_task_store
from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore

def no_remote(**_):
    raise AssertionError("an isolated local project must never call SSH")

save = project_task_store.save_task_event
mode = sys.argv[2]
def injected(arguments, **event):
    if event['action'] != 'submit' or not event['result'].get('local_run_id'):
        return save(arguments, **event)
    if mode == 'crash':
        os._exit(73)
    if mode == 'disconnect':
        from contextlib import contextmanager
        import psycopg
        original = PostgresqlDurableStateStore._connect
        @contextmanager
        def disconnected(store):
            with original(store) as connection:
                backend = connection.info.backend_pid
                with psycopg.connect(store.dsn, autocommit=True) as control:
                    assert control.execute('select pg_terminate_backend(%s)', (backend,)).fetchone()[0]
                yield connection
        PostgresqlDurableStateStore._connect = disconnected
        try:
            return save(arguments, **event)
        finally:
            PostgresqlDurableStateStore._connect = original
    return save(arguments, **event)

project_task_store.save_task_event = injected
mcp_router_catalog.run_remote_process = no_remote
raise SystemExit(chem_mcp_server.main([]))
"""

_SOLVER = """
import os, pathlib, sys, time
root = pathlib.Path(os.environ["CHEM_TEST_SOLVER_DIR"])
assert pathlib.Path(sys.argv[1]).read_text().startswith("! HF STO-3G SP")
with (root / "invocations").open("a") as stream:
    stream.write(str(os.getpid()) + "\\n")
print("Program Version 6.1.0", flush=True)
print("FINAL SINGLE POINT ENERGY -75.123", end="", flush=True)
(root / "running").touch()
for _ in range(400):
    if (root / "release").exists():
        break
    time.sleep(0.025)
else:
    raise SystemExit(80)
if (root / "fail").exists():
    raise SystemExit(42)
print("456", flush=True)
print("****ORCA TERMINATED NORMALLY****", flush=True)
"""


@contextmanager
def _server(env, mode="normal"):
    with subprocess.Popen(
        [sys.executable, "-c", _SERVER, str(REPO / "tools/mcp"), mode],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    ) as process:
        try:
            initialize_mcp(process)
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)


def _wait_for(check, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.03)
    pytest.fail("local process did not reach expected state")


@pytest.fixture
def native_case(tmp_path):
    if os.name != "posix":
        pytest.skip("local ORCA process port requires POSIX")
    dsn = os.getenv("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN")
    if not dsn:
        pytest.skip("requires dedicated PostgreSQL test database")
    destination = urlsplit(dsn)
    assert (destination.hostname, destination.port, destination.path) == ("localhost", 54329, "/chem_compute_test")
    from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore
    from psycopg import connect, sql

    schema = "test_local_native_" + uuid.uuid4().hex[:12]
    PostgresqlDurableStateStore(dsn=dsn, schema=schema)
    root = tmp_path / "project"
    root.mkdir()
    (root / "water.inp").write_text(
        "! HF STO-3G SP\n%maxcore 64\n* xyz 0 1\nO 0 0 0\nH 0 0 0.95\nH 0.9 0 -0.3\n*\n"
    )
    exe = tmp_path / "controlled-orca"
    exe.write_text(f"#!{sys.executable}\n{_SOLVER}")
    exe.chmod(0o700)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    env = {**os.environ, "CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
           "CHEM_COMPUTE_EXECUTION_MODE": "assist", "CHEM_COMPUTE_TASK_AUTHORITY_DSN": dsn,
           "CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA": schema, "CHEM_TEST_SOLVER_DIR": str(tmp_path),
           "CHEM_COMPUTE_LOCAL_ORCA_EXECUTABLE": str(exe)}
    try:
        yield tmp_path, root, env
    finally:
        (tmp_path / "release").touch()
        with connect(dsn) as connection:
            connection.execute(sql.SQL("drop schema {} cascade").format(sql.Identifier(schema)))


def _discover(process, names):
    assert "local-runtime" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
    result = call_mcp_tool(process, "chem_compute_list_tools", {
        "server": "chem-compute", "tools": names, "detail": "full",
    }, 3)
    assert result["status"] == "ok", result
    schemas = {row["name"]: row["inputSchema"] for row in result["tools"]}
    assert set(schemas) == set(names)
    return schemas


@pytest.mark.parametrize("fault", ["normal", "disconnect", "crash", "solver_failed", "timeout", "truncated"])
def test_native_local_run_reconciles_without_redispatch(native_case, fault, monkeypatch):
    directory, _root, env = native_case
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", env["CHEM_COMPUTE_EVIDENCE_ROOT"])
    submit = skill_example("chem-real-compute-orchestration", SUBMIT, case="local_orca_checked_input")
    reconcile = skill_example("chem-real-compute-orchestration", RECONCILE, case="local_orca_lost_reply")
    context = {"task_id": submit["task_id"], "engine": "orca", "backend": "local",
               "receipt_detail": "full", "execute": True}
    prepare = {**context, "input_path": "water.inp", "task_family": "single_point",
               "resources": {"nodes": 1, "ntasks": 1, "mem": "256M", "partition": "local",
                             "walltime": "00:00:02" if fault == "timeout" else "00:00:10"}}
    if fault == "solver_failed":
        (directory / "fail").touch()
    if fault == "truncated":
        # A controlled executable claims exit success with no native end marker.
        path = Path(env["CHEM_COMPUTE_LOCAL_ORCA_EXECUTABLE"])
        path.write_text(path.read_text().replace('print("****ORCA TERMINATED NORMALLY****", flush=True)', "pass"))
    with _server(env, fault) as process:
        schemas = _discover(process, [PREPARE, SUBMIT, RECONCILE, STATUS, COLLECT, ANALYZE, RECOVER])
        for name, example in ((SUBMIT, submit), (RECONCILE, reconcile), (PREPARE, prepare)):
            validate(example, schemas[name])
        applied = call_mcp_tool(process, PREPARE, prepare, 4)
        assert applied["status"] == "prepared", applied
        workdir = Path(applied["workdir"])
        if fault == "crash":
            mcp_notification(process, {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                       "params": {"name": SUBMIT, "arguments": submit}})
            assert process.wait(timeout=15) == 73
        else:
            submitted = call_mcp_tool(process, SUBMIT, {**submit, "receipt_detail": "full"}, 5)
            assert submitted["status"] == ("uncertain" if fault == "disconnect" else "submitted"), submitted
            assert submitted["local_run_id"] and not submitted.get("job_id")
            if fault != "disconnect":
                from chem_compute_ops.project_task_store import task_directory

                task_files, _ = task_directory({**context, "project_root": str(_root), "task_id": submit["task_id"]})
                assert not (task_files / "submit-reservation").exists()
            if fault == "disconnect":
                assert submitted["persistence_status"] == "failed"
                assert submitted["next_action"] == "reconcile"

    _wait_for((directory / "running").exists)
    with _server(env) as first, _server(env) as second:
        if fault != "timeout":
            running = call_mcp_tool(first, RECONCILE, reconcile, 8)
            assert running["status"] == "running", running
            assert running["persistence_status"] == "saved"
            assert running["local_pid"] == int((directory / "invocations").read_text())
            blocked = call_mcp_tool(first, COLLECT, {**context, "artifact_names": ["water.out"]}, 9)
            assert "completed_local_run_required" in blocked["blockers"], blocked
            with ThreadPoolExecutor(max_workers=2) as workers:
                duplicate = [workers.submit(
                    call_mcp_tool, server, SUBMIT, {**submit, "receipt_detail": "full"}, 10,
                ) for server in (first, second)]
                assert all(item.result()["submission_reused"] for item in duplicate)
            assert len((directory / "invocations").read_text().splitlines()) == 1
            (directory / "release").touch()
        expected = {"solver_failed": "failed", "timeout": "timeout"}.get(fault, "completed")

        def observed():
            result = call_mcp_tool(first, STATUS, context, 11)
            return result if result["status"] == expected else None

        complete = _wait_for(observed)
        assert complete["local_terminal_confirmed"] is True
        assert not complete.get("scheduler_terminal_confirmed")
        if fault in {"solver_failed", "timeout"}:
            assert complete["exit_code"] == (42 if fault == "solver_failed" else -9)
            blocked = call_mcp_tool(first, COLLECT, {**context, "artifact_names": ["water.out"]}, 12)
            assert "completed_local_run_required" in blocked["blockers"]
            return
        assert complete["exit_code"] == 0
        output = workdir / "water.out"
        verified = output.read_bytes()
        output.write_bytes(verified[:-1])
        changed = call_mcp_tool(first, COLLECT, {**context, "artifact_names": ["water.out"]}, 13)
        assert changed["blockers"] == ["local_run_output_identity_changed:water.out"], changed
        output.write_bytes(verified)
        collected = call_mcp_tool(first, COLLECT, {**context, "artifact_names": ["water.out"]}, 14)
        assert collected["status"] == "collected", collected
        assert collected["output_identity"]["water.out"]["sha256"] == hashlib.sha256(verified).hexdigest()
        parsed = call_mcp_tool(first, ANALYZE, context, 15)
        assert parsed["status"] in {"analyzed", "blocked"}, parsed
        assert parsed.get("scientific_qualification_passed") is not True
        if fault != "truncated":
            assert parsed["status"] == "analyzed", parsed
            assert "-75.123456" in str(parsed["analysis_result"])
        else:
            assert (parsed.get("analysis_result") or {}).get("quality", {}).get("status") != "pass"
        assert len((directory / "invocations").read_text().splitlines()) == 1


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_native_local_gaussian_irc_uses_stdin_and_keeps_direction(native_case, direction, monkeypatch):
    directory, root, env = native_case
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", env["CHEM_COMPUTE_EVIDENCE_ROOT"])
    gaussian_input = root / "irc.gjf"
    gaussian_input.write_text(
        "%chk=irc.chk\n%nprocshared=1\n%mem=256MB\n"
        f"#p HF/3-21G IRC=(CalcFC,{direction})\n\n"
        "IRC fixture\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    )
    executable = directory / "controlled-gaussian"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\nfrom pathlib import Path\n"
        "text = sys.stdin.read()\n"
        "assert '%chk=irc.chk' in text\n"
        "assert Path(os.environ['GAUSS_SCRDIR']).is_dir()\n"
        "print('Entering Gaussian System, Link 0=g16')\n"
        f"assert 'CalcFC,{direction}' in text\n"
        f"print('Point Number 1 in {direction.upper()} path direction.')\n"
        f"print('Point Number 2 in {direction.upper()} path direction.', flush=True)\n"
        "control = Path(os.environ['CHEM_TEST_SOLVER_DIR'])\n"
        "(control / 'running').touch()\n"
        "for _ in range(400):\n"
        "    if (control / 'release').exists():\n"
        "        break\n"
        "    time.sleep(0.025)\n"
        "else:\n"
        "    raise SystemExit(80)\n"
        "print('Reaction path calculation complete.')\n"
        "print('SCF Done: E(RHF) = -1.100000 A.U.')\n"
        "print('Normal termination of Gaussian 16')\n"
    )
    executable.chmod(0o700)
    env["CHEM_COMPUTE_LOCAL_GAUSSIAN_EXECUTABLE"] = str(executable)
    with _server(env) as process:
        schemas = _discover(process, [PREPARE, SUBMIT, STATUS, MONITOR, COLLECT, ANALYZE, RECOVER, RECONCILE, TASKS])
        common = {"project_root": str(root), "task_id": "irc-local", "engine": "gaussian",
                  "backend": "local", "input_path": "irc.gjf", "task_family": "irc",
                  "resources": {"nodes": 1, "ntasks": 1, "mem": "256M", "partition": "local",
                                "walltime": "00:00:10"}}
        prepared = call_mcp_tool(process, PREPARE, {**common, "execute": True}, 20)
        assert prepared["status"] == "prepared", prepared
        task_args = {"project_root": str(root), "task_id": "irc-local", "receipt_detail": "full", "execute": True}
        example = skill_example("chem-real-compute-orchestration", SUBMIT, case="local_gaussian_irc")
        request = {**example, **task_args}
        validate(request, schemas[SUBMIT])
        if direction == "forward":
            with _server({**env, "CHEM_COMPUTE_LOCAL_GAUSSIAN_EXECUTABLE": ""}) as unconfigured:
                unavailable = call_mcp_tool(unconfigured, SUBMIT, request, 21)
                assert unavailable["status"] == "blocked"
                assert unavailable["blockers"] == ["local_engine_execution_not_configured"]
            staged_input = Path(prepared["workdir"]) / "irc.gjf"
            original_deck = staged_input.read_bytes()
            staged_input.write_bytes(original_deck + b"\n")
            changed = call_mcp_tool(process, SUBMIT, request, 21)
            assert changed["blockers"] == ["sealed_input_identity_changed"]
            staged_input.write_bytes(original_deck)
        submitted = call_mcp_tool(process, SUBMIT, request, 21)
        assert submitted["status"] == "submitted", str(submitted)
        assert submitted["local_run_id"] and "job_id" not in submitted
        from chem_compute_ops.project_task_store import task_directory

        task_files, _ = task_directory(task_args)
        _wait_for((directory / "running").exists)
        live = call_mcp_tool(process, STATUS, {**task_args, "include_progress": True}, 22)
        assert live["status"] == "running", live
        assert live["progress"]["parsed"]["family_evidence"]["irc_" + direction + "_points"] == 2
        assert sum(item.get("bytes_read", 0) for item in live["logs"]) <= 3 * 32 * 1024
        monitor_example = skill_example("chem-real-compute-orchestration", MONITOR, case="one_shot_non_vasp_monitor")
        monitor = call_mcp_tool(process, MONITOR, {
            **monitor_example, **{key: value for key, value in task_args.items() if key != "receipt_detail"}
        }, 22)
        assert monitor["monitor"]["lifecycle"] == "running", monitor
        assert monitor["monitor"]["process"]["status"] == "running"
        assert monitor["next_action"] == "monitor"
        (directory / "release").touch()
        _wait_for((task_files / "local-run-exit.json").exists)
        status = call_mcp_tool(process, STATUS, task_args, 23)
        assert status["status"] == "completed", status
        monitor = call_mcp_tool(process, MONITOR,
                                {key: value for key, value in task_args.items() if key != "receipt_detail"}, 23)
        assert monitor["monitor"]["lifecycle"] == "completed", monitor
        assert monitor["next_action"] == "collect"
        exit_path = task_files / "local-run-exit.json"
        original_receipt = exit_path.read_bytes()
        exit_path.write_text(json.dumps({**json.loads(original_receipt), "id": "0" * 32}))
        reconcile = {key: value for key, value in task_args.items() if key != "receipt_detail"}
        validate(reconcile, schemas[RECONCILE])
        conflict = call_mcp_tool(process, RECONCILE, reconcile, 24)
        assert conflict["status"] == "uncertain" and "local_run_receipt_invalid" in conflict["blockers"]
        exit_path.write_bytes(original_receipt)
        reconciled = call_mcp_tool(process, RECONCILE, reconcile, 25)
        assert reconciled["status"] == "completed", reconciled
        collected = call_mcp_tool(process, COLLECT, {**task_args, "artifact_names": ["irc.log"]}, 26)
        assert collected["status"] == "collected", collected
        analyzed = call_mcp_tool(process, ANALYZE, task_args, 27)
        assert analyzed["status"] == "analyzed", analyzed
        evidence = analyzed["analysis_result"]["family_evidence"]
        assert evidence["irc_" + direction + "_points"] == 2
        assert evidence["irc_" + ("reverse" if direction == "forward" else "forward") + "_points"] == 0
        assert analyzed["analysis_result"]["last_scf_energy_hartree"] == pytest.approx(-1.1)
        recovery = {**reconcile, "new_task_id": "irc-local-recovered", "recovery_mode": "original"}
        validate(recovery, schemas[RECOVER])
        recovered = call_mcp_tool(process, RECOVER, recovery, 28)
        assert recovered["status"] == "inputs_recovered", recovered
        assert (Path(recovered["workdir"]) / "irc.gjf").read_bytes() == gaussian_input.read_bytes()
        assert not (Path(recovered["workdir"]) / "irc.log").exists()
        batch = {"project_root": str(root), "view": "results",
                 "task_ids": ["irc-local-recovered", "irc-local", "missing"]}
        validate(batch, schemas[TASKS])
        recorded = call_mcp_tool(process, TASKS, batch, 29)
        assert recorded["missing_task_ids"] == ["missing"]
        assert [item["task_id"] for item in recorded["tasks"]] == batch["task_ids"][:2]
        child, parent = recorded["tasks"]
        assert child["backend"] == parent["backend"] == "local"
        assert parent["local_run_id"] == submitted["local_run_id"]
        assert parent["local_terminal_confirmed"] and parent["exit_code"] == 0


def test_local_directory_claim_allows_only_one_independent_task(native_case, monkeypatch):
    directory, root, env = native_case
    from chem_compute_ops.project_execution import file_identity
    from chem_compute_ops.project_task_store import task_directory

    from chem_compute_ops import project_local_run as runtime

    for name in ("CHEM_COMPUTE_EVIDENCE_ROOT", "CHEM_TEST_SOLVER_DIR", "CHEM_COMPUTE_LOCAL_ORCA_EXECUTABLE"):
        monkeypatch.setenv(name, env[name])
    workdir = root / "shared-run"
    workdir.mkdir()
    (workdir / "water.inp").write_bytes((root / "water.inp").read_bytes())
    record = {"preparation_plan": {"input_file": "water.inp", "local_bundle_dir": str(workdir)},
              "input_identity": {"water.inp": file_identity(workdir / "water.inp")}}
    arguments = {"project_root": str(root), "workdir": str(workdir), "engine": "orca",
                 "backend": "local", "execute": True, "resources": {"walltime": "00:00:10"}}
    gate = Barrier(2)
    publish = runtime._publish

    def concurrent_claim(path, data):
        if path.name == ".chem-compute-local-run":
            gate.wait(timeout=5)
        publish(path, data)

    monkeypatch.setattr(runtime, "_publish", concurrent_claim)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(runtime.submit_local_run, {**arguments, "task_id": task}, record,
                                   ["water.out", "stderr"]) for task in ("first", "second")]
        first, second = [future.result(timeout=10) for future in futures]
    assert {first["status"], second["status"]} == {"submitted", "blocked"}
    blocked, winner = (first, "second") if first["status"] == "blocked" else (second, "first")
    assert blocked["blockers"] == ["local_run_directory_already_claimed"]
    _wait_for((directory / "running").exists)
    (directory / "release").touch()
    selected = {**arguments, "task_id": winner}
    task_files, _ = task_directory(selected)
    _wait_for((task_files / "local-run-exit.json").exists)
    assert len((directory / "invocations").read_text().splitlines()) == 1
    assert runtime.observe_local_run(selected)["status"] == "completed"
    displaced = root / "displaced"
    workdir.rename(displaced)
    workdir.mkdir()
    (workdir / ".chem-compute-local-run").write_bytes((displaced / ".chem-compute-local-run").read_bytes())
    assert runtime.observe_local_run(selected)["blockers"] == ["local_run_receipt_invalid"]
