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
    monitor_disconnect = mode == 'monitor_disconnect' and event['action'] == 'monitor'
    if not monitor_disconnect and (event['action'] != 'submit' or not event['result'].get('local_run_id')):
        return save(arguments, **event)
    if mode == 'crash':
        os._exit(73)
    if mode == 'disconnect' or monitor_disconnect:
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


def test_project_monitor_reads_local_aimd_attempt_via_skill(native_case):
    _, root, env = native_case
    example = skill_example("chem-real-compute-orchestration", MONITOR, case="local_cp2k_snapshot")
    request = {**example, "project_root": str(root), "aimd_attempt": 2}
    namespace = "aimd-" + hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:24]
    folder = Path(env["CHEM_COMPUTE_EVIDENCE_ROOT"]) / namespace / request["aimd_run_id"] / "attempt-2"
    folder.mkdir(parents=True)
    base = {"engine": "cp2k", "input_sha256": "a" * 64, "task": "md",
            "schema_version": "chem.compute.md.local-aimd.v1", "request_sha256": "c" * 64,
            "attempt_path": str(folder.resolve()), "run_id": request["aimd_run_id"], "attempt": 2}
    (folder / "started.json").write_text(json.dumps(base))
    with _server(env, "monitor_disconnect") as disconnected:
        failed = call_mcp_tool(disconnected, MONITOR, request, 3)
        assert failed["persistence_status"] == "failed", failed
        assert failed["next_action"] == "monitor"
        assert "task_record_ref" not in failed and "recovery" not in failed
    with _server(env) as first, _server(env) as second:
        schema = _discover(first, [MONITOR])[MONITOR]
        missing = {**request, "task_id": "missing", "aimd_run_id": "absent"}
        blocked = call_mcp_tool(first, MONITOR, missing, 4)
        assert blocked["blockers"] == ["aimd_attempt_not_found"], blocked
        assert "task_record_ref" not in blocked
        validate(request, schema)
        with ThreadPoolExecutor(max_workers=2) as pool:
            gate = Barrier(2)

            def monitor(server, args):
                gate.wait(timeout=5)
                return call_mcp_tool(server, MONITOR, args, 5)

            left = pool.submit(monitor, first, request)
            right = pool.submit(monitor, second, {**request, "task_id": "alias"})
            responses = [left.result(), right.result()]
        result = next(row for row in responses if row.get("task_record_ref"))
        rejected = next(row for row in responses if not row.get("task_record_ref"))
        assert rejected["blockers"] == ["aimd_run_id_bound_to_other_task"], rejected
        assert rejected["bound_task_id"] == result["task_id"]
        batch = skill_example("chem-real-compute-orchestration", MONITOR, case="saved_monitor_batch")
        batch.update(project_root=str(root), task_ids=[rejected["task_id"], result["task_id"], "missing"])
        validate(batch, schema)
        saved = call_mcp_tool(first, MONITOR, batch, 6)
        assert [row["status"] for row in saved["tasks"]] == ["missing", "saved", "missing"], saved
        assert saved["tasks"][1]["monitor"]["lifecycle"] == "unknown"
        assert saved["tasks"][1]["stale"] is False
        next_call = call_mcp_tool(first, TASKS, {
            "project_root": str(root), "task_id": result["task_id"],
        }, 7)["task"]["next_call"]
        assert next_call["tool"] == MONITOR
        live = call_mcp_tool(first, MONITOR, {**batch, "execute": True}, 8)
        assert live["source"] == "live_local_observation"
        assert [row["task_id"] for row in live["tasks"]] == batch["task_ids"]
        assert live["tasks"][1]["monitor"]["lifecycle"] == "unknown"
        assert live["tasks"][1]["source"] == "live"
        latest = {**request, "task_id": result["task_id"]}
        new_start = {**base, "input_sha256": "b" * 64}
        (folder / "started.json").write_text(json.dumps(new_start))
        changed = call_mcp_tool(first, MONITOR, latest, 9)
        assert changed["blockers"] == ["aimd_input_identity_changed"], changed
        assert "task_record_ref" not in changed
        mixed = call_mcp_tool(first, MONITOR, {**batch, "execute": True}, 10)
        rejected_refresh = mixed["tasks"][1]
        assert rejected_refresh["blockers"] == ["aimd_input_identity_changed"]
        assert rejected_refresh["stale"] is True
        for field in ("task_record_ref", "monitor", "monitor_snapshot", "recovery", "receipt_sha256"):
            assert rejected_refresh.get(field) is None, (field, rejected_refresh)
        (folder / "started.json").write_text(json.dumps(base))
        with _server(env, "monitor_disconnect") as disconnected:
            interrupted = call_mcp_tool(disconnected, MONITOR, {**batch, "execute": True}, 11)
            unsaved = interrupted["tasks"][1]
            assert unsaved["stale"] is True and unsaved["persistence_status"] == "failed"
            assert unsaved["next_action"] == "monitor"
            assert not unsaved.get("task_record_ref") and not unsaved.get("recovery")
        restored = call_mcp_tool(first, MONITOR, {**batch, "execute": True}, 12)
        assert not restored["tasks"][1]["stale"] and restored["tasks"][1]["task_record_ref"]
    assert result.get("state") == "exit_unconfirmed", json.dumps(result, default=str)
    assert result["monitor"]["convergence"]["status"] == "unknown"
    assert result["next_action"] == "monitor"
    assert "continuation" not in result["recovery"]


@pytest.mark.parametrize("engine", ["cp2k", "qe"])
def test_project_monitor_tracks_real_local_aimd_outputs(native_case, engine):
    _, root, env = native_case
    tool = "md_engine_aimd_run"
    if engine == "cp2k":
        executable = os.getenv("CHEM_COMPUTE_TEST_CP2K")
        basis_dir = os.getenv("CHEM_COMPUTE_TEST_CP2K_DATA")
        if not executable or not basis_dir:
            pytest.skip("requires the native CP2K executable and public basis/potential data")
        sources = {name: Path(basis_dir) / name for name in ("BASIS_MOLOPT", "GTH_POTENTIALS")}
    else:
        executable = os.getenv("CHEM_COMPUTE_TEST_PW_X")
        potential = os.getenv("CHEM_COMPUTE_TEST_H_UPF")
        if not executable or not potential:
            pytest.skip("requires the native PWscf executable and public H UPF")
        sources = {"H.upf": Path(potential)}
    receipts = {}
    for name, source in sources.items():
        data = source.read_bytes()
        (root / name).write_bytes(data)
        receipts[name] = {"path": name, "sha256": hashlib.sha256(data).hexdigest()}
    if engine == "cp2k":
        method = {"engine": "cp2k", "basis": receipts["BASIS_MOLOPT"],
                  "potential": receipts["GTH_POTENTIALS"], "cutoff_ry": 280, "relative_cutoff_ry": 40,
                  "kinds": {"H": {"basis": "DZVP-MOLOPT-GTH", "potential": "GTH-PBE-q1"}}}
        version = os.getenv("CHEM_COMPUTE_TEST_CP2K_VERSION", "7.1")
    else:
        method = {"engine": "qe", "cutoff_ry": 35, "density_cutoff_ry": 280,
                  "kinds": {"H": {"potential": receipts["H.upf"], "mass_amu": 1.008}}}
        version = os.getenv("CHEM_COMPUTE_TEST_QE_VERSION", "7.6")
    protocol = {
        "task": "md", "steps": 2, "timestep_fs": 0.5, "temperature_k": 100,
        "expected_version": version, "method_ref": engine + "-public-h2",
        "geometry": {"symbols": ["H", "H"], "positions_angstrom": [[2.5, 3, 3], [3.45, 3, 3]],
                     "cell_angstrom": [[6, 0, 0], [0, 6, 0], [0, 0, 6]]}, "method": method,
    }
    request = {"project_root": str(root), "protocol": protocol}
    monitor_args = skill_example("chem-real-compute-orchestration", MONITOR, case="local_cp2k_snapshot")
    monitor_args.update(project_root=str(root), task_id="small-h2", aimd_run_id="h2")
    env = {**env, "PATH": str(Path(executable).parent) + os.pathsep + os.defpath}
    with _server(env) as process:
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {
            "selections": {"chem-compute": [MONITOR, COLLECT], "md-engine": [tool]}, "detail": "full",
        }, 2)
        schemas = {row["name"]: row["inputSchema"] for row in catalog["tools"]}
        validate(monitor_args, schemas[MONITOR])

        def native(args, request_id):
            validate(args, schemas[tool])
            reply = call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "md-engine", "tool": tool, "arguments": args,
            }, request_id)
            assert reply["call_status"] == "ok", reply
            return reply["result"]

        preview = native({**request, "operation": "prepare"}, 3)
        original = native({**request, "operation": "run", "execute": True,
                           "run_id": "h2", "expected_input_sha256": preview["input_sha256"]}, 4)
        assert original["state"] == "finished", original
        report = call_mcp_tool(process, MONITOR, monitor_args, 5)
        assert report["monitor"]["collection"]["status"] == "verified_local_outputs", report
        assert report["monitor"]["convergence"]["status"] == "unknown"
        assert report["monitor"]["latest_valid_step"]["value"] == original["parsed_trajectory"]["last_native_step"]
        assert report["output_artifacts"] == original["output_artifacts"]
        collect = skill_example("chem-real-compute-orchestration", COLLECT, case="local_aimd_outputs")
        collect.update(project_root=str(root), task_id="small-h2")
        validate(collect, schemas[COLLECT])
        collected = call_mcp_tool(process, COLLECT, collect, 15)
        assert collected["status"] == "ok" and collected["collect_executed"] is True, collected
        assert collected["receipt_sha256"] == original["receipt_sha256"]
        assert collected["ingest_segment"] == original["ingest_segment"]
        assert collected["output_identity"]["stdout.log"]["sha256"] == (
            original["output_artifacts"]["stdout.log"]["sha256"]
        )
        assert "task_record_ref" in collected
        absent = call_mcp_tool(process, COLLECT, {**collect, "artifact_names": ["absent"]}, 16)
        assert absent["blockers"] == ["aimd_output_name_not_in_receipt"], absent
        continuation = report["recovery"]["continuation"]
        assert continuation["receipt_sha256"] == original["receipt_sha256"]
        resumed = native({**request, "operation": "prepare", "continuation": continuation}, 6)
        assert resumed["status"] == "ok", resumed
        checkpoint = report["checkpoint"]
        assert checkpoint["native_step"] >= report["monitor"]["latest_valid_step"]["value"]
        child = native({**request, "operation": "run", "execute": True, "run_id": "h2-child",
                        "continuation": continuation, "expected_input_sha256": resumed["input_sha256"]}, 7)
        assert child["state"] == "finished", child
        assert child["parsed_trajectory"]["last_native_step"] > original["parsed_trajectory"]["last_native_step"]

        stdout = Path(original["attempt_path"]) / "stdout.log"
        stdout.write_bytes(stdout.read_bytes() + b"\nchanged\n")
        refused = call_mcp_tool(process, COLLECT, collect, 17)
        assert refused["blockers"] == ["aimd_artifact_changed"], refused
        assert not refused["output_identity"] and "ingest_segment" not in refused
        damaged = call_mcp_tool(process, MONITOR, monitor_args, 8)
        assert damaged["monitor"]["lifecycle"] == "evidence_changed", damaged
        assert "continuation" not in damaged["recovery"]
        assert damaged["monitor"]["latest_valid_step"] is None


def test_project_monitor_tracks_real_openmm_checkpoints(native_case):
    pytest.importorskip("openmm")
    pytest.importorskip("mdtraj")
    _, root, env = native_case
    tool = "md_engine_openmm_run"
    coordinate = root / "input.gro"
    coordinate.write_text(
        "Argon\n3\n    1ARG     AR    1   0.100   0.100   0.100\n"
        "    2ARG     AR    2   0.900   0.900   0.900\n"
        "    3ARG     AR    3   1.500   1.500   1.500\n 2 2 2\n"
    )
    topology = root / "test.top"
    topology.write_text(
        "[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\nAR 18 39.95 0.0 A 0.34 0.99\n"
        "[ moleculetype ]\nARG 1\n[ atoms ]\n1 AR 1 ARG AR 1 0 39.95\n"
        "[ system ]\nArgon test\n[ molecules ]\nARG 3\n"
    )
    monitor = skill_example("chem-real-compute-orchestration", MONITOR, case="local_openmm_checkpoint")
    monitor["project_root"] = str(root)
    project_id = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    output = Path(env["CHEM_COMPUTE_EVIDENCE_ROOT"]) / "projects" / project_id / "openmm" / monitor["task_id"]
    output.parent.mkdir(parents=True)
    run = skill_example("chem-md-real-compute-runbook", tool, case="local_checkpoint")
    run.update(coordinate=str(coordinate), topology=str(topology), output_dir=str(output))
    with _server(env) as process:
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {
            "selections": {"chem-compute": [MONITOR], "md-engine": [tool]}, "detail": "full",
        }, 2)
        schemas = {item["name"]: item["inputSchema"] for item in catalog["tools"]}
        validate(monitor, schemas[MONITOR])
        validate(run, schemas[tool])
        preview = call_mcp_tool(process, MONITOR, {**monitor, "execute": False}, 10)
        assert preview["status"] == "planned" and Path(preview["output_dir"]) == output, preview
        assert "task_record_ref" not in preview

        def execute(arguments, request_id):
            receipt = call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "md-engine", "tool": tool, "arguments": arguments,
            }, request_id)
            assert receipt["call_status"] == "ok", receipt
            return receipt["result"]

        absent = call_mcp_tool(process, MONITOR, monitor, 3)
        assert absent["status"] == "unknown" and "task_record_ref" not in absent, absent
        started = execute(run, 4)
        observed = call_mcp_tool(process, MONITOR, monitor, 5)
        assert observed["status"] == "partial" and "task_record_ref" in observed, observed
        assert observed["monitor"]["process"]["terminal_confirmed"] is False
        assert observed["monitor"]["collection"]["status"] == "verified_local_outputs"
        assert observed["recovery"]["resume_seeds"] == run["seeds"]
        for original, row in zip(started["replicas"], observed["replicas"], strict=True):
            assert row["last_step"] == original["last_step"]
            assert row["checkpoint_sha256"] == original["checkpoint_chain"]["last_checkpoint_sha256"]
            assert row["last_time_ps"] == pytest.approx(original["last_step"] * run["protocol"]["dt_ps"])
        alias = call_mcp_tool(process, MONITOR, {**monitor, "task_id": "unrelated"}, 6)
        assert alias["status"] == "unknown" and "task_record_ref" not in alias, alias
        (output.parent / "unrelated").symlink_to(output, target_is_directory=True)
        linked = call_mcp_tool(process, MONITOR, {**monitor, "task_id": "unrelated"}, 11)
        assert linked["status"] == "output_unverified" and "task_record_ref" not in linked, linked
        continued = execute({**run, "seeds": observed["recovery"]["resume_seeds"],
                             "output_dir": observed["recovery"]["output_dir"]}, 7)
        assert continued["status"] == "ok", continued
        batch = call_mcp_tool(process, MONITOR, {
            "project_root": str(root), "task_ids": ["unrelated", monitor["task_id"]], "execute": True,
        }, 8)
        complete = batch["tasks"][1]
        assert complete["status"] == "completed", batch
        assert complete["monitor"]["convergence"]["status"] == "unknown"
        assert complete["recovery"]["resume_seeds"] == []
        assert complete["monitor_snapshot"]["replicas"][0]["outputs"]["trajectory.trr"]["sha256"] == (
            continued["replicas"][0]["segments"][-1]["files"]["trajectory.trr"]
        )
        lookup = {"project_root": str(root), "task_ids": ["unrelated", monitor["task_id"]]}
        started_at = time.perf_counter()
        individual = [call_mcp_tool(process, TASKS, {
            "project_root": str(root), "task_id": task, "view": "full",
        }, request_id) for request_id, task in enumerate(lookup["task_ids"], 20)]
        individual_ms = (time.perf_counter() - started_at) * 1000
        started_at = time.perf_counter()
        saved = call_mcp_tool(process, MONITOR, lookup, 22)
        batch_ms = (time.perf_counter() - started_at) * 1000
        assert saved["tasks"][0]["status"] == "missing"
        assert saved["tasks"][1]["monitor"] == individual[1]["task"]["last_observation"]["monitor"]
        individual_bytes = sum(len(json.dumps(row, ensure_ascii=False).encode()) for row in individual)
        batch_bytes = len(json.dumps(saved, ensure_ascii=False).encode())
        print(f"Saved monitor, 2 tasks: 2 calls {individual_ms:.1f} ms / {individual_bytes} B; "
              f"1 call {batch_ms:.1f} ms / {batch_bytes} B")
        segments = continued["replicas"][0]["segments"]
        checkpoint = Path(segments[-1]["checkpoint_path"])
        before = Path(segments[0]["path"])
        original = before.read_bytes()
        before.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        earlier_damage = call_mcp_tool(process, MONITOR, monitor, 23)
        assert [r["status"] for r in earlier_damage["replicas"]] == ["output_unverified", "completed"]
        assert earlier_damage["recovery"]["resume_seeds"] == []
        before.write_bytes(original)
        latest_record = checkpoint.with_name("record.json")
        record = json.loads(latest_record.read_bytes())
        latest_record.write_text(json.dumps({**record, "parent_checkpoint_sha256": "0" * 64}))
        broken_chain = call_mcp_tool(process, MONITOR, monitor, 24)
        assert broken_chain["replicas"][0]["status"] == "output_unverified"
        assert "parent mismatch" in broken_chain["replicas"][0]["diagnostic"]
        assert "outputs" not in broken_chain["replicas"][0]
        assert broken_chain["recovery"]["resume_seeds"] == []
        legacy_record = dict(record)
        legacy_record.pop("parent_checkpoint_sha256")
        latest_record.write_text(json.dumps(legacy_record))
        legacy = call_mcp_tool(process, MONITOR, monitor, 25)
        assert legacy["replicas"][0]["checkpoint_chain"]["status"] == "unrecorded_parents"
        assert legacy["replicas"][0]["checkpoint_chain"]["unverified_parent_end_steps"] == [record["end_step"]]
        latest_record.write_text(json.dumps(record))
        verified = call_mcp_tool(process, MONITOR, monitor, 26)
        assert verified["status"] == "completed"
        assert verified["replicas"][0]["checkpoint_chain"]["status"] == "verified_parents"
        assert verified["replicas"][0]["checkpoint_chain"]["bitwise_continuation_verified"] is False
        checkpoint.unlink()
        damaged = call_mcp_tool(process, MONITOR, monitor, 9)
        assert [row["status"] for row in damaged["replicas"]] == ["output_unverified", "completed"], damaged
        assert damaged["recovery"]["resume_seeds"] == []


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_irc_next_skill_runs_directional_recovery_and_kinetics(native_case, engine, monkeypatch):
    import math
    from copy import deepcopy

    from chem_compute_ops.project_task_store import task_directory
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Boltzmann, Planck, R, atm, c, physical_constants

    directory, root, env = native_case
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", env["CHEM_COMPUTE_EVIDENCE_ROOT"])
    skill = "chem-orca" if engine == "orca" else "chem-gaussian-real-compute-runbook"
    tool = "visualization_molecular_analysis"
    kinetics_tool = "chem_compute_campaign_plan_followups"
    isotope_tool = "reaction_profile_isotope_rates"
    request = skill_example(skill, tool, case="irc_next")
    args = request["arguments"]
    settings = args["parameters"]["prepare"]
    settings["paths"] = {}
    reaction = batch(root, engine)
    solvent = " CPCM(Water)" if engine == "orca" else " SCRF=(CPCM,Solvent=Water)"
    model = dict(environment="Water", solvation_model="CPCM")
    settings["electronic_model"].update(model)
    reaction["parameters"].update(**model, qh_cutoff_cm1=250, rrho_confirmed=True)
    logs = {}
    for name in ("ts", "forward", "reverse", "reactant", "product", "second"):
        path = root / f"{name}.out"
        logs[name] = path.read_text().replace("def2-SVP\n", f"def2-SVP{solvent}\n")
        if name in ("forward", "reverse"):
            # The first corrected point must belong to the declared direction.
            initial = "1.42" if name == "forward" else "1.38"
            logs[name] = logs[name].replace("1.5 0 0", initial + " 0 0")
        path.write_text(logs[name])
    # Reverse direction is recorded as an incomplete output on its first process attempt.
    termination = "****ORCA TERMINATED NORMALLY" if engine == "orca" else "Normal termination of Gaussian"
    failed_reverse = logs["reverse"].partition(termination)[0]
    payloads = {
        "ts": logs["ts"], "next-forward": logs["forward"], "next-reverse": failed_reverse,
        "next-forward-minimum": logs["product"], "crash-reverse": failed_reverse,
        "retry-reverse": logs["reverse"],
        "retry-reverse-minimum": logs["reactant"],
    }
    executable = directory / ("irc-fixture-" + engine)
    executable.write_text(
        f"#!{sys.executable}\nimport re, sys\nfrom pathlib import Path\n"
        f"payloads = {payloads!r}\n"
        "if len(sys.argv) > 1:\n"
        "    stem = Path(sys.argv[1]).stem\n"
        "    deck = Path(sys.argv[1]).read_text()\n"
        "else:\n"
        "    deck = sys.stdin.read()\n"
        "    stem = re.search(r'^%chk=(.*)\\.chk$', deck, re.M)[1]\n"
        "assert 'CPCM' in deck\n"
        "if stem.endswith('-minimum'):\n"
        "    assert 'Opt Freq' in deck\n"
        "elif stem != 'ts':\n"
        "    assert 'IRC' in deck\n"
        "Path('controlled-invocation').touch(exist_ok=False)\n"
        "sys.stdout.write(payloads[stem])\n"
        "if stem == 'crash-reverse':\n"
        "    raise SystemExit(42)\n"
    )
    executable.chmod(0o700)
    env[f"CHEM_COMPUTE_LOCAL_{engine.upper()}_EXECUTABLE"] = str(executable)
    suffix = ".inp" if engine == "orca" else ".gjf"
    output_suffix = ".out" if engine == "orca" else ".log"
    ts_input = "ts" + suffix
    coordinates = "C 0.0 0.0 0.0\nO 2.8 0.0 0.0\nH 1.4 0.0 0.0\n"
    (root / ts_input).write_text(
        f"! HF def2-SVP{solvent} OptTS Freq\n%maxcore 250\n* xyz 0 2\n{coordinates}*\n"
        if engine == "orca" else
        f"%chk=ts.chk\n%mem=1GB\n%nprocshared=1\n#p HF/def2-SVP{solvent} Opt=(TS,CalcFC) Freq\n\nTS\n\n0 2\n{coordinates}\n"
    )
    resources = {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "local", "walltime": "00:00:10"}
    args["project_root"] = str(root)
    with _server(env) as process:
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {
            "selections": {"visualization": [tool],
                           "chem-compute": [PREPARE, SUBMIT, STATUS, COLLECT, kinetics_tool],
                           "reaction-profile": [isotope_tool]},
            "detail": "full",
        }, 30)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 31)["servers"]
        schemas = {row["name"]: row["inputSchema"] for row in catalog["tools"]}
        counter = 32

        def call(name, payload):
            nonlocal counter
            counter += 1
            return call_mcp_tool(process, name, payload, counter)

        def run_job(job, *, submit=True, expect_failure=False):
            name = job["task_id"]
            context = {"project_root": str(root), "task_id": name, "engine": engine,
                       "backend": "local", "receipt_detail": "full", "execute": True}
            prep = {**context, "input_path": job["input"]["path"], "task_family": job["task_family"],
                    "resources": resources}
            validate(prep, schemas[PREPARE])
            prepared = call(PREPARE, prep)
            assert prepared["status"] == "prepared", prepared.get("blockers", prepared)
            if not submit:
                return
            launched = call(SUBMIT, context)
            assert launched["status"] == "submitted", launched
            assert launched["local_run_id"]
            task_files, _ = task_directory(context)
            _wait_for((task_files / "local-run-exit.json").exists)
            observed = call(STATUS, context)
            output = Path(job["input"]["path"]).stem + output_suffix
            collected = call(COLLECT, {**context, "artifact_names": [output]})
            if expect_failure:
                assert observed["status"] == "failed" and observed["exit_code"] == 42
                assert collected["blockers"] == ["completed_local_run_required"]
                return {"task_id": name}
            assert observed["status"] == "completed", observed
            assert collected["status"] == "collected", collected
            workdir = Path(prepared["workdir"])
            assert (workdir / "controlled-invocation").is_file()
            return {
                "path": str((workdir / output).relative_to(root)), "task_id": name,
                "atom_map": [0, 1, 2], "expected_sha256": hashlib.sha256((workdir / output).read_bytes()).hexdigest(),
            }

        def advance():
            validate(args, schemas[tool])
            result = call("chem_compute_call_tool", request)["result"]
            assert result["status"] == "ok", result
            return result["result"]

        ts = run_job({"task_id": "saddle", "task_family": "transition_state", "input": {"path": ts_input}})
        args.update(source_path=ts["path"], task_id=ts["task_id"])
        settings["expected_sha256"] = ts["expected_sha256"]
        first = advance()
        assert first["status"] == "inputs_ready" and first["source"]["task_id"] == "saddle"
        assert first["source_reads"] == 1 and len(first["jobs"]) == 2
        forward, reverse = first["jobs"]
        run_job(forward, submit=False)
        settings["paths"]["forward"] = {"task_id": forward["task_id"]}
        pending = advance()
        assert [j["task_id"] for j in pending["jobs"]] == [reverse["task_id"]]
        assert pending["directions"]["forward"]["status"] == "awaiting_output"
        forward_output = run_job(forward)
        del settings["paths"]["forward"]
        omitted = advance()
        assert [j["task_id"] for j in omitted["jobs"]] == [reverse["task_id"]]
        assert omitted["directions"]["forward"]["status"] == "awaiting_output"
        settings["paths"]["forward"] = forward_output
        settings["paths"]["reverse"] = run_job(reverse)
        partial = advance()
        assert partial["status"] == "partial"
        assert partial["directions"]["reverse"]["reason"].endswith(("termination_invalid", "termination_or_layer_invalid"))
        assert [j["task_id"] for j in partial["jobs"]] == ["next-forward-minimum"]
        repeated = advance()
        assert repeated["jobs"][0]["input"]["reused"]
        settings["minima"] = {"product": run_job(partial["jobs"][0])}
        settings["retry_directions"] = ["reverse"]
        assert advance()["jobs"] == []  # The first reverse task is sealed.
        args["output_stem"] = "crash"
        crash = advance()["jobs"]
        assert [j["task_id"] for j in crash] == ["crash-reverse"]
        settings["paths"]["reverse"] = run_job(crash[0], expect_failure=True)
        checked = advance()
        assert checked["directions"]["reverse"]["reason"] == "irc_local_task_confirmed_failed"
        assert checked["jobs"] == []
        args["output_stem"] = "retry"
        recovered = advance()
        assert [j["task_id"] for j in recovered["jobs"]] == ["retry-reverse"]
        settings["paths"]["reverse"] = run_job(recovered["jobs"][0])
        minimum = advance()["jobs"]
        assert [j["task_id"] for j in minimum] == ["retry-reverse-minimum"]
        settings["minima"]["reactant"] = run_job(minimum[0])
        complete = advance()
        assert complete["status"] == "endpoints_matched" and complete["jobs"] == []
        assert complete["endpoint_check"]["assignment"] == settings["irc"]["expected_assignment"]
        assert complete["source_reads"] == 5 and not complete["scientifically_qualified"]
        product_spec = settings["minima"]["product"]
        (root / "truncated-minimum.out").write_text(logs["product"].partition(termination)[0])
        settings["minima"]["product"] = {"path": "truncated-minimum.out", "atom_map": [0, 1, 2]}
        settings["retry_minima"] = ["product"]
        args["output_stem"] = "endpoint-retry"
        endpoint_retry = advance()
        assert [(job["direction"], job["task_family"]) for job in endpoint_retry["jobs"]] == [
            ("forward", "opt_freq")
        ]
        settings["minima"]["product"] = product_spec
        del settings["retry_minima"]
        product_spec["atom_map"] = [1, 0, 2]
        wrong_atom_order = advance()
        assert wrong_atom_order["directions"]["forward"]["reason"] == "product_atom_map_mismatch"
        assert "product" not in wrong_atom_order["irc"]["sources"] and wrong_atom_order["jobs"] == []
        product_spec["atom_map"] = [0, 1, 2]

        p = reaction["parameters"]
        for role, reference in (("reactant", settings["minima"]["reactant"]),
                                ("product", settings["minima"]["product"]), ("ts", ts)):
            p["species"][role]["conformers"][0]["path"] = reference["path"]
        p["species"]["ts"]["conformers"][0]["irc"] = complete["irc"]
        output = call("chem_compute_call_tool", {"server": "visualization", "tool": tool,
                    "arguments": {**reaction, "project_root": str(root)}})["result"]["result"]
        assert output["status"] == "complete", output
        assert output["ensembles"]["reactant"]["used"] == 2
        t = p["temperature_k"]
        hartree = physical_constants["Hartree energy"][0]
        rt_hartree = Boltzmann * t / hartree
        standard = rt_hartree * math.log(R * t * 1000 / atm)
        assert all(row["standard_shift_hartree"] == pytest.approx(standard) for row in output["conformers"])

        def oscillator_entropy_over_kb(wavenumber):
            energy_over_kt = Planck * c * 100 * wavenumber / (Boltzmann * t)
            n = 1 / math.expm1(energy_over_kt)
            return (1 + n) * math.log(1 + n) - n * math.log(n)

        floor = oscillator_entropy_over_kb(p["qh_cutoff_cm1"])
        predicted_shift = rt_hartree * sum(oscillator_entropy_over_kb(value) - floor for value in (100, 200))
        assert output["conformers"][0]["qh_shift_hartree"] == pytest.approx(predicted_shift)
        assert output["ensembles"]["reactant"]["g_hartree"] == pytest.approx(
            output["conformers"][0]["g_hartree"] - rt_hartree * math.log(4), abs=1e-10
        )
        handoff = {"task": {"task_id": "reaction", "task_family": "microkinetics", "gate_status": "PASS",
                   "handoff": {"initial": {"reactant": 1, "product": 0}, "time_s": 0.1, "molecular": output}}}
        validate(handoff, schemas[kinetics_tool])
        result = call(kinetics_tool, handoff)
        assert result["status"] == "ok", result
        rate, = result["required_followups"][0]["rates"]
        barriers = output["reactions"][0]
        for role in ("forward", "reverse"):
            expected = Boltzmann * t / Planck * math.exp(-1000 * barriers[f"{role}_barrier_kj_mol"] / (R * t))
            assert rate[f"{role}_s_inv"] == pytest.approx(expected)
        assert rate["forward_s_inv"] / rate["reverse_s_inv"] == pytest.approx(
            math.exp(-1000 * barriers["delta_g_kj_mol"] / (R * t))
        )

        def conditioned_case(name, temperature, mass, ts_g):
            def masses(value):
                if engine == "gaussian":
                    return f" AtmWgt= 12.000 15.995 {value}\n"
                return (" NO LB ZA FRAG MASS X Y Z\n"
                        " 0 C 6.0000 0 12.000 0 0 0\n"
                        " 1 O 8.0000 0 15.995 0 0 0\n"
                        f" 2 H 1.0000 0 {value} 0 0 0\n\n")

            conditioned = deepcopy(p)
            conditioned["temperature_k"] = temperature
            paths = conditioned["species"]["ts"]["conformers"][0]["irc"]
            paths["isotope_masses_amu"] = [12.0, 15.995, mass]
            for key, original in logs.items():
                text = masses(mass) + original.replace("298.15", str(temperature))
                if key == "ts":
                    text = text.replace("-112.44", str(ts_g))
                path = f"{name}-{key}.out"
                (root / path).write_text(text)
                if key in paths["sources"]:
                    spec = paths["sources"][key]
                    spec.update(path=path, segment_index=0,
                                expected_sha256=hashlib.sha256(text.encode()).hexdigest())
                if key in conditioned["species"]:
                    conditioned["species"][key]["conformers"][0]["path"] = path
                if key == "second":
                    conditioned["species"]["reactant"]["conformers"][1]["path"] = path
            for spec in conditioned["species"].values():
                spec["isotope_masses_amu"] = paths["isotope_masses_amu"]
            return {"id": name, "engine": engine, "parameters": conditioned}

        cases = [
            conditioned_case("light", t, 1.008, -112.44),
            conditioned_case("heavy", t, 2.014, -112.438),
            conditioned_case("hot", 330.0, 1.008, -112.44),
        ]
        batch_args = {"operation": "reaction_free_energies", "project_root": str(root),
                      "parameters": {"cases": cases, "workers": 2}}
        batch_call = {"server": "visualization", "tool": tool, "arguments": batch_args}
        panel = call("chem_compute_call_tool", batch_call)["result"]["result"]
        assert [item["status"] for item in panel["runs"]] == ["complete"] * 3
        assert panel["runs"][2]["conditions"]["temperature_k"] == 330.0
        isotope = skill_example("chem-gaussian-real-compute-runbook", isotope_tool, case="irc_isotopes")
        isotope["arguments"]["molecular"] = panel
        isotope["arguments"]["pairs"] += [
            {"numerator": "heavy", "denominator": "light"},
            {"numerator": "hot", "denominator": "heavy"},
        ]
        validate(isotope["arguments"], schemas[isotope_tool])
        comparison = call("chem_compute_call_tool", isotope)["result"]
        assert comparison["status"] == "partial", comparison
        assert comparison["estimated_cases"] == 2
        light, heavy, incompatible = comparison["comparisons"]
        ref_ratio = math.exp(0.002 * hartree / (Boltzmann * t))
        for direction in ("forward", "reverse"):
            assert light["rates"][0][direction]["rate_ratio"] == pytest.approx(ref_ratio)
            assert heavy["rates"][0][direction]["rate_ratio"] == pytest.approx(1 / ref_ratio)
        assert incompatible["reason"] == "isotope_cases_require_same_engine_and_conditions"

        wigner = deepcopy(isotope)
        wigner["arguments"]["rate_model"] = "wigner"
        wigner_result = call("chem_compute_call_tool", wigner)["result"]
        assert wigner_result["status"] == "partial", wigner_result
        assert wigner_result["rate_model"] == "wigner"
        assert wigner_result["wigner_boundary"]["max_dimensionless_frequency"] == 2

        tampered = root / "heavy-reverse.out"
        tampered.write_text(tampered.read_text().replace("2.014", "1.008"))
        new_hash = hashlib.sha256(tampered.read_bytes()).hexdigest()
        cases[1]["parameters"]["species"]["ts"]["conformers"][0]["irc"]["sources"]["reverse"][
            "expected_sha256"
        ] = new_hash
        revised = call("chem_compute_call_tool", batch_call)["result"]["result"]
        assert revised["runs"][1]["status"] == "blocked"
        assert revised["runs"][1]["conformers"][-1]["reason"] == "mapped_isotope_masses_mismatch"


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
            preview = call_mcp_tool(second, SUBMIT, {**submit, "execute": False, "receipt_detail": "full"}, 18)
            assert preview["submission_reused"] and preview["local_run_id"] == running["local_run_id"]
            assert preview["can_submit"] is preview["submit_executed"] is False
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
            if fault == "timeout":
                from chem_compute_ops.project_task_store import task_directory

                task_files, _ = task_directory({**context, "project_root": str(_root)})
                # A surviving PID in the receipt can now identify a different
                # live process. The worker lease and exit receipt are the evidence.
                receipt = task_files / "local-run-exit.json"
                start = task_files / "local-engine-start.json"
                terminal, original_start = receipt.read_bytes(), start.read_bytes()
                receipt.unlink()
                start.write_text(json.dumps({**json.loads(original_start), "pid": os.getpid()}))
                try:
                    observation = call_mcp_tool(first, MONITOR, {
                        "project_root": str(_root), "task_id": context["task_id"],
                    }, 13)
                    assert observation["monitor"]["lifecycle"] == "uncertain", observation
                    assert observation["next_action"] == "reconcile"
                    assert not observation.get("local_pid")
                finally:
                    start.write_bytes(original_start)
                    receipt.write_bytes(terminal)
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
        assert {"aimd_run_id", "aimd_attempt"} <= set(schemas[MONITOR]["properties"])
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
