from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module

pytest_plugins = ["test_project_execution_flow", "test_vasp_submission"]


def test_native_array_dispatch_has_separate_directories_and_startup_hashes(project, tmp_path):
    from chem_compute_ops.job_execution import submit_job_script
    from project_array import render_array

    entries = []
    for i in range(2):
        path = tmp_path / str(i)
        path.mkdir()
        (path / "INCAR").write_text("test input")
        entries.append(
            (
                {"remote_root": str(tmp_path), "remote_workdir": str(path)},
                {
                    "slurm_script": f"#!/bin/bash\n#SBATCH --nodes=1\nset -euo pipefail\ncd '{path}'\nprintf ran > result\n",
                    "input_identity": {
                        "INCAR": {"sha256": hashlib.sha256(b"test input").hexdigest()}
                    },
                    "protected_outputs": ["result"],
                },
            )
        )
    script, guards = render_array(entries, 1)
    assert "#SBATCH --array=0-1%1" in script
    for index in (0, 1):
        outcome = subprocess.run(
            ["bash", "-c", script],
            env={**os.environ, "SLURM_ARRAY_TASK_ID": str(index)},
            capture_output=True,
        )
        assert outcome.returncode == 0, outcome.stderr
        assert (tmp_path / str(index) / "result").read_text() == "ran"
    assert (
        subprocess.run(
            ["bash", "-c", script],
            env={**os.environ, "SLURM_ARRAY_TASK_ID": "9"},
            capture_output=True,
        ).returncode
        != 0
    )
    (tmp_path / "0" / "result").unlink()
    (tmp_path / "0" / "INCAR").write_text("tampered")
    assert (
        subprocess.run(
            ["bash", "-c", script],
            env={**os.environ, "SLURM_ARRAY_TASK_ID": "0"},
            capture_output=True,
        ).returncode
        != 0
    )
    assert not (tmp_path / "0" / "result").exists()

    (tmp_path / "0" / "INCAR").write_text("test input")
    (tmp_path / "1" / "result").unlink()
    (tmp_path / "1" / "INCAR").write_text("tampered")
    control = tmp_path / "control"
    control.mkdir()

    def execute(**request):
        completed = subprocess.run(
            ["bash", "-c", shlex.split(request["remote_command"])[2]],
            capture_output=True,
            text=True,
        )
        return {
            "status": "completed" if completed.returncode == 0 else "failed",
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    blocked = submit_job_script(
        target="test-cluster",
        workdir=str(control),
        remote_root=str(tmp_path),
        script=script,
        input_hashes={},
        protected_outputs=[],
        timeout_seconds=30,
        executor=execute,
        pre_submit_guard=("sbatch() { return 99; }", *guards),
    )
    assert blocked["status"] == "blocked", blocked["execution"]
    assert blocked["execution"]["exit_code"] == 69, blocked["execution"]
    assert blocked["blockers"] == ["pre_submit_guard_failed"]
    assert not list(tmp_path.glob("*/.chem-compute-daily-submit.lock"))


def test_full_array_streams_one_guarded_request_without_argv_expansion(project, tmp_path):
    from chem_compute_ops.job_execution import submit_job_script
    from project_array import render_array

    entries = []
    for i in range(100):
        path = tmp_path / f"水分子 {i}"
        path.mkdir()
        (path / "INCAR").write_bytes(b"ENCUT=520\n")
        entries.append((
            {"remote_root": str(tmp_path), "remote_workdir": str(path)},
            # Exceed the argv limit even with short temporary directory names.
            {"slurm_script": "#!/bin/bash\n#SBATCH --nodes=1\n# " + "x" * 512
             + "\nset -euo pipefail\nprintf '%s' ok > result\n",
             "input_identity": {"INCAR": {"sha256": hashlib.sha256(b"ENCUT=520\n").hexdigest()}},
             "protected_outputs": ["result"]},
        ))
    script, guards = render_array(entries, 2)
    control = tmp_path / "control"
    control.mkdir()

    def execute(*, remote_command, **request):
        assert len(remote_command.encode()) < 65536
        assert remote_command == "bash -ls"
        payload = request["stdin_text"]
        assert len(payload.encode()) > 131072
        for source in (payload[:-32], payload):
            result = subprocess.run(["bash", "--noprofile", "-ls"], input=source, capture_output=True,
                                    cwd=tmp_path, text=True, timeout=20)
            if source != payload:
                assert result.returncode and not (control / "submitted").exists()
                assert not list(tmp_path.glob("*/.chem-compute-daily-submit.lock"))
        assert result.returncode == 0, result.stderr
        return {"status": "completed", "stdout": result.stdout, "exit_code": result.returncode}

    result = submit_job_script(
        target="test-cluster", workdir=str(control), remote_root=str(tmp_path), new_array_control=True,
        script=script, input_hashes={}, protected_outputs=[], timeout_seconds=30, executor=execute,
        pre_submit_guard=("sbatch() { cat > submitted; echo '123;cluster'; }", *guards),
    )
    assert result["job_id"] == "123" and result["submission_performed"]
    assert (control / "submitted").read_text() == result["slurm_script"]
    subprocess.run(["bash", str(control / "submitted")], cwd=control,
                   env={**os.environ, "SLURM_ARRAY_TASK_ID": "99"}, check=True)
    assert (tmp_path / "水分子 99/result").read_text() == "ok"
    assert not (tmp_path / "水分子 98/result").exists()


def initial_task(args):
    from project_tasks import save_task_event

    root = Path(args["project_root"]) / args["task_id"]
    root.mkdir()
    for name in ("INCAR", "POSCAR", "KPOINTS"):
        (root / name).write_text(name)
    args = {**args, "workdir": str(root)}
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    return args


def worker_state(args):
    return {
        "deadline": time.time() + 60,
        "status": "running",
        "branches": [
            {
                "context": args,
                "index": 0,
                "status": "waiting",
                "stages": [
                    {
                        "task_id": args["task_id"],
                        "remote_workdir": args["remote_workdir"],
                        "stage": "relax",
                    },
                    {
                        "task_id": "next",
                        "remote_workdir": args["remote_root"] + "/calculations/Cu111_static_02",
                        "stage": "static",
                        "stage_incar_overrides": {"IBRION": -1},
                    },
                ],
            }
        ],
    }


def observation(state="COMPLETED", exit_code="0:0"):
    return {
        "status": "observed",
        "scheduler_terminal_confirmed": True,
        "accounting": {"123": {"state": state, "exit_code": exit_code}},
    }


@pytest.mark.parametrize("reported_job", ["124", "125"])
def test_worker_advances_completed_branch_and_never_repeats_after_crash(project, tmp_path, reported_job):
    from project_tasks import latest_task, save_task_event
    from project_worker import tick

    _, args, _ = project
    args = initial_task({**args, "scheduler_dependency": "afterany:42"})
    args["scheduler_workdir"] = args["remote_root"] + "/array-control"
    state = worker_state(args)
    calls = []
    parent = latest_task(args)
    state["branches"][0]["active_calculation_id"] = parent["calculation_id"]
    checkpoints = []

    def collect(values):
        path = Path(values["local_dir"])
        path.mkdir(parents=True)
        for name in ("INCAR", "POSCAR", "KPOINTS"):
            (path / name).write_text(name)
        return {"status": "collected"}

    def advance(values):
        calls.append(values)
        checkpoints.append(json.loads((tmp_path / "state.json").read_text()))
        save_task_event(
            {**args, "task_id": "next", "remote_workdir": args["remote_root"] + "/calculations/Cu111_static_02"},
            action="submit",
            result={"status": "submitted", "job_id": "124", "lineage": {
                "parent_task_id": args["task_id"], "parent_calculation_id": parent["calculation_id"],
                "reason": "stage_transition:static",
            }},
        )
        return {"submission_performed": True, "submission": {"job_id": reported_job}}

    updated = tick(
        tmp_path,
        state,
        {"collect": collect},
        {"reconcile": lambda _: observation(), "advance": advance},
    )
    assert len(calls) == 1
    assert "scheduler_dependency" not in calls[0]
    if reported_job != "124":
        blocked = updated["branches"][0]
        assert blocked["index"] == 0 and blocked["status"] == "blocked"
        assert blocked["error"] == "interrupted_stage_advance_requires_reconciliation"
        return
    assert updated["branches"][0]["index"] == 1
    state = checkpoints[0]
    assert state["branches"][0]["status"] == "advancing" and state["branches"][0]["source_dir"]
    tick(tmp_path, state, {}, {})
    assert state["branches"][0]["index"] == 1
    assert "source_dir" not in state["branches"][0]
    assert json.loads((tmp_path / "state.json").read_text())["branches"][0]["index"] == 1
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["directory", "parent_task", "parent_calculation", "stage", "no_lineage"])
def test_worker_cannot_adopt_an_unrelated_submitted_child(project, tmp_path, change):
    from project_tasks import latest_task, save_task_event
    from project_worker import tick

    _, args, _ = project
    args = initial_task(args)
    state = worker_state(args)
    branch = state["branches"][0]
    branch.update(status="advancing", source_dir=str(tmp_path / "collected-parent"))
    child = {**args, "task_id": "next", "remote_workdir": branch["stages"][1]["remote_workdir"]}
    lineage = {"parent_task_id": args["task_id"],
               "parent_calculation_id": latest_task(args)["calculation_id"],
               "reason": "stage_transition:static"}
    if change == "directory":
        child["remote_workdir"] += "_different"
    elif change == "parent_task":
        lineage["parent_task_id"] = "different-relax"
    elif change == "parent_calculation":
        lineage["parent_calculation_id"] = "different-calculation"
    elif change == "stage":
        lineage["reason"] = "stage_transition:frequency"
    else:
        lineage = {}
    save_task_event(child, action="submit", result={"status": "submitted", "job_id": "124", "lineage": lineage})

    tick(tmp_path, state, {}, {})
    assert branch["index"] == 0 and branch["status"] == "blocked"
    assert "reconciliation" in branch["error"]
    assert branch["source_dir"] == str(tmp_path / "collected-parent")
    assert latest_task(child)["job_ids"] == ["124"]


@pytest.mark.parametrize("stage", ["static", "frequency"])
@pytest.mark.parametrize("override", [False, True])
def test_worker_collects_stage_outputs_with_current_review(project, tmp_path, stage, override):
    from project_tasks import save_task_event
    from project_worker import tick, workflow_control

    _, args, _ = project
    args = initial_task({**args, "scientific_spec": {"method_profile": "from-input",
                                                    "method_version": "1", "require_vasprun_xml": False}})
    state = worker_state(args)
    branch = state["branches"][0]
    branch["stages"] = [{**branch["stages"][0], "stage": stage}]
    if override:
        # An explicit choice can intentionally match the original submission.
        plan = workflow_control({
            "project_root": args["project_root"], "workflow_id": "follow-up", "action": "create",
            "max_seconds": 60, "execute": False,
            "branches": [{"stages": branch["stages"], "scientific_spec": args["scientific_spec"]}],
        })
        state["branches"] = plan["branches"]
        branch = state["branches"][0]
    review = {**args["scientific_spec"], "require_vasprun_xml": True}
    save_task_event({**args, "scientific_spec": review}, action="assess",
                    result={"status": "blocked", "summary": {"completed": True}})
    requests, assessments = [], []

    def collect(values):
        requests.append(values["artifact_names"])
        path = Path(values["local_dir"])
        path.mkdir(parents=True)
        for name in ("INCAR", "POSCAR", "KPOINTS"):
            (path / name).write_text(name)
        return {"status": "collected"}

    tick(tmp_path, state, {"collect": collect}, {"reconcile": lambda _: observation(),
         "vasp_assess": lambda v: assessments.append(v) or {"status": "accepted"}})
    expected = ["INCAR", "POSCAR", "KPOINTS", "OUTCAR"]
    assert requests == [expected if override else [*expected, "vasprun.xml"]]
    assert assessments[0]["scientific_spec"] == (args["scientific_spec"] if override else review)
    assert branch["status"] == "completed"


def test_worker_rejects_changed_allocation_before_using_collected_source(project, tmp_path):
    from project_tasks import latest_task, save_task_event
    from project_worker import tick

    _, args, _ = project
    args = initial_task(args)
    state = worker_state(args)
    branch = state["branches"][0]
    branch.update(active_calculation_id=latest_task(args)["calculation_id"], source_dir=args["workdir"])
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "125"})
    tick(tmp_path, state, {}, {"reconcile": lambda _: pytest.fail("must not observe another run")})
    assert branch["status"] == "blocked" and branch["index"] == 0
    assert branch["error"] == "workflow_stage_identity_requires_reconciliation"


def test_worker_restores_current_stage_remote_hashes_instead_of_branch_initial_hashes(
    project, tmp_path
):
    from project_tasks import save_task_event
    from project_worker import tick

    _, args, _ = project
    old_hashes = {"POTCAR": "a" * 64}
    current_hashes = {"POTCAR": "b" * 64, "CHGCAR": "c" * 64}
    args = initial_task({**args, "expected_remote_hashes": old_hashes, "display_name": "Cu111_relax",
                         "job_name": "previous", "input_file": "POSCAR", "input_paths": ["old/POSCAR"]})
    current = {
        **{k: v for k, v in args.items() if k not in {"input_file", "input_paths"}},
        "task_id": "next",
        "display_name": "Cu111_static",
        "job_name": "current",
        "remote_workdir": args["remote_root"] + "/calculations/Cu111_static_02",
        "expected_remote_hashes": current_hashes,
    }
    save_task_event(current, action="submit", result={"status": "submitted", "job_id": "124"})
    state = worker_state(args)
    source = tmp_path / "already-collected-current-stage"
    source.mkdir()
    state["branches"][0].update(index=1, source_dir=str(source))
    observed = []

    def reconcile(values):
        observed.append(("reconcile", dict(values)))
        return {
            **observation(),
            "accounting": {"124": {"state": "COMPLETED", "exit_code": "0:0"}},
        }

    def assess(values):
        observed.append(("assess", dict(values)))
        return {"status": "accepted"}

    updated = tick(tmp_path, state, {}, {"reconcile": reconcile, "vasp_assess": assess})
    assert updated["status"] == "completed"
    assert [name for name, _ in observed] == ["reconcile", "assess"]
    for _, values in observed:
        assert values["task_id"] == "next"
        assert values["job_id"] == "124"
        assert values["expected_remote_hashes"] == current_hashes
        assert values["display_name"] == "Cu111_static" and values["job_name"] == "current"
        assert "input_file" not in values and "input_paths" not in values
    assert state["branches"][0]["context"]["expected_remote_hashes"] == old_hashes


@pytest.mark.parametrize("scheduler,code", [("FAILED", "1:0"), ("COMPLETED", "1:0")])
def test_worker_failed_job_blocks_only_its_branch(project, tmp_path, scheduler, code):
    from project_worker import tick

    _, args, _ = project
    args = initial_task(args)
    state = worker_state(args)
    tick(tmp_path, state, {}, {"reconcile": lambda _: observation(scheduler, code)})
    assert state["status"] == "finished_with_blocks"
    assert state["branches"][0]["error"] == "upstream_scheduler_failed"


def test_worker_pause_retains_collected_checkpoint_and_observes_heartbeat(project, tmp_path):
    from project_worker import tick

    _, args, _ = project
    args = initial_task(args)
    state = worker_state(args)
    source = tmp_path / "collected"
    source.mkdir()
    state["branches"][0]["source_dir"] = str(source)
    (tmp_path / "pause-submissions").touch()
    result = tick(
        tmp_path, state, {},
        {"reconcile": lambda _: observation(), "advance": lambda _: pytest.fail("paused")},
    )
    branch = result["branches"][0]
    assert result["status"] == "running"
    assert result["heartbeat"] > 0
    assert branch["last_observed_at"] > 0
    assert branch["wait_reason"] == "submissions_paused"
    assert branch["source_dir"] == str(source)
    assert branch["index"] == 0


def test_worker_unavailable_observation_updates_liveness_without_false_progress(project, tmp_path):
    from project_worker import tick

    _, args, _ = project
    state = worker_state(initial_task(args))
    result = tick(tmp_path, state, {}, {"reconcile": lambda _: {"status": "unknown"}})
    assert result["heartbeat"] > 0
    assert result.get("last_progress_at") is None
    assert result["branches"][0]["wait_reason"] == "scheduler_observation_unavailable"


def test_research_worker_bounds_concurrency_and_isolates_one_failed_plan(tmp_path):
    import threading

    tick_research = load_mcp_module("project_worker").tick_research

    state = {
        "deadline": time.time() + 60, "max_concurrent_plans": 6,
        "branches": [{"plan_id": str(index), "status": "waiting"} for index in range(9)],
    }
    counts = {"active": 0, "maximum": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def advance(directory, state, branch):
        with lock:
            counts["active"] += 1
            counts["maximum"] = max(counts["maximum"], counts["active"])
        if int(branch["plan_id"]) < 6:
            barrier.wait(timeout=5)
        with lock:
            counts["active"] -= 1
        if branch["plan_id"] == "1":
            raise RuntimeError("single plan failure")
        return {**branch, "status": "completed"}

    first = tick_research(tmp_path, state, advance=advance)
    assert counts["maximum"] == 6
    assert first["branches"][1]["status"] == "blocked"
    assert first["status"] == "finished_with_blocks"
    assert all(row["status"] == "completed" for row in first["branches"][6:])
    second = tick_research(tmp_path, first, advance=advance)
    assert second["status"] == "finished_with_blocks"
    assert sum(row["status"] == "completed" for row in second["branches"]) == 8
    assert second["active_operations"] == []


def test_worker_process_observation_only_reports_own_descendants_without_argv():
    from types import SimpleNamespace

    worker_process_snapshot = load_mcp_module("project_worker").worker_process_snapshot

    def ps(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="\n".join([
            f"100 {os.getpid()} 45.5 00:12 /python/bin/python /tools/local_mlip_worker.py --secret ABC",
            "101 100 2.0 00:10 /usr/bin/ssh cluster --private-value XYZ",
            "999 1 98.0 00:20 /another/python unrelated.py",
        ]))

    result = worker_process_snapshot(executor=ps)
    assert result["status"] == "observed"
    assert [row["pid"] for row in result["processes"]] == [100, 101]
    assert [row["role"] for row in result["processes"]] == ["local_mlip", "ssh"]
    assert result["processes"][0]["cpu_percent"] == 45.5
    assert "ABC" not in json.dumps(result) and "XYZ" not in json.dumps(result)


@pytest.mark.parametrize("changed_child_identity", [False, True])
def test_local_stop_rechecks_exact_owned_script_and_process_start_identity(tmp_path, changed_child_identity):
    import signal
    from types import SimpleNamespace

    from chem_compute_ml import local_runtime

    project_worker = load_mcp_module("project_worker")

    directory = tmp_path / "workflow"
    directory.mkdir()
    (directory / "process.json").write_text(json.dumps({"pid": 1200}))
    worker = str(Path(project_worker.__file__).resolve())
    local = str(Path(local_runtime.__file__).with_name("local_worker.py").resolve())
    first = "\n".join([
        f"1200 1 {os.getuid()} Fri Dec 4 10:00:00 2026 /python/bin/python {worker} {directory}",
        f"1201 1200 {os.getuid()} Fri Dec 4 10:01:00 2026 /python/bin/python -I {local}",
        f"1202 1 {os.getuid()} Fri Dec 4 10:01:00 2026 /python/bin/python -I {local}",
        f"1203 1200 {os.getuid()} Fri Dec 4 10:01:00 2026 /python/bin/python unrelated.py",
    ])
    calls = []

    def executor(command, **kwargs):
        calls.append(command)
        if command[0] == "lsof":
            return SimpleNamespace(returncode=0, stdout="n" + str(directory) + "\n")
        snapshot = first
        if changed_child_identity and sum(row[0] == "ps" for row in calls) > 1:
            snapshot = snapshot.replace("1201 1200", "1201 1")
        return SimpleNamespace(returncode=0, stdout=snapshot)

    signals = []
    result = project_worker.stop_local_operations(
        directory, execute=True, executor=executor,
        signal_process=lambda pid, sig: signals.append((pid, sig)),
    )
    assert (directory / "pause-local").exists()
    assert [row["pid"] for row in result["processes"]] == [1201]
    if changed_child_identity:
        assert result["status"] == "partial"
        assert signals == []
        assert result["processes"][0]["blockers"] == ["local_process_identity_changed"]
    else:
        assert result["status"] == "stop_requested"
        assert signals == [(1201, signal.SIGTERM)]
    assert not result["running_jobs_cancelled"]


def test_worker_stop_and_deadline_perform_no_operations(tmp_path):
    from project_worker import tick

    state = {"deadline": time.time() - 1, "branches": []}
    assert tick(tmp_path, state, {}, {})["status"] == "expired"
    (tmp_path / "stop").touch()
    assert tick(tmp_path, state, {}, {})["status"] == "stopped"


@pytest.mark.parametrize(("engine", "backend", "change", "reason"), [
    ("orca", "remote", {}, "workflow_requires_remote_vasp_job"),
    ("vasp", "local", {}, "workflow_requires_remote_vasp_job"),
    ("vasp", "remote", {"remote_root": "/scratch"}, "workflow_initial_root_mismatch"),
])
def test_workflow_rejects_unrelated_initial_job(project, engine, backend, change, reason):
    from project_worker import workflow_control

    _, args, _ = project
    args = initial_task({**args, "engine": engine, "backend": backend})
    with pytest.raises(ValueError, match=reason):
        workflow_control({
            "project_root": args["project_root"], "workflow_id": "follow-up", "action": "create",
            "max_seconds": 60, "execute": False, **change,
            "branches": [{"stages": [{"stage": "relax", "task_id": args["task_id"],
                                      "remote_workdir": args["remote_workdir"]}]}],
        })


def test_research_chain_preserves_initial_job_and_does_not_start_on_save(project):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    _, args, evidence = project
    tool = "chem_compute_research_orchestrate"
    request = skill_example("chem-real-compute-orchestration", tool, case="continue_vasp_chain")
    scope = request["available_resources"]
    for row in scope["stages"]:
        row["remote_workdir"] = row["remote_workdir"].replace("/project/", args["remote_root"] + "/")
    first = scope["stages"][0]
    initial_task({**args, "task_id": first["task_id"], "remote_workdir": first["remote_workdir"],
                  "task_family": "relax"})
    env = {"CHEM_COMPUTE_PROJECT_ROOT": args["project_root"], "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
           "CHEM_COMPUTE_COMMAND_SSH": str(evidence / "no-client")}
    identity = {"project_root": args["project_root"], "workflow_id": scope["workflow_id"]}
    times = []
    for first_execution in (True, False):
        with start_mcp_server("compute", env_overrides=env) as proc:
            initialize_mcp(proc)
            if first_execution:
                planned = call_mcp_tool(proc, tool, request, 2)
                assert planned["status"] == "planned"
                assert not planned["side_effects_executed"]
            saved = call_mcp_tool(proc, tool, {**request, "execute": True}, 3)
            assert saved["status"] == "completed", saved.get("blockers")
            assert saved["side_effects_executed"] is first_execution
            assert saved["completed_steps"][0]["status"] == "created"
            state = call_mcp_tool(proc, "chem_compute_project_workflow", {**identity, "action": "status"}, 4)
            assert state["progression_status"] == "ready" and not state["worker_running"]
            branch, = state["workflow"]["branches"]
            assert branch["context"]["job_ids"] == ["123"]
            assert branch["stages"] == scope["stages"]
            times.append(state["workflow"]["created_at"])
    assert times[0] == times[1]


def test_workflow_control_and_detached_process_exit_after_parent_session(project):
    from project_worker import workflow_control, workflow_directory

    _, args, _ = project
    args = initial_task(args)
    request = {
        **args,
        "workflow_id": "bounded",
        "max_seconds": 1,
        "poll_seconds": 1,
        "execute": True,
        "branches": [
            {
                "stages": [
                    {
                        "task_id": args["task_id"],
                        "remote_workdir": args["remote_workdir"],
                        "stage": "static",
                    }
                ]
            }
        ],
    }
    created = workflow_control({**request, "action": "create"})
    assert created["status"] == "created"
    directory = workflow_directory(request)
    state = json.loads((directory / "state.json").read_text())
    state["deadline"] = time.time() + 0.1
    (directory / "state.json").write_text(json.dumps(state))
    result = workflow_control({**request, "action": "start"})
    assert result["status"] == "started"
    # The child is bounded and starts its own session; no SSH occurs after expiry.
    end = time.time() + 15
    while time.time() < end:
        status = workflow_control({**request, "action": "status"})["workflow"]["status"]
        if status == "expired":
            break
        time.sleep(0.1)
    assert status == "expired", (directory / "worker.log").read_text()


def test_restart_inputs_are_allowed_only_with_verified_hashes(submission_case):
    module, args, _, _ = submission_case
    # Existing output protection cannot be disabled merely by naming a checkpoint.
    result = module.submit_vasp_job(
        {**args, "restart_identity": {"WAVECAR": {"sha256": "a" * 64}}}
    )
    assert "restart_checkpoint_identity_changed:WAVECAR" in result["blockers"]


def test_shared_submit_transport_uses_its_actual_signature(submission_case, monkeypatch):
    import inspect

    from chem_compute_ops.job_execution import submit_job_script
    from chem_mcp_shared import run_remote_process

    signature = inspect.signature(run_remote_process)

    def executor(**values):
        signature.bind(**values)
        return {"status": "completed", "stdout": "456\n", "exit_code": 0}

    result = submit_job_script(
        target="test-cluster",
        workdir="/scratch/project/next",
        remote_root="/scratch/project",
        script="#!/bin/bash\nset -euo pipefail\ntrue\n",
        input_hashes={},
        protected_outputs=[],
        timeout_seconds=30,
        executor=executor,
    )
    assert result["job_id"] == "456"


@pytest.mark.parametrize("fault", ["timeout", "transport", "truncated"])
def test_shared_submit_keeps_ambiguous_dispatch_pending(fault):
    from chem_compute_ops.job_execution import submit_job_script

    def execute(**request):
        if fault == "timeout":
            raise subprocess.TimeoutExpired("ssh", 30)
        if fault == "transport":
            raise OSError("lost SSH channel")
        return {"status": "completed", "stdout": "123\n", "stdout_truncated": True}

    result = submit_job_script(
        target="test-cluster", workdir="/project/next", remote_root="/project",
        script="#!/bin/bash\nset -euo pipefail\ntrue\n", input_hashes={}, protected_outputs=[],
        timeout_seconds=30, executor=execute,
    )
    assert result["status"] == "uncertain" and not result["job_id"]
    assert result["retry_permitted"] is False and result["next_action"] == "reconcile"


@pytest.mark.parametrize(
    ("queue_check", "scheduler_reply", "status"),
    [
        ('printf changed > INCAR', 'printf "12345\\n"', "blocked"),
        ("true", 'printf "accepted\\n"', "uncertain"),
        ("true", "exit 1", "uncertain"),
        ("true", 'printf "12345;cluster\\n"', "submitted"),
    ],
)
def test_shared_submit_distinguishes_guard_and_scheduler_results(
    submission_case, tmp_path, queue_check, scheduler_reply, status
):
    from chem_compute_ops.job_execution import submit_job_script

    workdir = tmp_path / "task"
    workdir.mkdir()
    (workdir / "INCAR").write_text("input")
    lock = workdir / ".chem-compute-daily-submit.lock"
    sbatch = tmp_path / "sbatch"
    sbatch.write_text(f"#!/bin/sh\ncat >/dev/null\ntouch sbatch-invoked\n{scheduler_reply}\n")
    sbatch.chmod(0o755)

    def execute(**request):
        completed = subprocess.run(
            ["bash", "-c", shlex.split(request["remote_command"])[2]],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]},
        )
        return {
            "status": "completed" if completed.returncode == 0 else "failed",
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    result = submit_job_script(
        target="test-cluster",
        workdir=str(workdir),
        remote_root=str(tmp_path),
        script="#!/bin/bash\nset -euo pipefail\ntrue\n",
        input_hashes={"INCAR": hashlib.sha256(b"input").hexdigest()},
        protected_outputs=[],
        timeout_seconds=30,
        executor=execute,
        pre_submit_guard=("test -d .chem-compute-daily-submit.lock", queue_check),
    )

    assert result["status"] == status, result["execution"]
    assert result["submission_attempted"] == (status != "blocked")
    assert result["submission_performed"] == (status == "submitted")
    assert result["submission_uncertain"] == (status == "uncertain")
    assert lock.exists() == (status != "blocked")
    assert (workdir / "sbatch-invoked").exists() == (status != "blocked")
    if status == "uncertain":
        assert result["retry_permitted"] is False
        assert result["next_action"] == "reconcile"
    if status == "submitted":
        assert result["job_id"] == "12345"
        assert (lock / "job-id").read_text() == "12345;cluster\n"


def test_job_automation_never_downgrades_controlled_mode(project):
    from project_array import submit_project_array
    from project_worker import workflow_control

    _, args, _ = project
    with pytest.raises(ValueError, match="controlled_project_automation_not_supported"):
        submit_project_array({**args, "execution_mode": "controlled"}, None, {})
    with pytest.raises(ValueError, match="controlled_project_automation_not_supported"):
        workflow_control(
            {
                **args,
                "workflow_id": "controlled",
                "action": "create",
                "execution_mode": "controlled",
            }
        )


@pytest.mark.parametrize(("submit_state", "cap"), [
    ("submitted", 1), ("submitted", None), ("blocked", 1), ("uncertain", 1),
    ("creation_blocked", 1), ("start_blocked", 1), ("concurrent_submit", 1),
    ("start_write_blocked", 1), ("creation_write_blocked", 1),
])
def test_array_uses_real_scoped_tickets_and_strict_transport_signature(
    project, monkeypatch, submit_state, cap
):
    import project_array
    import project_background
    from project_tasks import latest_task
    from servers import authorization, vasp_submission

    _, args, _ = project
    lease = authorization.authorization_create_project_lease(
        {
            **args,
            "engines": ["vasp"],
            "allowed_operations": ["prepare", "submit"],
            "resource_budget": "nodes<=1; ntasks<=2",
            **({"max_concurrent_nodes": cap} if cap is not None else {}),
            "walltime_budget": "00:02:00",
            "ttl_seconds": 600,
            "expected_artifacts": ["OUTCAR", "OSZICAR", "vasprun.xml", "CONTCAR"],
        }
    )
    monitor_calls = []

    def register_monitor(monitor_arguments, result):
        monitor_calls.append((dict(monitor_arguments), dict(result)))
        return {
            "status": "registered",
            "monitor_id": "monitor.array",
            "thread_id": "thread.array",
        }

    monkeypatch.setattr(project_background, "register_submission_monitor", register_monitor)
    values = {
        **args,
        "project_lease_path": lease["lease_path"],
        "execute": True,
        "background_monitor": True,
        "codex_thread_id": "thread.array",
        "array_concurrency": 1,
        "array_workdir": args["remote_root"] + "/calculations/array_control_01",
        "tasks": [
            {"task_id": "a", "remote_workdir": args["remote_root"] + "/calculations/Cu111_static_01"},
            {"task_id": "b", "remote_workdir": args["remote_root"] + "/calculations/Cu111_static_02"},
        ],
    }

    def preview(request, *, render_only):
        assert render_only
        checked = authorization.validate_project_lease_scope(
            request,
            target=request["target"],
            engine="vasp",
            operation="submit",
            remote_paths=[request["workdir"]],
            resources=request["resources"],
            expected_artifacts=["OUTCAR", "OSZICAR", "vasprun.xml", "CONTCAR"],
        )
        assert checked["status"] == "authorized", checked
        return {
            "can_submit": True,
            "authorization": checked,
            "input_identity": {"INCAR": {"sha256": "a" * 64}},
            "slurm_script": "#!/bin/bash\n#SBATCH --nodes=1\nset -euo pipefail\ntrue\n",
        }

    scheduler_calls = []

    def executor(
        *, target, remote_command, timeout_seconds, tool_id, side_effect_level, expected_outputs
    ):
        if tool_id == "sbatch":
            scheduler_calls.append(remote_command)
        if submit_state == "creation_blocked":
            return {"status": "failed"}
        if submit_state == "creation_write_blocked":
            raise OSError("connection dropped before submitting")
        return {"status": "completed", "exit_code": 0, "stdout": "999\n" if tool_id == "sbatch" else ""}

    monkeypatch.setattr(vasp_submission, "submit_vasp_job", preview)
    if submit_state in {"start_blocked", "start_write_blocked"}:
        def deny_second_start(record):
            if record["event"] == "started" and record["task_path"].endswith("/Cu111_static_02"):
                if submit_state == "start_write_blocked":
                    raise OSError("lost ledger connection")
                return {"status": "denied"}
            return authorization.record_project_execution(record)

        monkeypatch.setattr(project_array, "record_project_execution", deny_second_start)
    if submit_state in {"blocked", "uncertain"}:
        monkeypatch.setattr(
            project_array,
            "submit_job_script",
            lambda **_: {
                "status": submit_state,
                "submission_attempted": submit_state == "uncertain",
                "submission_performed": False,
                "job_id": None,
            },
        )
    if submit_state == "concurrent_submit":
        original = project_array.save_task_event

        def interleaved_save(row, **kwargs):
            if row["task_id"] == "b" and kwargs["action"] == "submit_intent":
                original(row, action="submit", result={"status": "submitted", "job_id": "411"})
            return original(row, **kwargs)

        monkeypatch.setattr(project_array, "save_task_event", interleaved_save)
        result = project_array.submit_project_array(
            values, executor, {"prepare": lambda _: {"status": "prepared"}}
        )
        assert result["submission_performed"] is False
        assert result["status"] == "blocked"
        assert scheduler_calls == []
        assert latest_task({**args, "task_id": "a"})["submission_uncertain"] is False
        assert latest_task({**args, "task_id": "b"})["job_ids"] == ["411"]
        return
    result = project_array.submit_project_array(
        values, executor, {"prepare": lambda _: {"status": "prepared"}}
    )
    expected_status = "blocked" if submit_state.endswith("_blocked") else submit_state
    assert result["status"] == expected_status
    log_path = Path(lease["lease_path"]).with_name(f"{lease['lease_id']}.project-execution.jsonl")
    terminal_events = [
        (entry["event"], entry["status"], entry["job_id"])
        for line in log_path.read_text().splitlines()
        if (entry := json.loads(line))["operation"] == "submit" and entry["event"] != "started"
    ]
    if submit_state != "submitted":
        assert result["submission_performed"] is False
        assert result["retry_permitted"] is False
        assert result["background_monitor"] is None
        assert [row["job_id"] for row in result["tasks"]] == [None, None]
        assert not monitor_calls
        assert not scheduler_calls
        for task_id in ("a", "b"):
            task = latest_task({**args, "task_id": task_id})
            assert task["status"] == expected_status
            assert task["submission_uncertain"] is (submit_state == "uncertain")
        assert terminal_events == [("failed", expected_status, None)] * (
            1 if submit_state.startswith("start_") else 2
        )
        return

    assert result["submission_performed"], result
    creation_events = [
        row for line in log_path.read_text().splitlines()
        if (row := json.loads(line))["operation"] == "prepare"
    ]
    assert [row["event"] for row in creation_events] == ["started", "completed"]
    for row in creation_events:
        assert row["task_path"] == values["array_workdir"]
        assert row["remote_paths"] == [values["array_workdir"]]
    assert "--array=0-1%1" in scheduler_calls[0]
    assert "--dependency" not in scheduler_calls[0]
    assert ("reserved_nodes=" in scheduler_calls[0]) == (cap is not None)
    assert result["job_id"] == "999"
    assert [row["job_id"] for row in result["tasks"]] == ["999_0", "999_1"]
    assert terminal_events == [
        ("completed", "submitted", "999_0"),
        ("completed", "submitted", "999_1"),
    ]
    assert len(monitor_calls) == 1
    monitor_arguments, monitor_result = monitor_calls[0]
    assert monitor_arguments["codex_thread_id"] == "thread.array"
    assert monitor_arguments["scheduler_workdir"] == values["array_workdir"]
    assert monitor_result["job_ids"] == ["999_0", "999_1"]
    assert monitor_arguments["task_record_ref"] == result["task_record_refs"][0]
    assert monitor_arguments["task_refs"] == result["task_record_refs"]
    assert monitor_result["task_record_refs"] == result["task_record_refs"]
    from project_monitor_registration import _recovery_binding_error

    settings = {
        "submission_followup": True, "target": args["target"], "task_refs": result["task_record_refs"],
        "job_ids": [result["job_id"], *monitor_result["job_ids"]],
    }
    state = {"project_root": args["project_root"], "settings": settings}
    assert _recovery_binding_error(state) is None
    assert settings["job_ids"] == ["999_0", "999_1"]
    settings["job_ids"] = ["999", "999_0", "999_2"]
    assert _recovery_binding_error(state) == "monitor_task_identity_mismatch"
    assert result["background_monitor"]["monitor_id"] == "monitor.array"
    from test_project_usability import tool

    second = latest_task({**args, "task_id": "b"})["operation_results"]
    assert "slurm_script" not in second["submit"] and "slurm_script" not in second["monitor_registered"]
    assert second["submit"]["array_submission_record_ref"] == result["task_record_refs"][0]
    full = tool("tasks", None)({
        "project_root": args["project_root"], "view": "full",
        "record_ref": second["submit"]["array_submission_record_ref"],
    })
    saved_script = full["task"]["operation_results"]["submit"]["slurm_script"]
    assert saved_script == result["slurm_script"]
    assert second["submit"]["slurm_script_sha256"] == hashlib.sha256(saved_script.encode()).hexdigest()
    assert latest_task({**args, "task_id": "a"})["job_ids"] == ["999_0"]
    assert (
        latest_task({**args, "task_id": "a"})["background_monitor"]["monitor_id"]
        == "monitor.array"
    )
    assert (
        latest_task({**args, "task_id": "b"})["background_monitor"]["monitor_id"]
        == "monitor.array"
    )

    def raise_register_monitor(_monitor_arguments, _result):
        raise RuntimeError("monitor start failed")

    monkeypatch.setattr(
        project_background, "register_submission_monitor", raise_register_monitor
    )
    original = project_array.save_task_event

    def fail_first_monitor_write(row, **kwargs):
        if row["task_id"] == "c" and kwargs["action"] == "monitor_registration_failed":
            raise OSError("ledger unavailable")
        return original(row, **kwargs)

    monkeypatch.setattr(project_array, "save_task_event", fail_first_monitor_write)
    failed_registration = project_array.submit_project_array(
        {
            **values,
            "array_workdir": args["remote_root"] + "/calculations/array_control_02",
            "tasks": [
                {"task_id": "c", "remote_workdir": args["remote_root"] + "/calculations/Cu111_static_03"},
                {"task_id": "d", "remote_workdir": args["remote_root"] + "/calculations/Cu111_static_04"},
            ],
        },
        executor,
        {"prepare": lambda _: {"status": "prepared"}},
    )
    assert failed_registration["submission_performed"] is True
    assert failed_registration["background_monitor"]["status"] == "failed"
    assert failed_registration["background_monitor"]["submission_preserved"] is True
    assert [row["job_id"] for row in failed_registration["tasks"]] == ["999_0", "999_1"]
    assert failed_registration["monitor_recording_failed_task_ids"] == ["c"]
    assert failed_registration["retry_permitted"] is False and len(scheduler_calls) == 2
    assert all(row["persistence_status"] == "saved" for row in failed_registration["tasks"])
    assert latest_task({**args, "task_id": "c"})["job_ids"] == ["999_0"]
    assert latest_task({**args, "task_id": "d"})["action"] == "monitor_registration_failed"


def test_array_reconcile_and_cancel_bind_only_recorded_child(project):
    from project_host import project_task_tools
    from project_tasks import save_task_event
    from servers.authorization import authorization_create_project_lease

    _, args, _ = project
    args = initial_task({**args, "scheduler_workdir": args["remote_root"] + "/control"})
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "999_1"})
    calls = []

    def executor(**values):
        calls.append(values)
        return {
            "status": "completed",
            "stdout": "WORKDIR="
            + args["remote_workdir"]
            + "\nACCOUNT_USER=fixture\n"
            + "999_0|"
            + args["scheduler_workdir"]
            + "\n"
            + f"ACCOUNT|999_1|COMPLETED|0:0|fixture|{args['scheduler_workdir']}\n",
        }

    tools = {
        tool.name.removeprefix("chem_compute_project_"): tool.handler
        for tool in project_task_tools(executor)
    }
    result = tools["reconcile"]({**args, "execute": True})
    assert result["scheduler_terminal_confirmed"]
    assert not result["matching_active_job_ids"]
    assert "JobID%64" in calls[0]["remote_command"]
    assert tools["cancel"]({**args, "job_id": "999", "execute": True})["status"] == "blocked"
    assert len(calls) == 1
    lease = authorization_create_project_lease(
        {
            **args,
            "engines": ["vasp"],
            "allowed_operations": ["cancel"],
            "resource_budget": "nodes<=1; ntasks<=2",
            "walltime_budget": "00:02:00",
            "ttl_seconds": 600,
        }
    )
    assert lease["status"] == "ok"
    cancelled = tools["cancel"]({**args, "execute": True})
    assert cancelled["status"] == "skipped"
    assert cancelled["scheduler_terminal_confirmed"]
    assert len(calls) == 1
    assert "--jobs=999_1" in shlex.split(calls[-1]["remote_command"])[2]
    assert args["scheduler_workdir"] in calls[-1]["remote_command"]


def test_array_uncertain_task_stops_before_preparation_or_remote_calls(project):
    from project_array import submit_project_array
    from project_tasks import save_task_event

    _, args, _ = project
    save_task_event(args, action="submit_intent", result={"submission_uncertain": True})
    with pytest.raises(ValueError, match="already_submitted_or_uncertain"):
        submit_project_array(
            {
                **args,
                "execute": True,
                "array_concurrency": 1,
                "tasks": [{"task_id": args["task_id"]}],
            },
            lambda **values: pytest.fail("no remote call after uncertain submit"),
            {"prepare": lambda values: pytest.fail("no preparation after uncertain submit")},
        )


@pytest.mark.parametrize("active", [False, True])
def test_array_lost_reply_recovers_exact_child_from_control_lock(project, active):
    from project_host import project_task_tools
    from project_tasks import latest_task, save_task_event

    _, args, _ = project
    args = {**args, "scheduler_workdir": args["remote_root"] + "/control", "array_task_index": 1}
    save_task_event(args, action="submit_intent", result={"submission_uncertain": True})

    def executor(**values):
        assert (
            args["scheduler_workdir"] + "/.chem-compute-daily-submit.lock/job-id"
            in values["remote_command"]
        )
        return {
            "status": "completed",
            "stdout": "WORKDIR="
            + args["remote_workdir"]
            + "\nACCOUNT_USER=fixture\nLOCK_JOB=999_1\n999_0|"
            + args["scheduler_workdir"]
            + "\n"
            + (
                "999_1|" + args["scheduler_workdir"] + "\n"
                if active
                else f"ACCOUNT|999_1|COMPLETED|0:0|fixture|{args['scheduler_workdir']}\n"
            ),
        }

    reconcile = next(
        t.handler
        for t in project_task_tools(executor)
        if t.name == "chem_compute_project_reconcile"
    )
    result = reconcile({**args, "execute": True})
    assert result["job_ids"] == ["999_1"]
    assert result["scheduler_terminal_confirmed"] is not active
    assert not latest_task(args)["submission_uncertain"]
    assert latest_task(args)["job_ids"] == ["999_1"]


def test_worker_rechecks_revoked_lease_at_successor_submission(project, tmp_path):
    from project_worker import tick
    from servers.authorization import (
        authorization_create_project_lease,
        authorization_revoke_project_lease,
    )

    server, args, _ = project
    args = initial_task(args)
    lease = authorization_create_project_lease(
        {
            **args,
            "engines": ["vasp"],
            "allowed_operations": ["submit"],
            "resource_budget": "nodes<=1; ntasks<=2",
            "walltime_budget": "00:02:00",
            "ttl_seconds": 600,
        }
    )
    args["project_lease_path"] = lease["lease_path"]
    state = worker_state(args)
    authorization_revoke_project_lease(
        {**args, "lease_path": lease["lease_path"], "reason": "test"}
    )

    def collect(values):
        path = Path(values["local_dir"])
        path.mkdir(parents=True)
        for name in ("INCAR", "POSCAR", "KPOINTS"):
            (path / name).write_text(name)
        return {"status": "collected"}

    def advance(values):
        return server.chem_compute_project_submit(
            {
                **{k: v for k, v in args.items() if k not in {"workdir", "local_bundle_dir"}},
                "execute": True,
                "task_id": values["new_task_id"],
                "remote_workdir": values["new_remote_workdir"],
            }
        )

    tick(
        tmp_path,
        state,
        {"collect": collect},
        {"reconcile": lambda values: observation(), "advance": advance},
    )
    branch = state["branches"][0]
    assert branch["status"] == "blocked"
    assert "project_lease_revoked" in branch["last_advance"]["blockers"]
    assert not branch["last_advance"]["execution_performed"]


@pytest.mark.parametrize("filename", ["INCAR", "POSCAR", "KPOINTS", "POTCAR"])
def test_checkpoint_input_changes_are_rejected_before_submission(submission_case, filename):
    module, args, workdir, snapshot = submission_case
    (workdir / "WAVECAR").write_bytes(b"checkpoint")
    digest = hashlib.sha256(b"checkpoint").hexdigest()
    snapshot["remote"]["files"].append({"name": "WAVECAR", "sha256": digest})
    binding = {
        row["name"]: row["sha256"]
        for row in snapshot["remote"]["files"]
        if row["name"] != "WAVECAR"
    }
    binding[filename] = "0" * 64
    result = module.submit_vasp_job(
        {
            **args,
            "restart_identity": {
                "WAVECAR": {
                    "sha256": digest,
                    "target_input_sha256": binding,
                }
            },
        }
    )
    assert "restart_target_inputs_changed:WAVECAR" in result["blockers"]
    assert not result.get("submit_executed")
