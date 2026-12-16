import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest
from test_project_task_continuation import seed
from test_project_usability import tool

pytest_plugins = ["test_project_execution_flow"]


@pytest.mark.parametrize("timeout", [False, True])
def test_cancel_after_send_cannot_replay_on_write_failure(project, monkeypatch, timeout):
    from servers.authorization import authorization_create_project_lease

    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["cancel"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
        "ttl_seconds": 600,
    })
    assert lease["status"] == "ok"
    request = {"project_root": args["project_root"], "task_id": args["task_id"], "execute": True}
    calls = []

    def executor(**kw):
        calls.append(kw)
        if timeout:
            raise TimeoutError
        return {"status": "completed", "stdout": ""}

    def broken(*a, **kw):
        raise ValueError("durable state write integrity failure")

    with monkeypatch.context() as patch:
        patch.setattr(actions, "save_task_event", broken)
        result = tool("cancel", executor)(request)
    assert result["job_id"] == "123"
    assert result["scheduler_accepted"] is (None if timeout else True)
    assert result["persistence_status"] == "failed"
    assert result["next_action"] == "reconcile"
    assert tool("cancel", executor)(request)["retry_permitted"] is False
    assert len(calls) == 1

    def reconcile(**kw):
        assert kw["tool_id"] == "squeue"
        return {"status": "completed", "stdout": (
            f"WORKDIR={args['remote_workdir']}\nACCOUNT|123|CANCELLED|0:15\n"
        )}

    from chem_compute_ops.project_task_store import latest_task

    recovered = tool("reconcile", reconcile)(request)
    assert recovered["scheduler_terminal_confirmed"] is True
    assert recovered["persistence_status"] == "saved"
    record = latest_task(request)
    assert record["operation_results"]["cancel:123"]["run_id"] == result["run_id"]
    assert record["lifecycle_stage"] == "cancelled"
    assert tool("reconcile", reconcile)(request)["persistence_status"] == "saved"
    assert latest_task(request)["event_id"] == record["event_id"]
    assert tool("cancel", executor)(request)["scheduler_request_sent"] is False
    assert len(calls) == 1


def test_adjustment_after_authority_write_failure(project, monkeypatch):
    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    calls = []

    def record(event):
        if event["event"] == "started":
            return {"status": "ok", "authorization": {"lease_path": "fixture"}, "lease_id": "fixture"}
        raise OSError("database unavailable")

    def executor(**kwargs):
        if kwargs["tool_id"] == "scontrol":
            calls.append(kwargs)
            return {"status": "completed"}
        assert "scontrol show job" in kwargs["remote_command"]
        return {"status": "completed", "stdout": (
            f"WORKDIR={args['remote_workdir']}\n123|{args['remote_workdir']}\n"
            "SETTING|123|Partition=free\n"
        )}

    monkeypatch.setattr(actions, "record_project_execution", record)
    request = {"project_root": args["project_root"], "task_id": args["task_id"],
               "execute": True, "partition": "free"}
    update = tool("adjust_queue", executor)
    first = update(request)
    assert first["persistence_status"] == "failed" and first["scheduler_accepted"]
    assert update(request)["retry_permitted"] is False
    assert len(calls) == 1
    del request["partition"]
    result = tool("reconcile", executor)(request)
    receipt = result["scheduler_action_receipts"]["adjust_queue:123"]
    assert receipt["run_id"] == first["run_id"]
    assert receipt["settings_confirmed"] is True
    assert result["persistence_status"] == "saved"


def test_batch_stops_on_accepted_but_unsaved_submission(project):
    _, args, _ = project
    result = tool("batch", None, facade={
        "prepare": lambda _: {"status": "prepared"},
        "submit": lambda _: {"status": "submitted", "job_id": "123", "scheduler_accepted": True,
                             "persistence_status": "failed"},
    })({**args, "failure_policy": "stop", "tasks": [
        {"task_id": key, "remote_workdir": args["remote_root"] + "/" + key} for key in ["Cu", "Ag"]
    ]})
    assert result["status"] == "blocked"
    assert result["progress"]["reconcile_task_ids"] == ["Cu"]
    assert result["progress"]["processed"] == 1
    assert result["progress"]["next_offset"] == 0
    assert result["tasks"][0]["submission"]["job_id"] == "123"


def test_batch_avoids_same_launcher_after_environment_failure(project):
    _, args, _ = project
    tasks = [{"task_id": key, "remote_workdir": args["remote_root"] + "/" + key} for key in ("Cu", "Ag", "Sn")]
    tasks[2]["module"] = "different/module"
    calls = []

    def submit(values):
        calls.append(values["task_id"])
        if values["task_id"] == "Cu":
            return {"status": "failed", "job_id": "101", "failure_diagnosis": {
                "job_id": "101", "failure_domain": "cluster_environment",
                "observations": [{"code": "vasp_dynamic_library_missing"}],
            }}
        return {"status": "submitted", "job_id": "103"}

    batch = tool("batch", None, facade={"prepare": lambda _: {"status": "prepared"}, "submit": submit})
    result = batch({**args, "execute": True, "tasks": tasks})
    assert calls == ["Cu", "Sn"]
    assert result["status"] == "partial"
    assert result["tasks"][1]["environment_failure_task_id"] == "Cu"
    assert result["tasks"][1]["submission_attempted"] is False


def test_process_exit_during_nested_batch_reconciles_then_resumes(project, tmp_path):
    from chem_compute_ops.project_task_store import latest_task, project_task_call

    _, args, _ = project
    rows = []
    for key in ("Cu", "Ag", "Sn"):
        local = Path(args["project_root"]) / "03_计算" / "cases" / key / "01_NO3"
        local.mkdir(parents=True)
        (local / "INCAR").write_text("NSW = 30\n")
        rows.append({"task_id": key, "remote_workdir": args["remote_root"] + "/" + key + "/01_NO3",
                     "local_bundle_dir": str(local)})
    request = {**args, "execute": True, "tasks": rows, "failure_policy": "stop", "background_monitor": False}
    repo = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        str(repo / "tools/mcp"), *(str(src) for src in sorted((repo / "packages").glob("*/src"))),
        env.get("PYTHONPATH", ""),
    ])
    child = subprocess.run([sys.executable, "-c", """
import json, os, sys
from chem_compute_ops.project_task_store import project_task_call
from project_vasp import _ProjectVaspActions

@project_task_call
def mock_submit(values):
    key = values["task_id"]
    print("dispatched", key, flush=True)
    if key == "Ag":
        os._exit(73)
    return {"status": "submitted", "job_id": "101"}

handler = _ProjectVaspActions(None, facade={"prepare": lambda _: {"status": "prepared"}, "submit": mock_submit})
print(handler.batch(json.load(sys.stdin)))
"""], input=json.dumps(request), cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert child.returncode == 73, (child.stdout, child.stderr)
    assert child.stdout.splitlines() == ["dispatched Cu", "dispatched Ag"]
    assert latest_task({**args, "task_id": "Cu"})["job_ids"] == ["101"]
    assert latest_task({**args, "task_id": "Ag"})["submission_uncertain"]
    assert latest_task({**args, "task_id": "Sn"}) is None
    calls = []

    @project_task_call
    def mock_submit(values):
        calls.append(values["task_id"])
        return {"status": "submitted", "job_id": "103"}

    batch = tool("batch", None, facade={"prepare": lambda _: {"status": "prepared"}, "submit": mock_submit})
    blocked = batch(request)
    assert blocked["progress"]["reconcile_task_ids"] == ["Ag"], blocked
    assert blocked["progress"]["reused_task_ids"] == ["Cu"]
    assert calls == []
    path = rows[1]["remote_workdir"]
    receipt = tool("reconcile", lambda **kw: {
        "status": "completed", "stdout": f"WORKDIR={path}\nLOCK_JOB=102\n102|{path}\n"
    })({"project_root": args["project_root"], "task_id": "Ag", "execute": True})
    assert receipt["job_ids"] == ["102"]
    resumed = batch(request)
    assert resumed["status"] == "completed", resumed
    assert resumed["progress"]["reused_task_ids"] == ["Cu", "Ag"]
    assert calls == ["Sn"]
    (Path(rows[1]["local_bundle_dir"]) / "INCAR").write_text("NSW = 99\n")
    assert batch(request)["status"] == "blocked"
    assert calls == ["Sn"]


def test_nested_bundle_only_for_existing_inputs(project):
    from chem_compute_ops.project_layout import bind_project_paths

    _, args, _ = project
    path = Path(args["project_root"]) / "03_计算/NO3RR221_20261215/Cu_FCC111/01_NO3"
    args = {**args, "local_bundle_dir": str(path),
            "remote_workdir": args["remote_root"] + "/Cu_FCC111/01_NO3"}
    args.pop("workdir", None)
    with pytest.raises(ValueError):
        bind_project_paths(args, action="submit", persist=False)
    path.mkdir(parents=True)
    assert bind_project_paths(args, action="submit", persist=False)["workdir"] == str(path)
    assert not list(path.iterdir())
    with pytest.raises(ValueError):
        bind_project_paths({**args, "local_bundle_dir": None, "workdir": str(path)},
                           action="prepare", persist=False)
    assert bind_project_paths(args, action="prepare")["workdir"] == str(path)
    assert bind_project_paths(args, action="submit")["workdir"] == str(path)


def test_submit_timeout_retains_reservation(project):
    from chem_compute_ops.project_task_tracking import project_task_call

    _, args, _ = project
    calls = []

    @project_task_call
    def test_submit(request):
        calls.append(request)
        raise ConnectionError

    for _ in range(2):
        result = test_submit({**args, "execute": True})
        assert result["next_action"] == "reconcile", result
        assert result["retry_permitted"] is False
    assert len(calls) == 1


def test_submit_intent_database_failure_does_not_reserve_unsent_job(project, monkeypatch):
    from chem_compute_ops.project_task_tracking import project_task_call

    from chem_compute_ops import project_task_store

    _, args, _ = project
    calls = []

    @project_task_call
    def sample_submit(request):
        calls.append(request)
        return {"status": "submitted", "job_id": "123", "scheduler_accepted": True}

    def broken(*a, **kw):
        raise OSError("database unavailable before dispatch")

    with monkeypatch.context() as patch:
        patch.setattr(project_task_store, "save_task_event", broken)
        result = sample_submit({**args, "execute": True})
        assert result["execution_performed"] is False and not calls
    assert sample_submit({**args, "execute": True})["job_id"] == "123"
    assert len(calls) == 1


@pytest.mark.parametrize("probe", ["active", "accounting"])
def test_submit_receipt_survives_final_database_failure(project, monkeypatch, probe):
    from chem_compute_ops.project_task_tracking import project_task_call

    from chem_compute_ops import project_task_store

    _, args, _ = project
    calls = []
    save = project_task_store.save_task_event

    def fail_final(*args, **kwargs):
        if kwargs["action"] == "submit":
            raise ValueError("durable state write integrity failure")
        return save(*args, **kwargs)

    @project_task_call
    def sample_submit(request):
        calls.append(request)
        return {"status": "submitted", "job_id": "123", "scheduler_accepted": True}

    with monkeypatch.context() as patch:
        patch.setattr(project_task_store, "save_task_event", fail_final)
        first = sample_submit({**args, "execute": True})
    assert first["scheduler_accepted"] is True and first["job_id"] == "123"
    assert first["persistence_status"] == "failed"
    from mcp_results import _compact_project_receipt

    compact = _compact_project_receipt({**first, "task_id": args["task_id"], "action": "submit",
                                      "contract_version": "chem.mcp.project-facade.v1", "execution_mode": "assist"})
    assert compact["next_action"] == "reconcile" and compact["job_id"] == "123"
    assert sample_submit({**args, "execute": True})["next_action"] == "reconcile"

    def reconcile(**kw):
        assert kw["tool_id"] == "squeue"
        if probe == "accounting":
            assert "sacct -n -P -j 123" in kw["remote_command"]
            return {"status": "completed", "stdout": (
                f"WORKDIR={args['remote_workdir']}\nOWNER=fixture\n"
                f"ACCOUNT|123|COMPLETED|0:0|fixture|{args['remote_workdir']}\n"
            )}
        return {"status": "completed", "stdout": (
            f"WORKDIR={args['remote_workdir']}\nLOCK_JOB=123\n123|{args['remote_workdir']}\n"
        )}

    if probe == "accounting":
        def different_owner(**kwargs):
            return {"status": "completed", "stdout": reconcile(**kwargs)["stdout"].replace("|fixture|", "|other|")}

        assert tool("reconcile", different_owner)({**args, "execute": True})["submission_uncertain"]
        assert not project_task_store.latest_task(args)["job_ids"]
    assert tool("reconcile", reconcile)({**args, "execute": True})["persistence_status"] == "saved"
    assert project_task_store.latest_task(args)["job_ids"] == ["123"]
    assert project_task_store.latest_task(args)["scheduler_terminal_confirmed"] == (probe == "accounting")
    assert sample_submit({**args, "execute": True})["submission_reused"] is True
    assert len(calls) == 1


def _adopt_twice(args, rows):
    # Replay scheduler and checksum observations. No remote or production writes.
    remaining = iter(rows)
    calls = []

    def executor(**kwargs):
        assert kwargs["tool_id"] == "squeue"
        row = next(remaining)
        directory = row["remote_workdir"]
        calls.append(row["job_id"])
        return {"status": "completed", "stdout": (
            f"OWNER=fixture\nWORKDIR={directory}\nSCHEDULER_WORKDIR={directory}\n"
            f"SOURCE=squeue\n{row['job_id']}|fixture|{directory}|PENDING\n"
            + "".join(f"INPUT|{name}|{digest}\n" for name, digest in row["input_hashes"].items())
        )}

    batch = tool("batch", executor)
    request = {**args, "tasks": rows, "execute": True, "submission_mode": "adopt"}
    for expected in ("adopted", "already_adopted"):
        offset = 0
        while offset is not None:
            result = batch({**request, "offset": offset})
            assert result["status"] in {"completed", "partial"}, result
            for item in result["tasks"]:
                assert item["status"] == expected, item
            offset = result["progress"]["next_offset"]
    assert calls == [row["job_id"] for row in rows]
    assert batch({**request, "submission_mode": "independent"})["status"] == "blocked"
    rows[0]["input_hashes"]["INCAR"] = "f" * 64
    assert batch({**request, "limit": 1})["tasks"][0]["status"] == "blocked"


def test_adoption_write_failure_preserves_verified_job(project, monkeypatch):
    import project_vasp

    _, args, _ = project
    request = {**args, "job_id": "123", "execute": True}
    path = args["remote_workdir"]

    def executor(**kwargs):
        assert kwargs["tool_id"] == "squeue"
        return {"status": "completed", "stdout": (
            f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|PENDING\n"
        )}

    def broken(*args, **kwargs):
        raise ValueError("durable state write integrity failure")

    adopt = tool("adopt", executor)
    with monkeypatch.context() as patch:
        patch.setattr(project_vasp, "save_task_event", broken)
        failed = adopt(request)
    assert failed["status"] == "blocked" and failed["job_id"] == "123"
    assert failed["persistence_status"] == "failed" and failed["scheduler_state"] == "PENDING"
    assert adopt(request)["status"] == "adopted"
    assert adopt(request)["status"] == "already_adopted"


def test_monitor_recovery_checks_bound_task_identity(project, monkeypatch):
    import project_background as background
    import project_monitor_control as control
    from chem_compute_ops.project_task_store import latest_task, save_task_event, task_recovery_card

    _, args, _ = project
    args = seed(args)
    ref = save_task_event(args, action="monitor_registered", result={
        "status": "submitted", "job_id": "123",
        "background_monitor": {"status": "registered", "monitor_id": "monitor.recover"},
    })
    card = task_recovery_card(latest_task(args))
    request = card["monitor_recovery"]["arguments"]
    assert request == {"action": "recover", "project_root": args["project_root"], "monitor_id": "monitor.recover"}
    directory = control._monitor_directory(request, request["monitor_id"])
    directory.mkdir(parents=True)
    state = {"schema_version": background.MONITOR_SCHEMA, "monitor_id": request["monitor_id"],
             "status": "monitoring", "project_root": args["project_root"],
             "settings": {"job_ids": ["222"], "task_refs": [ref], "submission_followup": True,
                          "target": args["target"], "workdirs": [args["remote_workdir"]],
                          "remote_root": args["remote_root"]}}
    background._atomic_json(directory / "state.json", state)
    monkeypatch.setattr(control, "_worker_is_alive", lambda _: False)
    monkeypatch.setattr(control, "_spawn_worker", lambda _: 4243)
    assert control.background_monitor_control(request)["reason"] == "monitor_task_identity_mismatch"
    state["settings"]["job_ids"] = ["123"]
    background._atomic_json(directory / "state.json", state)
    assert control.background_monitor_control(request)["status"] == "recovered"


def test_repeated_adoption(project):
    _, args, _ = project
    rows = [{"task_id": f"case_{i}", "job_id": str(i + 1),
             "remote_workdir": args["remote_root"] + f"/metal_{i}/01_NO3",
             "input_hashes": {k: "b" * 64 for k in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}}
            for i in range(8)]
    _adopt_twice(args, rows)


def test_adoption_reconciles_prepared_task_with_partial_input_identity(project):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    _, args, _ = project
    hashes = {name: "b" * 64 for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}
    save_task_event(args, action="submit_intent", result={
        "status": "started", "submission_uncertain": True,
        "input_identity": {k: {"sha256": v} for k, v in hashes.items() if k != "POTCAR"},
    })
    _adopt_twice(args, [{"task_id": args["task_id"], "job_id": "123",
                         "remote_workdir": args["remote_workdir"], "input_hashes": hashes}])
    record = latest_task(args)
    assert record["job_ids"] == ["123"] and not record["submission_uncertain"]
    assert record["historical_job"]["owner"] == "fixture"
    assert record["input_identity"]["POTCAR"]["content_redacted"]


@pytest.mark.skipif(not os.getenv("CHEM_JOBSUB_EVENTS"), reason="optional native jobsub receipts")
def test_historical_jobsub_receipts(project):
    _, args, _ = project
    base = Path(os.environ["CHEM_JOBSUB_BENCHMARK"])
    with Path(os.environ["CHEM_JOBSUB_EVENTS"]).open() as stream:
        completed = [row for row in map(json.loads, stream)
                     if row["action"] == "jobsub_submit" and row["event"] == "completed"]
    cases = json.loads((base / "dft_input_selection.json").read_text())["cases"]
    observed = json.loads((base / "progress_readonly_20261208.json").read_text())["rows"]
    jobs = {row["task_path"]: row for row in completed}
    checks = {row["job_id"]: row for row in observed}
    assert len(completed) == len(jobs) == len(checks) == len(cases) == 8
    rows = []
    root = base.parents[1].resolve() / "03_计算"
    for case in cases:
        record = jobs[case["remote_workdir"]]
        observation = checks[record["job_id"]]
        assert record["status"] == "submitted" and observation["workdir"] == record["task_path"]
        assert observation["label"] == case["label"]
        directory = Path(case["local_bundle_dir"])
        hashes = case["input_hashes"]
        for name in ("INCAR", "KPOINTS", "POSCAR", "POTCAR"):
            path = directory / name
            assert path.resolve().is_relative_to(root)
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == hashes[name]
            if name in observation["files"]:
                assert observation["files"][name]["sha256"] == hashes[name]
        rows.append({"task_id": case["task_id"], "target": record["target"], "job_id": record["job_id"],
                     "remote_workdir": record["task_path"], "input_hashes": hashes})
    remote_root = str(PurePosixPath(rows[0]["remote_workdir"]).parents[1])
    _adopt_twice({**args, "remote_root": remote_root}, rows)


@pytest.mark.skipif(not os.getenv("CHEM_RECEIPT_REPLAY"), reason="optional historical receipt files")
def test_historical_receipts(project):
    from chem_compute_ops.project_layout import bind_project_paths

    _, args, _ = project
    base = Path(os.environ["CHEM_RECEIPT_REPLAY"])
    inputs = Path(os.environ["CHEM_RECEIPT_INPUTS"])
    manifest = json.loads((base / "verify.json").read_text())
    with (base / "slurm_check.tsv").open() as stream:
        jobs = {row["job_id"]: row for row in csv.DictReader(stream, delimiter="\t")}
    with (base / "sbatch_receipts.tsv").open() as stream:
        receipts = list(csv.DictReader(stream, delimiter="\t"))
    assert len(receipts) == len(jobs) == 1079
    assert len(manifest) == 1162
    assert {r["workdir"] for r in receipts} == {k for k in manifest if not k.endswith("/00_clean")}
    root = str(PurePosixPath(jobs[receipts[0]["job_id"]]["workdir"]).parents[1])
    rows = []
    for receipt in receipts:
        case, job = receipt["workdir"], receipt["job_id"]
        assert jobs[job]["workdir"] == f"{root}/{case}"
        assert jobs[job]["state"] == "PENDING" and not jobs[job]["dependency"]
        for name in ("INCAR", "KPOINTS", "POSCAR"):
            assert hashlib.sha256((inputs / case / name).read_bytes()).hexdigest() == manifest[case][name]
        row = {"task_id": case.replace("/", "-"), "job_id": job, "remote_workdir": jobs[job]["workdir"],
               "input_hashes": {k: manifest[case][k] for k in ("INCAR", "KPOINTS", "POSCAR", "POTCAR")}}
        bound = bind_project_paths({**row, "project_root": str(inputs.parents[1]), "remote_root": root,
                                    "local_bundle_dir": str(inputs / case)}, action="submit",
                                   persist=False, read_authority=False)
        assert bound["workdir"] == str(inputs / case)
        rows.append(row)
    _adopt_twice({**args, "remote_root": root}, rows)
