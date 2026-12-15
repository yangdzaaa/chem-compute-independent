import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

import pytest
from test_daily_usability import tool
from test_project_task_continuation import seed

pytest_plugins = ["test_daily_project_flow"]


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


def test_submit_receipt_survives_final_database_failure(project, monkeypatch):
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
    assert sample_submit({**args, "execute": True})["next_action"] == "reconcile"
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


def test_repeated_adoption(project):
    _, args, _ = project
    rows = [{"task_id": f"case_{i}", "job_id": str(i + 1),
             "remote_workdir": args["remote_root"] + f"/metal_{i}/01_NO3",
             "input_hashes": {k: "b" * 64 for k in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}}
            for i in range(8)]
    _adopt_twice(args, rows)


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
