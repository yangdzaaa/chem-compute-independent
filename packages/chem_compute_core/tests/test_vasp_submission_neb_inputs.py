from __future__ import annotations

import hashlib
import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mcp_test_helpers import import_vasp_server, write_minimal_vasp_input_set
from chem_compute_vasp.modeling import (
    LocalStructureSnapshot,
    NebInterpolationRequest,
    build_neb_candidate_path,
    interpolate_neb_candidates,
    review_neb_candidate_path,
)


@pytest.fixture
def neb_inputs(tmp_path, monkeypatch, request):
    count = getattr(request, "param", 1)
    import_vasp_server()
    submission_case = importlib.reload(importlib.import_module("servers.vasp_submission"))
    stage = importlib.reload(importlib.import_module("project_vasp"))
    local = tmp_path / "project with spaces" / "inputs"
    write_minimal_vasp_input_set(local)
    coords = tuple((x / 5 + 0.1, y / 5 + 0.1, z / 5 + 0.1)
                   for x in range(5) for y in range(5) for z in range(5))
    coords = coords[:{1: 1, 8: 125, 16: 72, 32: 40, 33: 1}[count]]
    initial = LocalStructureSnapshot.from_payload(
        structure_id="neb.initial",
        species=("Si",) * len(coords),
        lattice_angstrom=((10, 0, 0), (0, 10, 0), (0, 0, 10)),
        fractional_coordinates=coords,
    )
    final = initial.model_copy(
        update={"structure_id": "neb.final", "fractional_coordinates": tuple((x + 0.05, y, z) for x, y, z in coords)}
    )
    request = NebInterpolationRequest(
        request_id="submission_case-neb",
        initial_structure=initial,
        final_structure=final,
        intermediate_image_count=count,
    )
    path = build_neb_candidate_path(request, interpolate_neb_candidates(request))
    review = review_neb_candidate_path(path)
    assert review["status"] == "ok"
    for image in review["images"]:
        directory = local / image["image_id"]
        directory.mkdir()
        (directory / "POSCAR").write_text(image["poscar_content"])
    (local / "POSCAR").write_text(review["images"][0]["poscar_content"])
    (local / "neb-path.json").write_text(
        json.dumps(path.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    )
    (local / "INCAR").write_text(f"ENCUT=400\nIMAGES={count}\nIBRION=2\nNSW=2\nISIF=2\nLCLIMB=.FALSE.\n")
    names = (
        "INCAR",
        "POSCAR",
        "KPOINTS",
        "POTCAR",
        "neb-path.json",
        "00/POSCAR",
        "01/POSCAR",
        "02/POSCAR",
        *(f"{i:02d}/POSCAR" for i in range(3, count + 2)),
    )
    metadata = {
        "status": "ok",
        "snapshot_workdir": str(local),
        "remote": {
            "status": "ok",
            "files": [
                {
                    "name": name,
                    "sha256": hashlib.sha256((local / name).read_bytes()).hexdigest(),
                    "size": (local / name).stat().st_size,
                }
                for name in names
            ],
        },
    }
    monkeypatch.setattr(submission_case.vasp, "vasp_validate_input_set", lambda _: metadata)
    monkeypatch.setattr(
        submission_case.vasp, "validate_vasp_mutation_authorization", lambda *a, **k: {"status": "authorized"}
    )
    monkeypatch.setattr(
        submission_case.vasp, "build_vasp_submit_structure_preflight_gate", lambda *a, **k: {"status": "PASS"}
    )
    observation = {"node_status": {"status": "completed"}, "queue": {"status": "completed"}}
    monkeypatch.setattr(
        submission_case.vasp,
        "vasp_active_submit_conflict",
        lambda *a, **k: {"status": "PASS", "execution": observation},
    )
    monkeypatch.setattr(
        submission_case.vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a, **k: (
            [{"node": "test-node", "cpus": 8, "state": "idle", "eligible_partitions": ["test"]}],
            [],
            observation,
        ),
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text("#!/bin/sh\ntest -d .chem-compute-daily-submit.lock\nexit 0\n")
    (bin_dir / "squeue").chmod(0o755)
    (bin_dir / "sbatch").write_text("#!/bin/sh\ncat > received-script\nprintf '1234\\n'\n")
    (bin_dir / "sbatch").chmod(0o755)
    # macOS readlink lacks GNU -m; preserve the production command and provide
    # its canonical-path operation in the local transport sandbox.
    (bin_dir / "readlink").write_text(
        f"#!{sys.executable}\nimport os,sys\nprint(os.path.realpath(sys.argv[-1]))\n"
    )
    (bin_dir / "readlink").chmod(0o755)
    calls = []

    def execute(**kwargs):
        calls.append(kwargs)
        script = shlex.split(kwargs["remote_command"])[2]
        completed = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": str(bin_dir) + ":" + os.environ["PATH"]},
        )
        return {
            "status": "completed" if completed.returncode == 0 else "failed",
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    monkeypatch.setattr(submission_case, "run_remote_process", execute)
    monkeypatch.setattr(submission_case, "run_remote_snapshot_process", execute)
    monkeypatch.setattr(
        stage, "configured_authorization_context", lambda _: {"project_root": str(local.parent)}
    )
    monkeypatch.setattr(
        stage,
        "mutation",
        lambda a, e, command, **k: e(remote_command="bash -lc " + shlex.quote(command)),
    )
    arguments = {
        "target": "test-cluster",
        "remote_root": str(local.parent),
        "workdir": str(local),
        "task_family": "neb",
        "logical_task_id": "test-neb",
        "resources": {"nodes": 1, "ntasks": 2, "walltime": "00:02:00", "partition": "test"},
        "expected_input_identity": {
            row["name"]: {"sha256": row["sha256"], "bytes": row["size"]}
            for row in metadata["remote"]["files"]
        },
    }
    return submission_case, stage, arguments, local, metadata, execute, calls


@pytest.fixture
def recorded_band(neb_inputs, monkeypatch, tmp_path):
    from chem_compute_ops.project_task_store import save_task_event

    _, _, args, folder, *_ = neb_inputs
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    remote = tmp_path / "remote"
    remote.mkdir()
    job = remote / "calculations" / "band_01"
    job.mkdir(parents=True)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(folder.parent), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
           "CHEM_REMOTE_PROJECT_ROOT": str(remote), "CHEM_COMPUTE_EXECUTION_MODE": "assist"}
    for k, value in env.items():
        monkeypatch.setenv(k, value)
    target = dict(project_root=str(folder.parent), task_id="neb-parent")
    (folder.parent / "03_计算").mkdir()
    folder = folder.rename(folder.parent / "03_计算" / "band_01")
    ctx = dict(engine="vasp", backend="remote", workdir=str(folder), local_bundle_dir=str(folder),
               resources=args["resources"], task_family="neb", target="test-cluster",
               remote_root=str(remote), remote_workdir=str(job),
               neb_path=json.loads((folder / "neb-path.json").read_text()))
    identity = dict(args["expected_input_identity"])
    identity.pop("neb-path.json")
    potential = b"TITEL = PAW_PBE Si 01Jan2000\nVRHFIN =Si: s2p2\nEnd of Dataset\n"
    (folder / "POTCAR").write_bytes(potential)
    identity["POTCAR"] = {"bytes": len(potential), "sha256": hashlib.sha256(potential).hexdigest()}
    save_task_event({**target, **ctx}, action="prepare", result={"status": "planned", "input_identity": identity})
    save_task_event({**target, **ctx}, action="submit", result={"status": "submitted", "job_id": "123"})
    return target, ctx, env, identity, folder, job


def test_retry_protocol(recorded_band, tmp_path):
    from _mcp_router_helpers import router_monitor_frame as frame
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    target, ctx, env, _, folder, job = recorded_band
    (job / "POTCAR").write_bytes((folder / "POTCAR").read_bytes())
    commands = tmp_path / "bin"
    for name, text in {
        "sinfo": "echo 'test-node|idle|8|0/8/0/8|test|none'",
        "flock": "exit 0",  # Single isolated scheduler double on macOS.
        "base64": 'if test "$1" = --; then exec /usr/bin/base64 < "$2"; else exec /usr/bin/base64 "$@"; fi',
        "wc": 'exec /usr/bin/wc "$@" | sed "s/^ *//"',
        "scontrol": "echo 'PartitionName=test MaxTime=01:00:00'",
        "sbatch": "cat > retry-script; exit 1",
        "cp": 'test "$1" = --no-clobber || exit 1; shift; exec /bin/cp -n "$@"',
    }.items():
        (commands / name).write_text("#!/bin/sh\n" + text + "\n")
        (commands / name).chmod(0o700)
    (job / "slurm-123.out").write_text("CHEM_FP cpu=Test\nvasp.6.2.1\nDAV: 1 -10\nKILLED BY SIGNAL: 11\n")
    frames = (
        frame(source="queue")
        + frame(source="scontrol", key="123", payload=f"JobId=123 JobState=FAILED ExitCode=127:0 WorkDir={job}")
        + frame(source="sacct", key="123", payload=f"JobID|State|ExitCode|WorkDir\n123|FAILED|127:0|{job}")
        + frame(source="progress", key=str(job), payload=f"__CHEM_TASK__|{job}")
        + frame(source="images", key=str(job), payload="IMAGES=1\n00\n01\n02\n")
    )
    from test_project_mcp_vasp_family import vasp_parser_file_frame as router_monitor_file_frame

    frames += router_monitor_file_frame(source="image_file", requested_path=str(job / "01/OSZICAR"),
                                        payload="DAV: 1 -10\n")
    ssh = tmp_path / "transport"
    ssh.write_text(
        f"#!{sys.executable}\nimport os,sys,shlex\ncommand=shlex.split(sys.argv[-1])\n"
        "if command[:2]==['python3','-c'] and command[-1] in ('signals','launch'):\n"
        f"    assert command[3]=={str(job)!r}\n"
        "    os.execv(sys.executable,[sys.executable,*command[1:]])\n"
        "if '__CHEM_MONITOR_FRAME__' not in sys.argv[-1]:\n"
        f"    os.environ['PATH']={str(commands)!r}+':'+os.environ['PATH']\n"
        "    args = command[2:] if command[:2] in (['bash','-lc'],['/bin/bash','-lc']) else [sys.argv[-1]]\n"
        "    os.execv('/bin/bash',['bash','-c',*args])\n"
        f"sys.stdout.write({frames!r})\n"
    )
    ssh.chmod(0o700)
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_neb_runtime_recovery", case="inspect_retry")
    request["arguments"].update(target)
    with start_mcp_server("compute", env_overrides={**env, "CHEM_COMPUTE_COMMAND_SSH": str(ssh)}) as process:
        initialize_mcp(process)
        status = skill_example("chem-vasp-real-compute-runbook", "chem_compute_project_status", case="neb_optimizer")
        check = call_mcp_tool(process, "chem_compute_project_status", {**status, **target}, 9)
        assert check.get("job_summary", {}).get("identity") == "matched", json.dumps(check)[:1000]
        result = call_mcp_tool(process, "chem_compute_call_tool", request, 1)["result"]
        assert result["status"] == "planned", result
        assert result["changes"] == {"LSCALAPACK": ".FALSE.", "stack_limit": "unlimited"}
        assert result["submission_performed"] is False
        request["arguments"].update(execute=True, expected_job_id="124")
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 2)["result"]["status"] == "blocked"
        request["arguments"].update(expected_job_id="123", project_lease_path=str(tmp_path / "absent"))
        denied = call_mcp_tool(process, "chem_compute_call_tool", request, 3)["result"]
        assert denied["status"] == "blocked" and not denied.get("submission_performed")
        assert not list(job.parent.glob("*retry*"))
        lease = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "authorization", "tool": "authorization_create_project_lease",
            "arguments": dict(project_root=target["project_root"], target=ctx["target"], lease_id="isolated-band",
                              remote_root=ctx["remote_root"], engines=["vasp"], resource_budget="nodes<=1; ntasks<=2",
                              walltime_budget="00:03:00", max_concurrent_nodes=1, ttl_seconds=3600,
                              allowed_operations=["prepare", "submit", "status"], expected_artifacts=["OUTCAR"],
                              purpose="Exercise one isolated retry", stop_condition="No further scheduler attempts"),
        }, 4)["result"]
        request["arguments"]["project_lease_path"] = lease["lease_path"]
        attempted = call_mcp_tool(process, "chem_compute_call_tool", request, 5)["result"]
        assert attempted.get("status") == "uncertain", attempted.get("blockers")
        log = Path(lease["lease_path"]).with_name("isolated-band.project-execution.jsonl")
        events = [row for line in log.read_text().splitlines()
                  if (row := json.loads(line))["operation"] == "submit"]
        assert [row["status"] for row in events] == ["started", "uncertain"]
        assert events[0]["run_id"] == events[1]["run_id"]
        submitted, = job.parent.glob("*/retry-script")
        assert "ulimit -S -s unlimited" in submitted.read_text()
        assert "LSCALAPACK = .FALSE." in (submitted.parent / "INCAR").read_text()
        for name in ("POTCAR", "KPOINTS", "POSCAR", "00/POSCAR", "01/POSCAR", "02/POSCAR"):
            assert (submitted.parent / name).read_bytes() == (folder / name).read_bytes()
        again = call_mcp_tool(process, "chem_compute_call_tool", request, 6)["result"]
        assert "existing_retry_reconcile_first" in again["blockers"]


@pytest.mark.parametrize("outcome", ["lost", "submitted", "changed"])
def test_guarded_retry(recorded_band, monkeypatch, outcome):
    from pathlib import Path

    from chem_compute_ops.project_task_store import latest_task, save_task_event
    from servers import vasp_neb_retry as retry

    target, ctx, _, identity, folder, _ = recorded_band
    observation = dict(job_id="123", scheduler_terminal_confirmed=True, status="failed",
                       job_summary=dict(job_id="123", identity="matched", workdir=ctx["remote_workdir"],
                                        status="failed", scheduler_state="FAILED", neb_progress={
                                            "image_sequence_verified": True, "images": [{"completed_ionic_steps": 0}]}),
                       failure_diagnosis=dict(job_id="123", phase="electronic", first_observed_signal=11,
                                              signal_scan_complete=True))
    save_task_event({**target, **ctx}, action="status", result=observation)
    calls = []

    def prepare(args):
        from mcp_vasp_input_intent import _read_preparation_intent

        root = Path(args["workdir"])
        intent, failure = _read_preparation_intent(args, project_root=Path(target["project_root"]),
                                                   workdir=root, backend="remote")
        assert not failure and not intent.input_bundle_arguments
        assert intent.arguments["neb_image_count"] == 1
        assert args["expected_remote_hashes"]["POTCAR"] == identity["POTCAR"]["sha256"]
        assert (root / "INCAR").read_text() == (folder / "INCAR").read_text() + "\nLSCALAPACK = .FALSE.\n"
        verified = {name: {"sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
                    for name in identity if name != "POTCAR"}
        verified["POTCAR"] = identity["POTCAR"]
        if outcome == "changed":
            verified.pop("01/POSCAR")
        save_task_event(args, action="prepare", result={"status": "planned", "input_identity": verified,
                                                        "preparation_plan": {"lease_id": "test"}})
        return {"status": "planned"}

    def submit(args):
        calls.append(args)
        if outcome == "lost":
            raise TimeoutError()
        return {"status": "submitted", "job_id": "124"}

    monkeypatch.setattr(retry, "_launch", lambda r: {})
    monkeypatch.setattr("mcp_project_observation.chem_compute_project_status", lambda a: observation)
    monkeypatch.setattr("mcp_project_context._project_facade_remote_lease_block", lambda *a, **k: None)
    monkeypatch.setattr("mcp_project_preparation.chem_compute_project_prepare", prepare)
    monkeypatch.setattr("mcp_project_submission.chem_compute_project_submit", submit)
    args = dict(target, strategy="combined", execute=True, expected_job_id="123", project_lease_path="/fixture")
    first = retry.vasp_neb_runtime_recovery(args)
    assert first["status"] == {"lost": "uncertain", "changed": "blocked", "submitted": "submitted"}[outcome], first
    assert "existing_retry_reconcile_first" in retry.vasp_neb_runtime_recovery(args)["blockers"]
    assert len(calls) == int(outcome != "changed")
    if calls:
        assert calls[0]["stack_limit"] == "unlimited" and calls[0]["background_monitor"]
        assert latest_task(target)["job_ids"] == ["123"]
    (folder / "01/POSCAR").write_text("drifted")
    assert retry.vasp_neb_runtime_recovery(args)["status"] == "blocked"


def test_monitor_binds_image_advances_to_the_parent_snapshot():
    import_vasp_server()
    from project_monitor_events import _progress_events

    def observation(seconds, step, directory="/run/band", target="cluster-a"):
        images = [dict(image_id="01", started=True, completed_ionic_steps=0, electronic_step=step)]
        band = dict(image_sequence_verified=True, intermediate_count=1, images=images)
        point = dict(job_id="15", allocation_epoch="first", scheduler_state="RUNNING",
                     checkpoint_mtime_epoch_seconds=None, electronic_step=None, workdir=directory,
                     neb_progress=band)
        return dict(scientific_progress=[point], target=target, observed_at=f"2025-01-01T00:00:{seconds:02d}Z")

    def compare(old, new):
        events = []
        _progress_events({"last_summary": old}, {}, new, lambda *args: events.append(args[0]))
        return events

    first = observation(5, 2)
    assert compare(first, observation(6, 3)) == ["neb_images_advanced"]
    assert not compare(first, observation(6, 3, directory="/other/band"))
    assert not compare(first, observation(6, 3, target="cluster-b"))
    assert not compare(first, observation(4, 3))
    assert not compare(first, observation(5, 3))
    wrong, later = observation(5, 2), observation(6, 3)
    for item in (wrong, later):
        item["scientific_progress"][0]["neb_progress"]["job_id"] = "16"
    assert not compare(wrong, later)
    quiet = observation(6, 2, directory="/other/band")
    quiet["scientific_progress"][0]["neb_progress"]["output_activity"] = {"quiet_images": ["01"]}
    assert not compare(first, quiet)


def test_advancement_and_history_layout():
    from chem_compute_vasp.neb_progress import advancement
    from chem_compute_vasp.neb_runtime import measured_layout
    from project_monitor_events import _progress_events, _progress_marker

    def sample(*steps):
        return dict(image_sequence_verified=True, output_activity={"quiet_images": ["02"]},
                    images=[dict(image_id=f"{i:02d}", completed_ionic_steps=0, electronic_step=n)
                            for i, n in enumerate(steps, 1)])

    assert advancement(sample(1, 1), sample(2, 2))["all_advanced"]
    partial = advancement(sample(1, 1), sample(2, 1))
    assert not partial["all_advanced"] and partial["quiet_without_progress"] == ["02"]
    history = [dict(ntasks=n, seconds_per_ionic_step=s, same_inputs=n != 16)
               for n, s in ((16, 2), (24, 5), (32, 4), (64, 3), (96, 1))]
    assert measured_layout(history, 8, 32)["ranks_per_image"] == 4
    events = []
    job = dict(job_id="15", scheduler_state="RUNNING", allocation_epoch="first",
               checkpoint_mtime_epoch_seconds=None, electronic_step=None)
    previous = {"scientific_progress": [{**job, "neb_progress": sample(1, 1)}]}
    for epoch, band in (("first", sample(2, 2)), ("first", sample(2, 1)), ("second", sample(3, 3))):
        current = {"scientific_progress": [{**job, "allocation_epoch": epoch, "neb_progress": band}]}
        _progress_events({"last_summary": previous}, {}, current, lambda *args: events.append(args[0]))
    assert events == ["neb_images_advanced", "neb_stall_suspected"]
    observation = {"neb_progress": sample(1, 1)}
    baseline = _progress_marker(observation)
    observation["neb_progress"]["images"][0]["age_seconds"] = 1700
    assert _progress_marker(observation) == baseline




def test_new_project_inputs_stay_private_on_group_writable_host(neb_inputs):
    _, stage, arguments, local, _, execute, _ = neb_inputs
    root = local.parent / "new-project"
    remote = root / "calculations" / "neb_private_01"
    original = local.parent.stat().st_mode

    def group_writable_host(**kwargs):
        script = shlex.split(kwargs["remote_command"])[2]
        return execute(remote_command="bash -lc " + shlex.quote("umask 002\n" + script))

    values = {
        **arguments, "project_root": str(local.parent), "local_bundle_dir": str(local),
        "remote_root": str(root), "remote_workdir": str(remote), "neb_image_count": 1,
        "execute": True,
    }
    result = stage.stage_remote_inputs(values, group_writable_host)
    assert result["readback_verified"], result["execution"].get("stderr")
    for item in (root, *root.rglob("*")):
        assert item.stat().st_mode & 0o077 == 0, item
    assert local.parent.stat().st_mode == original
    root.chmod(0o750)
    assert stage.stage_remote_inputs(values, group_writable_host)["reused_existing_inputs"]
    assert root.stat().st_mode & 0o777 == 0o750


@pytest.mark.parametrize("fault", ["wrong_bytes", "oversized", "bad_reuse", "hash", "size", "reuse"])
def test_conflicting_stage_readback_never_verifies(neb_inputs, fault):
    _, stage, arguments, local, _, execute, _ = neb_inputs

    def inconsistent(**kwargs):
        result = execute(**kwargs)
        assert result["status"] == "completed"
        if fault in ("wrong_bytes", "oversized"):
            size = "999" if fault == "wrong_bytes" else "9" * 5000
            result["stdout"] = result["stdout"].replace(
                f"__CHEM_INPUT_SIZE__ {(local / 'POSCAR').stat().st_size} POSCAR\n",
                f"__CHEM_INPUT_SIZE__ {size} POSCAR\n",
            )
        else:
            result["stdout"] = {
                "bad_reuse": "__CHEM_INPUT_REUSED__ true\n",
                "hash": "0" * 64 + "  POSCAR\n",
                "size": "__CHEM_INPUT_SIZE__ 999 POSCAR\n",
                "reuse": "__CHEM_INPUT_REUSED__ 1\n",
            }[fault] + result["stdout"]
        return result

    result = stage.stage_remote_inputs({
        **arguments, "project_root": str(local.parent), "local_bundle_dir": str(local),
        "remote_workdir": str(local.parent / "calculations" / "candidate_01"),
        "neb_image_count": 1, "execute": True,
    }, inconsistent)
    assert result["status"] == "blocked"
    assert result["readback_verified"] is False


@pytest.mark.parametrize("relative", ["calculations/new_remote_task_01", "calculations/candidate_01"])
def test_neb_staging_materializes_and_reads_back_all_candidate_bound_images(neb_inputs, relative):
    _, stage, arguments, local, _, execute, _ = neb_inputs
    remote = local.parent / relative
    result = stage.stage_remote_inputs(
        {
            **arguments,
            "project_root": str(local.parent),
            "local_bundle_dir": str(local),
            "remote_workdir": str(remote),
            "neb_image_count": 1,
            "execute": True,
        },
        execute,
    )
    assert result["status"] == "prepared", result
    assert set(result["input_identity"]) == {
        "INCAR",
        "POSCAR",
        "KPOINTS",
        "POTCAR",
        "00/POSCAR",
        "01/POSCAR",
        "02/POSCAR",
    }
    assert (remote / "01/POSCAR").read_bytes() == (local / "01/POSCAR").read_bytes()
    assert not (remote / "neb-path.json").exists()
    again = stage.stage_remote_inputs(
        {
            **arguments,
            "project_root": str(local.parent),
            "local_bundle_dir": str(local),
            "remote_workdir": str(remote),
            "neb_image_count": 1,
            "execute": True,
        },
        execute,
    )
    assert again["status"] == "prepared", again
    assert again["input_identity"] == result["input_identity"]
    assert again["reused_existing_inputs"] is True


@pytest.mark.parametrize("damage", ["hash", "extra_file", "extra_dir", "file_symlink", "image_symlink", "path_symlink"])
def test_staging_retry_preserves_existing_tree_on_conflict(neb_inputs, damage):
    _, stage, arguments, local, _, execute, _ = neb_inputs
    remote = local.parent / "calculations" / "retry_conflict_01"
    request = {
        **arguments, "project_root": str(local.parent), "local_bundle_dir": str(local),
        "remote_workdir": str(remote), "neb_image_count": 1, "execute": True,
    }
    assert stage.stage_remote_inputs(request, execute)["status"] == "prepared"
    if damage == "hash":
        (remote / "INCAR").write_text("user changes\n")
    elif damage == "extra_file":
        (remote / "OUTCAR").write_text("user output\n")
    elif damage == "extra_dir":
        (remote / "other").mkdir()
    elif damage == "file_symlink":
        (remote / "INCAR").unlink()
        (remote / "INCAR").symlink_to(local / "INCAR")
    elif damage == "image_symlink":
        (remote / "01/POSCAR").unlink()
        (remote / "01").rmdir()
        (remote / "01").symlink_to(local / "01", target_is_directory=True)
    else:
        real = remote.with_name("real-existing-tree")
        remote.rename(real)
        remote.symlink_to(real, target_is_directory=True)
    before = {str(p.relative_to(remote)): p.read_bytes() for p in remote.rglob("*") if p.is_file()}
    result = stage.stage_remote_inputs(request, execute)
    assert result["status"] == "blocked", result
    assert not result["readback_verified"]
    assert before == {str(p.relative_to(remote)): p.read_bytes() for p in remote.rglob("*") if p.is_file()}
    if damage.endswith("symlink"):
        assert (remote if damage == "path_symlink" else remote / ("01" if damage == "image_symlink" else "INCAR")).is_symlink()


@pytest.mark.parametrize("neb_inputs", [1, 33], indirect=True)
def test_submission_band_bound_applies_before_write_and_probe(neb_inputs):
    import project_neb

    module, stage, args, local, _, execute, calls = neb_inputs
    path = json.loads((local / "neb-path.json").read_text())
    count = path["request"]["intermediate_image_count"]
    candidate = {**args, "neb_path": path}
    if count == 1:
        (_, _, bundle, _) = project_neb.neb_candidate_inputs(
            candidate, {"incar_overrides": {"images": "1"}}, project_root=local.parent, directory=local,
        )
        assert bundle["incar_overrides"] == {"IMAGES": 1}
        (local / "INCAR").write_text("IMAGES = 2; images=1 ! duplicate\nISIF=2\n")
    with pytest.raises(ValueError, match="neb_images_invalid"):
        project_neb.neb_candidate_inputs(
            candidate, {"incar_overrides": {"IMAGES": count, " images ": count}} if count == 1 else {},
            project_root=local.parent, directory=local,
        )
    remote = local.parent / "calculations" / "candidate_01"
    with pytest.raises(ValueError, match="neb_image_count_invalid"):
        stage.stage_remote_inputs({
            **args, "project_root": str(local.parent), "local_bundle_dir": str(local),
            "remote_workdir": str(remote), "neb_image_count": count, "execute": True,
        }, execute)
    assert not remote.exists()
    assert module.inspect_neb_input_tree(args, local)["blockers"] == ["neb_image_count_invalid"]
    assert not calls


@pytest.mark.parametrize("setting", ["IMAGES=2", "! IMAGES=1"])
def test_neb_stage_checks_the_incar_bytes_being_sent(neb_inputs, setting):
    _, stage, args, local, _, execute, calls = neb_inputs
    (local / "INCAR").write_text(setting + "\n")
    with pytest.raises(ValueError, match="neb_images_incar_mismatch"):
        stage.stage_remote_inputs({
            **args, "project_root": str(local.parent), "local_bundle_dir": str(local),
            "remote_workdir": str(local.parent / "calculations" / "candidate_01"),
            "neb_image_count": 1, "execute": True,
        }, execute)
    assert not calls


def test_neb_overrides_cannot_bypass_bound_images(neb_inputs):
    import project_neb

    _, stage, args, local, _, execute, calls = neb_inputs
    path = json.loads((local / "neb-path.json").read_text())
    for value, code in [(None, "neb_images_invalid"), (False, "neb_images_invalid"),
                        (2, "neb_images_incar_mismatch")]:
        with pytest.raises(ValueError, match=code):
            project_neb.neb_candidate_inputs(
                {**args, "neb_path": path}, {"incar_overrides": {" IMAGES ": value}},
                project_root=local.parent, directory=local,
            )
    with pytest.raises(ValueError, match="neb_candidate_input_source_conflict"):
        stage.stage_remote_inputs({
            **args, "project_root": str(local.parent), "local_bundle_dir": str(local),
            "remote_workdir": str(local.parent / "calculations" / "candidate_01"),
            "remote_input_sources": {"INCAR": str(local / "INCAR")}, "neb_image_count": 1,
            "execute": True,
        }, execute)
    assert not calls


@pytest.mark.parametrize("broken", ["{", "{}", "null"])
def test_invalid_local_neb_path_never_falls_back_to_remote(neb_inputs, broken):
    module, _, args, local, _, _, calls = neb_inputs
    (local / "neb-path.json").write_text(broken)
    result = module.inspect_neb_input_tree({**args, "local_bundle_dir": str(local)}, local)
    assert result["blockers"] == ["neb_candidate_invalid"]
    assert not calls


@pytest.mark.parametrize("fault", [
    {"exit_code": 7}, {"exit_code": None}, {"timed_out": True}, {"stderr_truncated": True}, None,
])
def test_neb_complete_tree_cannot_mask_failed_transport(neb_inputs, fault, monkeypatch):
    module, _, args, local, _, execute, _ = neb_inputs
    monkeypatch.setattr(module, "run_remote_snapshot_process",
                        lambda **kw: None if fault is None else {**execute(**kw), **fault})
    result = module.inspect_neb_input_tree(args, local)
    assert result["blockers"] == ["neb_input_tree_read_failed"]
    assert not result["input_identity"]


@pytest.mark.parametrize("damage", [None, "remote_image", "potcar", "local_image", "manifest", "extra_directory"])
def test_replan_neb_rechecks_the_frozen_band_without_replacing_remote_potcar(neb_inputs, damage):
    from mcp_vasp_prepare import _reuse_prepared_inputs
    from project_neb import neb_candidate_inputs, write_neb_candidate_inputs

    module, _, args, remote, metadata, _, calls = neb_inputs
    local = remote.parent / "deferred"
    local.mkdir()
    for name in ("INCAR", "KPOINTS", "POSCAR"):
        (local / name).write_bytes((remote / name).read_bytes())
    path = json.loads((remote / "neb-path.json").read_text())
    args.update(neb_path=path, local_bundle_dir=str(local), dry_run=True)
    args["expected_input_identity"].pop("neb-path.json")
    _, _, bundle, contents = neb_candidate_inputs(
        args, {"defer_potcar": True}, project_root=local.parent, directory=local,
    )
    write_neb_candidate_inputs(local, contents)
    (remote / "neb-path.json").unlink()
    first = module.submit_vasp_job(args)
    assert first["can_submit"], first["blockers"]
    previous = {key: first.get(key) for key in (
        "input_sha256", "target", "workdir", "authorized_nodes", "lease_scope_sha256",
        "script_sha256", "resource_plan_sha256",
    )}
    previous.update(
        local_bundle_dir=str(local), remote_potential_selection={},
        local_hashes={name: first["input_identity"][name]["sha256"]
                      for name in ("INCAR", "KPOINTS", "POSCAR", "POTCAR")},
    )
    args.pop("expected_input_identity")
    args["resources"] = {**args["resources"], "ntasks": 4}
    resource = module.submit_vasp_job(args, plan_only=True)
    assert resource["resource_plan_sha256"] != previous["resource_plan_sha256"]
    intent = SimpleNamespace(
        arguments=args, remote_input_sources={}, nested_preflight={}, input_bundle_arguments=bundle,
        execute=True, remote_workdir=str(remote), remote_project_execution=True,
        previous_plan=previous, local_bundle_path=local, neb_contents=contents,
    )
    calls.clear()
    assert _reuse_prepared_inputs(intent, resource) is None
    if damage == "remote_image":
        (remote / "01/POSCAR").write_text("changed")
    elif damage == "potcar":
        next(row for row in metadata["remote"]["files"] if row["name"] == "POTCAR")["sha256"] = "e" * 64
    elif damage == "extra_directory":
        (remote / "03").mkdir()
    elif damage in {"local_image", "manifest"}:
        (local / ("01/POSCAR" if damage == "local_image" else "neb-path.json")).write_text("changed")
    answer = _reuse_prepared_inputs(intent, resource, recompiled=True)
    if damage in {"local_image", "manifest"}:
        assert answer is None and not calls
        return
    assert answer is not None
    checked, stages, error = answer
    assert error is None and not checked["submission_attempted"]
    assert stages["readback_verified"] is (damage is None)
    assert stages["remote_staging"]["reused_existing_inputs"] is (damage is None)
    assert not stages["remote_staging"]["files_written"] and not (local / "POTCAR").exists()
    assert all(call["tool_id"] == "vasp_neb_input_identity" for call in calls)
    if not damage:
        assert len(calls) == 1 and checked["input_sha256"] == previous["input_sha256"]
        assert checked["script_sha256"] == resource["script_sha256"]
        assert "01/POSCAR" in checked["input_identity"]
    else:
        assert checked["blockers"] and not checked["can_submit"]


@pytest.mark.parametrize("neb_inputs", [8, 16, 32], indirect=True)
def test_large_band(neb_inputs, monkeypatch):
    module, _, args, local, _, execute, _ = neb_inputs
    args["local_bundle_dir"] = str(local)
    assert sum(p.stat().st_size for p in local.glob("*/POSCAR")) > 50000
    monkeypatch.setattr(module, "run_remote_process", lambda **kw: {
        **(result := execute(**kw)), "stdout": result["stdout"][-20000:]
    })
    result = module.inspect_neb_input_tree(args, local)
    assert result["status"] == "ok", result
    assert len(result["input_identity"]) == len(list(local.glob("*/POSCAR")))
    monkeypatch.setattr(module, "run_remote_snapshot_process", lambda **kw: {
        "status": "BLOCK", "stdout_truncated": True
    })
    assert module.inspect_neb_input_tree(args, local)["blockers"] == ["neb_input_tree_truncated"]


def test_neb_input_tree_distinguishes_endpoint_access_size_and_transport(neb_inputs, monkeypatch):
    module, _, args, local, _, execute, _ = neb_inputs
    args["local_bundle_dir"] = str(local)
    endpoint = local / "02" / "POSCAR"
    endpoint.unlink()
    missing = module.inspect_neb_input_tree(args, local)
    assert missing["blockers"] == ["neb_input_missing_or_inaccessible:02/POSCAR"]
    assert not missing["input_identity"]

    with endpoint.open("wb") as stream:
        stream.truncate(8_000_001)
    oversized = module.inspect_neb_input_tree(args, local)
    assert oversized["blockers"] == ["neb_input_file_too_large:02/POSCAR"]
    assert oversized["file_limit"] == {"name": "02/POSCAR", "bytes": 8_000_001, "limit_bytes": 8_000_000}
    assert not oversized["input_identity"]

    # A failed transport must not be interpreted as a verified file issue.
    monkeypatch.setattr(module, "run_remote_snapshot_process", lambda **kw: {**execute(**kw), "exit_code": 7})
    failed = module.inspect_neb_input_tree(args, local)
    assert failed["blockers"] == ["neb_input_tree_read_failed"]
    assert "file_limit" not in failed and not failed["input_identity"]


def test_neb_prepare_inspection_uses_existing_shared_remote_transport(neb_inputs, monkeypatch):
    submission_case, _, arguments, local, _, _, calls = neb_inputs
    import chem_mcp_shared

    # Keep the real shared SSH adapter and replace only the process boundary.
    # A permissive **kwargs remote mock hid the incompatible expected_outputs
    # argument during prepare's dry-run submission preflight.
    popen = subprocess.Popen

    def process(command, **kwargs):
        assert command[:4] == [
            chem_mcp_shared.local_command_path("ssh"), "-x", "-T", arguments["target"]
        ]
        calls.append({"remote_command": command[-1]})
        return popen(["bash", "-c", shlex.split(command[-1])[2]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", process)
    monkeypatch.setattr(submission_case, "run_remote_snapshot_process", chem_mcp_shared.run_remote_snapshot_process)
    result = submission_case.inspect_neb_input_tree(arguments, local)
    assert result["status"] == "ok", result
    assert not result["blockers"]
    assert "01/POSCAR" in result["input_identity"]
    assert len(calls) == 1
    assert "sbatch" not in calls[0]["remote_command"]


@pytest.mark.parametrize(
    "damage", ["image_hash", "image_count", "endpoint_order", "path_hash", "incar_count"]
)
def test_neb_submit_rechecks_actual_candidate_tree_before_scheduler(
    neb_inputs, monkeypatch, damage
):
    submission_case, _, arguments, local, _, _, calls = neb_inputs
    if damage == "image_hash":
        (local / "01/POSCAR").write_text((local / "01/POSCAR").read_text() + "drift\n")
    elif damage == "image_count":
        (local / "03").mkdir()
    elif damage == "endpoint_order":
        (local / "02/POSCAR").write_bytes((local / "00/POSCAR").read_bytes())
    elif damage == "path_hash":
        path = json.loads((local / "neb-path.json").read_text())
        path["content_sha256"] = "0" * 64
        (local / "neb-path.json").write_text(json.dumps(path))
    else:
        (local / "INCAR").write_text((local / "INCAR").read_text().replace("IMAGES=1", "IMAGES=2"))
    monkeypatch.setattr(
        submission_case.vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a, **k: pytest.fail("damaged input must block before scheduler"),
    )
    result = submission_case.submit_vasp_job({**arguments, "dry_run": False})
    assert result["submission_performed"] is False
    assert result["blockers"]
    assert all(call.get("tool_id") != "sbatch" for call in calls)


def test_neb_submit_and_startup_guard_bind_image_hashes_and_preserve_outputs(neb_inputs):
    submission_case, _, arguments, local, _, execute, calls = neb_inputs
    result = submission_case.submit_vasp_job({**arguments, "dry_run": False})
    assert result["submission_performed"] is True, result
    script = (local / "received-script").read_text()
    assert "01/POSCAR" in script
    assert "neb-path.json" in script
    assert "01/OUTCAR" in script
    # Queue-time mutation must stop the generated startup script before VASP.
    (local / "01/POSCAR").write_text((local / "01/POSCAR").read_text() + "drift\n")
    completed = execute(remote_command="bash -lc " + shlex.quote(script))
    assert completed["status"] == "failed"
    assert calls[-1].get("tool_id") is None


def test_neb_existing_image_output_blocks_atomic_submit_and_preserves_bytes(neb_inputs):
    submission_case, _, arguments, local, _, _, _ = neb_inputs
    output = local / "01/OUTCAR"
    output.write_text("keep existing image result\n")
    result = submission_case.submit_vasp_job({**arguments, "dry_run": False})
    assert result["submission_performed"] is False
    assert output.read_text() == "keep existing image result\n"
