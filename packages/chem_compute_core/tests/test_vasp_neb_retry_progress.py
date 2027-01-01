"""A startup repair must never discard an advancing NEB calculation."""

import hashlib
import sys

import pytest
from _mcp_router_helpers import router_monitor_frame
from _mcp_test_helpers import (
    call_mcp_tool,
    import_vasp_server,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from test_project_mcp_vasp_family import vasp_parser_file_frame
from test_vasp_submission_neb_inputs import neb_inputs as neb_inputs
from test_vasp_submission_neb_inputs import recorded_band as recorded_band


@pytest.mark.parametrize("neb_inputs", [1, 8], indirect=True)
def test_retry_skill_blocks_after_partial_scf_progress(recorded_band, tmp_path):
    target, ctx, env, identity, folder, job = recorded_band
    count = ctx["neb_path"]["request"]["intermediate_image_count"]
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_neb_runtime_recovery", case="inspect_retry")
    request["arguments"].update(target)
    log = job / "slurm-123.out"
    startup = "CHEM_FP cpu=Test\nvasp.6.2.1\nDAV: 1 -10\nKILLED BY SIGNAL: 11\n"
    transport = tmp_path / "transport"
    data = tmp_path / "frames"
    transport.write_text(
        f"#!{sys.executable}\nimport os,sys,shlex\ncommand=shlex.split(sys.argv[-1])\n"
        "if command[:2]==['python3','-c'] and command[-1] in ('signals','launch'):\n"
        f"    assert command[3]=={str(job)!r}\n"
        "    os.execv(sys.executable,[sys.executable,*command[1:]])\n"
        "assert '__CHEM_MONITOR_FRAME__' in sys.argv[-1]\n"
        f"sys.stdout.write(open({str(data)!r}).read())\n"
    )
    transport.chmod(0o700)
    head = (
        router_monitor_frame(source="queue")
        + router_monitor_frame(source="scontrol", key="123", payload=f"JobId=123 JobState=FAILED ExitCode=127:0 WorkDir={job}")
        + router_monitor_frame(source="sacct", key="123", payload=f"JobID|State|ExitCode|WorkDir\n123|FAILED|127:0|{job}")
        + router_monitor_frame(source="progress", key=str(job), payload=f"__CHEM_TASK__|{job}")
        + router_monitor_frame(source="images", key=str(job), payload=f"IMAGES={count}\n" + "".join(
            f"{i:02d}\n" for i in range(count + 2)))
    )
    with start_mcp_server("compute", env_overrides={**env, "CHEM_COMPUTE_COMMAND_SSH": str(transport)}) as process:
        initialize_mcp(process)
        cases = ("control", "job_ionic") if count == 1 else (
            "image_scf", "control", "image_reset", "image_ionic", "job_scf", "job_ionic", "control",
            "image_cg", "job_cg", "image_repeat", "control",
        )
        for index, case in enumerate(cases, 1):
            extra = {
                "image_scf": "DAV: 2 -10\nDAV: 3 -10\n",
                "image_cg": "CG : 2 -10\nCG : 3 -10\n",
                "image_repeat": "DAV: 1 -11\n",
                "image_reset": "DAV: 2 -10\nDAV: 1 -10\n",
                "image_ionic": " 1 F= -10 E0= -10\nDAV: 1 -11\n",
            }.get(case, "")
            if case in {"job_scf", "job_cg"}:
                method = "CG " if case == "job_cg" else "DAV"
                log.write_text("CHEM_FP LSCALAPACK=.FALSE.\nvasp.6.2.1\nscaLAPACK will not be used\n"
                               f"DAV: 1 -10\n{method}: 2 -11\nKILLED BY SIGNAL: 11\n")
            elif case == "job_ionic":
                # Job-specific stdout has a completed ionic cycle, but every
                # retrieved image tail only shows the first electronic step.
                log.write_text("vasp.6.2.1\nDAV: 1 -10\n 1 F= -10 E0= -10\n"
                               "DAV: 1 -11\nKILLED BY SIGNAL: 11\n")
            else:
                log.write_text(startup)
            data.write_text(head + "".join(
                vasp_parser_file_frame(source="image_file", requested_path=str(job / f"{i:02d}/OSZICAR"),
                                       payload="DAV: 1 -10\n" + (extra if i == 4 else ""))
                for i in range(1, count + 1)
            ))
            result = call_mcp_tool(process, "chem_compute_call_tool", request, index)["result"]
            assert result["submission_performed"] is False
            comparison = result["planned_input_comparison"]
            assert comparison["unchanged_file_count"] == count + 5
            assert comparison["unchanged_files_excluding_incar"] == sorted(identity.keys() - {"INCAR"})
            assert comparison["remote_readback_verified"] is False
            assert all(hashlib.sha256((folder / name).read_bytes()).hexdigest() == entry["sha256"]
                       for name, entry in identity.items())
            images = result["source_progress"]["images"]
            assert [r["image_id"] for r in images] == [f"{i:02d}" for i in range(1, count + 1)]
            # An SCF reset without a footer is ambiguous, not evidence of zero ionic steps.
            fourth = {"image_repeat": None, "image_reset": None, "image_ionic": 1}.get(case, 0)
            assert [r["completed_ionic_steps"] for r in images] == [
                fourth if i == 4 else 0 for i in range(1, count + 1)
            ]
            assert [r["electronic_step"] for r in images] == [
                3 if case in {"image_scf", "image_cg"} and i == 4 else 1 for i in range(1, count + 1)
            ]
            assert result["launch"]["job_log_ionic_footer_seen"] is (case == "job_ionic")
            if case in {"job_scf", "job_cg"}:
                assert result["status"] == "blocked"
                assert "scf_progress_review_continuation" in result["blockers"]
                assert result["launch"]["scalapack_log"] == "disabled"
                assert result["job_log_scf_max"] == 2 and not result["advanced_scf_images"]
            elif case == "job_ionic":
                assert result["status"] == "blocked", result.get("status")
                assert "job_log_ionic_progress_review_continuation" in result["blockers"]
                assert result["job_log_scf_max"] == 1 and not result["advanced_scf_images"]
            elif case in {"image_ionic", "image_repeat"}:
                assert result["status"] == "blocked"
                assert "zero_completed_steps_not_verified_review_continuation" in result["blockers"]
                assert not result["advanced_scf_images"]
            elif extra:
                assert result["status"] == "blocked", result.get("status")
                assert "scf_progress_review_continuation" in result["blockers"]
                assert result["advanced_scf_images"] == ["04"]
            else:
                assert result["status"] == "planned", result["blockers"]
                assert not result["advanced_scf_images"] and result["job_log_scf_max"] == 1
    assert not list(job.parent.glob("*retry*"))


@pytest.mark.parametrize("defect", ["duplicate", "identity", "allocation", "resource", "scf", "missing", "log"])
def test_guarded_retry_rechecks_each_internal_image(tmp_path, monkeypatch, defect):
    import_vasp_server()
    import mcp_project_observation
    from servers import vasp_neb_retry as retry

    from chem_compute_vasp import neb_runtime

    key = dict(project_root=str(tmp_path), task_id="band")
    ctx = dict(engine="vasp", task_family="neb", backend="remote", target="fixture", workdir=str(tmp_path),
               remote_workdir="/fixture", neb_path={"images": 2})
    record = dict(key, context=ctx, job_ids=["123"])
    monkeypatch.setattr(neb_runtime, "retry_inputs", lambda *a: ({}, {"stack_limit": "unlimited"}, 2))
    monkeypatch.setattr(retry, "_history", lambda *a: ([], {}))
    monkeypatch.setattr(retry, "latest_task", lambda _: None)
    monkeypatch.setattr(retry, "task_directory", lambda _: (tmp_path, None))
    rows = [dict(image_id=name, completed_ionic_steps=0, electronic_step=1, ionic_step=1) for name in ("01", "02")]
    band = dict(image_sequence_verified=True, images=rows)
    diagnosis = dict(job_id="123", phase="electronic", first_observed_signal=11, signal_scan_complete=True,
                     startup={"fingerprint": {"ranks": "2"}})
    observation = dict(scheduler_terminal_confirmed=True, failure_diagnosis=diagnosis,
                       job_summary=dict(identity="matched", job_id="123", workdir="/fixture", status="failed",
                                        allocation_epoch="b", scheduler_state="FAILED", neb_progress=band))
    monkeypatch.setattr(mcp_project_observation, "chem_compute_project_status", lambda _: observation)
    if defect == "log":
        diagnosis["signal_source"] = "slurm-122.out"
    elif defect == "resource":
        diagnosis.update(failure_domain="resource", failure_class="scheduler_out_of_memory")
    elif defect == "allocation":
        band["allocation_epoch"] = "a"
    elif defect == "identity":
        rows[1]["job_id"] = "100"
    elif defect == "missing":
        rows[1].pop("image_id")
    elif defect == "duplicate":
        rows[1]["image_id"] = "01"
    else:
        rows[1]["electronic_step"] = 5
    result = retry._evaluate(key, key, record)
    assert result["status"] == "blocked" and not result["submission_performed"]


@pytest.mark.parametrize("fault", [
    {"dry_run": True}, {"submission_performed": False}, {"job_ids": ["125"]},
    {"status": "blocked"}, {"blockers": ["unverified"]}, {"task_id": "other"}, None,
])
def test_retry_contradictory_submission_is_not_proof_of_execution(fault):
    import_vasp_server()
    from servers.vasp_neb_retry import _submission_receipt

    receipt = dict(job_id="123", child_task_id="retry")
    response = None if fault is None else dict({"status": "submitted", "job_id": "124"}, **fault)
    result = _submission_receipt(receipt, response)
    assert result["status"] == "uncertain" and result["submission_performed"] is None
    assert not result["retry_permitted"] and not result["recovery_verified"]
    assert result["next_action"] == "reconcile"


@pytest.mark.parametrize("fault", ["none", "restarted", "open", "short", "unsigned", "energy", "tampered"])
def test_only_aligned_closed_runs_contribute_to_measured_layout(tmp_path, fault):
    import_vasp_server()
    from servers.vasp_neb_retry import _timing

    identity = {}
    for image, times in (("01", [8, 2]), ("02", [1, 6])):
        (tmp_path / image).mkdir()
        out, osz = " vasp.6.2.1\n", ""
        for step, seconds in enumerate(times, 1):
            if fault == "short" and image == "02" and step == 2:
                break
            out += (
                f" Iteration {step}( 1)\n POSITION TOTAL-FORCE\n free energy TOTEN = -{step} eV\n"
                f" NEB: Tangent\n FORCES: max atom, RMS 0.3 0.01\n LOOP+: cpu time 8: real time {seconds}\n"
            )
            osz += f" {step} F= -{step} E0= -{step}\n"
        if fault != "open":
            out += " General timing and accounting informations\n Voluntary context switches: 5\n"
        if image == "02" and fault == "restarted":
            out += out
        if image == "02" and fault == "energy":
            osz = osz.replace("F= -2", "F= -9")
        for name, content in (("OUTCAR", out), ("OSZICAR", osz)):
            path = f"{image}/{name}"
            (tmp_path / path).write_bytes(content.encode())
            identity[path] = {"sha256": hashlib.sha256(content.encode()).hexdigest()}
    if fault == "unsigned":
        identity.pop("01/OSZICAR")
    if fault == "tampered":
        (tmp_path / "02/OSZICAR").write_text(osz + " DAV: 1 -9\n")
    record = dict(project_root=str(tmp_path), context={"workdir": str(tmp_path)}, output_identity=identity)
    assert _timing(record, 2) == (7 if fault == "none" else None)


def test_layout_history_rejects_job_alias_and_reused_directory(tmp_path, monkeypatch):
    import_vasp_server()
    import project_status_overview
    from servers import vasp_neb_retry as retry

    key = {"project_root": str(tmp_path), "task_id": "now"}
    ctx = dict(target="test", remote_root="/test", task_family="neb", neb_path={"content_sha256": "id"},
               resources={"ntasks": 8}, remote_workdir="/test/now")
    record = dict(key, context=ctx, job_ids=["123"], input_identity={"INCAR": {"sha256": "aaa"}},
                  scheduler_terminal_confirmed=True, last_observation={"status": "completed"})
    old = {**record, "task_id": "old", "job_ids": ["100"], "context": dict(ctx, remote_workdir="/test/other")}
    records = [dict(old, job_ids=["123"]), dict(old, context=ctx), old, old]
    monkeypatch.setattr(project_status_overview, "_project_records", lambda _: records)
    monkeypatch.setattr(retry, "_launch", lambda _: {"ranks": "8"})
    monkeypatch.setattr(retry, "_timing", lambda *_: 2)
    history, layout = retry._history(key, record, {}, 8)
    assert [row["job_id"] for row in history] == ["100"]
    assert layout["samples"] == 1


def test_retry_readback_checks_every_input_and_rejects_aliases(tmp_path):
    import_vasp_server()
    from servers.vasp_neb_preparation import vasp_neb_input_consistency_gate

    parent, candidate = tmp_path / "source", tmp_path / "candidate"
    settings = "IMAGES=8\nENCUT=300\nEDIFF=1e-5\nEDIFFG=-.1\n"
    for root in parent, candidate:
        root.mkdir()
        for i in range(10):
            image = root / f"{i:02d}"
            image.mkdir()
            (image / "POSCAR").write_text(f"fixture\n1\n6 0 0\n0 6 0\n0 0 6\nHe\n1\nDirect\n0.{i} 0 0\n")
        (root / "POSCAR").write_bytes((root / "00/POSCAR").read_bytes())
        (root / "POTCAR").write_text("synthetic identity marker")
        (root / "KPOINTS").write_text("fixture\n0\nGamma\n1 1 1\n0 0 0\n")
        (root / "INCAR").write_text(settings)
    request = dict(recovery_source_dir=str(parent), initial_poscar=str(candidate / "00/POSCAR"),
                   final_poscar=str(candidate / "09/POSCAR"), neb_images=8, incar={"IMAGES": 8})
    candidate_settings = settings + "LSCALAPACK=.FALSE.\n"
    (candidate / "INCAR").write_text(candidate_settings)
    verified = vasp_neb_input_consistency_gate(request)
    assert verified["gate_status"] == "PASS"
    comparison = verified["recovery_comparison"]
    assert comparison["unchanged_file_count"] == 13 and comparison["changed_tags"] == ["LSCALAPACK"]
    assert comparison["submission_performed"] is False
    for name in comparison["source_sha256"].keys() - {"INCAR"}:
        path = candidate / name
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        denied = vasp_neb_input_consistency_gate(request)
        assert denied["gate_status"] == "BLOCK"
        assert "neb_recovery_file_changed:" + name in denied["blockers"]
        path.write_bytes(original)
    for tag in ("EDIFF", "ENCUT", "EDIFFG"):
        (candidate / "INCAR").write_text(candidate_settings.replace(tag + "=", tag + "=2"))
        assert "neb_recovery_incar_changed:" + tag in vasp_neb_input_consistency_gate(request)["blockers"]
    (candidate / "INCAR").write_text(settings + "LSCALAPACK=False\n")
    assert vasp_neb_input_consistency_gate(request)["gate_status"] == "PASS"
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    assert vasp_neb_input_consistency_gate(dict(request, recovery_source_dir=str(alias)))["gate_status"] == "BLOCK"
    (candidate / "1").mkdir()
    assert vasp_neb_input_consistency_gate(request)["gate_status"] == "BLOCK"
