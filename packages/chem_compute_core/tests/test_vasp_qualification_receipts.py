"""Family acceptance and clean NEB replay must honor their underlying evidence."""
from __future__ import annotations

import pytest
from _mcp_test_helpers import import_vasp_server, skill_example
from test_project_mcp_vasp_family import vasp_result_qualification_refs


def test_static_family_requires_successful_parser_and_uses_supplied_runbook(tmp_path, monkeypatch):
    import_vasp_server()
    from servers import vasp_compute_audit, vasp_input_checks, vasp_qualification

    monkeypatch.setattr(vasp_input_checks, "vasp_validate_input_set", lambda _: {"status": "ok"})
    monkeypatch.setattr(vasp_compute_audit, "vasp_task_readiness_audit", lambda _: {"status": "PASS"})
    work = tmp_path / "collected"
    work.mkdir()
    structure = "Si\n1\n4 0 0\n0 4 0\n0 0 4\nSi\n1\nDirect\n0 0 0\n"
    for name in ("POSCAR", "CONTCAR"):
        (work / name).write_text(structure)
    (work / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=0\nISMEAR=0\nSIGMA=0.05\n")
    (work / "OSZICAR").write_text("DAV: 1 -1.0 -1e-7 2e-8\n 1 F= -1.0 E0= -1.0 d E =-1e-5\n")
    (work / "OUTCAR").write_text(
        "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
        "free  energy   TOTEN  = -1.000000 eV\nGeneral timing and accounting informations for this job:\n"
    )
    runbook = tmp_path / "prepared.md"
    runbook.write_text("method_profile: static\ntask_family: static\n")
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_acceptance_by_family", case="static_handoff")
    args = {**example["arguments"], "workdir": str(work), **vasp_result_qualification_refs("si")}
    args.pop("runbook")
    missing = vasp_qualification.vasp_acceptance_by_family(args)
    assert missing["parser_result"]["profile_summary"]["blockers"] == ["runbook_missing_method_profile"]
    assert missing["status"] == "rejected"
    assert "static_parser_result_incomplete" in missing["blockers"]
    args["runbook"] = str(runbook)
    accepted = vasp_qualification.vasp_acceptance_by_family(args)
    assert accepted["parser_result"]["status"] == accepted["status"] == "accepted"
    assert accepted["result_qualification"]["status"] == "PASS"
    assert not accepted["can_promote_to_success"]
    mismatch = vasp_qualification.vasp_acceptance_by_family({**args, "input_bundle_ref": "input-bundle:other"})
    assert "result_qualification_chain_mismatch" in mismatch["blockers"]
    assert "result_qualification_refs_missing" not in mismatch["blockers"]


@pytest.mark.parametrize("steps", [0, False, 0.0, None, 1])
def test_neb_retry_requires_observed_integer_zero(tmp_path, monkeypatch, steps):
    import_vasp_server()
    import mcp_project_observation
    from servers import vasp_neb_retry as retry

    from chem_compute_vasp import neb_runtime

    args = skill_example("chem-vasp-real-compute-runbook", "vasp_neb_runtime_recovery", case="inspect_retry")["arguments"]
    key = {"project_root": str(tmp_path), "task_id": args["task_id"]}
    ctx = dict(engine="vasp", task_family="neb", backend="remote", target="fixture",
               workdir=str(tmp_path), remote_workdir="/fixture", neb_path={"images": 1})
    record = dict(key, context=ctx, job_ids=["123"])
    monkeypatch.setattr(neb_runtime, "retry_inputs", lambda *a: ({}, {"stack_limit": "unlimited"}, 1))
    monkeypatch.setattr(retry, "_history", lambda *a: ([], {}))
    monkeypatch.setattr(retry, "latest_task", lambda _: None)
    monkeypatch.setattr(retry, "task_directory", lambda _: (tmp_path, None))
    progress = {"image_sequence_verified": True, "images": [{"completed_ionic_steps": steps}]}
    observation = {
        "scheduler_terminal_confirmed": True,
        "job_summary": dict(identity="matched", job_id="123", workdir="/fixture", status="failed",
                            scheduler_state="FAILED", neb_progress=progress),
        "failure_diagnosis": dict(job_id="123", first_observed_signal=11, phase="startup",
                                  signal_scan_complete=True, startup={"fingerprint": {"ranks": "2"}}),
    }
    monkeypatch.setattr(mcp_project_observation, "chem_compute_project_status", lambda _: observation)
    result = retry._evaluate({**args, **key}, key, record)
    assert result["submission_performed"] is False
    if type(steps) is int and steps == 0:
        assert result["status"] == "planned"
    else:
        assert "zero_completed_steps_not_verified_review_continuation" in result["blockers"]
    observation["job_summary"]["status"] = "completed"
    monkeypatch.setattr(retry, "_timing", lambda *_: None)
    completed = retry._evaluate({**args, **key}, key, record)
    assert completed["status"] == "blocked"
    assert completed.get("all_images_completed_first_step") is (steps > 0 if type(steps) is int else None)


@pytest.mark.parametrize("job", ["123", None, True, "unknown", "0", "124"])
def test_neb_retry_receipt_requires_distinct_child(job):
    import_vasp_server()
    from servers.vasp_neb_retry import _submission_receipt

    result = _submission_receipt({"job_id": "123"}, {"status": "submitted", "job_id": job})
    assert not result["retry_permitted"] and not result["recovery_verified"]
    if job == "124":
        assert result["submission_performed"] and result["child_job_id"] == job
        assert result["next_action"] == "verify_image_advancement"
    else:
        assert result["status"] == "uncertain" and result["submission_performed"] is None
        assert result["next_action"] == "reconcile" and "child_job_id" not in result
