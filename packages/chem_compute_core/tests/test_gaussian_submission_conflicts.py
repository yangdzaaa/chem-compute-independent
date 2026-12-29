"""Scheduler responses are evidence of a single attempted submission, never a retry permit."""

import json
import subprocess
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from test_gaussian_recovery_ledger import arguments as recovery_args
from test_gaussian_recovery_ledger import server as server
from test_gaussian_submission import submission_case as submission_case
from test_gaussian_submission_reservation import site as site

PLAIN = dict(status="completed", exit_code=0, stdout="Submitted batch job 17\n")
CONFLICTS = [
    {"job_id": "18"}, {"scheduler_job_id": "18"}, {"job_ids": ["17", "18"]},
    {"scheduler_accepted": False}, {"scheduler_request_sent": False}, {"submission_uncertain": True},
    {"submission_performed": False}, {"scheduler_submit_outcome_known": False},
    {"persistence_status": "failed"}, {"recording_error": "disk"}, {"next_action": "reconcile"},
    {"stderr": "sbatch: error: rejected"}, {"stdout": "sbatch: fatal: failed\nSubmitted batch job 17"},
    {"stderr": "Submitted batch job 18"}, {"stderr": "CHEM_COMPUTE_SUBMIT_BLOCKED:bad_input"},
    {"exit_code": False}, {"exit_code": None}, {"exit_code": 0.0}, {"timed_out": True},
    {"stderr_truncated": True}, {"job_id": True}, {"job_ids": "17"}, {"scheduler_accepted": "false"},
    {"persistence_status": "FAILED"}, {"transport_receipt": None},
    {"stderr": "qsub: Job rejected by all possible destinations"},
    {"unconfirmed_job_ids": ["17"]}, {"scheduler_submission_confirmed": False},
    {"scheduler_submit_attempted": False}, {"scheduler_submission_confirmed": "true"},
    {"scheduler_accepted": True, "submission_attempted": False},
    {"transport_receipt": {"status": "partial"}},
    {"transport_receipt": {"status": "completed", "stdout_truncated": True}},
    {"target": "site1", "transport_receipt": {"status": "completed", "target": "site2"}},
]


@pytest.mark.parametrize("fields", CONFLICTS)
def test_contradictory_ack_never_confirms(fields):
    submit = load_mcp_module("mcp_gaussian_submission")
    assert submit._confirmed_job_id({**PLAIN, **fields}) is None


@pytest.mark.parametrize("scheduler,text,job", [
    ("slurm", "warning: 2 cpus\nsbatch: Submitted batch job 17\r\n", "17"),
    ("pbs", "17.cluster.local\n", "17.cluster.local"),
    ("pbs", "17", "17"),
])
def test_complete_ack_with_warnings_and_legacy_ids(scheduler, text, job):
    submit = load_mcp_module("mcp_gaussian_submission")
    base = dict(status="completed", stdout=text)
    assert submit._confirmed_job_id(base, scheduler) is None
    receipt = dict(base, exit_code=0, stderr="sbatch: warning: requested time adjusted\n")
    assert submit._confirmed_job_id(receipt, scheduler) == job
    assert submit._confirmed_job_id(dict(receipt, job_id=job, job_ids=[job]), scheduler) == job
    assert submit._confirmed_job_id(dict(receipt, job_id="17.other"), scheduler) is None


@pytest.mark.parametrize("kind", ["slurm", "pbs", "canonical"])
@pytest.mark.parametrize("fault", [{"job_id": "89"}, {"scheduler_request_sent": False},
                                    {"persistence_status": "failed"}, {"exit_code": None}])
def test_real_wrapper_keeps_uncertain_lock_and_skips_lineage(site, monkeypatch, kind, fault):
    submit = load_mcp_module("mcp_gaussian_submission")
    original = submit.run_remote_process

    def execute(**kwargs):
        return {**original(**kwargs), **fault}

    monkeypatch.setattr(submit, "run_remote_process", execute)
    for name in ("gaussian_post_submit_verification", "write_remote_gaussian_provenance_job_id",
                 "write_gaussian_recovery_lineage"):
        monkeypatch.setattr(submit, name, lambda *args, **kwargs: pytest.fail("unconfirmed replacement"))
    result = site.submit(kind)
    assert result["status"] == "REVIEW" and result["job_id"] is None
    assert result["submission_uncertain"] and result["next_action"] == "reconcile"
    assert not result["retry_permitted"] and not result["resubmission_permitted"]
    assert result.get("scheduler_request_sent") is not False
    assert ("78.local" if kind == "pbs" else "78") in result["unconfirmed_job_ids"]
    if "job_id" in fault:
        assert "89" in result["unconfirmed_job_ids"]
    monkeypatch.setattr(submit, "run_remote_process", original)
    assert site.submit("slurm" if kind == "canonical" else "canonical")["submission_uncertain"]
    assert len(site.sent.read_text().splitlines()) == 1


@pytest.mark.parametrize("fault", ["missing", "denied", "ioerror"])
def test_completed_job_survives_failure_to_write_final_event(site, monkeypatch, fault):
    module = load_mcp_module("mcp_gaussian_submission")
    events = []

    def record(entry):
        events.append(entry)
        if entry["event"] == "started":
            return {"status": "ok"}
        if fault == "ioerror":
            raise OSError("disk full")
        return None if fault == "missing" else {"status": "denied"}

    monkeypatch.setattr(module, "record_project_execution", record)
    result = site.submit("canonical", project_lease_path="isolated", project_operation="submit")
    assert [e["event"] for e in events] == ["started", "completed"]
    assert events[1]["job_id"] == result["job_id"] == "78"
    assert result["status"] == "REVIEW" and result["scheduler_accepted"] is True
    assert result["persistence_status"] == "failed" and not result["retry_permitted"]
    assert result["next_action"] == "reconcile" and site.sent.read_text() == "sbatch\n"


@pytest.mark.parametrize("fault", [{"job_id": "83"}, {"scheduler_accepted": False}, {"timed_out": True},
                                    {"stderr": "sbatch: error: refused"}, {"exit_code": None}])
def test_project_parsable_job_id_is_not_sufficient(submission_case, monkeypatch, fault):
    module, args, _ = submission_case
    monkeypatch.setattr(module, "run_remote_process", lambda **kwargs: {**PLAIN, "stdout": "17;site", **fault})
    result = module.submit_gaussian_job({**args, "dry_run": False})
    assert not result["submission_performed"] and result["submission_uncertain"]
    assert result.get("job_id") is None and "17" in result["unconfirmed_job_ids"]
    assert result["next_action"] == "reconcile" and not result["retry_permitted"]


@pytest.mark.parametrize("name,blocker", [
    ("write_remote_gaussian_provenance_job_id", "gaussian_provenance_update_failed"),
    ("gaussian_post_submit_verification", "post_submit_verification_failed"),
    ("write_gaussian_recovery_lineage", "recovery_lineage_write_failed"),
])
@pytest.mark.parametrize("fault", ["io", "missing", "conflict"])
def test_failed_post_submit_step_retains_exact_receipt(site, monkeypatch, name, blocker, fault):
    module = load_mcp_module("mcp_gaussian_submission")

    def fail(*args, **kwargs):
        if fault == "io":
            raise TimeoutError("lost after dispatch")
        if fault == "missing":
            return None
        return {
            "write_remote_gaussian_provenance_job_id": dict(status="completed", exit_code=0, job_id="79"),
            "gaussian_post_submit_verification": dict(status="PASS", job_id="78", actual={"JobId": "79"}),
            "write_gaussian_recovery_lineage": dict(status="ok", replacement_job_id="79"),
        }[name]

    monkeypatch.setattr(module, name, fail)
    result = site.submit("canonical")
    assert result["status"] == "REVIEW" and result["job_id"] == "78"
    assert result["scheduler_accepted"] and blocker in result["blockers"]
    assert result["next_action"] == "reconcile" and not result["retry_permitted"]
    assert site.submit("pbs")["submission_uncertain"]
    assert site.sent.read_text().splitlines() == ["sbatch"]


@pytest.mark.parametrize("kind", ["canonical", "project"])
@pytest.mark.parametrize("fault", ["io", "identity", "denied", "missing"])
def test_pre_dispatch_record_failure_never_runs_submit(site, submission_case, monkeypatch, kind, fault):
    project, args, _ = submission_case
    submit = load_mcp_module("mcp_gaussian_submission") if kind == "canonical" else project
    monkeypatch.setattr(project, "validate_project_lease_scope", lambda *args, **kw: {"status": "authorized"})

    def record(entry):
        assert entry["event"] == "started"
        if fault == "io":
            raise OSError("write failed")
        if fault == "identity":
            return {"status": "ok", "record": {**entry, "run_id": "stale"}}
        return {"status": "denied"} if fault == "denied" else None

    monkeypatch.setattr(submit, "record_project_execution", record)
    monkeypatch.setattr(submit, "run_remote_process", lambda **kw: pytest.fail("unrecorded submit"))
    if kind == "canonical":
        result = site.submit(kind, project_lease_path="isolated", project_operation="submit")
    else:
        result = project.submit_gaussian_job({**args, "dry_run": False, "project_lease_path": "isolated"})
    assert result["status"] == "BLOCK" and result["scheduler_request_sent"] is False
    assert not site.sent.exists()


@pytest.mark.parametrize("kind", ["canonical", "project"])
def test_wrong_identity_in_record_does_not_replace_confirmed_id(site, submission_case, monkeypatch, kind):
    project, args, _ = submission_case
    submit = load_mcp_module("mcp_gaussian_submission") if kind == "canonical" else project
    monkeypatch.setattr(project, "validate_project_lease_scope", lambda *args, **kw: {"status": "authorized"})

    def record(entry):
        return {"status": "ok", "record": entry if entry["event"] == "started" else {**entry, "job_id": "79"}}

    monkeypatch.setattr(submit, "record_project_execution", record)
    if kind == "canonical":
        result = site.submit(kind, project_lease_path="isolated", project_operation="submit")
    else:
        monkeypatch.setattr(submit, "run_remote_process", lambda **kw: {**PLAIN, "stdout": "78"})
        result = project.submit_gaussian_job({**args, "dry_run": False, "project_lease_path": "isolated"})
    assert result["status"] == "REVIEW" and result["job_id"] == "78" and result["scheduler_accepted"]
    assert result["persistence_status"] == "failed" and result["next_action"] == "reconcile"
    assert "gaussian_execution_record_failed" in result["blockers"]


@pytest.mark.parametrize("fault", [
    {"scheduler_accepted": True}, {"job_id": "17"}, {"submission_uncertain": True},
    {"scheduler_request_sent": True}, {"recording_error": "io"}, {"transport_receipt": {"status": "partial"}},
])
def test_capacity_deferral_cannot_override_conflicting_evidence(submission_case, monkeypatch, fault):
    module, args, _ = submission_case
    denial = dict(status="failed", exit_code=69, stderr="CHEM_COMPUTE_SUBMIT_BLOCKED:project_concurrency_limit_reached")
    monkeypatch.setattr(module, "run_remote_process", lambda **kwargs: denial)
    args.update(dry_run=False)
    assert module.submit_gaussian_job(args)["retry_permitted"] is True
    denial.update(fault)
    result = module.submit_gaussian_job(args)
    assert result["submission_uncertain"] and not result["retry_permitted"]
    assert not result["can_submit"] and result["next_action"] == "reconcile"


@pytest.mark.parametrize("kind", ["canonical", "slurm", "pbs"])
def test_foreign_receipt_never_binds_even_if_job_number_matches(monkeypatch, site, kind):
    module = load_mcp_module("mcp_gaussian_submission")
    run = module.run_remote_process
    monkeypatch.setattr(module, "run_remote_process", lambda **kw: {**run(**kw), "target": "other.invalid"})
    result = site.submit(kind, target="offline") if kind == "canonical" else site.submit(kind)
    assert not result["job_id"] and result["submission_uncertain"]
    assert result["unconfirmed_job_ids"] == ["78.local" if kind == "pbs" else "78"]
    assert len(site.sent.read_text().splitlines()) == 1


@pytest.mark.parametrize("case", ["conflict", "missing", "lost", "accepted"])
def test_project_execution_log_does_not_charge_unconfirmed_jobs(tmp_path, submission_case, monkeypatch, case):
    from tools.mcp.servers import authorization

    module, args, work = submission_case
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.delenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", raising=False)
    lease = authorization.authorization_create_project_lease(dict(
        project_root=str(project), evidence_root=str(evidence), target=args["target"],
        remote_root=str(work.parent), engines=["gaussian"], allowed_operations=["submit"],
        expected_artifacts=["water.log"], resource_budget="max_nodes=1 max_ntasks=2 max_mem=8G",
        walltime_budget="max_walltime=01:00:00", ttl_seconds=600,
    ))
    calls = []

    def submit(**kwargs):
        calls.append(kwargs["tool_id"])
        if case == "missing":
            return None
        if case == "lost":
            raise TimeoutError("after dispatch")
        return {**PLAIN, "stdout": "17;site", "job_id": "18" if case == "conflict" else "17"}

    monkeypatch.setattr(module, "run_remote_process", submit)
    args.pop("authorization_ticket_path")
    args.update(dry_run=False, run_id="project.run", project_root=str(project), evidence_root=str(evidence),
                project_lease_path=lease["lease_path"])
    result = module.submit_gaussian_job(args)
    assert calls == ["sbatch"], result["blockers"]
    log = Path(result["execution_record"]["record_path"])
    before = log.read_bytes()
    start, end = map(json.loads, before.splitlines())
    assert start["event"] == "started" and start["run_id"] == end["run_id"] == "project.run"
    assert start["resources"] == end["resources"] == args["resources"]
    assert start["task_path"] == end["task_path"] == str(work)
    if case == "accepted":
        assert end["event"] == "completed" and end["job_id"] == "17" and end["job_ids"] == ["17"]
    else:
        assert end["event"] == "failed" and end["status"] == "uncertain"
        assert end["job_id"] is None and end["job_ids"] == []
        assert end["result_summary"] == ("reconcile:17,18" if case == "conflict" else "reconcile:")
    assert module.submit_gaussian_job(args)["status"] == "BLOCK"
    assert log.read_bytes() == before and calls == ["sbatch"]


@pytest.mark.parametrize("case", ["cancel", "simulated", "over_time", "accepted", "unconfirmed"])
def test_canonical_lease_only_binds_actual_authorized_scheduler_requests(tmp_path, site, monkeypatch, case):
    from tools.mcp.servers import authorization

    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.delenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", raising=False)
    lease = authorization.authorization_create_project_lease(dict(
        project_root=str(project), evidence_root=str(evidence), target="offline",
        remote_root=str(tmp_path), engines=["gaussian"], allowed_operations=["cancel" if case == "cancel" else "submit"],
        expected_artifacts=["water.log"], resource_budget="max_nodes=1 max_ntasks=1 max_mem=8G",
        walltime_budget="max_walltime=01:00:00", ttl_seconds=600,
    ))
    args = dict(project_root=str(project), project_lease_path=lease["lease_path"],
                project_operation="cancel" if case == "cancel" else "submit", run_id="test.canonical",
                resources={"nodes": 1, "time": "02:00:00" if case == "over_time" else "00:30:00"})
    if case == "simulated":
        args["fixture_sbatch_stdout"] = "Submitted batch job 382"
    if case == "unconfirmed":
        site.reply = "Submitted batch job 78\nSubmitted batch job 79"
    result = site.submit("canonical", **args)
    if case in ("cancel", "simulated", "over_time"):
        assert result["status"] == "BLOCK" and result["scheduler_request_sent"] is False
        assert not list(evidence.rglob("*.project-execution.jsonl"))
        assert not site.sent.exists()
        return
    assert site.sent.read_text() == "sbatch\n"
    log = Path(result["execution_record"]["record_path"])
    start, end = map(json.loads, log.read_bytes().splitlines())
    assert start["resources"]["ntasks"] == 1 and start["resources"]["walltime"] == "00:30:00"
    assert end["resources"] == start["resources"]
    if case == "accepted":
        assert end["job_id"] == "78" and end["status"] == "submitted"
    else:
        assert end["job_id"] is None and end["status"] == "uncertain"
        assert end["result_summary"] == "reconcile:78,79"
    assert site.submit("canonical", **args)["status"] == "BLOCK"
    assert site.sent.read_text() == "sbatch\n"


@pytest.mark.parametrize("change", [
    {"target": "stale.invalid"}, {"job_ids": ["79"]},
    {"status": "partial"}, {"jobs": [{"JobId": "78", "job_id": "79"}]},
])
def test_secondary_detail_identity_conflict(site, monkeypatch, change):
    module = load_mcp_module("mcp_gaussian_submission")
    detail = {"jobs": [{"JobId": "78"}], "target": "offline", "job_ids": ["78"], "status": "ok", **change}
    monkeypatch.setattr(module, "gaussian_post_submit_verification", lambda *a, **kw: dict(
        status="PASS", job_id="78", job_detail=detail,
    ))
    result = site.submit("canonical")
    assert result["status"] == "REVIEW" and result["job_id"] == "78"
    assert result["next_action"] == "reconcile" and not result["retry_permitted"]


@pytest.mark.parametrize("failure", ["attempt", "ledger", "unconfirmed", "no_detail"])
def test_recovery_receipt_partial_failure_is_not_a_second_attempt(server, tmp_path, monkeypatch, failure):
    args = recovery_args(tmp_path)
    ledger = Path(args["local_or_remote_ledger_path"])
    monkeypatch.setattr(server, "run_remote_process", lambda **kwargs: pytest.fail("no transport"))
    observation = load_mcp_module("mcp_gaussian_observation")
    handlers = observation.get_remote_cluster_handlers()
    monkeypatch.setattr(handlers, "remote_job_detail", lambda args: pytest.fail("fixture must not query the site"))
    if failure == "attempt":
        def lost(**kwargs):
            raise ValueError("bad recovery receipt")
        monkeypatch.setattr(server, "gaussian_recovery_attempt_receipt", lost)
    elif failure == "ledger":
        monkeypatch.setattr(server, "write_gaussian_recovery_lineage",
                            lambda *a, **kw: dict(status="ok", entry={"replacement_job_id": "901"}))
    elif failure == "unconfirmed":
        args["fixture_sbatch_stdout"] += "Submitted batch job 901\n"
    else:
        del args["fixture_scontrol_stdout"]
    result = server.remote_submit_canonical_gaussian_task(args)
    assert result["status"] == "REVIEW" and result["next_action"] == "reconcile"
    assert not result["retry_permitted"] and result["submission_simulated"]
    assert result.get("scheduler_accepted") is not True
    if failure == "unconfirmed":
        assert result["job_id"] is None and result["recovery_attempt_receipt"] is None
        assert not ledger.exists() and result["unconfirmed_job_ids"] == ["900", "901"]
    else:
        assert result["job_id"] == "900"
        if failure == "attempt":
            assert result["recovery_attempt_receipt"] is None
            assert "recovery_attempt_record_failed" in result["blockers"]
            assert json.loads(ledger.read_text())["entries"][0]["replacement_job_id"] == "900"
        if failure == "ledger":
            assert "recovery_lineage_write_failed" in result["blockers"]


@pytest.mark.parametrize("kind,output,hints", [
    ("slurm", b"private\nSubmitted batch job 78\nSubmitted batch job 9", ["78"]),
    ("canonical", "Submitted batch job 89\n", ["89"]),
    ("project", b"78;cluster\n79;cluster\n", ["78", "79"]),
    ("pbs", b"76.test\n88", ["76.test"]),
    ("pbs", b"91", []),
])
def test_timeout_keeps_only_complete_ids_no_exception_payload(site, submission_case, monkeypatch, kind, output, hints):
    project, args, _ = submission_case
    module = project if kind == "project" else load_mcp_module("mcp_gaussian_submission")
    calls = []

    def lost(**kwargs):
        calls.append(kwargs["tool_id"])
        raise subprocess.TimeoutExpired("private", 2, output=output, stderr=b"private")

    monkeypatch.setattr(module, "run_remote_process", lost)
    result = project.submit_gaussian_job(dict(args, dry_run=False)) if kind == "project" else site.submit(kind)
    assert result["submission_uncertain"] and not result["retry_permitted"]
    assert result["unconfirmed_job_ids"] == hints and result.get("job_id") is None
    receipt = result["execution"] if kind != "canonical" else result["submission"]["execution_summary"]
    assert "private" not in str(receipt) and len(calls) == 1


@pytest.mark.parametrize("source", ["input", "queue"])
@pytest.mark.parametrize("bad", [None, {"target": "foreign.invalid"}, {"exit_code": 1}, {"timed_out": True}])
def test_invalid_observation_blocks_before_submit(submission_case, monkeypatch, source, bad):
    module, args, _ = submission_case
    faulty = dict(status="completed", **bad) if bad else None
    if source == "queue":
        monkeypatch.setattr(module.remote_cluster, "remote_slurm_queue", lambda *_: dict(jobs=[], execution=faulty))
    else:
        original = module.fetch_remote_file_snapshot

        def snapshot(**kwargs):
            original(**kwargs)
            return faulty

        monkeypatch.setattr(module, "fetch_remote_file_snapshot", snapshot)
    monkeypatch.setattr(module, "run_remote_process", lambda **kw: pytest.fail("observation failed"))
    result = module.submit_gaussian_job(dict(args, dry_run=False))
    assert result["status"] == "BLOCK" and not result["submission_attempted"]
    assert ("gaussian_input_readback_failed" if source == "input" else "scheduler_observation_failed") in result["blockers"]


@pytest.mark.parametrize("phase", ["started", "completed"])
@pytest.mark.parametrize("fault", ["resources", "remote_paths", "action", "persistence", "other_id"])
def test_recording_success_cannot_override_echoed_conflicts(site, monkeypatch, phase, fault):
    module = load_mcp_module("mcp_gaussian_submission")

    def save(entry):
        echo = {**entry}
        result = {"status": "ok", "record": echo}
        if entry["event"] == phase:
            if fault == "persistence":
                result["persistence_status"] = "failed"
            elif fault == "other_id":
                result["job_id"] = "100"
            else:
                echo[fault] = {"action": "cancel", "remote_paths": ["/other"], "resources": {"ntasks": 64}}[fault]
        return result

    monkeypatch.setattr(module, "record_project_execution", save)
    result = site.submit("canonical", project_lease_path="isolated", project_operation="submit")
    if phase == "started":
        assert result["status"] == "BLOCK" and not site.sent.exists()
    else:
        assert result["status"] == "REVIEW" and result["job_id"] == "78" and result["scheduler_accepted"]
        assert result["persistence_status"] == "failed" and not result["retry_permitted"]
        assert site.sent.read_text() == "sbatch\n"


@pytest.mark.parametrize("fault", [{"exit_code": 1}, {"timed_out": True}, {"exit_code": False}, {}, None])
def test_local_powershell_stub_cannot_claim_a_real_dispatch(tmp_path, monkeypatch, fault):
    module = load_mcp_module("mcp_gaussian_submission")
    (tmp_path / "water.gjf").write_text("water\n")
    monkeypatch.setattr(module, "validate_gaussian_authorization", lambda *a, **k: {"status": "authorized"})
    monkeypatch.setattr(module, "run_process", lambda **kwargs: (
        {"status": "completed", "exit_code": 0, "stdout": "Submitted batch job LOCAL-GAUSSIAN-SMOKE", **fault}
        if fault is not None else None
    ))
    result = module.remote_submit_gaussian_slurm(dict(backend="local", input_file="water.gjf", workdir=str(tmp_path)))
    assert result["status"] == ("submitted" if fault == {} else "BLOCK")
    assert result["submission_simulated"] and result["scheduler_request_sent"] is False
    assert result.get("job_id") is None and not result.get("scheduler_accepted")


@pytest.mark.parametrize("outer", [
    {"exit_code": 255}, {"exit_code": False}, {"timed_out": True}, {"stderr_truncated": True},
    {"stdout_truncated": True}, {"scheduler_accepted": False}, {"scheduler_job_id": "18"},
    {"job_ids": ["17", "18"]}, {"persistence_status": "failed"}, {"retry_permitted": True},
])
def test_projected_acceptance_cannot_override_outer_failure(submission_case, monkeypatch, outer):
    module, args, _ = submission_case
    projection = dict(status="submitted", job_id="17", submission_performed=True, **outer)
    monkeypatch.setattr(module, "submit_job_script", lambda **kw: projection)
    result = module.submit_gaussian_job(dict(args, dry_run=False))
    assert result["status"] == "uncertain" and result["submission_uncertain"]
    assert result.get("job_id") is None and not result.get("scheduler_job_id")
    assert "17" in result["unconfirmed_job_ids"] and result["next_action"] == "reconcile"
    assert not result["retry_permitted"] and not result["resubmission_permitted"]


@pytest.mark.parametrize("fault", [
    {"submission_attempted": True}, {"job_ids": ["17"]}, {"scheduler_job_id": "17"},
    {"scheduler_submit_outcome_known": False}, {"next_action": "reconcile"},
    {"persistence_status": "failed"}, {"unconfirmed_job_ids": ["17"]},
])
def test_conflicting_no_dispatch_summary_cannot_enable_retry(submission_case, monkeypatch, fault):
    module, args, _ = submission_case
    result = dict(status="blocked", blockers=["project_concurrency_limit_reached"], retry_permitted=True, **fault)
    monkeypatch.setattr(module, "submit_job_script", lambda **kw: result)
    response = module.submit_gaussian_job(dict(args, dry_run=False))
    assert response["status"] == "uncertain" and response["submission_uncertain"]
    assert response["next_action"] == "reconcile" and not response["retry_permitted"]


@pytest.mark.parametrize("bad_queue", [
    None, {"jobs": [None]}, {"jobs": [7]}, {"jobs": ["invalid"]}, {"target": "other.invalid"},
])
def test_no_observed_queue_means_no_dispatch(submission_case, monkeypatch, bad_queue):
    module, args, _ = submission_case
    base = {"status": "ok", "execution": {"status": "completed", "exit_code": 0}, "jobs": []}
    queue = {**base, **bad_queue} if bad_queue else None
    monkeypatch.setattr(module.remote_cluster, "remote_slurm_queue", lambda *_: queue)
    monkeypatch.setattr(module, "run_remote_process", lambda **kw: pytest.fail("no trusted queue"))
    result = module.submit_gaussian_job(dict(args, dry_run=False))
    assert not result["submission_attempted"] and "scheduler_observation_failed" in result["blockers"]
