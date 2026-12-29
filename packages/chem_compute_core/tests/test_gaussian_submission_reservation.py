"""Execute generated submission wrappers with local shell functions instead of a cluster."""

import hashlib
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module
from chem_compute_ops.task_record_storage import SUBMIT_LOCK

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires local Bash")


@pytest.fixture
def site(tmp_path, monkeypatch):
    module = load_mcp_module("mcp_gaussian_submission")
    work = tmp_path / "run with space"
    work.mkdir()
    source = work / "water.gjf"
    source.write_text("# HF/STO-3G\n\nWater\n\n0 1\nO 0.0 0.0 0.0\nH 0.0 0.0 1.0\nH 1.0 0.0 0.0\n\n")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    sent = tmp_path / "sent"
    control = SimpleNamespace(work=work, sent=sent, rows="", queue_exit=0, drop=False, reply="",
                              provenance_result={"status": "completed"})
    monkeypatch.setattr(module, "validate_gaussian_authorization", lambda *a, **kw: {"status": "authorized"})
    monkeypatch.setattr(module, "resolve_remote_shell_path",
                        lambda *a, **kw: {"status": "completed", "path": str(work)})
    monkeypatch.setattr(module, "gaussian_post_submit_verification", lambda *a, **kw: {"status": "PASS"})
    monkeypatch.setattr(module, "write_remote_gaussian_provenance_job_id", lambda **kw: control.provenance_result)
    monkeypatch.setattr(module, "write_gaussian_recovery_lineage", lambda *a, **kw: {"status": "SKIP"})

    def execute(**kwargs):
        command = shlex.split(kwargs["remote_command"])
        assert command[:2] == ["bash", "-lc"]
        script = r"""
squeue() { printf '%s\n' "$ROWS"; return "$QUEUE_EXIT"; }
sbatch() {
    test -z "${SBATCH_DEPENDENCY:-}" || return 97
    printf 'sbatch\n' >> "$SENT"
    printf '%s\n' "${REPLY:-Submitted batch job 78}"
}
qsub() { printf 'qsub\n' >> "$SENT"; printf '%s\n' "${REPLY:-78.local}"; }
"""
        result = subprocess.run(
            ["bash", "-c", script + command[2]], capture_output=True, text=True, timeout=10,
            env=dict(PATH="/usr/bin:/bin:/sbin", ROWS=control.rows, QUEUE_EXIT=str(control.queue_exit),
                     SENT=str(sent), SBATCH_DEPENDENCY=control.inherited, queue_conflict_rows="", REPLY=control.reply),
        )
        if control.drop or result.returncode == 97:
            raise TimeoutError
        return dict(status="failed" if result.returncode else "completed", exit_code=result.returncode,
                    stdout=result.stdout, stderr=result.stderr)

    monkeypatch.setattr(module, "run_remote_process", execute)
    control.inherited = ""

    def submit(kind="slurm", **extra):
        if kind != "canonical":
            return module.remote_submit_gaussian_job(
                dict(target="offline", workdir=str(work), input_file=source.name, **extra), scheduler=kind,
            )
        admission = SimpleNamespace(
            script_name="task.sh", provenance_name="record.json", backend="remote",
            raw_workdir=str(work), logical_task_id="water", family="sp", authorization={},
            target="offline", lineage_preflight={}, recovery_action=None, recovery_proposal=None,
        )
        checks = SimpleNamespace(
            preflight=dict(resolved_workdir=str(work), input_sha256=sha),
            node_strategy=dict(node="node1", partition="cpu"),
            runtime=dict(nodes=1, ntasks=1, cpus_per_task=1), resource_contract={},
            active_conflict={}, link0_check={}, module_preflight={},
        )
        payload = SimpleNamespace(input_file=source.name, script_text="#!/bin/bash\ntrue\n", provenance={"id": 1})
        return module._submit_remote_canonical_gaussian(extra, admission, checks, payload)

    control.submit = submit
    return control


@pytest.mark.parametrize("kind", ["slurm", "canonical"])
def test_queue_changed_between_preflight_and_submission(site, kind):
    site.rows = f"8|{site.work}/./|1|external|owner|RUNNING"
    conflict = site.submit(kind)
    assert not site.sent.exists()
    assert "existing_active_job_same_workdir" in conflict["blockers"]
    assert conflict["status"] == "BLOCK" and conflict["scheduler_request_sent"] is False
    assert [p.name for p in site.work.iterdir()] == ["water.gjf"]
    site.rows = ""
    site.queue_exit = 1
    failed = site.submit(kind)
    assert not site.sent.exists() and "scheduler_observation_failed" in failed["blockers"]
    site.queue_exit = 0
    site.inherited = "afterok:1000"
    receipt = site.submit(kind)
    assert receipt["status"] == "submitted" and receipt["job_id"] == "78"
    assert (site.work / SUBMIT_LOCK / "job-id").read_text().strip() == "78"


@pytest.mark.parametrize("kind", ["slurm", "pbs", "canonical"])
def test_missing_submit_reply_and_other_entry_do_not_dispatch_again(site, kind):
    site.drop = True
    lost = site.submit(kind)
    assert lost["submission_uncertain"] and not lost["resubmission_permitted"]
    site.drop = False
    repeated = site.submit("canonical" if kind == "slurm" else "slurm")
    assert repeated["status"] == "REVIEW" and repeated["submission_uncertain"]
    assert len(site.sent.read_text().splitlines()) == 1


def test_concurrent_wrappers_share_one_reservation(site):
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(site.submit, ["slurm", "canonical"])
    assert sorted([a["status"], b["status"]]) == ["REVIEW", "submitted"]
    assert site.sent.read_text().splitlines() == ["sbatch"]


@pytest.mark.parametrize(("kind", "name"), [
    ("slurm", "gaussian.sbatch"), ("pbs", "gaussian.pbs"), ("canonical", "record.json"),
    ("canonical", "task.sh"), ("slurm", "water.log"), ("canonical", "water.gjf"),
])
def test_submission_does_not_replace_an_existing_or_changed_file(site, kind, name):
    path = site.work / name
    path.write_text("preserve")
    before = {p.name: p.read_bytes() for p in site.work.iterdir()}
    result = site.submit(kind)
    assert not site.sent.exists() and result["status"] == "BLOCK"
    assert {p.name: p.read_bytes() for p in site.work.iterdir()} == before


@pytest.mark.parametrize(("kind", "reply"), [("pbs", "Submitted batch job 78"), ("slurm", "78")])
def test_other_scheduler_reply_never_binds_a_lock(site, kind, reply):
    site.reply = reply
    result = site.submit(kind)
    assert result["submission_uncertain"] and result["job_id"] is None
    assert not (site.work / SUBMIT_LOCK / "job-id").exists()
    assert site.submit(kind)["submission_uncertain"]
    assert len(site.sent.read_text().splitlines()) == 1


def test_unconfirmed_provenance_never_hides_the_submitted_job(site):
    site.provenance_result = {"status": "completed", "timed_out": True}
    result = site.submit("canonical")
    assert result["job_id"] == "78" and result["status"] == "REVIEW"
    assert "gaussian_provenance_update_failed" in result["blockers"]
    assert not result["resubmission_permitted"] and site.sent.read_text() == "sbatch\n"


@pytest.mark.parametrize("kind", ["slurm", "pbs"])
def test_deferred_script_does_not_truncate_a_new_log(site, kind):
    assert site.submit(kind)["status"] == "submitted"
    path = site.work / "water.log"
    path.write_text("independent result")
    script = (site.work / ("gaussian.pbs" if kind == "pbs" else "gaussian.sbatch")).read_text()
    result = subprocess.run(
        ["bash", "-c", "module() { :; }\ng16() { cat; }\n" + script], capture_output=True,
        env=dict(PATH="/usr/bin:/bin:/sbin", PBS_O_WORKDIR=str(site.work),
                 SLURM_SUBMIT_DIR=str(site.work), SLURM_JOB_ID="78"), timeout=10,
    )
    assert path.read_text() == "independent result" and result.returncode != 0


def _probe(module, work, backend="remote", **args):
    return module.build_gaussian_submit_preflight(
        dict(naming_policy="preserve", **args), backend=backend, target="offline", workdir=str(work),
        logical_task_id="water", family="sp", require_input_sha256=True,
    )


def _shell(**call):
    argv = shlex.split(call["remote_command"])
    assert argv[:2] == ["bash", "-lc"]
    result = subprocess.run(["bash", "-c", argv[2]], capture_output=True, text=True, timeout=10)
    return dict(status="failed" if result.returncode else "completed",
                stdout=result.stdout, stderr=result.stderr, exit_code=result.returncode)


@pytest.mark.parametrize("backend", ["remote", "local"])
def test_preflight_requires_a_unique_input_and_binds_the_explicit_choice(site, monkeypatch, backend):
    module = load_mcp_module("mcp_gaussian_input_preflight")
    monkeypatch.setattr(module, "run_remote_process", _shell)
    single = _probe(module, site.work, backend)
    assert single["status"] == "PASS" and single["input_file"] == "water.gjf"
    other = site.work / "selected.COM"
    other.write_text("second geometry\n")
    multi = _probe(module, site.work, backend)
    assert multi["status"] == "BLOCK" and "gaussian_input_ambiguous" in multi["blockers"]
    chosen = _probe(module, site.work, backend, input_file=other.name)
    assert chosen["status"] == "PASS" and chosen["input_file"] == other.name
    assert chosen["input_sha256"] == hashlib.sha256(other.read_bytes()).hexdigest()
    assert chosen["input_sha256"] != single["input_sha256"]
    link = site.work / "link.gjf"
    link.symlink_to(other)
    assert _probe(module, site.work, backend, input_file=link.name)["status"] == "BLOCK"


@pytest.mark.parametrize("field", ["timed_out", "stdout_truncated", "stderr_truncated", "exit_code"])
def test_preflight_hash_marker_cannot_override_a_lost_probe(site, monkeypatch, field):
    module = load_mcp_module("mcp_gaussian_input_preflight")
    monkeypatch.setattr(module, "run_remote_process", lambda **kw: {**_shell(**kw), field: 1})
    result = _probe(module, site.work, input_file="water.gjf")
    assert result["status"] == "BLOCK" and "remote_input_probe_failed" in result["blockers"]


@pytest.mark.parametrize("change", ["unmodified", "edited", "symlink", "hardlink"])
def test_provenance_job_binding_requires_the_original_file(site, monkeypatch, change):
    module = load_mcp_module("mcp_gaussian_recovery")
    monkeypatch.setattr(module, "run_remote_process", _shell)
    original = b'{"id": 1}\n'
    source = site.work / "saved.json"
    source.write_bytes(original)
    work = site.work / "record.json"
    if change == "symlink":
        work.symlink_to(source)
    elif change == "hardlink":
        work.hardlink_to(source)
    else:
        work.write_bytes(original if change == "unmodified" else b'{"id": 2}\n')
    before = work.read_bytes()
    result = module.write_remote_gaussian_provenance_job_id(
        target="offline", provenance_path=str(work), job_id="78", timeout_seconds=10,
        expected_sha256=hashlib.sha256(original).hexdigest(),
    )
    if change == "unmodified":
        assert result["status"] == "completed" and b'"job_id": "78"' in work.read_bytes()
    else:
        assert result["status"] == "failed" and work.read_bytes() == before
    assert source.read_bytes() == original


@pytest.mark.parametrize("mutation", [
    {"stdout": "Submitted batch job 78"}, {"stderr_truncated": True}, {"timed_out": True},
    {"exit_code": 69.0}, {"exit_code": 70}, {"status": "completed"}, {"failure_class": "disconnect"},
    {"stderr": "warning\nCHEM_COMPUTE_SUBMIT_BLOCKED:guard_failed\n"},
])
def test_incomplete_rejection_is_not_a_trusted_no_submission(mutation):
    module = load_mcp_module("mcp_gaussian_submission")
    receipt = dict(status="failed", exit_code=69, stderr="CHEM_COMPUTE_SUBMIT_BLOCKED:guard_failed\n")
    rejected = module._failed_submission(receipt)
    assert rejected["scheduler_request_sent"] is False and rejected["blockers"] == ["guard_failed"]
    unconfirmed = module._failed_submission({**receipt, **mutation})
    assert unconfirmed["submission_uncertain"] and not unconfirmed["resubmission_permitted"]


@pytest.mark.parametrize("key", ["fixture_preflight_stdout", "fixture_link0_text", "fixture_sinfo_stdout"])
def test_real_dispatch_must_not_use_injected_preflight(site, key):
    module = load_mcp_module("mcp_gaussian_submission")
    reply = module._check_canonical_gaussian_submit({key: "fake"}, SimpleNamespace(backend="remote"))
    assert not reply["scheduler_request_sent"] and "real_submission_requires_live_checks" in reply["blockers"]
    assert not site.sent.exists()


@pytest.mark.parametrize("name", ["water.gjf", "water.log", "../run.sh"])
def test_script_cannot_replace_local_input_log_or_sibling(site, name):
    source = site.work / "water.gjf"
    original = source.read_bytes()
    outcome = site.submit("slurm", backend="local", script_path=name)
    assert outcome["status"] == "BLOCK" and source.read_bytes() == original
    assert [p.name for p in site.work.iterdir()] == [source.name]
    assert not (site.work.parent / "run.sh").exists()


def test_job_start_verifies_the_input_after_waiting(site):
    module = load_mcp_module("mcp_gaussian_submission")
    source = site.work / "water.gjf"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    checks = SimpleNamespace(
        preflight=dict(resolved_workdir=str(site.work), input_file=source.name, input_sha256=digest),
        node_strategy=dict(node="n1", partition="cpu"), module="g16", executable="cat",
        runtime=dict(nodes=1, ntasks=1, cpus_per_task=1, walltime="00:02:00", output="o", error="e"),
    )
    pkg = module._render_canonical_gaussian_submit(
        {"workdir": str(site.work)}, SimpleNamespace(logical_task_id="water", family="sp"), checks,
    )
    command = ["bash", "-c", "module() { :; }\n" + pkg.script_text]
    env = dict(os.environ, HOME=str(site.work), USER="offline", SLURM_JOB_ID="78")
    original = source.read_bytes()
    source.write_bytes(original + b"changed\n")
    rejected = subprocess.run(command, capture_output=True, env=env, timeout=10)
    log = site.work / "water.log"
    assert rejected.returncode != 0 and not log.exists()
    assert b"gaussian_input_changed_or_missing" in rejected.stderr
    assert pkg.provenance["input_sha256"] == digest
    source.write_bytes(original)
    subprocess.run(command, capture_output=True, env=env, check=True, timeout=10)
    assert log.read_bytes() == original


def test_incomplete_module_or_link0_probe_is_not_a_pass(site, monkeypatch):
    module = load_mcp_module("mcp_gaussian_input_preflight")
    monkeypatch.setattr(module, "run_remote_process", lambda **kw: {
        "stdout": "/bin/g16", "status": "completed", "exit_code": 0, "timed_out": True,
    })
    probe = module.gaussian_module_preflight_check({}, backend="remote", target="offline",
                                                   module="test", executable="g16")
    assert "module_load_failed" in probe["blockers"]
    head = module.read_gaussian_input_head({}, backend="remote", target="offline", workdir=str(site.work),
                                          input_file="water.gjf")
    assert head["status"] == "failed"
