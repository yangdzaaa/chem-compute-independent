"""Lease and receipt replay under a private evidence root, no transport."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from chem_compute_ops.project_authorization_scope import command_allowed, path_in_scope
from test_project_lease_execution import _project_lease

from chem_compute_ops import project_authorization as auth


@pytest.fixture
def lease_case(tmp_path, monkeypatch):
    _, lease, context = _project_lease(tmp_path, monkeypatch)
    return lease, dict(context, target="test-cluster", engine="vasp", operation="submit",
                       run_id="unit.run", remote_paths=["/scratch/project/job"],
                       task_path="/scratch/project/job", resources={"ntasks": 2})


@pytest.mark.parametrize("ttl", [True, 5.5, 10**64, float("inf"), -1, "invalid"])
def test_invalid_lease_duration_does_not_publish(lease_case, ttl):
    lease, args = lease_case
    with pytest.raises(auth.AuthorizationTicketRootPolicyError, match="project_lease_ttl_invalid"):
        auth.authorization_create_project_lease(dict(args, ttl_seconds=ttl, resource_budget="ntasks<=2",
                                                     walltime_budget="00:01:00", lease_id="bad"))
    assert not (Path(lease["ticket_root"]) / "bad.lease.yaml").exists()


@pytest.mark.parametrize("paths", ["/scratch/project/job", [False], [""], ["/scratch/project/.."],
                                   ["/scratch/project."], ["/scratch/project/../elsewhere"],
                                   ["/scratch/project\\child"], ["/scratch/project/\nchild"]])
def test_structured_paths_are_not_command_prose(lease_case, paths):
    _, args = lease_case
    result = auth.authorization_check_project_lease(dict(args, remote_paths=paths))
    assert result["status"] == "denied" and not result["remote_path_allowed"]


def test_directory_glob_keeps_boundaries():
    assert path_in_scope("/scratch/run/sub", "/scratch/run/*")
    assert not path_in_scope("/scratch/run-copy", "/scratch/run/*")
    assert not path_in_scope("/scratch/run/../elsewhere", "/scratch/run/*")
    assert command_allowed("stage file", ["stage *"])
    assert not command_allowed("stage-other file", ["stage *"])


@pytest.mark.parametrize("change", ["artifacts", "resources"])
def test_partial_artifact_name_or_bad_resources_do_not_pass(lease_case, change):
    _, args = lease_case
    changed = {"expected_artifacts": ["OUT"]} if change == "artifacts" else {"resources": "unparsed"}
    assert auth.authorization_check_project_lease({**args, **changed})["status"] == "denied"


def test_concurrent_repeated_run_ids_cannot_replace_the_initial_identity(lease_case):
    _, args = lease_case
    start = dict(args, event="started")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(auth.record_project_execution, (start, start)))
    assert sorted(result["status"] for result in results) == ["denied", "ok"]
    path = Path(next(result["record_path"] for result in results if result["status"] == "ok"))
    other = dict(start, task_path="/scratch/project/other", remote_paths=["/scratch/project/other"])
    assert auth.record_project_execution(other)["status"] == "denied"
    assert auth.record_project_execution(dict(other, event="completed"))["status"] == "denied"
    assert auth.record_project_execution(dict(start, event="failed"))["status"] == "ok"
    assert auth.record_project_execution(start)["status"] == "denied"
    assert [json.loads(row)["event"] for row in path.read_text().splitlines()] == ["started", "failed"]


@pytest.mark.parametrize("damage", ["duplicate", "truncated", "array", "recursive", "foreign_lease"])
def test_corrupt_log_rejects_new_writes_without_truncation(lease_case, damage):
    _, args = lease_case
    result = auth.record_project_execution(dict(args, event="started"))
    path = Path(result["record_path"])
    original = path.read_text()
    bad = {"duplicate": '{"run_id":"wrong",' + original[1:], "array": "[]\n",
           "recursive": "[" * 3000 + "]" * 3000, "truncated": original[:-5],
           "foreign_lease": json.dumps({**json.loads(original), "lease_id": "other"}) + "\n"}[damage]
    path.write_text(bad)
    for event in ("completed", "started"):
        decision = auth.record_project_execution(dict(args, event=event))
        assert decision["status"] == "denied" and path.read_text() == bad
    path.write_text(original)
    assert auth.record_project_execution(dict(args, event="completed"))["status"] == "ok"


@pytest.mark.parametrize("damage", ["engine", "project_root", "target", "remote_paths", "allowed_commands", "expiry"])
def test_cached_operation_ticket_is_revalidated_without_overwrite(lease_case, damage):
    _, args = lease_case
    request = dict(action="submit_vasp_task", engine="vasp", operation="submit", target=args["target"],
                   remote_paths=args["remote_paths"], expected_artifacts=["OUTCAR"], command_candidates=["sbatch"])
    first = auth.issue_project_operation_ticket(args, **request)
    path = Path(first["ticket_path"])
    original = path.read_bytes()
    assert auth.issue_project_operation_ticket(args, **request)["ticket_path"] == str(path)
    ticket = yaml.safe_load(original)
    if damage == "expiry":
        ticket["expires_at"] = "broken"
    elif damage in {"remote_paths", "allowed_commands"}:
        ticket[damage] = ["*"]
    else:
        ticket[damage] = "other"
    path.write_text(yaml.safe_dump(ticket))
    modified = path.read_bytes()
    denied = auth.issue_project_operation_ticket(args, **request)
    assert denied["status"] == "denied" and not denied["ticket_path"]
    assert path.read_bytes() == modified
    path.write_bytes(original)
    assert auth.issue_project_operation_ticket(args, **request)["ticket_path"] == str(path)
