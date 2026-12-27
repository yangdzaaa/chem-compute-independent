"""Lease and receipt replay under a private evidence root, no transport."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from chem_compute_ops.project_authorization_scope import command_allowed, path_in_scope
from test_project_lease_execution import _project_lease

from chem_compute_ops import project_authorization as auth


def _lease_case(tmp_path, monkeypatch):
    _, lease, context = _project_lease(tmp_path, monkeypatch)
    return lease, dict(context, target="test-cluster", engine="vasp", operation="submit",
                       run_id="unit.run", remote_paths=["/scratch/project/job"],
                       task_path="/scratch/project/job", resources={"ntasks": 2})


@pytest.fixture
def lease_case(tmp_path, monkeypatch):
    return _lease_case(tmp_path, monkeypatch)


@pytest.mark.parametrize("ttl", [True, 5.5, 10**64, float("inf"), -1, "invalid"])
def test_invalid_lease_duration_does_not_publish(lease_case, ttl):
    lease, args = lease_case
    with pytest.raises(auth.AuthorizationTicketRootPolicyError, match="project_lease_ttl_invalid"):
        auth.authorization_create_project_lease(dict(args, ttl_seconds=ttl, resource_budget="ntasks<=2",
                                                     walltime_budget="00:01:00", lease_id="bad"))
    assert not (Path(lease["ticket_root"]) / "bad.lease.yaml").exists()


def test_project_end_must_be_a_valid_date(lease_case):
    lease, args = lease_case
    with pytest.raises(auth.AuthorizationTicketRootPolicyError, match="project_lease_end_invalid"):
        auth.authorization_create_project_lease(dict(
            args, project_end_at="2027-02-31T00:00:00Z", resource_budget="ntasks<=2",
            walltime_budget="00:01:00", lease_id="invalid_end",
        ))
    assert not (Path(lease["ticket_root"]) / "invalid_end.lease.yaml").exists()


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


@pytest.mark.parametrize("damage", ["duplicate", "truncated", "array", "recursive", "foreign_lease", "two_starts"])
def test_corrupt_log_rejects_new_writes_without_truncation(lease_case, damage):
    _, args = lease_case
    result = auth.record_project_execution(dict(args, event="started"))
    path = Path(result["record_path"])
    original = path.read_text()
    bad = {"duplicate": '{"run_id":"wrong",' + original[1:], "array": "[]\n",
           "recursive": "[" * 20000 + "]" * 20000, "truncated": original[:-5], "two_starts": original * 2,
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


@pytest.mark.parametrize("damage", ["workdir", "receipt_path", "zero_job", "bool_exit", "string_array", "id_missing"])
def test_fallback_receipt_cannot_bind_a_different_directory_or_invalid_job(tmp_path, monkeypatch, damage):
    from test_project_mcp_misc import _build_vasp_lease_ticket

    authorization, _, _, request = _build_vasp_lease_ticket(tmp_path, monkeypatch)
    nested = request["job_receipt"]
    if damage == "workdir":
        request["remote_workdir"] += "."
    elif damage == "receipt_path":
        nested["workdir"] += "."
    elif damage == "zero_job":
        request["job_id"] = nested["job_id"] = "0"
    elif damage == "bool_exit":
        request["return_code"] = False
    elif damage == "string_array":
        request["job_ids"] = request.pop("job_id")
        nested["job_ids"] = nested.pop("job_id")
    else:
        nested.pop("job_id")
        request.pop("job_id")
    denied = authorization.authorization_record_execution(request)
    assert denied["status"] == "denied" and denied["blockers"]
    assert not Path(request["ticket_path"]).with_suffix(".execution.jsonl").exists()


def test_legacy_top_level_job_id_can_supply_missing_duplicate(tmp_path, monkeypatch):
    from test_project_mcp_misc import _build_vasp_lease_ticket

    authorization, _, _, request = _build_vasp_lease_ticket(tmp_path, monkeypatch)
    request["job_receipt"].pop("job_id")
    result = authorization.authorization_record_execution(request)
    assert result["status"] == "ok" and result["record"]["job_id"] == request["job_id"]


@pytest.mark.parametrize("fallback", [False, True])
def test_directory_cannot_act_as_a_log(tmp_path, monkeypatch, fallback):
    if fallback:
        from test_project_mcp_misc import _build_vasp_lease_ticket

        authorization, _, _, args = _build_vasp_lease_ticket(tmp_path, monkeypatch)
        record = authorization.authorization_record_execution
    else:
        _, args = _lease_case(tmp_path, monkeypatch)
        args["event"] = "started"
        record = auth.record_project_execution
    result = record(args)
    assert result["status"] == "ok"
    path = Path(result["record_path"])
    assert path.resolve().is_relative_to(tmp_path.resolve())
    saved = path.with_suffix(".original")
    path.rename(saved)
    path.mkdir()
    denied = record(args)
    assert denied["status"] == "denied" and path.is_dir()
    assert denied["blockers"] == ["execution_record_invalid" if fallback else "project_execution_log_not_regular"]
    if fallback:
        path.rmdir()
        path.write_text('{"run_id":')
        assert record(args)["blockers"] == ["execution_record_invalid"]
        assert path.read_text() == '{"run_id":'
        saved.replace(path)
        assert record(args)["record"] == result["record"]


@pytest.mark.parametrize("change", ["bad_encoding", "other_ticket", "job_conflict", "repeat"])
def test_ticket_only_fallback_replay_is_bound_to_its_original_record(tmp_path, monkeypatch, change):
    from test_project_mcp_misc import _build_vasp_lease_ticket

    authorization, _, _, request = _build_vasp_lease_ticket(tmp_path, monkeypatch)
    record = authorization.authorization_record_execution
    first = record(request)
    path = Path(first["record_path"])
    assert path.resolve().is_relative_to(tmp_path.resolve()) and first["status"] == "ok"
    original = path.read_bytes()
    if change == "bad_encoding":
        path.write_bytes(original + b"\xff\n")
    if change == "other_ticket":
        path.write_text(json.dumps(dict(first["record"], run_id="another", ticket_path="foreign")) + "\n")
    if change == "job_conflict":
        request["job_id"] = request["job_receipt"]["job_id"] = "44724"
    snapshot = path.read_bytes()
    again = record(request)
    assert path.read_bytes() == snapshot
    if change == "repeat":
        assert again["status"] == "ok" and again["record"] == first["record"]
    else:
        assert again["status"] == "denied"
        assert again["blockers"] == [
            "execution_record_run_id_conflict" if change == "job_conflict" else "execution_record_invalid"
        ]


def test_fallback_replay_via_source_mcp_is_record_only(tmp_path, monkeypatch):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from jsonschema import validate
    from test_project_mcp_misc import _build_vasp_lease_ticket

    _, _, _, request = _build_vasp_lease_ticket(tmp_path, monkeypatch)
    query = dict(server="authorization", tool="authorization_record_execution")
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": request["project_root"],
        "CHEM_COMPUTE_EVIDENCE_ROOT": request["evidence_root"],
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_COMMAND_SSH": str(tmp_path / "disabled"),
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        schema = call_mcp_tool(server, "chem_compute_list_tools", {**query, "detail": "full"}, 1)
        validate(request, schema["tools"][0]["inputSchema"])

        def replay(seq):
            return call_mcp_tool(server, "chem_compute_call_tool", {**query, "arguments": request}, seq)["result"]

        first = replay(2)
        assert first["status"] == "ok", first
        path = Path(first["record_path"])
        assert path.resolve().is_relative_to(tmp_path.resolve())
        original = path.read_bytes()
        assert replay(3)["status"] == "ok" and path.read_bytes() == original
        request["job_id"] = request["job_receipt"]["job_id"] = "44724"
        conflict = replay(4)
        assert conflict["status"] == "denied" and "execution_record_run_id_conflict" in conflict["blockers"]
        assert path.read_bytes() == original


@pytest.mark.parametrize("damage", ["expiry", "naive_expiry", "missing_expiry", "scalar_commands", "scalar_paths"])
def test_damaged_file_ticket_cannot_authorize_operations(lease_case, damage):
    _, args = lease_case
    issued = auth.authorization_create_ticket(dict(
        args, operator="fixture", purpose="test", resource_budget="nodes<=1", walltime_budget="00:02:00",
        allowed_commands=["test"], stop_condition="stop on mismatch",
    ))
    path = Path(issued["ticket_path"])
    ticket = issued["ticket"]
    if damage == "scalar_commands":
        ticket["allowed_commands"] = "*"
    elif damage == "scalar_paths":
        ticket["remote_paths"] = "/scratch/project"
    elif damage == "missing_expiry":
        ticket.pop("expires_at")
    else:
        ticket["expires_at"] = "broken" if damage == "expiry" else "2099-01-01T00:00:00"
    path.write_text(yaml.safe_dump(ticket))
    checked = auth.validate_authorization_ticket_scope(
        ticket_path=str(path), target=args["target"], command_candidates=["test"],
        remote_paths=args["remote_paths"] if damage == "scalar_paths" else [],
    )
    assert checked["status"] == "denied" and checked["blockers"]
    if damage == "scalar_paths":
        assert "authorization_remote_path_scope_missing" in checked["blockers"]
