"""Adoption and cancellation exercise local records and a recording executor only."""

import json
import os
from pathlib import Path

import pytest
import yaml
from _mcp_router_helpers import load_mcp_module

pytest_plugins = ["test_project_execution_flow"]


@pytest.fixture
def historical(project, monkeypatch):
    from chem_compute_ops.project_task_store import task_directory
    from servers.authorization import authorization_create_project_lease

    host, args, _ = project
    workdir = args["remote_workdir"]
    identity = {k: args[k] for k in ("project_root", "task_id")}
    identity["execute"] = True
    requests = []

    def observe(**call):
        if call["tool_id"] == "scancel":
            requests.append(call["remote_command"])
            return {"status": "completed", "exit_code": 0, "stdout": ""}
        assert call["side_effect_level"] == "P3_remote_probe"
        if call["tool_id"] == "squeue" and "OWNER=" not in call["remote_command"]:
            return {"status": "completed", "exit_code": 0,
                    "stdout": f"WORKDIR={workdir}\n123|{workdir}\nACCOUNTING_UNAVAILABLE\n"}
        assert "OWNER=" in call["remote_command"]
        return {"status": "completed", "exit_code": 0, "stdout": (
            f"OWNER=me\nWORKDIR={workdir}\nSCHEDULER_WORKDIR={workdir}\nSOURCE=squeue\n"
            f"123|me|{workdir}|RUNNING\n"
        )}

    monkeypatch.setattr(load_mcp_module("mcp_router_catalog"), "run_remote_process", observe)
    tools = host.build_tools("compute")

    def invoke(action, **values):
        reply = host.invoke_mcp_tool(
            "compute", "chem_compute_project_" + action, tools, {**identity, **values},
            execution_mode="assist",
        )
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    def grant(**options):
        result = authorization_create_project_lease({
            **args, "engines": ["vasp"], "allowed_operations": ["cancel"],
            "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
            "ttl_seconds": 600, **options,
        })
        assert result["status"] == "ok", result
        return result["lease_path"]

    adopted = invoke("adopt", job_id="123", **{k: args[k] for k in (
        "engine", "target", "remote_root", "remote_workdir",
    )})
    assert adopted["status"] == "adopted" and not adopted["history_is_authorization"], adopted
    return invoke, grant, requests, task_directory(args)[0]


@pytest.mark.parametrize("scope", ["absent", "other_project", "operation", "engine", "target", "path",
                                    "empty_operations", "empty_engines", "partial_resources", "missing_budget",
                                    "bad_concurrency", "cycle", "corrupt_revocation",
                                    "wrong_job", "broken", "broken_discovered", "invalid_operations",
                                    "duplicate_scope", "invalid_resources", "revoked_incomplete",
                                    "expired_naive", "renamed_copy"])
def test_historical_action_scope_and_recovery(historical, scope, tmp_path):
    invoke, grant, requests, directory = historical
    request = {}
    if scope == "other_project":
        other = tmp_path / "other"
        other.mkdir()
        request["project_lease_path"] = grant(project_root=str(other))
        assert invoke("cancel")["status"] in {"blocked", "missing"}
    elif scope == "wrong_job":
        request.update(job_id="321", project_lease_path=grant())
    elif scope in {"broken", "broken_discovered", "invalid_operations", "duplicate_scope",
                   "invalid_resources", "revoked_incomplete", "expired_naive", "renamed_copy",
                   "partial_resources", "missing_budget", "bad_concurrency", "cycle", "corrupt_revocation"}:
        path = Path(grant())
        # Synthetic lease created by this test only.
        lease = yaml.safe_load(path.read_text())
        if scope in {"broken", "broken_discovered"}:
            path.write_text("authorization_type: project_lease\nallowed_operations: [")
        elif scope == "duplicate_scope":
            path.write_text("allowed_operations: [prepare]\n" + path.read_text())
        elif scope == "expired_naive":
            path.write_text(yaml.safe_dump(dict(lease, expires_at="2020-01-01T00:00:00")))
        elif scope == "renamed_copy":
            duplicate = path.with_name("backup.lease.yaml")
            duplicate.write_bytes(path.read_bytes())
            path = duplicate
        elif scope == "revoked_incomplete":
            path.with_name(path.name.removesuffix(".lease.yaml") + ".revocation.json").write_text(
                json.dumps({"lease_id": lease["authorization_id"]})
            )
        elif scope == "corrupt_revocation":
            path.with_name(path.name.removesuffix(".lease.yaml") + ".revocation.json").write_bytes(b"\xff")
        elif scope == "cycle":
            path.unlink()
            try:
                path.symlink_to(path)
            except OSError:
                pytest.skip("symlink unavailable")
        else:
            if scope == "invalid_operations":
                lease["allowed_operations"] = {"cancel": False}
            elif scope == "partial_resources":
                lease["resource_limits"] = {"max_nodes": 1}
            elif scope == "missing_budget":
                del lease["resource_budget"]
            elif scope == "bad_concurrency":
                lease["max_concurrent_nodes"] = -1
            else:
                lease["resource_limits"] = "unreadable"
            path.write_text(yaml.safe_dump(lease))
        if scope != "broken_discovered":
            request["project_lease_path"] = str(path)
    elif scope != "absent":
        change = {"operation": {"allowed_operations": ["prepare"]}, "target": {"target": "other"},
                  "empty_operations": {"allowed_operations": []}, "empty_engines": {"engines": []},
                  "engine": {"engines": ["orca"]}, "path": {"remote_root": "/scratch/other"}}
        request["project_lease_path"] = grant(**change[scope])
    response = invoke("cancel", **request)
    assert response["status"] in {"blocked", "missing", "denied"}, response
    assert not requests and not (directory / "cancel-123.reservation").exists()
    verified = grant()
    result = invoke("cancel", project_lease_path=verified)
    assert result["status"] == "cancel_requested" and not result["scheduler_terminal_confirmed"]
    repeat = invoke("cancel", project_lease_path=verified)
    assert repeat["next_action"] == "reconcile" and not repeat["retry_permitted"]
    assert len(requests) == 1 and "HISTORICAL_JOB_OWNER_MISMATCH" in requests[0]


@pytest.mark.parametrize("fault", [
    "trailing_record", "contradictory", "duplicate_status", "wrong_action", "missing_acceptance", "valid",
])
def test_reconcile_preserves_ambiguous_action_reservations(historical, fault):
    invoke, grant, requests, directory = historical
    marker = directory / "cancel-123.reservation"
    receipt = dict(job_id="123", run_id="cancel." + "a" * 32, status="pre_dispatch",
                   scheduler_request_sent=fault == "contradictory", scheduler_accepted=None)
    if fault == "wrong_action":
        receipt.update(status="queue_update_accepted", scheduler_request_sent=True, scheduler_accepted=True)
    if fault == "missing_acceptance":
        del receipt["scheduler_accepted"]
    text = json.dumps(receipt)
    if fault == "trailing_record":
        text = text.ljust(2048) + json.dumps(dict(receipt, status="dispatch_reserved"))
    elif fault == "duplicate_status":
        text = '{"status":"dispatch_reserved",' + text[1:]
    marker.write_text(text)
    result = invoke("reconcile")
    assert result["status"] not in {"error", "blocked"}, result
    if fault == "valid":
        assert not marker.exists()
    else:
        assert marker.is_file() and marker.read_text() == text
        assert result["invalid_action_receipts"] == [{"job_id": "123", "action": "cancel"}]
        assert "scheduler_action_receipt_invalid" in result["warnings"]
        blocked = invoke("cancel", project_lease_path=grant())
        assert not blocked["retry_permitted"] and blocked["next_action"] == "reconcile"
    assert not requests


@pytest.mark.parametrize("fault", [
    "wrong_id", "missing_root", "wrong_type", "invalid_root", "unreadable", "wrong_project", "replaced_link",
    "ambiguous_latest", "invalid_artifacts", "bad_expiry", "non_mapping", "broken_root",
])
def test_lease_does_not_fall_back_or_lose_project_identity(historical, fault, monkeypatch, project):
    invoke, grant, requests, _ = historical
    older = Path(grant())
    os.utime(older, (1, 1))
    path = Path(grant())
    options = {}
    if fault == "wrong_id":
        options.update(project_lease_path=str(path), lease_id="not-the-same")
    elif fault == "ambiguous_latest":
        os.utime(path, (1, 1))
    elif fault == "unreadable":
        path.write_bytes(b"\xff")
    elif fault == "non_mapping":
        path.write_text("- cancel\n")
    elif fault == "replaced_link":
        path.unlink()
        try:
            path.symlink_to(older)
        except OSError:
            pytest.skip("symlink unavailable")
    else:
        lease = yaml.safe_load(path.read_text())
        if fault == "missing_root":
            monkeypatch.chdir(project[1]["project_root"])
            del lease["project_root"]
        elif fault == "wrong_type":
            lease["authorization_type"] = "invalid"
        elif fault == "invalid_artifacts":
            lease["expected_artifacts"] = {"*": False}
        elif fault == "broken_root":
            lease["project_root"] += "\x00"
        elif fault == "bad_expiry":
            lease["expires_at"] = "invalid"
        elif fault == "wrong_project":
            lease["project_root"] = str(Path(project[1]["project_root"]).parent)
        else:
            lease["project_root"] = "relative"
        path.write_text(yaml.safe_dump(lease))
    denied = invoke("cancel", **options)
    assert denied["status"] in {"blocked", "missing", "denied"} and not requests, denied
    if fault == "ambiguous_latest":
        assert "project_lease_ambiguous" in denied["blockers"]
    assert invoke("cancel", project_lease_path=str(older))["status"] == "cancel_requested"
    assert len(requests) == 1
