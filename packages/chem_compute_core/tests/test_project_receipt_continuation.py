"""A project operation's compact SDK receipt should be usable without replaying its inputs."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from _mcp_router_helpers import load_mcp_module
from jsonschema import Draft202012Validator
from test_gaussian_molecular_prepare import linux_executor as linux_executor
from test_gaussian_molecular_prepare import setup as setup


@pytest.mark.parametrize("parse_now", [True, False])
def test_follow_staged_water_via_bounded_sdk_receipts(setup, linux_executor, monkeypatch, parse_now):
    server, args = setup
    from project_tasks import latest_task
    from servers import authorization, gaussian_submission

    source = Path(args["project_root"]) / "water.xyz"
    source.write_text("3\nWater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    args.pop("input_bundle_arguments")
    args.pop("input_file")
    args["structure_path"] = source.name
    lease = authorization.authorization_create_project_lease(dict(
        args, resource_budget="nodes<=1; ntasks<=1; mem<=1G", walltime_budget="00:01:00",
        ttl_seconds=600, engines=["gaussian"], allowed_operations=["prepare", "submit"],
    ))
    args["project_lease_path"] = lease["lease_path"]
    attempts = []

    def submit(values):
        name = values["input_file"]
        contents = (Path(values["workdir"]) / name).read_bytes()
        identity = {name: {"sha256": hashlib.sha256(contents).hexdigest(), "bytes": len(contents)}}
        if attempts:
            assert values["expected_input_identity"] == identity
        attempts.append(values["dry_run"])
        if values["dry_run"]:
            return dict(status="planned", can_submit=True, input_identity=identity)
        return dict(status="submitted", job_id="123", submission_performed=True)

    monkeypatch.setattr(gaussian_submission, "submit_gaussian_job", submit)
    monkeypatch.setattr("mcp_project_adapters.run_remote_process", linux_executor)
    tools = server.build_tools("compute")
    handler = load_mcp_module("mcp_sdk_requests")._handle_sdk_call_tool
    deliver = load_mcp_module("mcp_delivery").bounded_reply
    app = SimpleNamespace(request_context=SimpleNamespace(meta={}))

    def follow(call, **changes):
        tool = call["tool"]
        reply = deliver(anyio.run(handler, app, "compute", tools, tool, call["arguments"] | changes))
        result = reply.structuredContent
        assert not reply.isError, result
        schema = load_mcp_module("mcp_protocol")._advertise_delivery(server.mcp_sdk_tool("compute", tools[tool])).outputSchema
        if schema:
            Draft202012Validator(schema).validate(result)
        assert json.loads(reply.content[0].text).get("next_call") == result.get("next_call")
        return result

    prepared = follow(dict(tool="chem_compute_project_prepare", arguments=args))
    preview = prepared["next_call"]
    key = {k: args[k] for k in ("project_root", "task_id")}
    assert follow(dict(tool="chem_compute_project_tasks", arguments=key))["task"]["next_call"] == preview
    assert preview["tool"] == "chem_compute_project_submit"
    assert preview["arguments"]["execute"] is False
    assert set(preview["arguments"]) == {*key, "engine", "execute", "expected_input_identity"}
    assert "snapshot_path" not in json.dumps(preview)
    assert follow(preview)["status"] == "planned"
    assert attempts == [True, True] and not latest_task(args)["job_ids"]
    drift = {"input.gjf": {"sha256": "0" * 64}}
    blocked = follow(preview, expected_input_identity=drift, execute=True, background_monitor=False)
    assert "expected_input_identity_mismatch" in blocked["blockers"] and "next_call" not in blocked
    submitted = follow(preview, execute=True, background_monitor=False)
    assert submitted["job_id"] == "123"
    assert submitted["next_call"] == dict(tool="chem_compute_project_status", arguments=dict(key, execute=True))

    def observe(values):
        assert values["job_ids"] == ["123"] and values["remote_workdir"] == args["remote_workdir"]
        return dict(status="ok", scheduler_terminal_confirmed=True,
                    scheduler_observation=dict(status="completed", job_id="123"),
                    job_summary=dict(status="completed", identity="matched", next_step="check"),
                    monitor_snapshot={"result": {"transport_receipt": {"transport": "fixture"}}})

    monkeypatch.setattr(load_mcp_module("mcp_project_observation"), "chem_compute_real_run_status", observe)
    status = follow(submitted["next_call"])
    assert status["next_call"]["tool"] == "chem_compute_project_collect"
    assert status["next_call"]["arguments"]["artifact_names"] == ["input.log"]
    data = b" SCF Done:  E(RHF) =  -74.00     A.U. after  10 cycles\n Normal termination of Gaussian 16\n"

    def fetch(request):
        assert request["remote_path"] == args["remote_workdir"] + "/input.log"
        path = Path(request["local_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return dict(status="completed", local_path=str(path), resolved_remote_path=request["remote_path"])

    transfer = load_mcp_module("mcp_project_results")
    monkeypatch.setattr(transfer, "remote_transfer_get", fetch)
    monkeypatch.setattr(transfer, "remote_checksum", lambda v: dict(
        status="completed", stdout=hashlib.sha256(data).hexdigest() + "  " + v["path"] + "\n"))
    monkeypatch.setattr(transfer, "resolve_remote_transfer_source", lambda _, path, **kw: dict(status="completed", path=path))
    if parse_now:
        parsed = follow(status["next_call"])
    else:
        collected = follow(status["next_call"], parse=False, local_dir="04_分析/first")
        assert collected["status"] == "collected"

        def forbid(*args, **kwargs):
            pytest.fail("saved project log attempted remote access")

        for name in ("remote_transfer_get", "remote_checksum", "resolve_remote_transfer_source"):
            monkeypatch.setattr(transfer, name, forbid)
        opened = follow(dict(tool="chem_compute_project_tasks", arguments=key))
        analyze = opened["task"]["next_call"]
        assert analyze == collected["next_call"] and analyze["tool"] == "chem_compute_project_analyze"
        assert analyze["arguments"]["log_path"] == "04_分析/first/input.log"
        assert "collected_gaussian_log_binding_mismatch" in follow(analyze, log_path="other/input.log")["blockers"]
        parsed = follow(analyze)
        assert parsed["collection_reused"] and not parsed["collect_executed"]
        assert parsed["output_origin"] == "collected"

    assert parsed["analysis_result"]["last_scf_energy_hartree"] == -74
    assert parsed["analysis_id"] == latest_task(args)["analysis_id"]
    assert "next_call" not in parsed and attempts == [True, True, False]
    if not parse_now:
        log = Path(key["project_root"]) / analyze["arguments"]["log_path"]
        log.write_bytes(data.replace(b"-74.", b"-77."))
        changed = follow(analyze)
        assert changed["status"] == "blocked" and not changed.get("analysis_id")
        assert "output_manifest_hash_mismatch" in changed["blockers"]
        assert not latest_task(args)["analysis_id"]
        assert "collected_gaussian_log_binding_mismatch" in follow(analyze)["blockers"]


def test_only_checked_remote_inputs_offer_preview_and_custom_status_call_wins(setup, monkeypatch):
    from project_tasks import save_task_event, task_recovery_card

    server, args = setup
    key = {k: args[k] for k in ("project_root", "task_id")}
    context = dict(key, engine="vasp", backend="remote", target=args["target"],
                   remote_root=args["remote_root"], remote_workdir=args["remote_workdir"], task_family="static")
    record = dict(key, lifecycle_stage="prepared", context=context,
                  input_identity={name: {"sha256": "d" * 64, "bytes": 16}
                                  for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")})
    assert "next_call" not in task_recovery_card(record)
    record["preparation_plan"] = {field: "a" * 64 for field in ("script_sha256", "resource_plan_sha256", "input_sha256")}
    preview = task_recovery_card(record)["next_call"]
    assert preview["arguments"] == dict(key, engine="vasp", expected_input_identity=record["input_identity"], execute=False)
    stopped = dict(record, task_intent={"goal": "check", "stop_after": "prepared"})
    assert "next_call" not in task_recovery_card(stopped)

    save_task_event(context, action="submit", result=dict(status="submitted", job_id="123"))
    monkeypatch.setattr(load_mcp_module("mcp_project_observation"), "chem_compute_real_run_status",
                        lambda _: dict(status="ok", scheduler_observation=dict(status="unknown", job_id="123"),
                                       job_summary=dict(status="unknown", identity="unconfirmed", next_step="verify")))
    result = server.invoke_mcp_tool("compute", "chem_compute_project_status", server.build_tools("compute"),
                                    dict(key, execute=True, include_scheduler=True, include_progress=False))
    assert result["call_status"] == "ok", str(result.get("error"))
    payload = result["payload"]
    assert payload["task_card"]["next_call"]["tool"] == "chem_compute_project_status"
    assert payload["next_call"]["tool"] == "chem_compute_call_tool"
    assert payload["next_call"]["arguments"]["tool"] == "remote_vasp_progress"
