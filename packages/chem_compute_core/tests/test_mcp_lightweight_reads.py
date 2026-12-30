"""Wire-size and read-only batch regressions for the unified MCP router."""

import hashlib
import json

from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    mcp_request,
    skill_example,
    start_mcp_server,
    write_minimal_vasp_input_set,
)
from jsonschema import validate


def test_skill_gamma_mesh_through_stdio(tmp_path):
    args = skill_example("chem-vasp-real-compute-runbook", "vasp_kpoints_plan")
    assert (args["server"], args["tool"]) == ("vasp", "vasp_kpoints_plan")
    write_minimal_vasp_input_set(tmp_path)
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert args["server"] in servers["servers"]
        check = "vasp_validate_input_set"
        query = dict(server=args["server"], tools=[args["tool"], check], detail="full")
        catalog = call_mcp_tool(process, "chem_compute_list_tools", query, 3)
        schemas = {item["name"]: item["inputSchema"] for item in catalog["tools"]}
        validate(args["arguments"], schemas[args["tool"]])
        reply = call_mcp_tool(process, "chem_compute_call_tool", args, 4)
        assert reply["handler_executed"] and reply["result_status"] == "ok"
        plan = reply["result"]
        assert plan["mode"] == "Gamma" and plan["mesh"] == [3, 3, 1]
        assert plan["shift"] == [0, 0, 0] and not reply["can_promote_to_success"]
        expected = dict(centering=plan["mode"], mesh=plan["mesh"], shift=plan["shift"])
        inputs = dict(workdir=str(tmp_path), expected_kpoints=expected)
        validate(inputs, schemas[check])
        request = dict(server="vasp", tool=check, arguments=inputs)
        mismatch = call_mcp_tool(process, "chem_compute_call_tool", request, 5)
        assert "kpoints_expectation_mismatch" in mismatch["result"]["problems"]
        (tmp_path / "KPOINTS").write_text(plan["content"], encoding="utf-8")
        verified = call_mcp_tool(process, "chem_compute_call_tool", request, 6)
        assert verified["result_status"] == "ok"
        assert verified["result"]["input_settings"]["kpoints"] == expected
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_embedded_script_summary_preserves_errors_arguments_and_full_receipt():
    render = load_mcp_module("mcp_results").mcp_success_call_result
    code = "# 结构\n" * 1200
    command = ["python", "-c", code, "锚点.extxyz", "POSCAR"]
    failure = dict(tool_id="ase-convert", command_preview=command, exit_code=1,
                   status="failed", blockers=["unsupported_coordinate_unit"], output_written=False)
    payload = dict(contract_version="chem.mcp.invocation.v1", result=failure, result_status="failed")
    reply = render(payload, summarize_command_preview=True)
    marker = reply.structuredContent["result"]["command_preview"][2]
    assert len(marker) < 150 and hashlib.sha256(code.encode()).hexdigest() in marker
    assert str(len(code.encode())) in marker
    assert reply.structuredContent["result"] == dict(
        failure, command_preview=["python", "-c", marker, "锚点.extxyz", "POSCAR"]
    )
    assert json.loads(reply.content[0].text) == reply.structuredContent
    assert command[2] == code
    assert render(payload, summarize_command_preview=True, full_receipt=True).structuredContent == payload
    for untouched in (
        dict(failure, tool_id="python"),
        dict(failure, command_preview=["python", "-m", code]),
        dict(failure, command_preview=["python", "-c", "print(1)"]),
    ):
        raw = dict(payload, result=untouched)
        assert render(raw, summarize_command_preview=True).structuredContent == raw


def test_bounded_reply_keeps_structure_and_removes_duplicate_text(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    payload = {"status": "ok", "tasks": [{"task_id": str(i)} for i in range(400)]}
    raw = results.mcp_success_call_result(payload)
    result = delivery.bounded_reply(raw)
    assert result.structuredContent == payload
    assert len(result.content[0].text) < 600
    assert json.loads(result.content[0].text)["full_result"] == "structuredContent"
    assert len(result.model_dump_json().encode()) < len(raw.model_dump_json().encode()) * 0.6


def test_overflow_preserves_uncertainty_and_recovers_by_path(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    payload = {"status": "partial", "task_id": "a", "job_id": "42",
               "submission_uncertain": True, "retry_permitted": False,
               "blockers": ["receipt_missing"], "logs": ["中文 🧪" * 15000],
               "values": [{"force": None, "unit": "eV/Å"}]}
    raw = results.mcp_success_call_result(payload)
    result = delivery.bounded_reply(raw)
    assert len(result.model_dump_json().encode()) <= delivery.WIRE_LIMIT
    preview = result.structuredContent
    assert preview["submission_uncertain"] and not preview["retry_permitted"]
    assert preview["blockers"] == payload["blockers"]
    request = preview["delivery"]["next_call"]["arguments"]
    value = delivery.read_result(dict(request, result_path=["values", 0]))
    assert value["value"] == payload["values"][0]
    bad = delivery.read_result(dict(request, result_path=["values", 3]))
    assert bad["status"] == "blocked"
    chunks = []
    while request:
        page = delivery.read_result(request)
        chunks.append(page["json_chunk"])
        request = page.get("next_call", {}).get("arguments")
    assert json.loads("".join(chunks)) == raw.structuredContent


def test_cached_pages_fit_wire_without_rewrapping_or_excess_calls(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    router = load_mcp_module("mcp_router_call")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    for unit in ("energy,eV ", "测量🧪", '"\\\n'):
        original = unit * 8000
        key, _ = delivery._save(delivery._json({"status": "partial", "log": original}).encode())
        args = {"result_ref": key, "result_path": ["log"]}
        chunks = []
        while args:
            wire = delivery.bounded_reply(results.mcp_success_call_result(router.chem_compute_call_tool(args)))
            assert len(wire.model_dump_json(by_alias=True).encode()) <= delivery.WIRE_LIMIT
            page = wire.structuredContent["result"]
            assert page["source_status"] == "partial" and page["result_ref"] == key
            chunks.append(page["json_chunk"])
            args = page.get("next_call", {}).get("arguments")
        assert json.loads("".join(chunks)) == original
        if unit.isascii() and unit.isprintable():
            assert len(chunks) <= 8


def test_cached_columns_avoid_full_read_and_preserve_missing_and_uncertainty(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    data = {"status": "partial", "tasks": [
        {"task_id": "one", "context": {"remote_workdir": "/a"}, "submission_uncertain": True,
         "noise": "a" * 160000},
        {"task_id": "two", "context": {}, "blockers": ["missing_task"], "noise": "b" * 160000},
    ]}
    key, _ = delivery._save(delivery._json(data).encode())
    request = dict(result_ref=key, result_path=["tasks"], fields=["context.remote_workdir"])
    reply = delivery.read_result(request)
    assert "next_call" not in reply and reply["source_status"] == "partial"
    assert reply["value"]["data"] == [
        {"task_id": "one", "context": {"remote_workdir": "/a"}, "submission_uncertain": True},
        {"task_id": "two", "context": {}, "blockers": ["missing_task"]},
    ]
    assert reply["value"]["selection"]["missing"] == ["[1].context.remote_workdir"]
    assert delivery.read_result(dict(request, fields=[]))["status"] == "blocked"
    assert delivery.read_result(dict(request, result_path=["status"]))["status"] == "blocked"
    large = dict(request, fields=["noise"])
    first = delivery.read_result(large)
    follow = first["next_call"]["arguments"]
    assert follow["fields"] == ["noise"]
    assert delivery.read_result(follow)["value_sha256"] == first["value_sha256"]
    assert "noise" not in str(delivery.read_result(request)["value"])


def test_cached_monitor_columns_keep_paths_and_force_provenance(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    workdir = "/scratch/" + "nested/" * 19
    trend = {"max_force_ev_per_ang": 0.0, "force_source": "outcar_optimizer_summary"}
    row = {"workdir": workdir, "resolved_workdir": "/other", "path_status": "mismatch", "trends": trend}
    data = {"result": {"progress": [dict(row, outcar_tail="b" * 60000)],
                       "convergence_evidence": {workdir: {"energy_ev": None}}}}
    key, _ = delivery._save(delivery._json(data).encode())
    request = dict(result_ref=key, result_path=["result"], fields=["progress.trends.max_force_ev_per_ang"])
    assert delivery.read_result(request)["value"]["data"]["progress"] == [row]
    request.update(result_path=["result", "convergence_evidence", workdir], fields=["energy_ev"])
    value = delivery.read_result(request)["value"]
    assert value["data"] == {"energy_ev": None} and not value["selection"]["missing"]


def test_cached_column_suggestions_retain_failure_evidence(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    task = {"task_id": "x", "context": {"remote_workdir": "/a", "task_family": "vasp"}}
    snapshot = {"tasks": [{"status": "unknown", "workdir": "/a"}], "deadline_exceeded": True,
                "fatal_markers": ["fatal"], "can_unlock_dependencies": False}
    for payload, expected in [
        ({"canonical_tool": "remote_vasp_monitor_snapshot", "result": snapshot}, snapshot),
        ({"task_version": "v", "task": task}, {"task": task}),
        ({"task_version": "v", "tasks": [task]}, {"tasks": [task]}),
    ]:
        raw = results.mcp_success_call_result(dict(payload, noise="b" * 30000))
        cached = delivery.bounded_reply(raw).structuredContent["delivery"]
        shortcut = cached["fields_call"]
        assert shortcut["tool"] == "chem_compute_call_tool"
        assert cached["next_call"]["arguments"] == {"result_ref": shortcut["arguments"]["result_ref"]}
        selected = delivery.read_result(shortcut["arguments"])["value"]
        assert selected["selection"]["missing"] == []
        assert selected["data"] == expected


def test_repeated_pages_reuse_one_verified_selection_and_recheck_scope(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "first"))
    body = delivery._json({"status": "partial", "tasks": ["能量" * 15000, "other"]}).encode()
    key, _ = delivery._save(body)
    file = tmp_path / "mcp-replies" / (key + ".json.gz")
    count = 0
    original = delivery.gzip.GzipFile

    def opened(*args, **kwargs):
        nonlocal count
        count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(delivery.gzip, "GzipFile", opened)
    args = {"result_ref": key, "result_path": ["tasks", 0]}
    page = delivery.read_result(args)
    follow = page["next_call"]["arguments"]
    assert delivery.read_result(follow)["value_sha256"] == page["value_sha256"]
    assert count == 1
    assert delivery.read_result(dict(args, result_path=["tasks", False]))["status"] == "blocked"
    assert delivery.read_result(dict(args, result_path=["tasks", 1]))["value"] == "other"
    with monkeypatch.context() as changed:
        changed.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "other"))
        assert delivery.read_result(follow)["status"] == "blocked"
    assert delivery.read_result(follow)["status"] == "ok"
    file.chmod(0o644)
    assert delivery.read_result(follow)["status"] == "blocked"
    file.chmod(0o600)
    file.write_bytes(b"invalid")
    assert delivery.read_result(follow)["status"] == "blocked"
    file.unlink()
    assert delivery.read_result(follow)["status"] == "blocked"


def test_large_batch_preserves_resume_offset_and_reconciliation_scope(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    ids = [f"task-{'x' * 60}-{i}" for i in range(100)]
    data = {
        "status": "partial", "failure_policy": "isolate", "retry_permitted": False,
        "progress": {"offset": 100, "processed": 100, "total": 300, "next_offset": 200,
                     "scope": "current_page", "reconcile_task_ids": [ids[-1]],
                     "incomplete_task_ids": ids, "reused_task_ids": []},
        "tasks": [{"task_id": name, "status": "uncertain",
                   "submission": {"job_id": str(1234 + i), "submission_uncertain": True,
                                  "submission_reused": False, "details": "x" * 512}}
                  for i, name in enumerate(ids)],
    }
    result = delivery.bounded_reply(results.mcp_success_call_result(data))
    assert len(result.model_dump_json(by_alias=True).encode()) <= delivery.WIRE_LIMIT
    preview = result.structuredContent
    assert preview["progress"]["next_offset"] == 200
    assert preview["progress"]["reconcile_task_ids"] == [ids[-1]]
    assert preview["progress"]["incomplete_task_ids_count"] == len(ids)
    assert preview["failure_policy"] == "isolate"
    first = preview["row_previews"]["tasks"]["rows"][0]["submission"]
    assert first["job_id"] == "1234" and first["submission_uncertain"]
    args = preview["delivery"]["next_call"]["arguments"]
    assert delivery.read_result(dict(args, result_path=["progress", "incomplete_task_ids"]))["value"] == ids


def test_array_preview_preserves_partial_recording_and_monitor_errors(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    payload = {
        "status": "submitted", "job_id": "123", "batch_is_native_slurm_array": True,
        "slurm_script": "x" * 35000, "retry_permitted": False, "next_action": "reconcile",
        "reconcile_task_ids": ["t0"], "monitor_recording_failed_task_ids": ["t1"],
        "background_monitor": {"status": "failed", "reason": "registration_error:OSError",
                               "job_ids": [f"123_{i}" for i in range(1000)]},
        "tasks": [{"task_id": "t0", "job_id": "123_0", "persistence_status": "failed"},
                  {"task_id": "t1", "job_id": "123_1", "monitor_recording_error": "OSError"}],
    }
    preview = delivery.bounded_reply(results.mcp_success_call_result(payload)).structuredContent
    assert preview["batch_is_native_slurm_array"] and not preview["retry_permitted"]
    assert preview["background_monitor"] == {"status": "failed", "reason": "registration_error:OSError"}
    assert preview["reconcile_task_ids"] == ["t0"]
    assert preview["monitor_recording_failed_task_ids"] == ["t1"]
    assert preview["row_previews"]["tasks"]["rows"] == payload["tasks"]


def test_monitor_delivery_preserves_identity_uncertainty_and_queue_scope(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    row = {
        "job_id": "1", "task_id": "x", "scheduler_state": "RUNNING",
        "progress": {"ionic_steps": 358, "max_force_ev_per_ang": 0.044315,
                     "force_source": "outcar_optimizer_summary", "force_trend": {"label": "flat"}},
        "numerical_evidence": {"active_max_force_ev_per_ang": None, "force_threshold_ev_per_ang": None,
                               "electronic_status": "unknown", "newer_force_block_incomplete": True},
        "monitor_health": {"status": "stale"}, "raw": "z" * 1024,
    }
    payload = {"status": "partial", "jobs": [dict(row, job_id=str(i)) for i in range(80)],
               "total": 102, "next_offset": 80, "issues": ["incomplete"], "page_token": "q"}
    result = delivery.bounded_reply(results.mcp_success_call_result(payload))
    assert len(result.model_dump_json().encode()) <= delivery.WIRE_LIMIT
    data = result.structuredContent
    assert "jobs" not in data and data["next_offset"] == 80
    preview = data["row_previews"]["jobs"]
    assert preview["omitted"] + len(preview["rows"]) == 80 and preview["omitted"] > 0
    assert data["issues"] == ["incomplete"] and data["total"] == 102
    first = preview["rows"][0]
    assert first["job_id"] == "0" and first["monitor_health"] == row["monitor_health"]
    assert first["numerical_evidence"] == row["numerical_evidence"]
    assert first["progress"] == row["progress"]
    snapshot = {
        "status": "partial", "deadline_exceeded": True, "queue": {"completeness": "partial"},
        "jobs": {"lookup_by_job": {"22": {"JobId": "22", "JobState": "NODE_FAIL"}}},
        "progress": [{"workdir": "/run/a", "path_status": "observed", "resolved_workdir": "/run/a",
                      "latest_outcar_iteration": "Iteration 74(   7)", "outcar_tail": "-" * 6000}],
    }
    raw = results.mcp_success_call_result({"canonical_tool": "remote_vasp_monitor_snapshot",
                                            "status": "ok", "result": snapshot})
    short = delivery.bounded_reply(raw).structuredContent["result"]
    assert short["deadline_exceeded"] and short["queue_completeness"] == "partial"
    assert short["row_previews"]["lookup_by_job"]["rows"][0]["JobState"] == "NODE_FAIL"
    progress = short["row_previews"]["progress"]["rows"][0]
    assert progress["workdir"] == "/run/a" and progress["progress"]["outcar_ionic_step"] == 74
    assert "job_id" not in progress
    assert raw.structuredContent["result"] == snapshot


def test_task_receipt_preview_keeps_the_next_action_and_does_not_mask_uncertainty(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    for action in ("prepare", "collect", "recover", "submit"):
        raw = results.mcp_success_call_result({
            "contract_version": "chem.mcp.project-facade.v1", "action": action, "status": "partial",
            "task_card": {"task_id": "sample", "stage": action, "next_action": "reconcile"},
            "submission_uncertain": True, "retry_permitted": False, "task_id": "sample",
            "task_record_ref": {"task_id": "sample"}, "details": {"tail": "z" * 8200},
        })
        data = delivery.bounded_reply(raw).structuredContent
        assert data["next_action"] == "reconcile" and data["retry_permitted"] is False
        assert data["submission_uncertain"] and data["task_record_ref"] == {"task_id": "sample"}
        assert "details" not in data and data["delivery"]["retrievable"]
        assert delivery.bounded_reply(raw, full_receipt=True).structuredContent == raw.structuredContent


def test_delivery_bound_extreme_fields_and_cache_boundaries(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    raw = results.mcp_success_call_result({"status": "x" * 30000, "logs": "🧪" * 5000})
    reply = delivery.bounded_reply(raw)
    assert len(reply.model_dump_json().encode()) <= delivery.WIRE_LIMIT
    args = reply.structuredContent["delivery"]["next_call"]["arguments"]
    bad = delivery.read_result(dict(args, result_path=["🧪" * 95] * 24))
    assert bad["blockers"] == ["invalid_result_selection"]
    for mode in ("different", ""):
        monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / mode))
        assert delivery.read_result(args)["status"] == ("ok" if not mode else "blocked")
    monkeypatch.setattr(delivery, "_MAX_DOCUMENT", 300)
    unavailable = delivery.bounded_reply(raw).structuredContent["delivery"]
    assert unavailable["storage"] == "document_too_large"
    assert unavailable["retrievable"] is False and "next_call" not in unavailable


def test_codex_budget_and_cache_read_through_two_stdio_sessions(tmp_path):
    options = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    query = {"server": "chem-compute", "detail": "input", "tools": [
        "chem_compute_project_" + action for action in ("status", "tasks", "prepare", "submit", "adopt")
    ]}

    def invoke(name, args):
        raw = mcp_request(process, {"jsonrpc": "2.0", "method": "tools/call", "id": 4,
                                    "params": {"name": name, "arguments": args}})
        reply = raw["result"]
        assert len(json.dumps(reply, separators=(",", ":"), ensure_ascii=False).encode()) <= 24576
        return reply

    process = start_mcp_server("compute", env_overrides=options)
    try:
        initialize_mcp(process, client_name="codex-mcp-client")
        catalog = mcp_request(process, {"jsonrpc": "2.0", "method": "tools/list", "id": 2})
        schemas = {row["name"]: row for row in catalog["result"]["tools"]}
        assert invoke("chem_compute_list_servers", {"compact": True})["structuredContent"]["status"] == "ok"
        listing = "chem_compute_list_tools"
        search = skill_example("chem-real-compute-orchestration", listing, case="global_query")
        validate(search, schemas[listing]["inputSchema"])
        found = invoke(listing, search)
        catalog_page = found["structuredContent"]
        validate(catalog_page, schemas[listing]["outputSchema"])
        assert catalog_page["status"] in {"ok", "partial"} and catalog_page["detail"] == "index"
        assert any(row["server"] == "remote-cluster" and row["name"] == "remote_vasp_monitor_snapshot"
                   for row in catalog_page["tools"])
        capped = invoke(listing, {"server": "vasp", "limit": 100})["structuredContent"]
        assert capped["next_call"]["arguments"]["offset"] == 32
        assert capped["tool_count"] == 32
        empty = invoke(listing, {"query": "xyzzzzzzneverfound"})["structuredContent"]
        assert empty["match_count"] == 0
        assert not invoke(empty["next_call"]["tool"], empty["next_call"]["arguments"])["isError"]
        first = invoke(listing, {"server": "vasp"})["structuredContent"]
        assert len(first["tools"]) == 16 and first["detail"] == "index"
        second = invoke(listing, first["next_call"]["arguments"])["structuredContent"]
        assert second["offset"] == 16 and first["catalog_version"] == second["catalog_version"]
        selected = skill_example("chem-real-compute-orchestration", listing, case="reuse_definition")
        loaded = invoke(listing, selected)["structuredContent"]
        assert loaded["detail"] == "input" and "inputSchema" in loaded["tools"][0]
        retained = invoke(listing, dict(selected, if_schema_version=loaded["schema_version"]))
        assert retained["structuredContent"]["not_modified"]
        assert invoke(listing, dict(selected, detail="full"))["structuredContent"]["detail"] == "full"
        wire = invoke(listing, query)
        preview = wire["structuredContent"]
        validate(preview, schemas[listing]["outputSchema"])
        assert preview["tool_count"] == 5
        assert [r["name"] for r in preview["row_previews"]["tools"]["rows"]] == query["tools"]
        follow = preview["delivery"]["next_call"]
        assert preview["delivery"]["storage"] == "local_cache"
        same = invoke(listing, dict(query, if_schema_version=preview["schema_version"]))
        assert same["structuredContent"]["not_modified"]
    finally:
        process.terminate()
        process.wait(timeout=10)
    process = start_mcp_server("compute", env_overrides=options)
    try:
        initialize_mcp(process, client_name="codex")
        args = skill_example("chem-real-compute-orchestration", follow["tool"], case="read_cached_field")
        args.update(follow["arguments"], execution_mode="assist")
        validate(args, schemas[follow["tool"]]["inputSchema"])
        loaded = invoke(follow["tool"], args)["structuredContent"]
        validate(loaded, schemas[follow["tool"]]["outputSchema"])
        assert loaded["result"]["value"] == query["tools"][0]
        columns = skill_example("chem-real-compute-orchestration", follow["tool"], case="read_cached_columns")
        columns.update(follow["arguments"])
        validate(columns, schemas[follow["tool"]]["inputSchema"])
        compact = invoke(follow["tool"], columns)["structuredContent"]["result"]["value"]
        assert [row["name"] for row in compact["data"]] == query["tools"]
        assert compact["selection"]["missing"] == []
        assert "inputSchema" not in str(compact)
        invalid = invoke(follow["tool"], dict(args, server="vasp", tool="vasp_kpoints_plan"))
        assert invalid["isError"]
        path = tmp_path / "mcp-replies" / (args["result_ref"] + ".json.gz")
        path.write_bytes(b"invalid")
        blocked = invoke(follow["tool"], args)["structuredContent"]
        assert blocked["result"]["status"] == "blocked"
    finally:
        process.terminate()
        process.wait(timeout=10)


def request():
    return {
        "server": "vasp",
        "tool": "vasp_kpoints_plan",
        "arguments": {"strategy": "gamma"},
        "fields": ["mesh", "mode"],
        "batch": [
            {"id": "a", "arguments": {"mesh": [3, 3, 1]}},
            {"id": "bad", "arguments": {"mesh": [0, 1, 1]}},
            {"id": "c", "arguments": {"mesh": [2, 2, 1]}},
        ],
    }


def test_mixed_local_batch_skill_through_stdio(tmp_path):
    from contextlib import ExitStack

    from _mcp_test_helpers import mcp_request

    args = skill_example(
        "chem-real-compute-orchestration", "chem_compute_call_tool", case="mixed-local-reads"
    )
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORITY_DB": "",
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    router = "chem_compute_call_tool"
    with ExitStack() as stack:
        process = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(process.terminate)
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert {row["server"] for row in args["batch"]} <= set(servers["servers"])
        selections = {
            "compute": [router],
            "vasp": ["vasp_kpoints_plan", "vasp_parse_oszicar"],
            "spectroscopy": ["spectroscopy_broaden_ir"],
        }
        definitions = call_mcp_tool(
            process, "chem_compute_list_tools", dict(detail="full", selections=selections), 3
        )["tools"]
        by_name = {row["name"]: row for row in definitions}
        validate(args, by_name[router]["inputSchema"])
        for row in args["batch"]:
            definition = by_name[row["tool"]]
            assert definition["local_batch"] and definition["execution_reuse_available"]
            validate(row["arguments"], definition["inputSchema"])

        def read(client, request, number):
            wire = mcp_request(client, {
                "jsonrpc": "2.0", "id": number, "method": "tools/call",
                "params": {"name": router, "arguments": request},
            })["result"]
            result = wire["structuredContent"]
            validate(result, by_name[router]["outputSchema"])
            return result, json.loads(wire["content"][0]["text"])

        path = tmp_path / "OSZICAR"
        path.write_text(" 1 F= -1.0 E0= -1.0 d E = 0.0\n")
        parse = dict(id="file", server="vasp", tool="vasp_parse_oszicar",
                     arguments={"path": str(path)})
        forbidden = dict(id="remote", server="remote-cluster", tool="remote_slurm_queue",
                         arguments={})
        cursor = dict(parse, id="cursor", arguments=dict(
            parse["arguments"], incremental=True, persistent_cursor=True,
        ))
        request = dict(args, batch=[args["batch"][0], parse, forbidden, cursor, args["batch"][1]])
        data, summary = read(process, request, 4)
        assert data["result_status"] == "partial"
        assert [row["id"] for row in data["result"]["items"]] == [
            "mesh", "file", "remote", "cursor", "trace",
        ]
        mesh, failed, refused, cursor_refused, trace = data["result"]["items"]
        assert mesh["result"]["mesh"] == [2, 2, 1]
        assert trace["result"]["point_count"] == 41
        assert not trace["stage_response"]["scientific_qualification_passed"]
        assert summary["unsuccessful_items"] == [failed, refused, cursor_refused]
        assert failed["error"]["code"] == "execution_reuse_unavailable"
        assert not any(row["handler_executed"] for row in summary["unsuccessful_items"])
        assert refused["error"]["code"] == cursor_refused["error"]["code"] == "invalid_local_batch_item"
        corrected, text = read(process, dict(
            request, batch=[parse], text_mode="full", **failed["error"]["details"]["retry_with"],
        ), 5)
        assert corrected == text
        assert corrected["result"]["items"][0]["result"]["last_free_energy"] == -1.0

        second = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(second.terminate)
        initialize_mcp(second)
        pins = {row["id"]: row["result_version"] for row in (mesh, trace)}
        changed = dict(args["batch"][0], arguments={"strategy": "gamma", "mesh": [3, 3, 1]})
        latest, summary = read(second, dict(
            args, batch=[args["batch"][1], changed], known_result_versions=pins,
        ), 7)
        kept, updated = latest["result"]["items"]
        assert kept["result_reused"] and kept["execution_reused"]
        assert kept["result"] is None and kept["run_id"] != trace["run_id"]
        assert updated["handler_executed"] and updated["result"]["mesh"] == [3, 3, 1]
        assert summary["reused_count"] == summary["execution_reused_count"] == 1


def test_parallel_domain_batch_preserves_order_and_validates_each_input():
    app = load_chem_mcp_server()
    args = dict(request(), max_workers=3)
    tool = app.build_tools("compute")["chem_compute_call_tool"]
    validate(args, tool.input_schema)
    reply = app.chem_compute_call_tool(args)
    assert reply["result"]["max_workers"] == 3
    assert [r["id"] for r in reply["result"]["items"]] == ["a", "bad", "c"]
    assert reply["result"]["unsuccessful_ids"] == ["bad"]


def test_batch_preserves_partial_results_and_isolation():
    app = load_chem_mcp_server()
    args = request()
    tool = app.build_tools("compute")["chem_compute_call_tool"]
    discovery = app.chem_compute_list_tools({
        "server": "vasp", "tool": "vasp_kpoints_plan", "detail": "input"
    })
    assert discovery["tools"][0]["local_batch"] is True
    validate(args, tool.input_schema)
    reply = app.chem_compute_call_tool(args)
    validate(reply, tool.output_schema)
    assert reply["status"] == "partial"
    assert reply["result"]["unsuccessful_ids"] == ["bad"]
    first, failed, last = reply["result"]["items"]
    assert first["result"]["mesh"] == [3, 3, 1] and first["result"]["mode"] == "Gamma"
    assert last["result"]["mesh"] == [2, 2, 1]
    assert "content" not in first["result"]
    assert failed["status"] in {"error", "failed", "blocked"}
    assert failed.get("error") or failed["result"]["problems"]
    assert not reply["can_promote_to_success"]
    assert args == request()


def test_unsafe_batch_never_dispatches(monkeypatch):
    app = load_chem_mcp_server()
    router = load_mcp_module("mcp_router_call")

    def forbidden(*args, **kwargs):
        raise AssertionError("unsafe dispatch")

    monkeypatch.setattr(router, "_dispatch_domain_call", forbidden)
    for overrides in (
        {"tool": "remote_submit_canonical_vasp_task"},
        {"server": "other"},
        {"batch": []},
        {"batch": request()["batch"] * 2},
        {"batch": [{"id": "x", "arguments": {"backend": "remote"}}]},
        {"execution_binding": {}},
    ):
        reply = app.chem_compute_call_tool({**request(), **overrides})
        assert reply["handler_executed"] is False
        assert reply["status"] == "error"


def test_selection_distinguishes_missing_and_keeps_diagnostics():
    app = load_chem_mcp_server()
    args = request()
    args.pop("batch")
    args["fields"] = ["mesh", "not_present"]
    reply = app.chem_compute_call_tool(args)
    assert reply["result"]["mesh"] == [1, 1, 1]
    assert reply["selection"]["missing"] == ["not_present"]
    assert "content" not in reply["result"]
    assert reply["result"]["status"] == "ok"
    args.pop("fields")
    assert app.chem_compute_call_tool(args)["result"]["content"]


def test_selection_keeps_zero_and_nested_warnings_without_changing_payload():
    load_chem_mcp_server()
    select = load_mcp_module("mcp_router_call")._select_fields
    raw = {"status": "ok", "warnings": ["review"], "large": [1, 2, 3],
           "stats": {"warnings": ["partial"], "value": 0, "unit": "eV", "array": [1]}}
    reply = {"result": raw, "status": "ok"}
    select(reply, ["stats.value", "stats.missing"])
    assert reply["result"]["stats"] == {"warnings": ["partial"], "value": 0, "unit": "eV"}
    assert reply["result"]["warnings"] == ["review"]
    assert reply["selection"]["missing"] == ["stats.missing"]
    assert "array" in raw["stats"]
    for payload in (dict(raw, job_id="44"), dict(raw, scheduler_accepted=True)):
        response = {"status": "ok", "result": payload}
        select(response, ["stats.value"])
        assert response["result"] == payload


def test_select_columns_preserves_identity_order_and_reports_missing_indices():
    load_chem_mcp_server()
    select = load_mcp_module("mcp_router_call")._select_fields
    jobs = [{"job_id": "7", "state": "RUNNING", "data": {"steps": 0, "extra": [2]}},
            {"job_id": "8", "state": "PENDING", "warnings": ["partial"]}]
    reply = {"status": "ok", "result": {"jobs": jobs, "job_ids": ["7", "8"]}}
    select(reply, ["jobs.state", "jobs.data.steps"])
    assert reply["result"]["jobs"] == [
        {"job_id": "7", "state": "RUNNING", "data": {"steps": 0}}, jobs[1]
    ]
    assert reply["selection"]["missing"] == ["jobs[1].data.steps"]
    assert jobs[0]["data"]["extra"] == [2]
    many = {"status": "ok", "result": {"jobs": [{"job_id": str(i)} for i in range(100)]}}
    select(many, ["jobs.data.steps"])
    assert len(many["selection"]["missing"]) == 32
    assert many["selection"]["missing_count"] == 100


def test_schema_failure_does_not_repeat_required_fields_or_echo_long_inputs():
    schema = load_mcp_module("mcp_schemas")
    spec = schema.object_schema(
        {"a": {}, "b": {}, "c": {}, "mesh": {"type": "array"}}, required=["a", "b", "c"]
    )
    errors = schema.validate_mcp_arguments(spec, {"mesh": "large input" * 1000})
    assert len(errors) == 4
    assert errors.count("arguments.a is required") == 1
    assert "arguments.mesh" in errors[-1] and "array" in errors[-1]
    assert "large input" not in errors[-1]


def test_text_fallback_is_compact_lossless_json_and_aliases_are_discoverable():
    app = load_chem_mcp_server()
    schema = load_mcp_module("mcp_schemas")
    spec = app.build_tools("compute")["chem_compute_call_tool"]
    sdk = schema.mcp_sdk_tool("compute", spec)
    assert "chem.compute/compatibilityAliases" not in sdk.meta
    assert schema.mcp_tool_discovery_row("compute", spec)["compatibility_aliases"]
    payload = {"test": ["中文", 0, False, None, "a, b: c"]}
    result = app.mcp_success_call_result(payload)
    assert result.content[0].text == json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    assert result.structuredContent == payload
