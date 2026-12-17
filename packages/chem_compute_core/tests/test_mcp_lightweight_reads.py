"""Wire-size and read-only batch regressions for the unified MCP router."""

import json

from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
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
