"""Cross-domain discovery and read-only recovery from large Codex MCP replies."""

import json

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import (
    initialize_mcp,
    instrumented_router,
    mcp_request,
    portable_test_binding,
    router_stdio_parameters,
    skill_example,
    start_mcp_server,
)
from jsonschema import Draft202012Validator

LIST = "chem_compute_list_tools"
CALL = "chem_compute_call_tool"
SKILL = "chem-real-compute-orchestration"


@pytest.fixture
def invoke(tmp_path):
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
    })
    try:
        initialize_mcp(process, client_name="codex")
        catalog = mcp_request(process, {"jsonrpc": "2.0", "method": "tools/list", "id": 2})
        tools = {item["name"]: item for item in catalog["result"]["tools"]}

        def run(name, args, *, invalid=False):
            if not invalid:
                Draft202012Validator(tools[name]["inputSchema"]).validate(args)
            reply = mcp_request(process, {
                "jsonrpc": "2.0", "method": "tools/call", "id": 3,
                "params": {"name": name, "arguments": args},
            })["result"]
            assert len(json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode()) <= 24576
            data = reply["structuredContent"]
            assert reply["isError"] == invalid
            if not invalid and "outputSchema" in tools[name]:
                Draft202012Validator(tools[name]["outputSchema"]).validate(data)
            return data

        assert {"vasp", "spectroscopy"} <= set(run("chem_compute_list_servers", {"compact": True})["servers"])
        yield run
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_selected_fields_keep_limits_without_preventing_exploratory_calls(invoke):
    tools = ["gaussian_gate_single_point", "gaussian_recovery_plan"]
    catalog = invoke(LIST, dict(server="gaussian", tools=tools, detail="full"))
    assert {item["name"] for item in catalog["tools"]} == set(tools)
    log = " Convergence failure -- run terminated.\n Error termination via Lnk1e in l502.exe\n"
    args = dict(server="gaussian", arguments={"log_text": log})
    gate = invoke(CALL, dict(args, tool=tools[0]))
    assert gate["handler_executed"] and gate["call_status"] == "ok"
    assert gate["result_status"] == "blocked" and gate["result"]["blockers"]
    plan = invoke(CALL, dict(args, tool=tools[1], fields=["options.action"]))
    assert plan["handler_executed"] and plan["call_status"] == "ok"
    assert plan["result"]["failure_class"] == "scf_convergence"
    assert plan["result"]["options"][0]["action"] == "add_scf_xqc"
    assert "route_patch" not in plan["result"]["options"][0] and "Lnk1e" not in str(plan)
    assert "provenance" not in plan["result"]
    assert plan["result"]["scientific_gate_status"] == "not_evaluated"
    assert plan["result"]["can_promote_to_claim_evidence"] is False

    screen = invoke(CALL, dict(
        server="knowledge-claim", tool="knowledge_claim_check_claim_boundary",
        arguments=dict(claim="Exploratory observation", boundary="Single calculation only"),
        fields=["boundary_ok"],
    ))
    assert screen["handler_executed"] and screen["result"]["boundary_ok"]
    assert screen["result"]["validation_scope"] == "english_keyword_screen"
    assert screen["result"]["scientifically_qualified"] is False
    assert "forbidden_finality_terms" not in screen["result"]


def test_blank_tool_selection_never_expands_the_whole_catalog(invoke):
    discover = load_mcp_module("mcp_discovery").chem_compute_list_tools
    result = discover({"server": "vasp", "tool": " "}, catalog=pytest.fail)
    assert result["error"]["code"] == "invalid_tool_selection"
    for selection in ({"tool": ""}, {"tool": "  "}, {"tools": [" "]}, {"selections": {"vasp": [" "]}}):
        args = selection if "selections" in selection else {"server": "vasp", **selection}
        rejected = invoke(LIST, args, invalid=True)
        assert rejected["error"]["code"] == "schema_validation_failed"
        assert not rejected["handler_executed"] and "delivery" not in rejected
    corrected = skill_example(SKILL, LIST, case="reuse_definition")
    assert [row["name"] for row in invoke(LIST, corrected)["tools"]] == ["vasp_kpoints_plan"]


def test_catalog_overflow_preserves_pinned_continuation_and_route(invoke):
    page = skill_example(SKILL, LIST, case="cross-domain-input-page", reference="methods.md")
    vasp = invoke(LIST, dict(server="vasp", detail="input", limit=32))
    retained = vasp["delivery"]["next_call"]["arguments"]
    fields = skill_example(SKILL, CALL, case="read_cached_columns")
    columns = invoke(CALL, dict(fields, **retained))["result"]["value"]["data"]
    held = {"vasp": {row["name"]: row["schema_version"] for row in columns}}
    first = invoke(LIST, dict(page, known_tool_versions=held))
    follow = first["next_call"]["arguments"]
    assert follow["known_tool_versions"] == held
    assert follow["catalog_version"] == first["catalog_version"]
    second = invoke(LIST, follow)
    assert second["offset"] == 32 and second["catalog_version"] == first["catalog_version"]
    assert second["reused_tools"][0]["server"] == "vasp"
    selected = invoke(CALL, dict(fields, **first["delivery"]["next_call"]["arguments"]))["result"]
    rows = selected["value"]["data"]
    assert len(rows) == 32 and all(row["call_with"] == "direct" and row["server"] == "compute" for row in rows)
    assert not selected["value"]["selection"]["missing"]
    exact = invoke(LIST, {"selections": {"compute": [rows[0]["name"]]}})
    assert exact["tools"][0]["schema_version"] == rows[0]["schema_version"]
    expired = invoke(LIST, dict(follow, catalog_version="0" * 64))
    assert expired["error"]["code"] == "catalog_version_mismatch"
    assert invoke(LIST, expired["next_call"]["arguments"])["offset"] == 0


def test_batch_failure_location_and_cached_projection_through_stdio(invoke):
    mesh, spectrum = skill_example(SKILL, CALL, case="mixed-local-reads")["batch"]
    query = {"selections": {row["server"]: [row["tool"]] for row in (mesh, spectrum)}}
    found = invoke(LIST, query)["tools"]
    for row, spec in zip((mesh, spectrum), found, strict=True):
        assert spec["local_batch"] and spec["server"] == row["server"]
        Draft202012Validator(spec["inputSchema"]).validate(row["arguments"])
    batch = [spectrum] + [dict(mesh, id=f"k{i}") for i in range(42)]
    batch[-2]["arguments"] = {"strategy": "gamma", "mesh": [0, 1, 1]}
    batch[-1]["arguments"] = {"strategy": "gamma", "mesh": "wrong"}
    reply = invoke(CALL, {"batch": batch})
    assert reply["status"] == "partial"
    assert reply["result"]["row_previews"]["items"]["omitted"] > 0
    failures = reply["result"]["failure_previews"]
    assert failures["omitted"] == 0
    blocked, invalid = failures["rows"]
    assert blocked["index"] == 41 and blocked["blockers"] == ["invalid_kpoints"]
    assert invalid["index"] == 42 and invalid["id"] == "k41"
    assert invalid["error_code"] == "schema_validation_failed"
    assert "arguments.mesh" in invalid["schema_errors"][0]
    ref = reply["delivery"]["next_call"]["arguments"]
    selected = skill_example(SKILL, CALL, case="cached-batch-mesh", reference="methods.md")
    args = dict(selected, **ref)
    result = invoke(CALL, args)["result"]
    assert result["source_status"] == "partial"
    chunks = []
    while "json_chunk" in result:
        chunks.append(result["json_chunk"])
        if "next_call" not in result:
            break
        page = invoke(CALL, result["next_call"]["arguments"])["result"]
        assert page["value_sha256"] == result["value_sha256"]
        result = page
    value = json.loads("".join(chunks)) if chunks else result["value"]
    assert [row["id"] for row in value["data"]] == [row["id"] for row in batch]
    assert value["data"][1]["result"]["mesh"] == [2, 2, 1]
    assert value["data"][0]["server"] == spectrum["server"]
    assert value["data"][0]["tool"] == spectrum["tool"]
    assert "[0].result.mesh" in value["selection"]["missing"]
    assert value["data"][-1]["handler_executed"] is False
    path = ["result", "items", len(batch)]
    missing = invoke(CALL, dict(ref, result_path=path))["result"]
    assert missing["blockers"] == ["result_path_missing"]
    assert missing["path_error"] == {"index": 2, "expected": "array_index", "length": len(batch)}
    path[-1] = invalid["index"]
    failed = invoke(CALL, dict(ref, result_path=path))["result"]["value"]
    assert failed["id"] == invalid["id"]
    fixed = invoke(CALL, {"batch": [dict(mesh, id=row["id"]) for row in failures["rows"]]})
    assert fixed["status"] == "ok" and not fixed["result"]["unsuccessful_ids"]
    assert [row["id"] for row in fixed["result"]["items"]] == ["k40", "k41"]


def test_mixed_route_schema_error_targets_the_bad_row_without_echo(invoke):
    mesh, spectrum = skill_example(SKILL, CALL, case="mixed-local-reads")["batch"]
    invalid = dict(spectrum, arguments={"project_root": "private-location"})
    del invalid["tool"]
    error = invoke(CALL, {"batch": [mesh, invalid]}, invalid=True)
    assert error["handler_executed"] is False
    assert error["error"]["details"]["schema_errors"] == ["arguments.batch[1].tool is required"]
    assert "private-location" not in str(error)
    assert invoke(CALL, {"batch": [mesh, spectrum]})["status"] == "ok"


def test_monitor_parse_failure_is_distinct_from_a_valid_empty_filter(invoke):
    example = skill_example(SKILL, "remote_node_status", case="malformed-node-fixture", reference="methods.md")
    assert example["arguments"] == {"fixture_stdout": "MALFORMED"}
    spec = invoke(LIST, {"server": example["server"], "tool": example["tool"]})["tools"][0]
    assert spec["name"] == "remote_node_status"
    valid = "cn1|idle|52|0/52/0/52|none\n"
    for args, status, parsed, business in (
        (example["arguments"], "format_error", "invalid", "failed"),
        ({"fixture_stdout": ""}, "parse_empty", "empty", "failed"),
        ({"fixture_stdout": valid + "MALFORMED"}, "parse_warning", "partial", "partial"),
        ({"fixture_stdout": valid, "nodes": ["cn9"]}, "no_nodes", "valid", "ok"),
        ({"fixture_stdout": valid}, "ok", "valid", "ok"),
    ):
        Draft202012Validator(spec["inputSchema"]).validate(args)
        reply = invoke(CALL, dict(example, arguments=args, fields=["nodes.node"]))
        assert reply["call_status"] == "ok" and reply["handler_executed"]
        assert reply["result"]["status"] == status and reply["result"]["parse_status"] == parsed
        assert reply["status"] == reply["result_status"] == business
        assert not reply["can_promote_to_success"]


@pytest.mark.parametrize(
    "tool,case,raw_status",
    [
        ("local_get_tool", "unknown-tool", "not_found"),
        ("codex_ops_check_wrapper", "missing-wrapper", "missing"),
    ],
)
def test_failed_local_lookups_keep_diagnostics_when_selecting_fields(invoke, tool, case, raw_status):
    args = skill_example(SKILL, tool, case=case, reference="methods.md")
    reply = invoke(CALL, args)
    assert reply["handler_executed"] and reply["call_status"] == "ok"
    assert reply["status"] == reply["result_status"] == "failed"
    assert "selection" not in reply
    result = reply["result"]
    assert result["status"] == raw_status
    if tool == "local_get_tool":
        assert result["tool_id"] == args["arguments"]["tool_id"]
        assert result["known_tool_count"] >= 0
    else:
        assert result["script"] == args["arguments"]["script"]
        assert result["path"].endswith(result["script"])
        assert result["exists"] is False


def test_incomplete_neb_review_keeps_blockers_through_router(invoke, tmp_path):
    args = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_task_family_check",
        case="neb_saddle", reference="workflows.md",
    )
    args["arguments"]["workdir"] = str(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES = 2\nLCLIMB = .TRUE.\n")
    reply = invoke(CALL, dict(args, fields=["workdir"]))
    assert reply["handler_executed"] and reply["call_status"] == "ok"
    assert reply["result"]["status"] == "needs_attention"
    assert "neb_image_count_or_sequence_mismatch" in reply["result"]["blockers"]
    assert reply["status"] == reply["result_status"] == "partial"
    assert not reply["can_promote_to_success"]
    assert "selection" not in reply
    args["arguments"].update(series_directories=["band-a", "band-b"], workers=2)
    series = invoke(CALL, dict(args, fields=["ready"]))
    assert series["status"] == series["result_status"] == "partial"
    assert series["result"]["ready"] == []
    assert series["result"]["retry"] == ["band-a", "band-b"]
    assert all(row["blockers"] == ["missing_or_invalid_directory"] for row in series["result"]["rows"])


def test_failed_and_uncertain_domain_results_are_not_successful():
    normalize = load_mcp_module("mcp_results").mcp_business_result_status
    for status in ("FAIL", "format_error", "invalid_configuration", "missing_input", "missing_output",
                   "persistence_failed", "permission_denied", "remote_unreachable"):
        assert normalize({"status": status}) == "failed"
    for status in ("incomplete", "uncertain", "timeout", "needs_attention"):
        assert normalize({"status": status}) == "partial"
    assert normalize({"status": "ok", "submission_uncertain": True}) == "partial"
    assert normalize({"status": "cancelled"}) == "ok"
    assert normalize({"status": "ok", "tools": []}) == "ok"
    assert normalize({"status": "ok", "optional": {"status": "missing"}}) == "ok"


def test_node_preview_retains_reported_cpu_counts_without_inference(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    rows = [
        {"node": "a", "cpu_state": "4/12/0/16", "effective_cpus": 14, "schedulable_idle_cpus": 10},
        {"node": "b", "cpu_state": "0/16/0/16", "effective_cpus": 16, "schedulable_idle_cpus": 0},
        {"node": "c", "cpu_state": "unknown", "effective_cpus": None, "schedulable_idle_cpus": None},
        {"node": "d", "cpu_state": "0/16/0/16"},
    ]
    source = {"status": "partial", "canonical_tool": "remote_node_status",
              "result": {"status": "parse_warning", "nodes": rows, "tail": "x" * 30000}}
    wire = delivery.bounded_reply(results.mcp_success_call_result(source))
    assert wire.structuredContent["result"]["row_previews"]["nodes"]["rows"] == rows
    assert len(wire.model_dump_json().encode()) <= delivery.WIRE_LIMIT


def test_node_preview_matches_cached_columns_through_stdio(invoke):
    example = skill_example(SKILL, "remote_node_status", case="malformed-node-fixture", reference="methods.md")
    assert example["tool"] == "remote_node_status"
    spec = invoke(LIST, {"server": example["server"], "tool": example["tool"]})["tools"][0]
    fixture = {"fixture_stdout": "".join(f"cn{i}|idle|52|0/52/0/52|cpu|none\n" for i in range(160))}
    Draft202012Validator(spec["inputSchema"]).validate(fixture)
    reply = invoke(CALL, dict(example, arguments=fixture))
    preview = reply["result"]["row_previews"]["nodes"]
    assert preview["rows"] and len(preview["rows"]) + preview["omitted"] == 160
    ref = reply["delivery"]["next_call"]["arguments"]
    args = skill_example(SKILL, CALL, case="cached-node-capacity", reference="methods.md")
    selected = invoke(CALL, dict(args, **ref))["result"]["value"]
    row = preview["rows"][0]
    for field in args["fields"]:
        if field in selected["data"]:
            assert row[field] == selected["data"][field]
        else:
            assert field in selected["selection"]["missing"] and field not in row


def _installed_preview(project, payload):
    # Result references are deliberately scoped to one runtime. Produce the
    # receipt in that release, then retrieve it through an ordinary MCP client.
    setup = """
import json, sys
import mcp_delivery, mcp_results
raw = mcp_results.mcp_success_call_result(json.load(sys.stdin))
print(json.dumps(mcp_delivery.bounded_reply(raw).structuredContent))
raise SystemExit(0)
"""
    with instrumented_router(router_stdio_parameters(project), setup) as proc:
        output, err = proc.communicate(json.dumps(payload).encode(), timeout=30)
        assert proc.returncode == 0, err
        return json.loads(output)


def test_cached_vasp_prepare_and_submit_keep_node_role_and_availability(invoke, tmp_path, monkeypatch):
    results = load_mcp_module("mcp_results")
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    selection = {
        "selected_nodes": ["n2", "n1", "n3"],
        "selected_nodes_role": "recommendation_only",
        "selected_node_cpu_availability": {
            "n2": "fits_idle_cpus", "n1": "queue_required", "n3": "unknown",
        },
    }
    for action, container, key in (("prepare", "prepare_stages", "submission_preflight"),
                                   ("submit", "details", "submission")):
        name = f"chem_compute_project_{action}"
        spec = invoke(LIST, {"server": "compute", "tool": name, "detail": "contract"})
        assert spec["call_with"] == "direct"
        payload = {
            "contract_version": results.PROJECT_FACADE_CONTRACT_VERSION,
            "action": action, "status": "planned", "engine": "vasp", "execution_mode": "assist",
            "execution_allowed": False, "execute_requested": False, "can_promote_to_success": False,
            "task_id": "fixture", "run_id": "plan", "task_record_ref": "chem-task://fixture",
            "warnings": ["large diagnostic" * 500],
            container: {key: {**selection, "status": "planned", "slurm_script": "not-for-preview"}},
        }
        raw = results.mcp_success_call_result(payload)
        assert raw.structuredContent[container][key] == dict(selection, status="planned")
        assert "slurm_script" in results.mcp_success_call_result(
            payload, full_receipt=True
        ).structuredContent[container][key]
        preview = delivery.bounded_reply(raw).structuredContent
        if portable_test_binding():
            source_ref = preview["delivery"]["next_call"]["arguments"]
            blocked = invoke(CALL, source_ref)["result"]
            assert blocked["blockers"] == ["result_ref_integrity_failed"]
            preview = _installed_preview(tmp_path, payload)
        ref = preview["delivery"]["next_call"]["arguments"]
        args = skill_example(SKILL, CALL, case=f"cached-{action}-nodes", reference="methods.md")
        read = invoke(CALL, dict(args, **ref))["result"]
        assert read["source_status"] == "planned"
        assert not read["value"]["selection"]["missing"]
        assert read["value"]["data"] == dict(selection, status="planned")
        assert not read["can_promote_to_success"]


@pytest.mark.parametrize("role", ["recommendation_only", "reviewed_script_nodelist", "scheduler_selected"])
def test_short_vasp_submit_receipt_preserves_only_reported_node_facts(role):
    results = load_mcp_module("mcp_results")
    schemas = load_mcp_module("mcp_schemas")
    selection = {"selected_nodes": [] if role == "scheduler_selected" else ["n1"],
                 "selected_nodes_role": role}
    if role == "recommendation_only":
        selection["selected_node_cpu_availability"] = {"n1": "unknown"}
    payload = {
        "contract_version": results.PROJECT_FACADE_CONTRACT_VERSION,
        "action": "submit", "status": "submitted", "engine": "vasp", "execution_mode": "reproducible",
        "task_id": "fixture", "job_id": "17", "details": {"submission": selection},
    }
    compact = results.mcp_success_call_result(payload).structuredContent
    assert compact == dict(selection, status="submitted", task_id="fixture", job_id="17")
    Draft202012Validator(schemas.project_facade_output_schema(compact_submit=True)).validate(compact)
    reused = results.mcp_success_call_result(dict(payload, status="already_running")).structuredContent
    assert reused == dict(compact, status="already_running")
    preview = dict(payload, status="already_running", source_mode="preview", submission_reused=True,
                   can_submit=False, submit_executed=False, retry_permitted=False, next_action="monitor")
    short = results.mcp_success_call_result(preview).structuredContent
    assert short["submission_reused"] and short["source_mode"] == "preview"
    assert short["can_submit"] is short["submit_executed"] is short["retry_permitted"] is False
    assert short["next_action"] == "monitor"
    Draft202012Validator(schemas.project_facade_output_schema(compact_submit=True)).validate(short)
    failed = results.mcp_success_call_result(
        dict(payload, persistence_status="failed", next_action="reconcile", retry_permitted=False)
    ).structuredContent
    assert failed["retry_permitted"] is False and failed["next_action"] == "reconcile"
    assert failed["selected_nodes_role"] == role and failed["job_id"] == "17"
    legacy = results.mcp_success_call_result(dict(payload, details={})).structuredContent
    assert legacy == {"status": "submitted", "task_id": "fixture", "job_id": "17"}


def test_full_examples_match_effective_schema_and_summary_advertises_batch(invoke):
    query = {"server": "compute", "tools": ["chem_compute_project_cancel", "chem_compute_list_servers"]}
    cancel, servers = invoke(LIST, dict(query, detail="full"))["tools"]
    assert servers["examples"]
    for item in (cancel, servers):
        for example in item["examples"]:
            Draft202012Validator(item["inputSchema"]).validate(example)
    local = {"server": "vasp", "tool": "vasp_kpoints_plan"}
    for mode in ("assist", "controlled"):
        summary = invoke(LIST, dict(local, execution_mode=mode, detail="summary"))["tools"][0]
        assert summary["local_batch"]
        assert bool(summary.get("execution_reuse_available")) == (mode == "assist")
    denied = invoke(CALL, {"server": "vasp", "tool": "vasp_input_bundle_compile",
                           "execution_mode": "controlled", "arguments": {}})
    assert not denied["handler_executed"]
    assert denied["error"]["code"] == "decision_authority_required"


def test_discovery_mode_survives_stdio_paging_and_recovery(invoke):
    for mode in ("controlled", "reproducible"):
        args = {"query": "vasp", "execution_mode": mode, "limit": 2}
        first = invoke(LIST, args)
        assert first["execution_mode"] == mode
        cursor = first["next_call"]["arguments"]
        second = invoke(LIST, cursor)
        assert second["execution_mode"] == mode and second["offset"] == 2
        assert second["catalog_version"] == first["catalog_version"]
        for broken in (dict(cursor, offset=10000), dict(cursor, catalog_version="0" * 64)):
            retry = invoke(LIST, broken)["next_call"]["arguments"]
            resumed = invoke(LIST, retry)
            assert resumed["execution_mode"] == mode and resumed["offset"] == 0
        spec = invoke(LIST, dict(server="compute", tool=LIST, execution_mode=mode))["tools"][0]
        assert spec["inputSchema"]["properties"]["execution_mode"]["default"] == mode


def test_large_schema_failure_retains_actionable_locations_and_full_errors(invoke):
    wrong = {f"unexpected_{i}": i for i in range(8)}
    reply = invoke(CALL, {"batch": [wrong] * 100}, invalid=True)
    assert reply["error"]["code"] == "schema_validation_failed"
    assert not reply["handler_executed"]
    details = reply["error"]["details"]
    assert "arguments.batch[0]" in details["schema_errors"][0]
    assert details["schema_error_count"] > len(details["schema_errors"])
    ref = reply["delivery"]["next_call"]["arguments"]
    path = ["error", "details", "schema_errors", details["schema_error_count"] - 1]
    last = invoke(CALL, dict(ref, result_path=path))["result"]["value"]
    assert "arguments.batch[99]" in last


def test_ambiguous_and_single_route_errors_do_not_echo_inputs(invoke):
    mesh, _ = skill_example(SKILL, CALL, case="mixed-local-reads")["batch"]
    request = {"server": mesh["server"], "tool": mesh["tool"], "batch": [mesh]}
    rejected = invoke(CALL, request, invalid=True)
    assert set(rejected["error"]["details"]["schema_errors"]) == {
        "arguments.batch[0].server is not allowed", "arguments.batch[0].tool is not allowed",
    }
    schema = load_mcp_module("mcp_schemas")
    spec = {"type": "object", "oneOf": [{"required": ["a"]}, {"required": ["b"]}]}
    errors = schema.validate_mcp_arguments(spec, {"a": "private", "b": 1})
    assert len(errors) == 1 and "a or b" in errors[0] and "private" not in errors[0]
    spec = {"type": "object", "patternProperties": {"^item": {}}, "additionalProperties": False}
    errors = schema.validate_mcp_arguments(spec, {"item1": "ok", "extra": "wrong"})
    assert errors == ["arguments.extra is not allowed"]
    errors = schema.validate_mcp_arguments({"items": {"type": "string"}}, list(range(12)))
    assert errors[2].startswith("arguments[2]") and errors[-1].startswith("arguments[11]")


def test_validation_expected_fields_match_the_displayed_mode():
    registry = load_mcp_module("mcp_tool_registry")
    dispatch = load_mcp_module("mcp_invocation")
    tools = registry.build_tools("vasp")
    name = "vasp_input_bundle_compile"
    response = dispatch.invoke_mcp_tool("vasp", name, tools, {}, execution_mode="controlled")
    assert not response["handler_executed"]
    assert "decision_context" in response["error"]["expected_fields"]


def test_catalog_matches_reused_for_pages_only_within_same_index(monkeypatch, tmp_path):
    discovery = load_mcp_module("mcp_discovery")
    registry = load_mcp_module("mcp_tool_registry")
    calls = []
    original = discovery._matching_descriptions

    def match(*args):
        calls.append(args[1:])
        return original(*args)

    names = ["vasp_kpoints_plan", "vasp_validate_input_set"]

    def catalog(server):
        return {name: registry.ToolSpec(name=name, description="test", input_schema={},
                                        handler=lambda _: {}) for name in names}

    def lookup(args):
        return discovery.chem_compute_list_tools(args, catalog=catalog)

    monkeypatch.setattr(discovery, "_matching_descriptions", match)
    request = {"server": "vasp", "query": "test", "limit": 1}
    first = lookup(request)
    cursor = first["next_call"]["arguments"]
    assert lookup(cursor)["tools"][0]["name"] == names[1]
    assert len(calls) == 1
    assert lookup(dict(request, stage="prepare"))["match_count"] == 2
    assert lookup(dict(request, query="other"))["match_count"] == 0
    assert len(calls) == 3
    names.pop()
    stale = lookup(dict(cursor, refresh=True))
    assert stale["error"]["code"] == "catalog_version_mismatch"
    assert lookup(stale["next_call"]["arguments"])["match_count"] == 1
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "elsewhere"))
    names.clear()
    assert lookup(request)["match_count"] == 0


def test_small_projection_reuses_verified_selection_and_detects_damage(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    body = {"status": "ok", "items": [{"id": "one", "result_reused": True,
            "result_version": "a" * 64, "result": None}], "noise": "x" * 30000}
    key, _ = delivery._save(delivery._json(body).encode())
    request = dict(result_ref=key, fields=["items.result"])
    calls = []
    original = delivery._select

    def count(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(delivery, "_select", count)
    first = delivery.read_result(request)["value"]
    first["data"]["items"].clear()
    second = delivery.read_result(request)["value"]
    assert len(calls) == 1
    assert second["data"]["items"] == body["items"]
    assert delivery.read_result(dict(request, fields=["other"]))["value"]["selection"]["missing"] == ["other"]
    assert len(calls) == 2
    (tmp_path / "mcp-replies" / (key + ".json.gz")).write_bytes(b"broken")
    assert delivery.read_result(request)["status"] == "blocked"
