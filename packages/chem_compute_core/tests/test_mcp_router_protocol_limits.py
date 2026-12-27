"""Check real source stdio against synthetic home directories and offline scheduler frames."""
import json
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module, router_monitor_frame
from _mcp_test_helpers import initialize_mcp, mcp_request, skill_example, start_mcp_server
from jsonschema import Draft202012Validator

SKILL = "chem-real-compute-orchestration"
LIST = "chem_compute_list_tools"
CALL = "chem_compute_call_tool"


@pytest.fixture
def client(tmp_path, request):
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home), "USERPROFILE": str(home), "CODEX_HOME": str(home / ".codex"),
        "PATH": str(home), "CHEM_COMPUTE_SHARED_SKILLS_ROOT": getattr(request, "param", str(home / "shared")),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORITY_DB": "", "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    with start_mcp_server("compute", env_overrides=env) as process:
        try:
            assert "result" in initialize_mcp(process, client_name="codex")
            tools = mcp_request(process, dict(jsonrpc="2.0", id=2, method="tools/list"))
            specs = {t["name"]: t for t in tools["result"]["tools"]}
            sequence = 2

            def call(name, arguments, *, invalid=False, with_text=False):
                nonlocal sequence
                sequence += 1
                if not invalid:
                    Draft202012Validator(specs[name]["inputSchema"]).validate(arguments)
                raw = mcp_request(process, {
                    "jsonrpc": "2.0", "method": "tools/call", "id": sequence,
                    "params": {"name": name, "arguments": arguments},
                })["result"]
                assert raw["isError"] is invalid, raw.get("structuredContent")
                payload = raw["structuredContent"]
                if not invalid and specs[name].get("outputSchema"):
                    Draft202012Validator(specs[name]["outputSchema"]).validate(payload)
                if with_text:
                    return payload, json.loads(raw["content"][0]["text"])
                return payload

            assert "codex-ops" in call("chem_compute_list_servers", {"compact": True})["servers"]
            yield call
        finally:
            process.stdin.close()
            process.wait(timeout=15)


def _domain(call, server, tool):
    spec, = call(LIST, dict(server=server, tool=tool, detail="input"))["tools"]
    assert spec["name"] == tool
    schema = Draft202012Validator(spec["inputSchema"])

    def invoke(inputs, **options):
        schema.validate(inputs)
        if server == "remote-cluster":
            assert "fixture_stdout" in inputs and "target" not in inputs
        return call(CALL, dict(server=server, tool=tool, arguments=inputs, **options))
    return invoke


def test_toml_server_list_treats_comments_and_multiline_text_as_data(client, tmp_path):
    config = tmp_path / "home/.codex/config.toml"
    config.parent.mkdir()
    config.write_text(
        'notes = """fixture\n[mcp_servers.private-value]\n"""\n'
        '[mcp_servers.real] # enabled\ncommand="hidden"\n'
        '[mcp_servers.real.env]\nDATA="hidden"\n'
        '[mcp_servers."local.tools"]\ncommand = "hidden"\n'
        '[mcp_servers.other.http_headers]\nTOKEN="hidden"\n',
        encoding="utf-8",
    )
    query = _domain(client, "codex-ops", "codex_ops_list_mcp_config")
    result = query({})["result"]
    assert "private-value" not in str(result) and "hidden" not in str(result)
    assert result["servers"] == ["real", "local.tools", "other"] and result["server_count"] == 3
    config.write_text('[mcp_servers.valid]\nkey = "invalid', encoding="utf-8")
    bad = query({})
    assert bad["result_status"] == "failed" and bad["result"]["status"] == "format_error"
    assert bad["result"]["servers"] == []
    config.write_text("[mcp_servers.valid]\n", encoding="utf-8")
    assert query({})["result"]["servers"] == ["valid"]


@pytest.mark.parametrize("client", [""], indirect=True)
def test_default_skill_search_finds_the_documented_orchestration_entry(client):
    listing = _domain(client, "codex-ops", "codex_ops_list_skills")
    result = listing({"filter": SKILL, "limit": 1})["result"]
    entry, = result["skills"]
    assert entry["name"] == SKILL
    assert Path(entry["path"]).parts[-2:] == (SKILL, "SKILL.md")


def test_skill_filter_skips_broken_aliases_and_counts_only_unique_files(client, tmp_path):
    skills = tmp_path / "home/.codex/skills"
    for folder in ("skip", "matched", "matched-broken", "matched-link"):
        (skills / folder).mkdir(parents=True)
    for name in ("skip", "matched"):
        (skills / name / "SKILL.md").write_text("# Synthetic", encoding="utf-8")
    (skills / "matched-broken/SKILL.md").symlink_to(skills / "absent")
    (skills / "matched-link/SKILL.md").symlink_to(skills / "matched/SKILL.md")
    query = _domain(client, "codex-ops", "codex_ops_list_skills")
    result = query({"filter": "MATCHED", "limit": 1})["result"]
    assert len(result["skills"]) == 1 and not result["truncated"]
    assert result["skills"][0]["name"] in {"matched", "matched-link"}
    assert not query({"filter": "__nonexistent__", "limit": 500})["result"]["skills"]


def test_directory_is_not_a_codex_wrapper(client, tmp_path):
    root = tmp_path / "home/.codex/mcp"
    root.mkdir(parents=True)
    query = _domain(client, "codex-ops", "codex_ops_check_wrapper")
    directory = query({"script": "."})
    assert directory["result_status"] == "failed" and not directory["result"]["exists"]
    assert directory["result"]["size"] is None
    (root / "wrapper").write_bytes(b"sample")
    assert query({"script": "wrapper"})["result"]["size"] == 6
    outside = tmp_path / "home/.codex/unrelated"
    outside.write_bytes(b"fixture")
    (root / "link-outside").symlink_to(outside)
    for name in ("../unrelated", "link-outside"):
        invalid = query({"script": name})
        assert invalid["result_status"] == "failed" and invalid["result"]["status"] == "invalid"
        assert invalid["result"]["size"] is None
    example = skill_example(SKILL, "codex_ops_check_wrapper", case="missing-wrapper", reference="methods.md")
    missing = client(CALL, example)
    assert missing["result_status"] == "failed" and missing["result"]["script"] == example["arguments"]["script"]


def test_job_array_projection_preserves_identity_and_partial_lookup_evidence(client):
    args = skill_example(SKILL, "remote_job_detail")
    assert args["arguments"] == {"job_ids": ["123_0", "123_1"]}
    fixture = "JobId=124 ArrayJobId=123 ArrayTaskId=0 JobState=RUNNING WorkDir=/fixture/0"
    detail = _domain(client, "remote-cluster", args["tool"])
    partial = detail(dict(args["arguments"], fixture_stdout=fixture), fields=["jobs.JobState"])
    assert partial["result_status"] == "partial"
    result = partial["result"]
    assert result["scheduler_timezone"] == "site_local" and result["missing_job_ids"] == ["123_1"]
    assert result["failed_by_job"]["123_1"]["primary"]["status"] == "fixture"
    assert result["execution"]["status"] == "partial_ok"
    job, = result["jobs"]
    assert (job["JobId"], job["SchedulerJobId"], job["ArrayJobId"], job["ArrayTaskId"]) == (
        "123_0", "124", "123", "0",
    )
    complete = detail({"job_ids": ["123_0"], "fixture_stdout": fixture}, fields=["jobs.JobState"])
    assert complete["result_status"] == "ok" and complete["result"]["jobs"] == [job]


def test_force_selection_keeps_path_and_source_on_first_read(client):
    directory = "/fixture/1"
    progress = (
        "__CHEM_TASK__|/fixture/1\n__CHEM_FILE__|/fixture/1/OUTCAR|128\n"
        "__CHEM_TAIL__|OUTCAR\n FORCES: max atom, RMS = 0.234 0.01\n__CHEM_ENDTAIL__\n"
        "__CHEM_FORCE_SUMMARY__|FORCES: max atom, RMS = 0.234 0.01\n"
    )
    frames = (
        router_monitor_frame(source="queue", payload="1|c|v|u|RUNNING|0|1|cn1|/fixture/1|")
        + router_monitor_frame(source="nodes", payload="cn1|idle|52|0/52/0/52|c")
        + router_monitor_frame(source="partitions", payload="PartitionName=c Nodes=cn1 State=UP")
        + router_monitor_frame(source="scontrol", key="1", payload="JobId=1 JobState=RUNNING WorkDir=/fixture/1")
        + router_monitor_frame(
            source="sacct", key="1",
            payload="JobID|JobName|State|ExitCode|NodeList|WorkDir\n1|v|RUNNING|0:0|cn1|/fixture/1",
        )
        + router_monitor_frame(source="progress", key=directory, payload=progress)
        + router_monitor_frame(source="images", key=directory)
    )
    query = _domain(client, "remote-cluster", "remote_vasp_monitor_snapshot")
    values = dict(remote_root="/fixture", job_ids=["1"], workdirs=[directory], fixture_stdout=frames)
    reply = query(values)
    assert reply["result_status"] == "ok", str(reply["result"])[:600]
    if "progress" in reply["result"]:
        original = reply["result"]["progress"][0]
    else:
        ref = reply["delivery"]["next_call"]["arguments"]["result_ref"]
        original = client(CALL, dict(result_ref=ref, result_path=["result", "progress", 0]))["result"]["value"]
    assert original["trends"]["force_source"] == "outcar_optimizer_summary"
    narrow = query(values, fields=["progress.trends.max_force_ev_per_ang"])
    row, = narrow["result"]["progress"]
    assert row["trends"]["max_force_ev_per_ang"] == pytest.approx(0.234)
    assert row["workdir"] == directory
    assert row["trends"]["force_source"] == original["trends"]["force_source"]
    assert "outcar_tail" not in row and not narrow["can_promote_to_success"]


def test_batch_missing_fields_are_capped_without_losing_the_total(client):
    params = skill_example("chem-vasp-real-compute-runbook", "vasp_kpoints_plan")
    plan = _domain(client, params["server"], params["tool"])
    reply = plan(
        params["arguments"], batch=[{"id": "mesh", "arguments": {}}],
        fields=["mesh.absent" + str(index) for index in range(16)], decision_context={},
    )
    row, = reply["result"]["items"]
    assert reply["result_status"] == "ok" and row["id"] == "mesh"
    assert len(row["missing_fields"]) == 32 and row["missing_count"] == 48
    assert row["missing_fields"][0] == "mesh[0].absent0"
    corrected = plan(params["arguments"], batch=[{"id": "mesh", "arguments": {}}], fields=["mesh"])
    assert corrected["result"]["items"][0]["result"]["mesh"] == [3, 3, 1]


def test_invalid_modes_and_absent_results_do_not_dispatch():
    router = load_mcp_module("mcp_router_call")
    lookup = dict(server="vasp", tool="vasp_kpoints_plan", execution_mode="unsupported")
    single = router.chem_compute_call_tool(lookup)
    assert single["error"]["code"] == "invalid_execution_mode" and not single["handler_executed"]
    router._select_fields(single, ["mesh"])
    empty = {"status": "ok", "result": None}
    router._select_fields(empty, ["mesh"])
    assert "selection" not in empty
    batch = router.chem_compute_call_tool(dict(lookup, batch=[{"id": "mesh", "arguments": {}}]))
    assert batch["error"] == single["error"] and not batch["handler_executed"]


@pytest.mark.parametrize("engine", ["vasp", "gaussian"])
def test_parameter_gate_reports_missing_evidence_and_recovers_without_qualification(client, engine):
    tool = engine + "_parameter_reason_coverage"
    query = _domain(client, engine, tool)
    if engine == "gaussian":
        example = skill_example("chem-gaussian-real-compute-runbook", tool, case="irc_options")
        args = example["arguments"]
    else:
        args = {"incar": {"ENCUT": 450}, "task_family": "static"}
    denied = query(args, fields=["covered_parameters"])
    missing = denied["result"]["missing_parameters"]
    assert missing and denied["result"]["gate_status"] == "BLOCK"
    assert denied["call_status"] == "ok" and denied["result_status"] == "blocked"
    assert denied["result"]["blockers"] and "selection" not in denied
    refs = {name: "fixture/" + name for name in denied["result"]["decision_source_gate"]["missing_refs"]}
    corrected = dict(args, decision_refs=refs, parameter_reasons={key: "fixture rationale" for key in missing})
    reply = query(corrected, fields=["covered_parameters.name"])
    assert reply["result_status"] == "ok" and reply["result"]["gate_status"] == "PASS"
    assert {row["name"] for row in reply["result"]["covered_parameters"]} == set(missing)
    assert reply["result"]["missing_parameters"] == []
    assert reply["result"]["publication_ready"] is False
    assert not reply["can_promote_to_success"] and not reply["result"]["can_promote_to_success"]
    assert "decision_source_gate" not in reply["result"]


def test_config_probe_missing_file_and_blank_marker_are_distinct(client, tmp_path):
    tool = "codex_ops_read_config_snippet"
    query = _domain(client, "codex-ops", tool)
    example = skill_example(SKILL, tool, case="config-marker", reference="methods.md")
    assert example["server"] == "codex-ops" and example["tool"] == tool
    missing = query(example["arguments"])
    assert missing["result_status"] == "failed" and missing["result"]["status"] == "missing"
    assert missing["result"]["match_count"] == 0 and missing["result"]["snippets"] == []
    for marker in ("", "  "):
        rejected = client(CALL, dict(server="codex-ops", tool=tool, arguments={"marker": marker}))
        assert rejected["error"]["code"] == "schema_validation_failed"
        assert not rejected["handler_executed"]
    servers = _domain(client, "codex-ops", "codex_ops_list_mcp_config")
    absent = servers({})
    assert absent["result_status"] == "failed" and absent["result"]["status"] == "missing"
    config = tmp_path / "home/.codex/config.toml"
    config.mkdir(parents=True)
    for reply in (servers({}), query(example["arguments"])):
        assert reply["result_status"] == "failed" and reply["result"]["status"] == "invalid_configuration"
    config.rmdir()
    config.write_text("# no registered servers", encoding="utf-8")
    assert servers({})["result_status"] == "ok" and query(example["arguments"])["result"]["match_count"] == 0
    config.write_text('[mcp_servers.local]\ncommand = "hidden"\n', encoding="utf-8")
    assert query(example["arguments"])["result"]["snippets"] == [{"line": 1, "text": "[mcp_servers.local]"}]
    config.write_text('mcp_servers = ["not-a-server-table"]', encoding="utf-8")
    malformed = servers({})["result"]
    assert malformed["status"] == "format_error" and malformed["servers"] == []
    config.unlink()
    config.symlink_to(config.name)
    assert servers({})["result"]["status"] == "invalid_configuration"


def test_config_probe_ignores_matching_names_inside_valid_multiline_values(client, tmp_path):
    config = tmp_path / "home/.codex/config.toml"
    config.parent.mkdir()
    config.write_text(
        'notes = """fixture\n[mcp_servers.fixture]\ncommand="private"\n"""\n'
        "literal = '''\n[mcp_servers.fixture]\ncommand = 'hidden'\n'''\n"
        '[mcp_servers.fixture] # selected\ncommand = "actual"\n'
        'groups = [\n[91418]\n]\n',
        encoding="utf-8",
    )
    probe = _domain(client, "codex-ops", "codex_ops_read_config_snippet")
    for marker, number in (("mcp_servers.fixture", 9), ("command", 10)):
        found = probe({"marker": marker, "context_lines": 20})["result"]
        assert found["match_count"] == 1
        row, = found["snippets"]
        assert row["line"] == number and row["text"].count("command") == 1
        assert not any(hidden in row["text"] for hidden in ("private", "hidden", "actual", "selected", "91418"))
    assert probe({"marker": "91418"})["result"]["match_count"] == 0


def test_materials_project_compatibility_schemas_match_public_discovery(client):
    router = load_mcp_module("mcp_router_catalog")
    by_name = {spec.name: spec for spec in router.compute_router_tools()}
    legacy = router.materials_project_router_tools()
    assert {"chem_compute_mp_status", "chem_compute_mp_search"} <= {spec.name for spec in legacy}
    for spec in legacy:
        live, = client(LIST, dict(server="compute", tool=spec.name, detail="input"))["tools"]
        assert live["name"] == spec.name
        assert live["inputSchema"] == by_name[spec.name].input_schema == spec.input_schema


def test_unknown_result_keeps_all_evidence_even_with_requested_fields():
    router = load_mcp_module("mcp_router_call")
    evidence = {"status": "unknown", "diagnostic": "waiting for readback"}
    response = {"status": "ok", "result_status": "unknown", "result": evidence}
    router._select_fields(response, ["status"])
    assert response["result"] == evidence and "selection" not in response


def test_batch_distinguishes_forbidden_reuse_from_a_handler_failure(client, tmp_path):
    parse = {"server": "vasp", "tool": "vasp_parse_oszicar"}
    path = tmp_path / "OSZICAR"
    path.write_text(" 1 F= -1.0 E0= -1.0 d E = 0.0\n", encoding="utf-8")
    item = {"id": "energy", "arguments": {"path": str(path)}}
    request = dict(parse, batch=[item], reuse_execution=True)
    spec, = client(LIST, dict(parse, detail="full"))["tools"]
    assert spec["local_batch"] and not spec.get("execution_reuse_available")
    Draft202012Validator(spec["inputSchema"]).validate(item["arguments"])
    error = client(CALL, request)
    assert error["error"]["code"] == "execution_reuse_unavailable" and not error["handler_executed"]
    fixed = client(CALL, request | error["error"]["details"]["retry_with"])
    row, = fixed["result"]["items"]
    assert row["id"] == "energy" and row["result"]["last_free_energy"] == -1
    assert row["handler_executed"] and not row.get("execution_reused")
    mesh, _ = skill_example(SKILL, CALL, case="mixed-local-reads")["batch"]
    config = dict(id="config", server="codex-ops", tool="codex_ops_list_mcp_config", arguments={})
    mixed = client(CALL, dict(batch=[mesh, parse | item, config], reuse_execution=True))
    usable, no_reuse, unsupported = mixed["result"]["items"]
    assert mixed["result_status"] == "partial" and mixed["result"]["unsuccessful_ids"] == ["energy", "config"]
    assert usable["result"]["mesh"] == [2, 2, 1]
    assert no_reuse["error"]["code"] == "execution_reuse_unavailable"
    assert unsupported["error"]["code"] == "invalid_local_batch_item"
    assert not no_reuse["handler_executed"] and not unsupported["handler_executed"]


def test_retry_after_pre_dispatch_failure_preserves_per_row_execution_identity(client):
    mesh, _ = skill_example(SKILL, CALL, case="mixed-local-reads")["batch"]
    request = {
        "server": mesh["server"], "tool": mesh["tool"], "arguments": mesh["arguments"],
        "batch": [{"id": mesh["id"], "arguments": {}}], "reuse_execution": True, "text_mode": "summary",
    }
    rejected = client(CALL, dict(request, max_workers=0), invalid=True)
    assert not rejected["handler_executed"] and rejected["error"]["code"] == "schema_validation_failed"
    assert "max_workers" in str(rejected["error"]["details"]["schema_errors"])
    first, text = client(CALL, request, with_text=True)
    assert first["result"]["execution_cache_available"] == text["execution_cache_available"]
    original, = first["result"]["items"]
    assert original["handler_executed"] and original["result"]["mesh"] == [2, 2, 1]
    second, summary = client(CALL, request, with_text=True)
    repeated, = second["result"]["items"]
    assert repeated["run_id"] != original["run_id"] and repeated["result"] == original["result"]
    if text["execution_cache_available"]:
        assert summary["execution_reused_count"] == 1 and not repeated["handler_executed"]
    else:
        assert repeated["handler_executed"] and not repeated.get("execution_reused")


def test_node_selection_after_controlled_authority_refusal_keeps_parse_status(client):
    tool = "vasp_input_bundle_compile"
    spec, = client(LIST, dict(server="vasp", tool=tool, detail="input", execution_mode="controlled"))["tools"]
    assert "decision_context" in spec["inputSchema"]["required"]
    denied = client(CALL, dict(server="vasp", tool=tool, execution_mode="controlled", arguments={}))
    assert denied["error"]["code"] == "decision_authority_required" and not denied["handler_executed"]
    snapshot = _domain(client, "remote-cluster", "remote_node_status")
    selected = snapshot({"fixture_stdout": "cn1|idle|52|0/52/0/52|none\n"}, fields=["nodes.cpu_state"])
    assert selected["result_status"] == "ok" and selected["result"]["parse_status"] == "valid"
    row, = selected["result"]["nodes"]
    assert row["node"] == "cn1" and row["cpu_state"] == "0/52/0/52"
    assert "gres" not in row and not selected["can_promote_to_success"]
