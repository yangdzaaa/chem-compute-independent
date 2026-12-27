"""Check real source stdio against synthetic home directories and offline scheduler frames."""
import pytest
from _mcp_router_helpers import load_mcp_module, router_monitor_frame
from _mcp_test_helpers import initialize_mcp, mcp_request, skill_example, start_mcp_server
from jsonschema import Draft202012Validator

SKILL = "chem-real-compute-orchestration"
LIST = "chem_compute_list_tools"
CALL = "chem_compute_call_tool"


@pytest.fixture
def client(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home), "USERPROFILE": str(home), "CODEX_HOME": str(home / ".codex"),
        "PATH": str(home), "CHEM_COMPUTE_SHARED_SKILLS_ROOT": str(home / "shared"),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORITY_DB": "", "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    with start_mcp_server("compute", env_overrides=env) as process:
        try:
            assert "result" in initialize_mcp(process, client_name="codex")
            tools = mcp_request(process, dict(jsonrpc="2.0", id=2, method="tools/list"))
            specs = {t["name"]: t for t in tools["result"]["tools"]}
            sequence = 2

            def call(name, arguments, *, invalid=False):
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
