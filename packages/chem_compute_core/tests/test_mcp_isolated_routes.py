"""Exercise routed local operations without using the caller's configuration or services."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from _mcp_test_helpers import (
    initialize_mcp,
    mcp_request,
    portable_test_binding,
    skill_example,
    start_mcp_server,
)
from jsonschema import Draft202012Validator

LIST = "chem_compute_list_tools"
CALL = "chem_compute_call_tool"
SKILL = "chem-real-compute-orchestration"


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("CHEM_COMPUTE_COMMAND_"):
            monkeypatch.delenv(key)
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "CODEX_HOME": str(home / ".codex"),
        "PATH": str(home),
        "CHEM_COMPUTE_SHARED_SKILLS_ROOT": str(home / "shared"),
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_AUTHORITY_DB": "",
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_COMMAND_TEST_INTERPRETER": sys.executable,
    }
    with start_mcp_server("compute", env_overrides=env) as process:
        try:
            assert "result" in initialize_mcp(process, client_name="codex")
            public = mcp_request(process, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            specs = {row["name"]: row for row in public["result"]["tools"]}
            request_id = 2

            def run(name, args, *, with_text=False):
                nonlocal request_id
                request_id += 1
                Draft202012Validator(specs[name]["inputSchema"]).validate(args)
                receipt = mcp_request(process, {
                    "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                    "params": {"name": name, "arguments": args},
                })["result"]
                assert not receipt["isError"], receipt
                body = receipt["structuredContent"]
                if "outputSchema" in specs[name]:
                    Draft202012Validator(specs[name]["outputSchema"]).validate(body)
                if with_text:
                    return body, json.loads(receipt["content"][0]["text"])
                return body

            domains = run("chem_compute_list_servers", {"compact": True})["servers"]
            assert {"services", "codex-ops", "local-runtime"} <= set(domains)
            yield run
        finally:
            process.stdin.close()
            process.wait(timeout=15)


def _domain(invoke, server, **common):
    schemas = {}
    request = {"server": server, "detail": "input", "limit": 4}
    while request:
        page = invoke(LIST, request)
        assert page["status"] == "ok" and page["offset"] == len(schemas)
        assert 0 < len(page["tools"]) <= 4
        for item in page["tools"]:
            assert item["server"] == server and item["name"] not in schemas
            schemas[item["name"]] = item["inputSchema"]
        request = page.get("next_call", {}).get("arguments")
        if request:
            assert request["catalog_version"] == page["catalog_version"]
    assert len(schemas) == page["match_count"]

    def call(tool, *, expected="ok", **arguments):
        args = arguments | common
        Draft202012Validator(schemas[tool]).validate(args)
        reply = invoke(CALL, dict(server=server, tool=tool, arguments=args))
        assert reply["handler_executed"] and reply["call_status"] == "ok"
        assert reply["status"] == reply["result_status"] == expected, reply
        return reply["result"]

    return call


def test_services_round_trip_and_source_preserving_migration(invoke, tmp_path):
    project = tmp_path / "project"
    config = tmp_path / "profiles.json"
    call = _domain(invoke, "services", project_root=str(project), config_path=str(config))
    status = call("services_status", probe=False)
    assert not status["config_exists"] and status["settings"]["artifacts"] == "local"
    profile = call("services_connect", service="minio", connection={"endpoint": "http://localhost:9000"})
    assert not profile["project_settings_changed"] and Path(profile["config_path"]) == config
    choices = call("services_configure", settings={"artifacts": "local"}, expected_revision=0)
    initial_ttl = choices["settings"]["cache_ttl_seconds"]

    data = b"local fixture\x00\xff"
    original = project / "sample.bin"
    original.write_bytes(data)
    receipt = call("services_file_put", source=original.name)["receipt"]
    assert receipt["sha256"] == hashlib.sha256(data).hexdigest()
    assert Path(receipt["locations"][0]["path"]).is_relative_to(tmp_path / "evidence")
    artifact = {"artifact_id": receipt["artifact_id"]}
    assert call("services_file_inspect", **artifact)["receipt"] == receipt
    assert call("services_file_list")["files"] == [receipt]
    output = call("services_file_get", **artifact, destination="copy.bin")
    assert output["sha256"] == receipt["sha256"] and output["backend"] == "local"
    conflict = call("services_file_get", **artifact, destination="copy.bin", expected="failed")
    assert conflict["error"] == "download_destination_already_exists"
    assert (project / "copy.bin").read_bytes() == original.read_bytes() == data

    docs = project / "docs"
    docs.mkdir()
    source = docs / "fixture.md"
    source.write_text("copper adsorption", encoding="utf-8")
    plan = call("services_migration_plan", source="docs", settings={"cache_ttl_seconds": 120})
    assert plan["phase"] == "planned" and not plan["target_writes_performed"]
    migration = {"migration_id": plan["migration_id"]}
    premature = call("services_migration_verify", **migration, expected="failed")
    assert premature["error"] == "migration_not_ready_for_verification"
    for action, phase in (
        ("services_migration_apply", "copied"),
        ("services_migration_apply", "copied"),
        ("services_migration_verify", "verified"),
        ("services_migration_activate", "active"),
    ):
        progress = call(action, **migration)
        assert progress["phase"] == phase and progress["source_fingerprint"] == plan["source_fingerprint"]
    assert call("services_status")["settings"]["cache_ttl_seconds"] == 120
    assert call("services_migration_rollback", **migration)["target_copies_retained"]
    assert call("services_migration_status", **migration)["phase"] == "rolled_back"
    assert call("services_status")["settings"]["cache_ttl_seconds"] == initial_ttl
    assert source.read_text(encoding="utf-8") == "copper adsorption"


def test_service_index_replan_and_rollback_restore_search_results(invoke, tmp_path):
    project = tmp_path / "project"
    call = _domain(
        invoke, "services", project_root=str(project), config_path=str(tmp_path / "profiles.json")
    )
    for folder in ("docs", "new"):
        (project / folder).mkdir()
        (project / folder / "fixture.md").write_text(f"copper adsorption {folder}", encoding="utf-8")
    index = call("services_search_import", source="docs", format="documents", activate=True)
    assert index["local_verified"] and index["activated"]
    example = skill_example(SKILL, "services_search_query", case="local-without-qdrant")
    hit = call("services_search_query", **example)
    assert hit["backend"] == "local" and hit["index_id"] == index["index_id"]
    assert [item["source_ref"] for item in hit["results"]] == ["docs/fixture.md"]

    args = dict(source="new", kind="search", settings={"retrieval": "local"})
    plan = call("services_migration_plan", **args)
    source = project / "new" / "fixture.md"
    source.write_text("copper adsorption updated", encoding="utf-8")
    failed = call("services_migration_apply", migration_id=plan["migration_id"], expected="failed")
    assert failed["error"] == "migration_source_changed_replan_required"
    revised = call("services_migration_plan", **args)
    assert revised["source_fingerprint"] != plan["source_fingerprint"]
    migration = {"migration_id": revised["migration_id"]}
    assert call("services_migration_apply", **migration)["completed_count"] == 1
    assert call("services_migration_verify", **migration)["phase"] == "verified"
    assert call("services_search_query", **example)["index_id"] == hit["index_id"]
    for action, expected_path in (
        ("services_migration_activate", "new/fixture.md"),
        ("services_migration_rollback", "docs/fixture.md"),
    ):
        call(action, **migration)
        revision = call("services_status")["revision"]
        call(action, **migration)
        assert call("services_status")["revision"] == revision
        current = call("services_search_query", **example)
        assert [item["source_ref"] for item in current["results"]] == [expected_path]
        assert (current["index_id"] == hit["index_id"]) == (action == "services_migration_rollback")
    refused = call("services_migration_apply", **migration, expected="failed")
    assert refused["error"] == "migration_already_activated_or_rolled_back"
    assert source.read_text(encoding="utf-8") == "copper adsorption updated"


def test_local_runtime_selection_and_controlled_refusal(invoke, tmp_path):
    call = _domain(invoke, "local-runtime")
    tool_id = "test-interpreter"
    entry, = call("local_list_tools", filter=tool_id.upper())["tools"]
    assert dict(entry, status="ok") == call("local_get_tool", tool_id=tool_id)
    assert Path(entry["command"]).samefile(sys.executable)
    assert call("local_list_tools", filter="absent-command")["tools"] == []
    envs = call("local_list_python_envs")["python_envs"]
    assert Path(envs["main-python"]["python"]).samefile(sys.executable)
    project = tmp_path / "project"
    code = "from pathlib import Path; print(Path('input.txt').read_text())"
    (project / "input.txt").write_text("local input", encoding="utf-8")
    for name, args in (
        ("local_run_tool", {"tool_id": tool_id, "args": ["-c", code]}),
        ("local_run_python_env", {"env_id": "main-python", "code": code}),
    ):
        request = dict(server="local-runtime", tool=name, execution_mode="controlled")
        spec, = invoke(LIST, dict(request, detail="input"))["tools"]
        assert "decision_context" in spec["inputSchema"]["required"]
        denied = invoke(CALL, dict(request, arguments=dict(args, workdir=str(project))))
        assert not denied["handler_executed"] and denied["error"]["code"] == "decision_authority_required"
        result = call(name, **args, workdir=str(project))
        assert result["exit_code"] == 0 and result["stdout"].strip() == "local input"
        assert not result["can_promote_to_success"]


def test_python_entrypoint_contract_matches_skill_and_all_execution_forms(invoke, tmp_path):
    sample = skill_example(SKILL, "local_run_python_env")
    route = {"server": sample["server"], "tool": sample["tool"]}
    project = tmp_path / "project"
    common = {"env_id": "main-python", "workdir": str(project)}
    tool, = invoke(LIST, dict(route, detail="full"))["tools"]
    validator = Draft202012Validator(tool["inputSchema"])
    summary, = invoke(LIST, dict(route, detail="summary"))["tools"]
    choices = summary["input_schema_summary"]["oneOf"]
    assert [choice["required"] for choice in choices] == [["code"], ["script"], ["module"]]
    for entry in ({}, {"code": " "}, {"script": ""}, {"code": "print(3)", "module": "fixture"}):
        args = common | entry
        assert not validator.is_valid(args)
        rejected = invoke(CALL, dict(route, arguments=args))
        assert not rejected["handler_executed"]
        assert rejected["error"]["code"] == "schema_validation_failed"
        assert "arguments" in rejected["error"]["details"]["schema_errors"][0]
    assert sample["arguments"] in tool["examples"]
    controlled, = invoke(LIST, dict(route, detail="full", execution_mode="controlled"))["tools"]
    assert not controlled["examples"]
    params = dict(sample["arguments"], workdir=str(project))
    validator.validate(params)
    assert validator.is_valid(dict(params, script="  "))
    runtime = invoke(CALL, dict(sample, arguments=params))["result"]
    assert runtime["stdout"].split()[0] == sys.version.split()[0]
    (project / "sample_runner.py").write_text(
        "import sys\nprint(sys.argv[1])\n", encoding="utf-8",
    )
    for mode, value in (("script", "sample_runner.py"), ("module", "sample_runner")):
        args = dict(common, **{mode: value}, args=["fixture-output"])
        validator.validate(args)
        result = invoke(CALL, dict(route, arguments=args))["result"]
        assert result["exit_code"] == 0 and result["stdout"].strip() == "fixture-output"


def test_codex_ops_uses_isolated_home_and_exact_context(invoke, tmp_path):
    home = tmp_path / "home"
    codex = home / ".codex"
    (codex / "mcp").mkdir(parents=True)
    (codex / "mcp" / "fixture").write_bytes(b"fixture")
    (codex / "config.toml").write_text(
        '[mcp_servers.fixture]\ncommand="example"\n[mcp_servers.fixture.env]\n'
        'SAMPLE="hidden-fixture"\n[mcp_servers.other]\ncommand="other"\n'
        'args = [\n  "hidden-argument"\n]\n# hidden-comment\n'
        'notes = """hidden-multiline\ninside_fixture = 3\n"""\n', encoding="utf-8",
    )
    call = _domain(invoke, "codex-ops")
    profile = call("codex_ops_profile")
    assert Path(profile["codex_home"]) == codex
    assert call("codex_ops_list_mcp_config")["servers"] == ["fixture", "other"]
    wrapper = call("codex_ops_check_wrapper", script="fixture")
    assert wrapper["exists"] and wrapper["size"] == 7
    for name in ("sample-route-one", "sample-route-two"):
        folder = codex / "skills" / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text("synthetic", encoding="utf-8")
    roots = {Path(row["path"]) for row in profile["skill_roots"]}
    outside = {path for path in roots if not path.is_relative_to(home)}
    if outside:
        # A managed launcher pins its registered project Skills ahead of the fake HOME.
        binding = portable_test_binding()
        assert binding is not None
        manifest = json.loads((binding[1] / "install-manifest.json").read_bytes())
        assert outside == {Path(manifest["shared_skills_root"])}
        assert not outside.intersection({Path.home() / ".codex/skills", Path.home() / ".agents/skills"})
    skills = call("codex_ops_list_skills", filter="SAMPLE-ROUTE-", limit=1)
    assert skills["truncated"] and len(skills["skills"]) == 1
    found = call("codex_ops_list_skills", filter="sample-route-", limit=2)
    assert not found["truncated"] and len(found["skills"]) == 2
    assert all(Path(item["path"]).is_relative_to(codex) for item in found["skills"])
    args = {"marker": "fixture.env"}
    exact = call("codex_ops_read_config_snippet", **args, context_lines=0)
    assert exact["snippets"] == [{"line": 3, "text": "[mcp_servers.fixture.env]"}]
    wider = call("codex_ops_read_config_snippet", **args, context_lines=1)
    assert len(wider["snippets"][0]["text"].splitlines()) == 3
    default = call("codex_ops_read_config_snippet", **args)
    assert len(default["snippets"][0]["text"].splitlines()) == 6
    maximum = call("codex_ops_read_config_snippet", **args, context_lines=20)
    assert "SAMPLE" in maximum["snippets"][0]["text"]
    for reply in (wider, default, maximum):
        assert "hidden-" not in str(reply) and "inside_fixture" not in str(reply)
    for marker in ("hidden-", "redacted", "inside_fixture"):
        assert call("codex_ops_read_config_snippet", marker=marker)["match_count"] == 0
    for invalid in (-1, 21):
        error = invoke(CALL, {
            "server": "codex-ops", "tool": "codex_ops_read_config_snippet",
            "arguments": dict(args, context_lines=invalid),
        })
        assert not error["handler_executed"] and error["error"]["code"] == "schema_validation_failed"
    (codex / "config.toml").write_text('invalid = "hidden-value', encoding="utf-8")
    broken = call("codex_ops_read_config_snippet", **args, expected="failed")
    assert broken["status"] == "format_error" and broken["snippets"] == []
    assert "hidden-value" not in str(broken)


def test_md_analyze_alias_routes_named_and_paged_calls_to_same_schema(invoke):
    example = skill_example(SKILL, "md_analysis_diffusion_from_msd", case="reusable-inline-msd")
    tool = example["tool"]
    base = dict(tool=tool, detail="input", stage="analyze")
    canonical = invoke(LIST, dict(base, server="md-analysis"))
    spec, = canonical["tools"]
    for alias in ("md", "chem-md-mcp", "chem_md", "md_mcp", "chem_md_mcp"):
        response = invoke(LIST, dict(base, server=alias))
        assert response["server"] == "md-analysis" and response["tools"] == [spec]
        assert response["schema_version"] == canonical["schema_version"]
    page = invoke(LIST, {
        "search_servers": ["chem_md_mcp", "services"], "stage": "analyze",
        "query": tool, "detail": "input", "limit": 1,
        "known_tool_versions": {"chem_md": {tool: spec["schema_version"]}},
    })
    assert page["match_count"] == 1 and page["tools"] == []
    assert page["reused_tools"][0]["server"] == "md-analysis"
    assert invoke(LIST, {"server": "chem_md_mcp", "limit": 1})["server"] == "md-engine"
    for row in example["batch"]:
        Draft202012Validator(spec["inputSchema"]).validate(example["arguments"] | row["arguments"])
    reply = invoke(CALL, dict(example, server=response["server"]))
    assert reply["status"] == "ok"
    for row in reply["result"]["items"]:
        fit = row["result"]["msd_fit_diagnostics"]
        assert fit["candidate_diffusion_cm2_s"] == pytest.approx(1e-4 / 6)
        assert fit["qualification"] == "not_evaluated"


def test_failed_batch_row_keeps_path_without_input_and_recovers_by_id(invoke):
    request = skill_example(SKILL, CALL, case="mixed-local-reads")
    mesh, trace = request["batch"]
    for row in (mesh, trace):
        spec, = invoke(LIST, dict(server=row["server"], tool=row["tool"], detail="input"))["tools"]
        Draft202012Validator(spec["inputSchema"]).validate(row["arguments"])
    original = invoke(CALL, request)["result"]["items"]
    pins = {row["id"]: row["result_version"] for row in original}
    invalid = dict(mesh, arguments=dict(mesh["arguments"], mesh=[2, {"input": "private-fixture"}, 1]))
    retry = dict(request, known_result_versions=pins, batch=[trace, invalid])
    partial, text = invoke(CALL, retry, with_text=True)
    held, failed = partial["result"]["items"]
    assert partial["status"] == "partial" and text["unsuccessful_items"] == [failed]
    assert held["id"] == trace["id"] and held["result_reused"] and held["result"] is None
    assert failed["id"] == mesh["id"] and not failed["handler_executed"]
    assert "result_version" not in failed and not failed.get("execution_reused")
    message, = failed["error"]["details"]["schema_errors"]
    assert "arguments.mesh[1]" in message and "integer" in message
    assert "private-fixture" not in str((partial, text))
    fixed = dict(mesh, arguments=dict(mesh["arguments"], mesh=[3, 3, 1]))
    corrected = invoke(CALL, dict(retry, batch=[fixed]))["result"]["items"]
    assert len(corrected) == 1 and corrected[0]["result"]["mesh"] == [3, 3, 1]
    assert corrected[0]["result_version"] != pins[mesh["id"]]
    assert corrected[0]["run_id"] != failed["run_id"]


def test_batch_projection_route_and_mode_isolate_held_versions(invoke):
    request = skill_example(SKILL, CALL, case="mixed-local-reads")
    mesh, trace = request["batch"]
    selections = {row["server"]: [row["tool"]] for row in (mesh, trace)}
    for mode in ("assist", "controlled"):
        specs = invoke(LIST, {"selections": selections, "execution_mode": mode})["tools"]
        for spec, item in zip(specs, request["batch"], strict=True):
            assert bool(spec.get("execution_reuse_available")) == (mode == "assist")
            Draft202012Validator(spec["inputSchema"]).validate(item["arguments"])
    initial = invoke(CALL, request)["result"]["items"]
    pins = {row["id"]: row["result_version"] for row in initial}
    same = dict(request, known_result_versions=pins)
    fresh = invoke(CALL, dict(same, reuse_execution=False))["result"]["items"]
    for old, new in zip(initial, fresh, strict=True):
        assert new["handler_executed"] and not new.get("execution_reused")
        assert new["result_reused"] and new["result"] is None and new["run_id"] != old["run_id"]
    swapped = [dict(mesh, id=trace["id"]), dict(trace, id=mesh["id"])]
    for change in ({"fields": ["mesh"]}, {"batch": swapped}, {"execution_mode": "reproducible"}):
        rows = invoke(CALL, same | change)["result"]["items"]
        assert all(row["result"] and row["result_version"] != pins[row["id"]] for row in rows)
        if "fields" in change:
            assert rows[1]["missing_fields"] == ["mesh"]
    controlled = invoke(CALL, dict(same, execution_mode="controlled"))
    for row in controlled["result"]["items"]:
        assert row["handler_executed"] and not row.get("execution_reused")
        assert row["result"] and "result_version" not in row and not row.get("result_reused")


def test_named_schema_repair_reports_held_and_invalidated_rows_in_summary(invoke):
    sample = skill_example(SKILL, LIST, case="grouped-schema-reuse")
    initial = invoke(LIST, sample)
    held = {row["server"]: {row["name"]: row["schema_version"]} for row in initial["tools"]}
    held["vasp"]["retired_tool"] = "0" * 64
    reused, summary = invoke(LIST, dict(
        sample, known_tool_versions=held, text_mode="summary",
    ), with_text=True)
    assert not reused["tools"] and summary["tool_count"] == 0
    assert summary["reused_tool_count"] == len(reused["reused_tools"]) == 2
    assert summary["invalidated_tool_count"] == len(reused["invalidated_tools"]) == 1
    assert reused["invalidated_tools"][0]["reason"] == "unavailable"

    query = {
        "selections": {
            "services": ["services_migration_verifi", "services_file_get"],
            "codex_ops": ["codex_ops_profile"],
            "local-runtime": ["local_list_python_envs"],
        },
        "detail": "contract", "allow_partial": True,
        "execution_mode": "reproducible", "text_mode": "summary",
    }
    first = invoke(LIST, query)
    assert first["status"] == "partial" and first["error"]["code"] == "unknown_tool"
    held = {row["server"]: {row["name"]: row["schema_version"]} for row in first["tools"]}
    partial, summary = invoke(LIST, dict(query, known_tool_versions=held), with_text=True)
    assert not partial["tools"] and summary["reused_tool_count"] == 3
    assert [row["position"] for row in partial["reused_tools"]] == [0, 1, 2]
    assert summary["correction_call"] == partial["correction_call"]
    correction = summary["correction_call"]["arguments"]
    fixed = invoke(LIST, correction)
    assert fixed["status"] == "ok" and fixed["execution_mode"] == "reproducible"
    assert [row["name"] for row in fixed["tools"]] == ["services_migration_verify"]
    assert [row["position"] for row in fixed["reused_tools"]] == [1, 2, 3]
    changed, summary = invoke(LIST, dict(correction, detail="summary"), with_text=True)
    assert not changed["reused_tools"] and summary["invalidated_tool_count"] == 3
    assert {row["reason"] for row in changed["invalidated_tools"]} == {"version_mismatch"}
    assert all("inputSchema" not in row for row in changed["tools"])
    verify = changed["tools"][0]["input_schema_summary"]
    assert verify["required"] == ["project_root", "migration_id"]
    assert verify["field_count"] == len(verify["field_names"]) == 3
