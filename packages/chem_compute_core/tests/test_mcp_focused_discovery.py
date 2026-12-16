"""Discovery should return just the requested schemas without loading unrelated engines."""

import json

import jsonschema
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server


def test_named_schema_survives_restart_and_cache_damage(tmp_path):
    selection = {"selections": {"vasp": ["vasp_kpoints_plan"], "compute": ["chem_compute_project_status"]}}

    def session(*requests):
        process = start_mcp_server(
            "compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)},
        )
        try:
            initialize_mcp(process)
            return [call_mcp_tool(process, "chem_compute_list_tools", query, i)
                    for i, query in enumerate(requests, 2)]
        finally:
            process.kill()
            process.wait()

    first, = session(selection)
    assert first["tool_count"] == 2
    conditional = dict(selection, if_schema_version=first["schema_version"])
    same, full, forced, controlled = session(
        conditional, selection, dict(conditional, refresh=True),
        dict(selection, execution_mode="controlled"),
    )
    assert same["schema_reused"] and same["not_modified"] and same["tools"] == []
    assert full["schema_reused"] and full["tools"] == first["tools"]
    assert not forced.get("schema_reused") and forced["tools"] == first["tools"]
    assert not controlled.get("schema_reused")
    slot, = (tmp_path / "mcp-schemas").glob("*.json")
    slot.write_text("{}", encoding="utf-8")
    recovered, = session(selection)
    assert not recovered.get("schema_reused") and recovered["tools"] == first["tools"]


def test_compact_discovery_over_stdio():
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        legacy = call_mcp_tool(process, "chem_compute_list_servers", {}, 2)
        brief = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 3)
        assert brief["servers"] == legacy["servers"]
        assert len(json.dumps(brief)) < len(json.dumps(legacy)) / 3
        for server in brief["servers"]:
            assert brief["shared_metadata"] == legacy["server_metadata"][server]
        selections = {
            "vasp": ["vasp_kpoints_plan", "vasp_validate_input_set"],
            "remote": ["remote_slurm_queue"],
            "chem-compute": ["chem_compute_project_status"],
        }
        args = {"selections": selections}
        result = call_mcp_tool(process, "chem_compute_list_tools", args, 4)
        assert result["detail"] == "input" and result["tool_count"] == 4
        assert [r["server"] for r in result["tools"]] == [
            "vasp", "vasp", "remote-cluster", "compute",
        ]
        for idx, row in enumerate(result["tools"]):
            server = row["server"]
            assert row["call_with"] == ("direct" if server == "compute" else "chem_compute_call_tool")
            query = {"server": server, "tool": row["name"], "detail": "full"}
            old = call_mcp_tool(process, "chem_compute_list_tools", query, 5 + idx)
            assert row["inputSchema"] == old["tools"][0]["inputSchema"]
            assert "examples" not in row and "outputSchema" not in row
    finally:
        process.kill()
        process.wait()


def test_exact_selection_scopes_cache_and_refresh(monkeypatch):
    server = load_chem_mcp_server()
    router = load_mcp_module("mcp_router_catalog")
    calls = []

    def catalog(name):
        calls.append(name)
        return {"example": server.ToolSpec(
            name="example", description="Example helper", handler=lambda _: None,
            input_schema=server.object_schema({"f": {"type": "string"}}),
        )}

    monkeypatch.setattr(router, "build_tools", catalog)
    args = {"selections": {"vasp": ["example"], "gaussian": ["example"]}}
    discover = server.chem_compute_list_tools
    result = discover(args)
    assert calls == ["vasp", "gaussian"]
    result["tools"][0]["inputSchema"].clear()
    assert "properties" in discover(args)["tools"][0]["inputSchema"]
    conditional = dict(args, if_schema_version=result["schema_version"])
    unchanged = discover(conditional)
    assert unchanged["not_modified"] and unchanged["tools"] == []
    for change in ({"detail": "full"}, {"execution_mode": "controlled"},
                   {"selections": {"gaussian": ["example"], "vasp": ["example"]}}):
        assert not discover(conditional | change)["not_modified"]
    assert calls == ["vasp", "gaussian"]
    assert not discover(dict(conditional, refresh=True))["not_modified"]
    assert calls == ["vasp", "gaussian"] * 2


def test_ambiguous_discovery_cannot_trigger_catalog_loads():
    discover = load_mcp_module("mcp_discovery").chem_compute_list_tools
    schemas = load_mcp_module("mcp_schemas")
    selection = {"selections": {"vasp": ["a"]}}
    for query in (
        {"selections": {}}, {"selections": {"vasp": ["a"], "unknown": ["x"]}},
        {"selections": {"vasp": ["a"] * 33}}, {"selections": {"vasp": "x"}},
        {"selections": {"remote": ["x"], "remote-cluster": ["b"]}},
        selection | {"tool": "abc"}, selection | {"server": "vasp"},
        selection | {"query": "a"}, selection | {"stage": "prepare"},
        {"server": "vasp", "query": " "}, {"server": "vasp", "query": "a", "tools": ["x"]},
    ):
        result = discover(query, catalog=lambda _: 1 / 0)
        assert result["status"] == "error"
        jsonschema.validate(result, schemas.mcp_discovery_output_schema())


def test_catalog_keyword_filter_is_case_insensitive_and_combines_with_stage():
    discover = load_chem_mcp_server().chem_compute_list_tools
    args = {"server": "vasp", "query": "InPuT validate", "stage": "prepare"}
    result = discover(args)
    assert {row["name"] for row in result["tools"]} == {
        "vasp_input_restore", "vasp_validate_input_set",
    }
    assert result["tool_count"] < result["available_tool_count"]
    assert discover(dict(args, if_schema_version=result["schema_version"]))["not_modified"]
    assert discover(dict(args, query="nonexistent"))["empty_reason"] == "query_matches_no_tools"
    assert discover(dict(args, detail="input"))["tools"][0]["inputSchema"]["properties"]
    bad = discover({"selections": {"vasp": ["vasp_kpoints_pln"]}})
    assert bad["status"] == "error"
    assert "vasp_kpoints_plan" in bad["error"]["details"]["suggestions"]
