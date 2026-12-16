"""Discovery should return just the requested schemas without loading unrelated engines."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from errno import ENOSPC, EROFS
from hashlib import sha256
from threading import Barrier

import jsonschema
import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    mcp_request,
    skill_example,
    start_mcp_server,
)


def test_named_schema_survives_restart_and_cache_damage(tmp_path):
    selection = {
        "selections": {"vasp": ["vasp_kpoints_plan"], "compute": ["chem_compute_project_status"]}
    }

    def session(*requests):
        process = start_mcp_server(
            "compute",
            env_overrides={
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            },
        )
        try:
            initialize_mcp(process)
            return [
                call_mcp_tool(process, "chem_compute_list_tools", query, i)
                for i, query in enumerate(requests, 2)
            ]
        finally:
            process.kill()
            process.wait()

    (first,) = session(selection)
    assert first["tool_count"] == 2
    conditional = dict(selection, if_schema_version=first["schema_version"])
    same, full, forced, controlled = session(
        conditional,
        selection,
        dict(conditional, refresh=True),
        dict(selection, execution_mode="controlled"),
    )
    assert same["schema_reused"] and same["not_modified"] and same["tools"] == []
    assert full["schema_reused"] and full["tools"] == first["tools"]
    assert not forced.get("schema_reused") and forced["tools"] == first["tools"]
    assert not controlled.get("schema_reused")
    slots = sorted((tmp_path / "mcp-schemas").glob("*.json"))
    assert len(slots) == 2
    slots[0].write_bytes(slots[0].read_bytes()[:127])
    (recovered,) = session(selection)
    assert recovered["schema_cache_hits"] == 1 and recovered["tools"] == first["tools"]
    (reread,) = session(selection)
    assert reread["schema_cache_hits"] == 2 and reread["tools"] == first["tools"]


def test_skill_grouped_schema_and_client_versions_over_two_stdio_processes(tmp_path):
    example = skill_example(
        "chem-real-compute-orchestration",
        "chem_compute_list_tools",
        case="grouped-schema-reuse",
    )
    environment = {
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
    }

    with ExitStack() as stack:

        def start():
            proc = stack.enter_context(start_mcp_server("compute", env_overrides=environment))
            stack.callback(proc.terminate)
            initialize_mcp(proc)
            assert (
                "vasp"
                in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            )
            return proc

        first_process = start()
        original = call_mcp_tool(first_process, "chem_compute_list_tools", example, 3)
        assert original["status"] == "ok" and original["tool_count"] == 2
        assert all(
            {"inputSchema", "outputSchema", "defaults", "schema_version"} <= row.keys()
            for row in original["tools"]
        )
        direct = "chem_compute_project_status"
        known = {row["server"]: {row["name"]: row["schema_version"]} for row in original["tools"]}
        known["vasp"]["vasp_validate_input_set"] = "0" * 64
        edited = {
            "selections": {
                "vasp": ["vasp_kpoints_plan", "vasp_validate_input_set"],
                "compute": [direct],
            },
            "detail": "full",
        }
        second_process = start()
        registration = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            {
                "server": "chem-compute",
                "tool": "chem_compute_list_tools",
            },
            3,
        )["tools"][0]
        assert "known_tool_versions" in registration["inputSchema"]["properties"]
        assert "reused_tools" in registration["outputSchema"]["properties"]
        request = dict(edited, known_tool_versions=known)
        jsonschema.validate(request, registration["inputSchema"])
        partial = call_mcp_tool(second_process, "chem_compute_list_tools", request, 4)
        jsonschema.validate(partial, registration["outputSchema"])
        assert partial["invalidated_tools"] == [
            dict(server="vasp", name="vasp_validate_input_set", reason="version_mismatch")
        ]
        assert partial["schema_cache_hits"] == 2 and partial["tool_count"] == 1
        assert [row["position"] for row in partial["reused_tools"]] == [0, 2]
        retained = {
            (row["server"], row["name"], row["schema_version"]): row for row in original["tools"]
        }
        merged = partial["tools"].copy()
        for hit in partial["reused_tools"]:
            merged.insert(
                hit["position"], retained[hit["server"], hit["name"], hit["schema_version"]]
            )
        full = call_mcp_tool(second_process, "chem_compute_list_tools", edited, 5)
        assert full["tools"] == merged and full["schema_version"] == partial["schema_version"]
        alias_request = dict(
            request,
            selections={
                "chem-vasp": ["mcp__chem_vasp__vasp_kpoints_plan"],
                "chem-compute": [direct],
            },
        )
        aliased = call_mcp_tool(second_process, "chem_compute_list_tools", alias_request, 11)
        assert aliased["tool_count"] == 0 and aliased["schema_cache_hits"] == 2
        assert [
            (row["server"], row["name"], row["position"]) for row in aliased["reused_tools"]
        ] == [
            ("vasp", "vasp_kpoints_plan", 0),
            ("compute", direct, 1),
        ]
        conditional = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            dict(
                edited,
                if_schema_version=full["schema_version"],
            ),
            6,
        )
        assert conditional["not_modified"] and not conditional["tools"]
        invalid = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            dict(
                request,
                if_schema_version=full["schema_version"],
            ),
            7,
        )
        assert invalid["error"]["code"] == "invalid_tool_versions"
        unavailable = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            dict(
                request,
                selections={"vasp": ["vasp_kpoints_pln"]},
            ),
            8,
        )
        assert unavailable["error"]["code"] == "unknown_tool" and not unavailable["tools"]
        recovery = call_mcp_tool(
            second_process,
            **{
                "name": unavailable["next_call"]["tool"],
                "arguments": unavailable["next_call"]["arguments"],
                "request_id": 9,
            },
        )
        assert recovery["tools"][0]["schema_version"] == known["vasp"]["vasp_kpoints_plan"]
        rebuilt = call_mcp_tool(
            second_process, "chem_compute_list_tools", dict(request, refresh=True), 10
        )
        assert rebuilt["tools"] == merged and rebuilt["reused_tools"] == []


def test_skill_catalog_pages_exact_recovery_and_detail_binding(tmp_path):
    request = skill_example(
        "chem-real-compute-orchestration", "chem_compute_list_tools", case="paged-capability-search"
    )
    environment = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path)
    )
    with ExitStack() as stack:

        def call_from(root):
            process = stack.enter_context(
                start_mcp_server(
                    "compute",
                    env_overrides=environment
                    | {
                        "CHEM_COMPUTE_EVIDENCE_ROOT": str(root),
                    },
                )
            )
            stack.callback(process.terminate)
            initialize_mcp(process)
            ids = iter(range(2, 100))
            assert (
                "vasp"
                in call_mcp_tool(
                    process, "chem_compute_list_servers", {"compact": True}, next(ids)
                )["servers"]
            )
            return lambda args: call_mcp_tool(process, "chem_compute_list_tools", args, next(ids))

        call = call_from(tmp_path)
        first = call(request)
        assert first["tool_count"] == 2 and first["match_count"] > 2
        assert all("inputSchema" not in row for row in first["tools"])
        pages = first["tools"].copy()
        next_call = first["next_call"]
        while next_call:
            page = call(next_call["arguments"])
            assert page["catalog_version"] == first["catalog_version"]
            pages.extend(page["tools"])
            next_call = page.get("next_call")
        expected = []
        for server in ("compute", "vasp"):
            index = call(dict(server=server, stage="prepare", detail="index"))
            expected.extend((server, row["name"]) for row in index["tools"])
        assert [(row["server"], row["name"]) for row in pages] == expected
        restarted = call_from(tmp_path)
        cursor = first["next_call"]["arguments"]
        original_page = call(cursor)
        known_page = {}
        for item in original_page["tools"][:1]:
            known_page.setdefault(item["server"], {})[item["name"]] = item["schema_version"]
        read_delta = dict(cursor, known_tool_versions=known_page)
        delta = restarted(read_delta)
        assert delta == restarted(read_delta)
        assert delta["reused_tools"][0]["position"] == 0
        assert [original_page["tools"][0], *delta["tools"]] == original_page["tools"]
        row = pages[0]
        exact = dict(server=row["server"], tool=row["name"], detail="full")
        summary = call(dict(exact, detail="summary"))["tools"][0]
        inputs = call(dict(exact, detail="input"))["tools"][0]
        contract = call(dict(exact, detail="contract"))["tools"][0]
        assert "outputSchema" in contract and "examples" not in contract
        for partial in (row, summary, inputs, contract):
            known = {row["server"]: {row["name"]: partial["schema_version"]}}
            changed = call(dict(exact, known_tool_versions=known))
            assert changed["invalidated_tools"][0]["reason"] == "version_mismatch"
            assert changed["tools"][0]["inputSchema"] == inputs["inputSchema"]
            assert "outputSchema" in changed["tools"][0] and changed["reused_tools"] == []
            assert changed["tools"][0]["outputSchema"] == contract["outputSchema"]
        full = changed["tools"][0]
        isolated = call_from(tmp_path / "other")
        pin = {row["server"]: {row["name"]: full["schema_version"]}}
        updated = isolated(dict(exact, known_tool_versions=pin))
        assert updated["reused_tools"] == [] and "schema_cache_hits" not in updated
        assert updated["tools"][0]["inputSchema"] == full["inputSchema"]
        restart = isolated(first["next_call"]["arguments"])
        assert restart["error"]["code"] == "catalog_version_mismatch"
        assert isolated(restart["next_call"]["arguments"])["offset"] == 0
        bad = call(
            dict(search_servers=["chem-compute", "vasp"], query="chem_compute_project_statuus")
        )
        assert bad["empty_reason"] == "query_matches_no_tools"
        corrected = call(bad["next_call"]["arguments"])
        assert corrected["tools"][0]["name"] == "chem_compute_project_status"
        corrections = call(
            dict(
                selections={
                    "vasp": ["vasp_kpoints_pln"],
                    "gaussian": ["gaussian_parse_log_summry"],
                },
                detail="input",
            )
        )
        assert corrections["error"]["code"] == "unknown_tool"
        repaired = call(corrections["correction_call"]["arguments"])
        assert [row["name"] for row in repaired["tools"]] == [
            "vasp_kpoints_plan",
            "gaussian_parse_log_summary",
        ]


def test_cross_process_cache_recovery_and_project_scope(tmp_path):
    request = {"server": "vasp", "tool": "vasp_kpoints_plan", "detail": "full"}
    cache_directory = tmp_path / "mcp-schemas"
    root = {"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    project = str(tmp_path / "first")

    def run(process, query, rid=2):
        return call_mcp_tool(process, "chem_compute_list_tools", query, rid)

    with ExitStack() as stack:

        def start(project_root, extra=None):
            process = stack.enter_context(
                start_mcp_server(
                    "compute",
                    env_overrides={
                        **root,
                        "CHEM_COMPUTE_PROJECT_ROOT": project_root,
                        **(extra or {}),
                    },
                )
            )
            stack.callback(process.terminate)
            initialize_mcp(process)
            return process

        writers = [start(project), start(project)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(run, process, dict(request, refresh=True)) for process in writers
            ]
            original, parallel = [future.result(timeout=15) for future in futures]
        assert original == parallel
        (slot,) = cache_directory.glob("*.json")
        assert list(cache_directory.iterdir()) == [slot]
        same = run(start(project), request)
        assert same["schema_cache_hits"] == 1 and same["tools"] == original["tools"]
        known = {"vasp": {"vasp_kpoints_plan": same["tools"][0]["schema_version"]}}
        different = run(start(str(tmp_path / "second")), dict(request, known_tool_versions=known))
        assert not different.get("schema_reused") and different["reused_tools"] == []
        assert different["tools"][0]["inputSchema"] == same["tools"][0]["inputSchema"]
        assert different["schema_version"] != same["schema_version"]
        returned = run(start(project), dict(request, known_tool_versions=known))
        assert returned["schema_cache_hits"] == 1 and returned["tool_count"] == 0
        assert returned["reused_tools"][0]["call_with"] == "chem_compute_call_tool"
        wrong_mode = run(
            start(project), dict(request, known_tool_versions=known, execution_mode="controlled")
        )
        assert wrong_mode["execution_mode"] == "controlled" and wrong_mode["reused_tools"] == []
        cache_directory.chmod(0o755)
        refused = run(start(project), request)
        assert not refused.get("schema_reused") and refused["tools"] == original["tools"]
        assert cache_directory.stat().st_mode & 0o777 == 0o755


def test_compact_discovery_over_stdio(tmp_path):
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        },
    )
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
            "vasp",
            "vasp",
            "remote-cluster",
            "compute",
        ]
        for idx, row in enumerate(result["tools"]):
            server = row["server"]
            assert row["call_with"] == (
                "direct" if server == "compute" else "chem_compute_call_tool"
            )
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
        return {
            "example": server.ToolSpec(
                name="example",
                description="Example helper",
                handler=lambda _: None,
                input_schema=server.object_schema({"f": {"type": "string"}}),
            )
        }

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
    for change in (
        {"detail": "full"},
        {"execution_mode": "controlled"},
        {"selections": {"gaussian": ["example"], "vasp": ["example"]}},
    ):
        assert not discover(conditional | change)["not_modified"]
    assert calls == ["vasp", "gaussian"]
    assert not discover(dict(conditional, refresh=True))["not_modified"]
    assert calls == ["vasp", "gaussian"] * 2


def test_ambiguous_discovery_cannot_trigger_catalog_loads():
    discover = load_mcp_module("mcp_discovery").chem_compute_list_tools
    schemas = load_mcp_module("mcp_schemas")
    selection = {"selections": {"vasp": ["a"]}}
    for query in (
        {"selections": {}},
        {"selections": {"vasp": ["a"], "unknown": ["x"]}},
        {"selections": {"vasp": ["a"] * 33}},
        {"selections": {"vasp": "x"}},
        {"selections": {"remote": ["x"], "remote-cluster": ["b"]}},
        selection | {"tool": "abc"},
        selection | {"server": "vasp"},
        selection | {"query": "a"},
        selection | {"stage": "prepare"},
        {"server": "vasp", "query": " "},
        {"server": "vasp", "query": "a", "tools": ["x"]},
        selection | {"known_tool_versions": {"vasp": {"a": "incomplete"}}},
        selection
        | {"known_tool_versions": {"vasp": {"a": "0" * 64}, "chem-vasp": {"b": "0" * 64}}},
        {"server": "vasp", "known_tool_versions": {"vasp": {"a": "0" * 64}}},
    ):
        result = discover(query, catalog=lambda _: 1 / 0)
        assert result["status"] == "error"
        jsonschema.validate(result, schemas.mcp_discovery_output_schema())


def test_catalog_keyword_filter_is_case_insensitive_and_combines_with_stage():
    discover = load_chem_mcp_server().chem_compute_list_tools
    args = {"server": "vasp", "query": "InPuT validate", "stage": "prepare"}
    result = discover(args)
    assert {row["name"] for row in result["tools"]} == {
        "vasp_input_restore",
        "vasp_validate_input_set",
    }
    assert result["tool_count"] < result["available_tool_count"]
    assert discover(dict(args, if_schema_version=result["schema_version"]))["not_modified"]
    assert discover(dict(args, query="nonexistent"))["empty_reason"] == "query_matches_no_tools"
    assert discover(dict(args, detail="input"))["tools"][0]["inputSchema"]["properties"]
    bad = discover({"selections": {"vasp": ["vasp_kpoints_pln"]}})
    assert bad["status"] == "error"
    assert "vasp_kpoints_plan" in bad["error"]["details"]["suggestions"]


def test_schema_versions_detect_defaults_names_and_stage_changes(monkeypatch, tmp_path):
    module = load_mcp_module("mcp_discovery")
    server = load_chem_mcp_server()
    setting = tmp_path / "schema-config.json"
    setting.write_text("old", encoding="utf-8")
    monkeypatch.setenv("CHEM_COMPUTE_STRUCTURE_REVIEW_CONFIG", str(setting))
    mode = {"threshold": 1, "third": "legacy"}

    def catalog(_):
        return {
            name: server.ToolSpec(
                name=name,
                description=name,
                handler=lambda _: None,
                input_schema=server.object_schema(
                    {"threshold": {"type": "integer", "default": default}}
                ),
            )
            for name, default in (("first", mode["threshold"]), ("second", 9), (mode["third"], 7))
        }

    def discover(query):
        return module.chem_compute_list_tools(query, catalog=catalog)

    args = {"server": "vasp", "tools": ["first", "second"], "detail": "full"}
    initial = discover(args)
    versions = {"vasp": {row["name"]: row["schema_version"] for row in initial["tools"]}}
    # Simulate a new registry for a source revision with one changed default and one renamed tool.
    mode.update(threshold=2, third="new_name")
    with module._MCP_DISCOVERY_CACHE_LOCK:
        module._clear_discovery_caches()
    delta = discover(dict(args, known_tool_versions=versions))
    assert delta["schema_version"] != initial["schema_version"]
    assert [row["name"] for row in delta["tools"]] == ["first"]
    assert delta["tools"][0]["defaults"]["threshold"] == 2
    assert [row["name"] for row in delta["reused_tools"]] == ["second"]
    versions["vasp"]["legacy"] = "0" * 64
    removed = discover(dict(args, tools=["second", "legacy"], known_tool_versions=versions))
    assert removed["invalidated_tools"] == [
        dict(server="vasp", name="legacy", reason="unavailable")
    ]
    assert removed["error"]["details"]["missing_tools"][0]["canonical_tool"] == "legacy"
    recovered = discover(removed["next_call"]["arguments"])
    assert recovered["reused_tools"][0]["name"] == "second" and not recovered["tools"]
    assert discover({"server": "vasp", "tool": "legacy"})["error"]["code"] == "unknown_tool"
    assert discover({"server": "vasp", "tool": "new_name"})["tool_count"] == 1
    before = discover(dict(args, stage="prepare"))
    index = dict(server="vasp", stage="prepare", detail="index")
    initial_index = discover(index)
    assert before["empty_reason"] == "stage_filter_matches_no_tools"
    monkeypatch.setitem(module.MCP_DISCOVERY_STAGE_TOOLS, "prepare", {"second"})
    after = discover(dict(args, stage="prepare", if_schema_version=before["schema_version"]))
    assert not after["not_modified"] and [row["name"] for row in after["tools"]] == ["second"]
    assert (
        discover(dict(index, if_schema_version=initial_index["schema_version"]))["tool_count"] == 1
    )
    retained = {"vasp": {row["name"]: row["schema_version"] for row in discover(args)["tools"]}}
    setting.chmod(0o400)
    changed = discover(dict(args, known_tool_versions=retained))
    assert changed["tool_count"] == 2 and changed["reused_tools"] == []


def test_discovery_without_posix_ownership_uses_memory_only(monkeypatch, tmp_path):
    module = load_mcp_module("mcp_discovery")
    registry = load_mcp_module("mcp_tool_registry")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.delattr(module.os, "geteuid", raising=False)
    result = module.chem_compute_list_tools(
        {"server": "vasp", "tool": "vasp_kpoints_plan"}, catalog=registry.build_tools
    )
    assert result["tools"][0]["inputSchema"]
    assert not (tmp_path / "mcp-schemas").exists()


def test_schema_cache_capacity_and_record_size(tmp_path, monkeypatch):
    module = load_mcp_module("mcp_discovery")
    first = dict(
        server="vasp",
        name="vasp_kpoints_plan",
        mode=module.ExecutionMode.ASSIST,
        detail="full",
        scope="first",
    )
    second = dict(first, name="vasp_validate_input_set", scope="second")
    monkeypatch.setattr(module, "_SCHEMA_SLOT_COUNT", 1)
    first_slot = module._schema_slot(tmp_path, **first)
    second_slot = module._schema_slot(tmp_path, **second)
    assert first_slot[0] == second_slot[0] and first_slot[1] != second_slot[1]
    for slot, name in ((first_slot, first["name"]), (second_slot, second["name"])):
        item = module._NamedTool(name, (name,), json.dumps({"name": name}), "1" * 64)
        module._save_schemas(*slot, item)
        assert module._read_schemas(*slot).name == name
    assert module._read_schemas(*first_slot) is None
    monkeypatch.setattr(module, "_MAX_SCHEMA_BYTES", second_slot[0].stat().st_size + 16)
    item = module._NamedTool(
        first["name"], (first["name"],), '{"padding":"' + "x" * 300 + '"}', "2" * 64
    )
    module._save_schemas(*first_slot, item)
    assert module._read_schemas(*first_slot) is None
    assert module._read_schemas(*second_slot).name == second["name"]
    assert len(list(tmp_path.iterdir())) == 1


def test_named_cache_rebuilds_invalid_row_with_intact_checksum(tmp_path, monkeypatch):
    discovery = load_mcp_module("mcp_discovery")
    registry = load_mcp_module("mcp_tool_registry")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    request = dict(server="vasp", tool="vasp_kpoints_plan", detail="full")
    original = discovery.chem_compute_list_tools(request, catalog=registry.build_tools)
    scope = discovery._schema_scope()
    root = tmp_path / "mcp-schemas"
    path, key = discovery._schema_slot(
        root, "vasp", "vasp_kpoints_plan", discovery.ExecutionMode.ASSIST, "full", scope
    )
    _, header, _ = path.read_bytes().split(b"\n", 2)
    body = header + b"\n{truncated:}"
    path.write_bytes(sha256(key.encode() + body).hexdigest().encode() + b"\n" + body)
    with discovery._MCP_DISCOVERY_CACHE_LOCK:
        discovery._clear_discovery_caches()
    fresh = discovery.chem_compute_list_tools(request, catalog=registry.build_tools)
    assert fresh["tools"] == original["tools"] and "schema_cache_hits" not in fresh


def test_structured_discovery_skill_keeps_full_schemas_across_stdio_processes(tmp_path):
    example = skill_example(
        "chem-real-compute-orchestration", "chem_compute_list_tools", case="structured-schema-reuse"
    )
    environment = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path)
    )
    with ExitStack() as stack:

        def start():
            process = stack.enter_context(start_mcp_server("compute", env_overrides=environment))
            stack.callback(process.terminate)
            initialize_mcp(process)
            assert (
                "vasp"
                in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)[
                    "servers"
                ]
            )
            return process

        def call(process, arguments, request_id):
            reply = mcp_request(
                process,
                dict(
                    jsonrpc="2.0",
                    id=request_id,
                    method="tools/call",
                    params=dict(name="chem_compute_list_tools", arguments=arguments),
                ),
            )
            return reply["result"]

        first = start()
        published = call_mcp_tool(
            first,
            "chem_compute_list_tools",
            {
                "server": "compute",
                "tool": "chem_compute_list_tools",
                "detail": "full",
            },
            3,
        )["tools"][0]
        jsonschema.validate(example, published["inputSchema"])
        compact = call(first, example, 4)
        complete = call(first, dict(example, text_mode="full"), 5)
        structured = compact["structuredContent"]
        text = json.loads(compact["content"][0]["text"])
        assert text["full_result"] == "structuredContent" and text["tool_count"] == 2
        assert (
            structured
            == complete["structuredContent"]
            == json.loads(complete["content"][0]["text"])
        )
        jsonschema.validate(structured, published["outputSchema"])
        search = dict(search_servers=["compute", "vasp", "md-analysis"], stage="analyze", limit=4)
        first_page = call(first, search, 6)["structuredContent"]
        second = start()
        second_page = call(second, search, 3)["structuredContent"]
        assert second_page["catalog_cache_hits"] == 3
        assert second_page["tools"] == first_page["tools"]
        engine_stages = call(
            second,
            {
                "search_servers": [
                    "electronic-post",
                    "md-analysis",
                    "reaction-profile",
                    "spectroscopy",
                ],
                "stage": "analyze",
                "limit": 32,
            },
            14,
        )["structuredContent"]
        assert {
            "sumo_band_dos_render",
            "md_analysis_aimd",
            "reaction_profile_energy_table",
            "spectroscopy_broaden_ir",
        } <= {item["name"] for item in engine_stages["tools"]}
        args = dict(example, selections={"vasp": ["vasp_kpoints_pln"]})
        failure = call(second, args, 4)["structuredContent"]
        assert failure["error"]["code"] == "unknown_tool"
        full = call(second, failure["next_call"]["arguments"], 5)["structuredContent"]
        vasp = next(row for row in structured["tools"] if row["server"] == "vasp")
        (tool,) = full["tools"]
        assert tool["name"] == vasp["name"] and tool["inputSchema"] == vasp["inputSchema"]
        gamma = {"strategy": "gamma"}
        jsonschema.validate(gamma, tool["inputSchema"])
        planned = call_mcp_tool(
            second,
            "chem_compute_call_tool",
            dict(
                server="vasp",
                tool=tool["name"],
                arguments=gamma,
            ),
            15,
        )
        assert planned["handler_executed"] and planned["result_status"] == "ok"
        assert planned["result"]["mesh"] == [1, 1, 1]
        assert planned["stage_response"]["scientific_qualification_passed"] is False
        pins = {row["server"]: {row["name"]: row["schema_version"]} for row in structured["tools"]}
        delta = call(second, dict(example, known_tool_versions=pins), 6)["structuredContent"]
        assert delta["tool_count"] == 0 and len(delta["reused_tools"]) == 2


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (ModuleNotFoundError, "optional_dependency_unavailable"),
        (FileNotFoundError, "catalog_files_unavailable"),
    ],
)
def test_discovery_isolates_failed_optional_catalog_and_retries(failure, reason):
    discovery = load_mcp_module("mcp_discovery")
    router = load_chem_mcp_server()
    calls = []
    broken = {"md-analysis"}

    def catalog(server):
        calls.append(server)
        if server in broken:
            raise failure("fixture missing catalog dependency")
        return {
            "example": router.ToolSpec(
                name="example",
                description="discover me",
                input_schema=router.object_schema({}),
                handler=lambda _: None,
            )
        }

    def call(args):
        return discovery.chem_compute_list_tools(args, catalog=catalog)

    found = call(dict(search_servers=["md-analysis", "vasp"], query="find nothing"))
    assert found["status"] == "partial"
    assert found["unavailable_servers"] == [dict(server="md-analysis", reason=reason)]
    searched = call(dict(search_servers=["md-analysis", "vasp"], query="discover"))
    assert searched["status"] == "partial" and searched["tools"][0]["server"] == "vasp"
    assert searched["retry_call"]["arguments"]["search_servers"] == ["md-analysis"]
    group = dict(selections={"md-analysis": ["example"], "vasp": ["example"]})
    response = call(group)
    assert response["status"] == "partial" and response["tool_count"] == 1
    assert response["tools"][0]["server"] == "vasp"
    assert calls.count("vasp") == 1
    broken.clear()
    retry = call(response["next_call"]["arguments"])
    assert retry["status"] == "ok" and retry["tools"][0]["server"] == "md-analysis"
    search_retry = call(searched["retry_call"]["arguments"])
    assert search_retry["status"] == "ok" and search_retry["tools"][0]["server"] == "md-analysis"
    ambiguous = call(dict(search_servers=["md-analysis", "vasp"], query="exmple"))
    proposed = ambiguous["next_call"]["arguments"]
    assert proposed["selections"] == {"md-analysis": ["example"], "vasp": ["example"]}
    assert [row["server"] for row in call(proposed)["tools"]] == ["md-analysis", "vasp"]


def test_catalog_recovers_after_index_description_changes_with_same_tool_names():
    discovery = load_mcp_module("mcp_discovery")
    router = load_chem_mcp_server()
    descriptions = {"one": "initial", "two": "unchanged"}

    def catalog(_):
        return {
            name: router.ToolSpec(
                name=name,
                description=description,
                input_schema=router.object_schema({}),
                handler=lambda _: None,
            )
            for name, description in descriptions.items()
        }

    def call(args):
        return discovery.chem_compute_list_tools(args, catalog=catalog)

    args = dict(search_servers=["vasp"], limit=1, refresh=True)
    first = call(args)
    cursor = first["next_call"]["arguments"]
    assert call(cursor)["tools"][0]["name"] == "two"
    descriptions["one"] = "updated description"
    changed = call(dict(cursor, refresh=True))
    assert changed["error"]["code"] == "catalog_version_mismatch"
    recovered = call(changed["next_call"]["arguments"])
    assert recovered["tools"][0]["description"] == descriptions["one"]
    assert call(dict(args, offset=3))["empty_reason"] == "catalog_offset_exhausted"


def test_two_concurrent_first_reads_build_only_selected_schema(monkeypatch, tmp_path):
    discovery = load_mcp_module("mcp_discovery")
    router = load_chem_mcp_server()
    original = discovery.mcp_tool_discovery_row
    registrations, definitions = [], []
    barrier = Barrier(2)

    def describe(server, tool, **options):
        definitions.append((server, tool.name))
        return original(server, tool, **options)

    def catalog(server):
        registrations.append(server)
        return {
            name: router.ToolSpec(
                name=name,
                description=name,
                input_schema=router.object_schema({}),
                handler=lambda _: None,
            )
            for name in ("chosen", "other")
        }

    def lookup(_):
        barrier.wait(timeout=5)
        return discovery.chem_compute_list_tools(
            {"server": "vasp", "tool": "chosen"}, catalog=catalog
        )

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(discovery, "mcp_tool_discovery_row", describe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lookup, [1, 2])
    assert first == second
    assert registrations == ["vasp"] and definitions == [("vasp", "chosen")]


@pytest.mark.parametrize("problem", [ENOSPC, EROFS])
def test_catalog_cache_disk_write_failure_leaves_discovery_usable(tmp_path, monkeypatch, problem):
    discovery = load_mcp_module("mcp_discovery")
    catalog = load_mcp_module("mcp_tool_registry").build_tools
    with monkeypatch.context() as always_failing:
        always_failing.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
        request = dict(search_servers=["vasp"], query="kpoints", limit=2)
        baseline = discovery.chem_compute_list_tools(dict(request, refresh=True), catalog=catalog)
        assert baseline["tools"]
        before = {path.name: path.read_bytes() for path in (tmp_path / "mcp-schemas").iterdir()}

        def fail(*args, **kwargs):
            raise OSError(problem, "fixture cache write failed")

        always_failing.setattr(discovery, "NamedTemporaryFile", fail)
        forced = discovery.chem_compute_list_tools(dict(request, refresh=True), catalog=catalog)
        assert forced["tools"] == baseline["tools"]
        assert before == {
            path.name: path.read_bytes() for path in (tmp_path / "mcp-schemas").iterdir()
        }
