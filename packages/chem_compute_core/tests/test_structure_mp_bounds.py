"""Keep the official SDK's empty ID selection distinct from a full collection."""

from types import SimpleNamespace

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    import_structure_server,
    initialize_mcp,
    mcp_request,
    portable_test_binding,
    skill_example,
    start_mcp_server,
)
from jsonschema import validate


@pytest.fixture
def scoped_sdk(monkeypatch):
    tools = pytest.importorskip("mp_api.mcp.tools")
    structure = import_structure_server()
    calls = []

    def summary(**kwargs):
        calls.append(("summary", kwargs))
        if kwargs.get("formula") or kwargs.get("chemsys"):
            return []
        return [{"material_id": mid} for mid in kwargs.get("material_ids") or ["mp-149"]]

    def descriptions(**kwargs):
        calls.append(("robocrys", kwargs))
        return [{"material_id": "mp-149", "description": "Unrelated Si"}]

    class Client:
        materials = SimpleNamespace(
            summary=SimpleNamespace(search=summary),
            similarity=SimpleNamespace(search=lambda **kwargs: []),
            robocrys=SimpleNamespace(search_docs=descriptions),
            thermo=SimpleNamespace(get_phase_diagram_from_chemsys=lambda *args: None),
        )

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(
        tools.MPCoreMCP, "reset_client", lambda self: setattr(self, "client", Client())
    )
    monkeypatch.setenv("CHEM_COMPUTE_MATERIALS_PROJECT_API_KEY", "isolated-sdk")
    return structure, calls


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("mp_search", {"query": "Cu999O"}),
        ("mp_fetch", {"idx": "Cu999O"}),
        ("mp_fetch_many", {"str_idxs": "Cu999O,Cu998O"}),
    ],
)
def test_empty_selection_does_not_read_unfiltered_collections(scoped_sdk, tool, args):
    structure, calls = scoped_sdk
    result = getattr(structure, tool)(args)
    assert [key for key, _ in calls] == ["summary"]
    assert result.get("result") in (None, [], {"results": []})
    if tool == "mp_fetch":
        assert result["blockers"] == ["materials_project_no_match"]
    else:
        assert result["status"] == "ok"


def test_mixed_request_preserves_only_resolved_ids(scoped_sdk):
    structure, calls = scoped_sdk
    result = structure.mp_fetch_many({"str_idxs": "Cu999O,mp-149"})
    assert [doc["id"] for doc in result["result"]] == ["mp-149"]
    assert calls[-1][1]["material_ids"] == ["mp-149"]


def test_fetch_all_does_not_silently_ignore_a_page_filter(scoped_sdk):
    structure, calls = scoped_sdk
    result = structure.mp_fetch_all({"page": 1})
    assert result["status"] == "blocked" and not calls


def test_explicit_ids_as_a_bounded_page(scoped_sdk):
    structure, calls = scoped_sdk
    example = skill_example("chem-scientific-modeling", "mp_fetch_many", case="two_ids")
    result = structure.mp_fetch_many(example["arguments"])
    assert {doc["id"] for doc in result["result"]} == {"mp-149", "mp-30"}
    assert all(set(args["material_ids"]) == {"mp-149", "mp-30"} for _, args in calls)


def test_full_fetch_is_unfiltered_on_an_isolated_collection_only(scoped_sdk):
    structure, calls = scoped_sdk
    result = structure.mp_fetch_all({})
    assert [doc["id"] for doc in result["result"]] == ["mp-149"]
    assert all(args["material_ids"] is None for _, args in calls)


@pytest.mark.parametrize(
    ("expected", "returned", "matches"),
    [
        ("mp-149", "mp-aaaaaaft", True),
        ("mp-aaaaaabe", "mp-30", True),
        ("mp-149", "mp-aaaaaabe", False),
        ("mp-149", "other-aaaaaaft", False),
        ("mp-149", "mp-fT", False),
        ("mp-149", "mp-149a", False),
    ],
)
def test_provider_record_identity_across_mpid_representations(expected, returned, matches):
    pytest.importorskip("emmet.core.mpid")
    import_structure_server()
    from servers.structure_sources import _materials_project_structure_data

    site = {"lattice": {"a": 3.6}}
    data = {"data": [{"material_id": returned, "structure": site}]}
    assert _materials_project_structure_data(data, expected_record_id=expected) == (
        site if matches else None
    )


def test_missing_thermodynamic_dataset_cannot_be_reported_as_authentication_failure(scoped_sdk):
    structure, _ = scoped_sdk
    result = structure.mp_get_phase_diagram_from_elements({"elements": "Li,F"})
    assert result["status"] == "blocked"
    assert result["blockers"] == ["materials_project_phase_diagram_unavailable"]
    assert "authenticated" not in result and "result" not in result


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("mp_search", {"query": " "}),
        ("mp_fetch", {"idx": "mp-149,mp-30"}),
        ("mp_fetch_many", {"str_idxs": "mp-149, "}),
        ("mp_get_phase_diagram_from_elements", {"elements": "Si,"}),
    ],
)
def test_invalid_provider_queries_are_blocked_before_lookup(scoped_sdk, name, args):
    structure, calls = scoped_sdk
    result = getattr(structure, name)(args)
    assert result["status"] == "blocked" and not calls
    assert result["blockers"] == ["materials_project_invalid_query"]


def test_unconfigured_source_mcp_rejects_bulk_and_bounded_lookups(tmp_path):
    if portable_test_binding():
        pytest.skip("only source subprocesses use this explicit empty credential environment")
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_MATERIALS_PROJECT_API_KEY": "",
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        },
    )
    try:
        initialize_mcp(process)
        assert (
            "structure"
            in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        )
        methods = mcp_request(
            process, {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
        )
        direct = next(
            tool
            for tool in methods["result"]["tools"]
            if tool["name"] == "chem_compute_mp_fetch_all"
        )
        schemas = call_mcp_tool(
            process, "chem_compute_list_tools", {"server": "structure", "detail": "input"}, 4
        )
        by_name = {spec["name"]: spec["inputSchema"] for spec in schemas["tools"]}
        assert by_name["mp_fetch_all"] == direct["inputSchema"]
        assert (
            not direct["inputSchema"]["properties"]
            and not direct["inputSchema"]["additionalProperties"]
        )
        example = skill_example("chem-scientific-modeling", "mp_fetch_many", case="two_ids")
        validate(example["arguments"], by_name["mp_fetch_many"])
        page = call_mcp_tool(process, "chem_compute_call_tool", example, 5)["result"]
        assert page["blockers"] == ["materials_project_api_key_missing"]
        full = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(server="structure", tool="mp_fetch_all", arguments={}),
            6,
        )["result"]
        assert full == call_mcp_tool(process, direct["name"], {}, 7)
        assert full["blockers"] == page["blockers"]
    finally:
        process.stdin.close()
        process.wait(timeout=20)
