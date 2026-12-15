"""Dispatch reuses tool specifications, but never request-specific state."""

import asyncio
from types import SimpleNamespace

from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module


def test_dispatch_shares_catalog_but_revalidates_and_reexecutes(monkeypatch):
    host = load_chem_mcp_server()
    sdk = load_mcp_module("mcp_sdk_requests")
    lifecycle = load_mcp_module("mcp_lifecycle_values")
    router = host.build_tools("compute")
    builds = []
    calls = []

    def catalog(server):
        builds.append(server)
        field = "x" if len(builds) == 1 else "y"

        def handle(arguments):
            calls.append(arguments[field])
            return {"status": "ok", "counter": len(calls)}

        tool = host.ToolSpec(
            name="fixture_plan",
            description="Fixture",
            input_schema=host.object_schema({field: {"type": "integer"}}, required=[field]),
            handler=handle,
        )
        return {tool.name: tool}

    for name in ("mcp_router_catalog", "mcp_sdk_requests", "mcp_router_call", "mcp_lifecycle_values"):
        monkeypatch.setattr(load_mcp_module(name), "build_tools", catalog)

    target = {"server": "vasp", "tool": "fixture_plan"}

    def call(**kwargs):
        args = dict(target, tool="mcp__chem_vasp__fixture_plan", arguments=kwargs)
        return asyncio.run(
            sdk._handle_sdk_call_tool(None, "compute", router, "chem_compute_call_tool", args)
        ).structuredContent

    assert host.chem_compute_list_tools(dict(target, detail="full"))["status"] == "ok"
    assert lifecycle.lifecycle_filtered_target_arguments(**target, arguments={"x": 7}) == {"x": 7}
    assert lifecycle.lifecycle_required_fields_missing(**target, arguments={}) == ["x"]
    assert call(x=1)["result"]["counter"] == 1
    assert call(x=1)["result"]["counter"] == 2
    assert call(x="bad")["error"]["code"] == "schema_validation_failed"
    assert calls == [1, 1]
    assert builds == ["vasp"]

    host.chem_compute_list_tools(dict(target, refresh=True))
    assert call(x=1)["error"]["code"] == "schema_validation_failed"
    assert call(y=9)["result"]["counter"] == 3
    assert calls == [1, 1, 9]
    assert builds == ["vasp", "vasp"]


def test_scoped_loader_cannot_leak_handlers_to_later_requests(monkeypatch):
    host = load_chem_mcp_server()
    loader = load_mcp_module("mcp_loader")
    target = {"server": "vasp", "tool": "fixture_scoped_plan"}
    for scope in ("first", "second"):
        tool = host.ToolSpec(
            name=target["tool"],
            description=f"Scoped tool {scope}",
            input_schema=host.object_schema({}),
            handler=lambda args, tag=scope: {"status": "ok", "scope": tag},
        )
        monkeypatch.setattr(
            loader, "load_server_module", lambda server, spec=tool: SimpleNamespace(tools=lambda: [spec])
        )
        schema = host.chem_compute_list_tools(dict(target, detail="full"))
        assert schema["tools"][0]["description"] == f"Scoped tool {scope}"
        result = host.chem_compute_call_tool(dict(target, arguments={}))
        assert result["result"]["scope"] == scope
