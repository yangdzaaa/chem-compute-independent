"""Compact parameter lookup through both paths to the project and domain catalogs."""

import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

LIST = "chem_compute_list_tools"


def guide(*args):
    path = Path(__file__).resolve().parents[3] / ".codex/skills/chem-knowledge/guide.py"
    return json.loads(subprocess.check_output([sys.executable, "-B", str(path), *args, "--json"]))


def test_nested_names_actions_and_refresh_are_scoped_to_public_inputs():
    module = load_mcp_module("mcp_discovery")
    registry = load_mcp_module("mcp_tool_registry")
    fields = {
        "operation": {"enum": ["review_run"]},
        "user_input": {"default": "default_sentinel"},
        "nested": {"items": {"$ref": "#/$defs/cycle"}},
    }
    schema = {
        "properties": fields,
        "$defs": {
            "cycle": {"properties": {"reused_token": {"$ref": "#/$defs/cycle"}}},
            "unused": {"properties": {"unused_sentinel": {}}},
        },
    }

    def catalog(_):
        return {
            name: registry.ToolSpec(
                name=name,
                description=description,
                input_schema=public,
                handler=lambda _: {},
                output_schema={"properties": {"output_sentinel": {}}},
            )
            for name, description, public in (
                ("first", "demo", schema),
                ("second", "demo reused_token", {}),
            )
        }

    def lookup(q, **kwargs):
        return module.chem_compute_list_tools(
            dict(server="compute", query=q, **kwargs), catalog=catalog
        )

    for detail in ("index", "input", "full"):
        hits = lookup("DEMO Reused_Token", detail=detail)
        assert [r["name"] for r in hits["tools"]] == ["second", "first"]
    first = lookup("reused_token", limit=1)
    cursor = first["next_call"]["arguments"]
    assert module.chem_compute_list_tools(cursor, catalog=catalog)["tools"][0]["name"] == "first"
    assert lookup("review_run", limit=2)["match_count"] == 1
    for miss in ("review_ru", "unused_sentinel", "output_sentinel", "default_sentinel"):
        assert not lookup(miss)["tools"]
    del fields["nested"]
    stale = module.chem_compute_list_tools(dict(cursor, refresh=True), catalog=catalog)
    assert stale["error"]["code"] == "catalog_version_mismatch"


def test_chinese_example_headings_distinguish_intent_from_grammar():
    assert not guide("--examples", "上的")
    for question, case in (
        ("金属表面上的 CO 吸附构型", "auto_sites"),
        ("把小分子放到晶面上, 给我几个初始吸附位点", "auto_sites"),
        ("在表面放个分子", "auto_sites"),
        ("NO3 在 Cu(111) 上的吸附自由能", "adsorption-backfill"),
        ("中断的任务怎么恢复", "multi_engine_status"),
        ("核对反应路径缺失的对照", "path-evidence"),
        ("IRC 反应路径", "linked_path"),
        ("同一几何上的 ORCA 电子态", "orca_ordered_geometry"),
        ("xTB → Gaussian", "xtb_only_preview"),
        ("先用 xTB 优化水分子, 再生成 Gaussian 输入", "xtb_only_preview"),
        ("已有 xTB 候选转 Gaussian 输入", "candidate_bohr"),
        ("已有 XYZ 转 ORCA 输入", "candidate_bohr"),
        ("CO 在 Cu(111) 上的吸附自由能", "adsorption-backfill"),
        ("吸附自由能接入动力学网格", "adsorption-che-grid"),
    ):
        (hit,) = guide("--examples", question, "--limit", "1")
        assert hit["id"].split(":")[2] == case
        if case == "candidate_bohr":
            args = guide("--example", hit["id"])["template"]["arguments"]
            assert args["engine"] == ("orca" if "ORCA" in question else "gaussian")
        if case == "multi_engine_status":
            assert hit["tool"] == "chem_compute_project_status"
            assert guide("--example", hit["id"])["template"]["engine"] == "all"


def test_stdio_guide_to_exact_che_input_and_comparison(tmp_path):
    (hit,) = guide("--examples", "按反应计量求分步自由能和限制电位", "--limit", "1")
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        assert (
            call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["status"]
            == "ok"
        )
        for index, query in enumerate(
            ("vasp_adsorbate_harmonics", "vasp_sources", "plot_path_id", "potential_comparison"), 3
        ):
            result = call_mcp_tool(
                process, LIST, dict(server=hit["server"], query=query, detail="index"), index
            )
            assert hit["tool"] in {row["name"] for row in result["tools"]}
            assert all("inputSchema" not in row for row in result["tools"])
        result = call_mcp_tool(
            process,
            LIST,
            dict(search_servers=["compute", "visualization"], query="kinetic_sweep", limit=5),
            7,
        )
        assert {"chem_compute_campaign_plan_followups", "visualization_scientific_plot"} <= {
            row["name"] for row in result["tools"]
        }
        result = call_mcp_tool(
            process,
            LIST,
            dict(server=hit["server"], query="plot_path_id potential_comparison", detail="input"),
            8,
        )
        (selected,) = result["tools"]
        assert selected["name"] == hit["tool"]
        data = guide("--example", hit["id"])["template"]
        data["che_profile"].update(
            plot_path_id="peroxide", potential_comparison={"condition_index": 0, "window_v": [0, 1]}
        )
        jsonschema.validate(data, selected["inputSchema"])
        response = call_mcp_tool(process, selected["name"], data, 9)
        report = response["che_profile"]["potential_comparison"]
        assert report["pathways"][0]["limiting_steps"] == ["form", "release"]
        assert report["pathways"][1]["status"] == "unresolved"

        # This reference contains a bare domain payload, not a compute tool.
        (raw,) = guide(
            "--examples", "xvg_series", "--skill", "chem-md-real-compute-runbook", "--limit", "1"
        )
        assert raw["server"] is None and raw["path"].endswith("references/workflows.md")
        assert guide("--examples", "均方位移扩散", "--limit", "1") == [raw]
        example = guide("--example", raw["id"])
        query = example["next_call"]
        listing = call_mcp_tool(process, query["tool"], query["arguments"], 10)
        (domain,) = [item["server"] for item in listing["tools"] if item["name"] == raw["tool"]]
        assert domain == "md-analysis"
        args = dict(server=domain, tool=raw["tool"])
        schema = call_mcp_tool(process, LIST, dict(args, detail="input"), 11)["tools"][0][
            "inputSchema"
        ]
        jsonschema.validate(example["template"], schema)
        fit = call_mcp_tool(
            process, "chem_compute_call_tool", dict(args, arguments=example["template"]), 12
        )
        diagnostics = fit["result"]["msd_fit_diagnostics"]
        assert diagnostics["candidate_diffusion_cm2_s"] == pytest.approx(1e-8)

        # A valid tool route cannot turn an opt-in patch into a complete model.
        (partial,) = guide("--examples", "恒电位核验", "--limit", "1")
        assert partial["template_kind"] == "fragment"
        fragment = guide("--example", partial["id"])
        assert "不能证明" in fragment["usage"]
        patch = fragment["template"]["task"]["handoff"]["potential_response"]
        assert patch == {"require_verified_constant_potential": True}
        (complete,) = guide("--examples", "电位插值", "--limit", "1")
        assert complete["template_kind"] == "fixture"
        args = guide("--example", complete["id"])["template"]
        response = call_mcp_tool(process, complete["tool"], args, 13)
        assert response["status"] == "ok", str(response)[:400]
        result = response["required_followups"][0]
        provenance = result["rates"][0]["provenance"]["potential_response"]
        assert provenance["constant_potential_verified"] is False
        args["task"]["handoff"]["document"]["network"]["potential_response"].update(patch)
        blocked = call_mcp_tool(process, complete["tool"], args, 14)
        assert blocked["status"] == "BLOCK" and "no_verified_constant_potential" in repr(
            blocked["caveats"]
        )


def test_sdk_saved_sweep_schema_follows_guide_without_network_or_snapshot(tmp_path):
    import anyio
    from _mcp_test_helpers import router_stdio_parameters
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    server = router_stdio_parameters(
        tmp_path, CHEM_COMPUTE_AUTHORITY_DB="", CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
    )

    async def check():
        async with (
            stdio_client(server) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            tools = (await client.list_tools()).tools
            discovery = next(tool for tool in tools if tool.name == "chem_compute_list_servers")
            assert "chem-real-compute-orchestration/SKILL.md" in discovery.description
            reply = await client.call_tool("chem_compute_list_servers", {"compact": True})
            binding = reply.structuredContent["skill_binding"]
            entry = Path(binding["root"]) / binding["guide"]

            def lookup(*args):
                cmd = [sys.executable, "-I", "-B", str(entry), *args, "--json"]
                return json.loads(subprocess.check_output(cmd, cwd=tmp_path))

            schemas = {}
            for question in (
                "哪种产物占优", "已保存的动力学控制度表图", "将扫描覆盖度导出 CSV",
                "用已存自由能和正逆势垒准备动力学模型",
            ):
                (hit,) = lookup("--examples", question, "--limit", "1")
                assert "schema_call" not in hit and "template" not in hit
                detail = lookup("--example", hit["id"])
                call = detail["schema_call"]
                field = detail["schema_path"][-1]
                assert call["arguments"]["task"]["schema"] == field
                if field not in schemas:
                    response = await client.call_tool(call["tool"], call["arguments"])
                    assert not response.isError
                    result = response.structuredContent
                    assert result["status"] == "ok" and result["can_promote_to_success"] is False
                    assert "snapshot_token" not in result
                    schemas[field] = result["schema"]
                schema = schemas[field]
                selection = detail["template"]
                for part in detail["schema_path"]:
                    selection = selection[part]
                jsonschema.validate(selection, schema)
                if field == "kinetic_channel":
                    assert {"additional_channels", "reference_from_task_id"} <= schema["properties"].keys()
                    invalid = dict(selection, direction="guess")
                else:
                    assert {"compare", "include_plot", "transition_state"} <= schema["properties"].keys()
                    invalid = dict(selection, potential_scale="unspecified")
                with pytest.raises(jsonschema.ValidationError):
                    jsonschema.validate(invalid, schema)
            assert set(schemas) == {"kinetic_sweep", "kinetic_channel"}

    anyio.run(check)
