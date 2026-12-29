"""Exercise both documented diffusion inputs via the MCP router."""

import asyncio
import hashlib

import pytest
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

from mcp import ClientSession

TOOL = "md_analysis_diffusion_from_msd"


def example(case):
    return skill_example("chem-md-real-compute-runbook", TOOL, case=case, reference="workflows.md")


def test_msd_xvg_source_and_recovery(tmp_path):
    async def run():
        async with (
            stdio_client(router_stdio_parameters(tmp_path)) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            route = dict(server="md-analysis", tool=TOOL)
            schema = await session.call_tool("chem_compute_list_tools", dict(route, detail="full"))
            properties = schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            assert {"time", "msd", "xvg_text", "xvg_series_index"} <= properties.keys()

            async def request(payload):
                response = await session.call_tool(
                    "chem_compute_call_tool", dict(route, arguments=payload)
                )
                return response.structuredContent

            source = example("xvg_series")
            first = (await request(source))["result"]
            fit = first["msd_fit_diagnostics"]
            assert fit["source_sha256"] == hashlib.sha256(source["xvg_text"].encode()).hexdigest()
            assert fit["candidate_diffusion_cm2_s"] == pytest.approx(1e-8)
            assert first["plot_data"]["series"][1]["points"][-1] == [3, 0.012]
            assert not first["publication_ready"] and not first["units_validated"]
            bulk = example("cubic_finite_size")
            bad = dict(source, time_unit="ps", finite_size=bulk["finite_size"])
            envelope = await request(bad)
            assert envelope["status"] == "blocked"
            blocked = envelope["result"]
            assert blocked["status"] == "BLOCK"
            assert blocked["blockers"] == ["xvg_msd_unit_conflict"]
            assert blocked["plot_data"] == first["plot_data"]
            assert not blocked["declared_unit_conversion_validated"]
            diag = blocked["msd_fit_diagnostics"]
            assert "candidate_diffusion_cm2_s" not in diag
            assert "finite_size_sensitivity" not in diag
            assert (await request(dict(source, msd=bulk["msd"])))["status"] == "error"
            assert (await request(dict(bulk, xvg_series_index=0)))["status"] == "error"
            assert (await request(source))["result"]["msd_fit_diagnostics"] == fit
            cubic = (await request(bulk))["result"]["msd_fit_diagnostics"]
            assert cubic["candidate_diffusion_cm2_s"] == pytest.approx(1e-5)
            assert cubic["finite_size_sensitivity"]["status"] == "sensitivity_only"

    asyncio.run(run())
