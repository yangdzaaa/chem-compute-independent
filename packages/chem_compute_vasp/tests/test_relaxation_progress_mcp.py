"""Source-bound terminal labels and advice from the documented VASP recovery tool."""

import asyncio
import hashlib

from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

from mcp import ClientSession

from .test_relaxation_progress import HEADER, POSCAR, trace


def test_advice_separates_observed_counts_from_forecasts(tmp_path):
    project = tmp_path.resolve()
    doc = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_recovery_advice", case="tilted_relax"
    )
    doc["arguments"]["workdir"] = str(project)
    path = project / "OUTCAR"
    for name in ("POSCAR", "CONTCAR"):
        (project / name).write_text(POSCAR)

    async def run():
        async with (
            stdio_client(router_stdio_parameters(project)) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server=doc["server"], tool=doc["tool"], detail="input"),
            )
            assert schema.structuredContent["tools"][0]["inputSchema"]["required"] == ["workdir"]

            async def observe(text, g=-0.03):
                (project / "INCAR").write_text(
                    f"IBRION=2\nNSW=18\nEDIFFG={g}\nNELM=60\nEDIFF=1E-5\n"
                )
                path.write_text(text.replace("-0.03", str(g)))
                response = await session.call_tool("chem_compute_call_tool", doc)
                envelope = response.structuredContent
                assert envelope["status"] == "ok", envelope.get("error")
                result = envelope["result"]
                assert result["trajectory_advice"]["advisory_only"]
                health = result["diagnosis"]["trajectory_health"]
                assert health["trajectory_advice"] == result["trajectory_advice"]
                assert health["remaining_steps"]["prediction_interval"] is None
                return result, health

            start = "vasp.6.4.3\n" + HEADER
            tail = "reached required accuracy\nGeneral timing and accounting informations\n"
            prefix = start + trace([0.8, 0.5, 0.4, 0.3, 0.2], [0] * 5)
            terminal = (prefix + trace([0.01], [0], start=6)).replace(
                " ----\n free energy",
                " ----\n FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n free energy",
            ) + tail
            before, live = await observe(prefix)
            assert before["trajectory_advice"]["action"] == "continue_monitoring"
            assert live["remaining_steps"]["unused_nsw_after_complete_step"] == 13
            assert "retrospective_only" not in live["remaining_steps"]
            for g in (-0.03, 0.01):
                result, h = await observe(terminal, g)
                assert result["failure_class"] == "converged"
                assert result["trajectory_advice"]["action"] == "review_terminal"
                end = h["remaining_steps"]
                assert end["status"] == "observed_converged"
                assert end["observed_remaining_steps"] == 0 and end["terminal_iteration"] == 6
                assert end["unused_nsw_after_complete_step"] == 12
                retrospective = end["retrospective_only"]
                assert retrospective["additional_steps_after_window"] == {"5": 1}
                assert (
                    retrospective["outcar_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
                )
            for bad, g in (
                (terminal, 0),
                (terminal.removesuffix(tail), -0.03),
                (terminal.replace("Iteration 6", "Iteration 8"), -0.03),
                (terminal.replace("Iteration 6( 1)", "POTIM = 0.1\nIteration 6( 1)"), -0.03),
                (terminal.replace("EDIFF is reached", "NELM reached", 1), -0.03),
                (terminal.replace("FREE ENERGIE", "not a footer"), 0.01),
                (terminal + "\nvasp.6.4.3\nIteration 1( 1)\n", -0.03),
            ):
                _, h = await observe(bad, g)
                assert "observed_remaining_steps" not in h["remaining_steps"]
                assert "retrospective_only" not in h["remaining_steps"]
            osc, _ = await observe(start + trace([0.7, 0.4, 0.6, 0.3, 0.5]))
            assert osc["trajectory_advice"]["action"] == "review_optimizer"
            assert any("POTIM" in row for row in osc["recommendations"])
            _, retry = await observe(prefix)
            assert retry["remaining_steps"] == live["remaining_steps"]
            assert retry["segments"] == live["segments"]

    asyncio.run(run())
