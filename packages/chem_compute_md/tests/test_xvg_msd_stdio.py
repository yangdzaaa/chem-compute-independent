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


def test_project_file_replica_fits(tmp_path):
    import csv
    import json

    import numpy as np

    args = example("xvg_replicas") | dict(project_root=str(tmp_path))
    first, second = args["xvg_files"]
    a, b = [tmp_path / spec["path"] for spec in (first, second)]
    a.write_text(
        '@ xaxis label "Time (ns)"\n@ yaxis label "MSD (nm^2)"\n@ s0 legend "MSD (xy)"\n0 0\n1 .004\n2 .008\n3 .012\n4 .016\n'
    )
    header = '@ xaxis label "Time (ps)"\n@ yaxis label "MSD (angstrom^2)"\n@ s0 legend "MSD (xy)"\n'
    data = "0 0\n1000 .8\n2000 1.6\n3000 2.4\n4000 3.2\n"
    b.write_text(header + data)
    first["expected_sha256"] = hashlib.sha256(a.read_bytes()).hexdigest()

    async def run():
        async with (
            stdio_client(router_stdio_parameters(tmp_path)) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            route = dict(server="md-analysis", tool=TOOL)
            schema = await session.call_tool("chem_compute_list_tools", dict(route, detail="full"))
            assert "xvg_files" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]

            async def call(*files, status="ok", **extra):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(route, arguments=args | dict(xvg_files=list(files)) | extra),
                )
                payload = response.structuredContent
                assert payload["status"] == status, str(payload)[:900]
                return payload.get("result")

            result = await call(first, second)
            assert result["replica_summary_status"] == "descriptive"
            summary = result["replica_summary"]
            assert summary["fit_count"] == 4
            assert summary["fit_bounds_ps"] == pytest.approx([1000, 4000])
            assert summary["signed_slope_nm2_ps"] == pytest.approx(6e-6)
            assert summary["candidate_diffusion_cm2_s"] == pytest.approx(1.5e-8)
            assert summary["candidate_sem_cm2_s"] == pytest.approx(0.5e-8)
            assert not result["publication_ready"]
            row = result["replicas"][1]
            assert row["msd_fit_diagnostics"]["actual_fit_window"] == [1000, 4000]
            assert row["display"]["points"][-1] == [4000, 3.2]
            assert row["source_sha256"] == hashlib.sha256(b.read_bytes()).hexdigest()
            output = tmp_path / "report"
            options = dict(msd_report=dict(destination="report", compact=True))
            await call(first, second, status="error", **options)
            options["execute"] = True
            await call(first, second | dict(time_unit="ns"), status="blocked", **options)
            assert not output.exists()
            saved = await call(first, second, **options)
            assert "display" not in saved["replicas"][0]
            manifest = saved["report"]
            for name, digest in manifest["file_sha256"].items():
                assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
            assert (output / "msd-0.png").read_bytes().startswith(b"\x89PNG")
            plot = json.loads((output / "msd-0.plot.json").read_text())
            assert [guide["value"] for guide in plot["guides"]] == pytest.approx([1000, 4000])
            for i, series in enumerate(plot["datasets"], 1):
                assert [point["x"] for point in series["points"]] == pytest.approx(
                    np.arange(5) * 1000
                )
                assert [point["y"] for point in series["points"]] == pytest.approx(
                    np.arange(5) * i * 0.004
                )
                assert (
                    series["source"]["source_sha256"] == result["replicas"][i - 1]["source_sha256"]
                )
            with (output / "msd-fits.csv").open() as stream:
                table = list(csv.DictReader(stream))
            assert len(table) == 3 and table[-1]["file_number"] == "mean"
            assert float(table[-1]["candidate_replica_sem_cm2_s"]) == pytest.approx(0.5e-8)
            assert (
                json.loads((output / "analysis.json").read_text())["result"]["replicas"]
                == result["replicas"]
            )
            await call(first, second, status="error", **options)
            assert (await call(first))["replica_summary_status"] == "single_file"
            assert (await call(dict(path="a.xvg"), second))[
                "replica_summary_status"
            ] == "missing_trajectory_ref"
            for key in ("trajectory_ref", "replica_id"):
                same = await call(first, second | {key: first[key]})
                assert same["replica_summary_status"] == "reused_" + key
                assert "replica_summary" not in same
            conflict = await call(first, second | dict(time_unit="ns"), status="blocked")
            assert conflict["blockers"] == ["xvg_msd_unit_conflict"]
            assert len(conflict["replicas"]) == 2
            await call(first | dict(expected_sha256="0" * 64), status="error")
            await call(first | dict(path="../a.xvg"), status="error")
            b.write_text(header + data.replace("2000", "2100"))
            assert (await call(first, second))["replica_summary_status"] == "different_lag_support"
            b.write_text(header.replace("xy", "xz") + data)
            assert (await call(first, second))["replica_summary_status"] == "different_series"
            b.write_text(header + "0 0\n1000 .4\n2000 .8\n3000 1.2\n4000 1.6\n")
            assert (await call(first, second))["replica_summary_status"] == "reused_signal"
            b.write_text(header + "0 0\n1000 3.2\n2000 2.4\n3000 1.6\n4000 .8\n")
            negative = await call(first, second)
            assert negative["replica_summary_status"] == "nonpositive_member_slope"
            assert negative["replica_summary"]["signed_slope_nm2_ps"] == pytest.approx(-2e-6)
            assert negative["replica_summary"]["candidate_diffusion_cm2_s"] is None

            # More than the inline transport limit. Include a short transient
            # between uniform samples and a column from another group.
            times = np.arange(40_001) / 10
            msd = 4e-6 * times
            msd[12001:12009] += 0.002
            long = tmp_path / "large.xvg"
            np.savetxt(
                long,
                np.column_stack([times, 2 * msd, msd]),
                fmt="%.12f",
                header='@ xaxis label "Time (ps)"\n@ yaxis label "MSD (nm^2)"',
                comments="",
            )
            assert long.stat().st_size > 1_000_000
            file = dict(path=long.name, time_unit="ps", xvg_series_index=1)
            large = (await call(file))["replicas"][0]
            assert large["display"]["sampled"] and large["fit_count"] == 30001
            assert any(1200 < t < 1201 and m > 0.006 for t, m in large["display"]["points"])
            fit = times >= 1000
            slope, _ = np.linalg.lstsq(
                np.column_stack([times[fit], np.ones(fit.sum())]), msd[fit], rcond=None
            )[0]
            assert large["signed_slope_nm2_ps"] == pytest.approx(slope, rel=1e-10)
            assert abs(slope - 4e-6) > 1e-10
            assert large["msd_fit_diagnostics"]["header_evidence"]["series_index"] == 1

    asyncio.run(run())
