"""End-to-end pressure XVG selection, segmented Green-Kubo and irregular Helfand."""

import asyncio
import csv
import hashlib
import json

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from scipy.constants import Boltzmann

TOOL = "md_analysis_transport_properties"


def _write(path, time, values, order, unit):
    labels = ["Pres-XY", "Pres-XZ", "Pres-YZ"]
    legends = ['@ s0 legend "Pressure"'] + [
        f'@ s{i} legend "{labels[j]}"' for i, j in enumerate(order, 1)
    ]
    np.savetxt(
        path,
        np.column_stack([time, np.full(len(time), 1000), values[:, order]]),
        header=f'@ xaxis label "Time ({unit})"\n@ yaxis label "(bar)"\n' + "\n".join(legends),
        comments="",
    )


def _check_pressure(result, values):
    y = values - values.mean(axis=0)
    acf = np.asarray([(y[: len(y) - k] * y[k:]).mean(axis=0) for k in range(7)])
    np.testing.assert_allclose(result["correlation"], acf, atol=1e-12)
    integral = np.cumsum((acf[1:] + acf[:-1]) * 0.125, axis=0)
    expected = integral * 8e-27 * 1e10 * 1e-12 * 1e3 / (300 * Boltzmann)
    assert result["units"] == "mPa*s"
    assert result["correlation_units"] == "bar^2"
    assert result["cumulative_integral_units"] == "bar^2 ps"
    assert result["lag_pair_counts"] == list(range(len(y), len(y) - 7, -1))
    np.testing.assert_allclose(result["running_estimate"][1:], expected, rtol=1e-10)
    assert result["running_estimate"][-1] == result["estimate"]
    np.testing.assert_allclose(result["estimate"], expected[-1], rtol=1e-10)
    np.testing.assert_allclose(result["plateau"]["mean"], expected[1:4].mean(axis=0), rtol=1e-10)


def test_shear_file_to_transport_stdio(tmp_path):
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="gk_shear_file")
    args.update(
        project_root=str(tmp_path), replica_id="A", trajectory_ref="run-A", gk_stream_state={}
    )
    path = tmp_path / args["shear_xvg"]["path"]
    y = np.random.default_rng(129).normal(size=(64, 3)) * [1, 2, 3]
    time = np.arange(64) * 0.25
    _write(path, time[:32] * 1000, y[:32], [1, 2, 0], "fs")
    args["shear_xvg"]["expected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    second = tmp_path / "restart.xvg"
    _write(second, time[31:], y[31:], [2, 0, 1], "ps")
    alternate = tmp_path / "irregular.xvg"
    irregular = np.cumsum(np.tile([0.25, 0.5], 16))
    _write(alternate, irregular, np.tile([1, -2, 4], (len(irregular), 1)), [0, 2, 1], "ps")

    async def run():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            route = dict(server="md-analysis", tool=TOOL)
            schema = await session.call_tool("chem_compute_list_tools", dict(route, detail="full"))
            assert "shear_xvg" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]

            async def call(payload, error=False):
                reply = await session.call_tool(
                    "chem_compute_call_tool", dict(route, arguments=payload)
                )
                content = reply.structuredContent
                assert content["status"] == ("error" if error else "ok"), str(content)[:900]
                return content.get("result")

            first = await call(args)
            source = first["shear_source"]
            assert source["source_sha256"] == args["shear_xvg"]["expected_sha256"]
            assert source["row_count"] == 32 and source["selected_rows"] == 24
            assert source["observed_window_ps"] == [2, 7.75] and source["time_unit"] == "fs"
            assert source["series_indices"] == {"Pres-XY": 3, "Pres-XZ": 1, "Pres-YZ": 2}
            _check_pressure(first, y[8:32])
            joined = await call(
                args
                | dict(shear_xvg=dict(path=second.name), gk_stream_state=first["gk_stream_state"])
            )
            assert joined["stream_samples"] == dict(total=56, appended=32, boundary_duplicates=1)
            _check_pressure(joined, y[8:])

            runs = skill_example("chem-md-real-compute-runbook", TOOL, case="gk_pressure_runs")
            runs["project_root"] = str(tmp_path)
            other = tmp_path / "other.xvg"
            # The xy estimates cross within the plateau. Its SEM therefore
            # differs from averaging the per-lag SEMs.
            independent = np.random.default_rng(71).normal(size=(64, 3)) * [1.5, 1, 2]
            _write(other, time, independent, [2, 0, 1], "ps")
            comparison = await call(runs)
            run_a, run_b = comparison["replicas"]
            assert [s["appended"] for s in run_a["segments"]] == [24, 32]
            assert run_a["state_sha256"] == joined["gk_stream_state"]["sha256"]
            assert comparison["samples_appended"] == 120
            assert all("gk_stream_state" not in row["result"] for row in comparison["replicas"])
            _check_pressure(run_a["result"], y[8:])
            _check_pressure(run_b["result"], independent)
            expected = np.asarray([r["result"]["plateau"]["mean"] for r in comparison["replicas"]])
            np.testing.assert_allclose(comparison["replica_summary"]["mean"], expected.mean(axis=0))
            np.testing.assert_allclose(
                comparison["replica_summary"]["sem"], np.abs(expected[0] - expected[1]) / 2
            )
            curves = np.array([r["result"]["running_estimate"] for r in comparison["replicas"]])
            trace = comparison["replica_summary"]["running"]
            assert trace["status"] == "matched_lags"
            np.testing.assert_allclose(trace["mean"], curves.mean(axis=0))
            np.testing.assert_allclose(trace["sem"], abs(curves[0] - curves[1]) / 2)
            assert not np.allclose(
                np.mean(trace["sem"][2:5], axis=0),
                comparison["replica_summary"]["sem"],
                rtol=1e-6,
                atol=0,
            )
            report = runs | dict(gk_report=dict(destination="review"), curve_page=dict(limit=0))
            review = tmp_path / "review"
            await call(report, True)
            assert not review.exists()
            report["execute"] = True
            receipt = await call(report)
            assert receipt["replicas"][0]["result"]["running_estimate"] == []
            assert receipt["replica_summary"]["running"] == dict(status="no_display_points")
            for name, digest in receipt["report"]["file_sha256"].items():
                assert hashlib.sha256((review / name).read_bytes()).hexdigest() == digest
            archive = json.loads((review / "analysis.json").read_text())["result"]
            assert archive["replica_summary"]["running"] == trace
            with (review / "green-kubo.csv").open() as stream:
                table = list(csv.DictReader(stream))
            assert len(table) == 3 * 3 * 7
            assert table[6]["lag_pairs"] == "50"
            assert float(table[6]["coefficient"]) == pytest.approx(curves[0, -1, 0])
            assert float(table[6]["raw_integral"]) == pytest.approx(
                run_a["result"]["cumulative_integral"][-1][0]
            )
            for j, component in enumerate(("xy", "xz", "yz")):
                plot = json.loads((review / f"gk-{component}.plot.json").read_text())
                assert plot["y_axis"]["unit"] == "mPa*s"
                assert [g["value"] for g in plot["guides"]] == [0.5, 1.0]
                mean = plot["datasets"][-1]
                assert (
                    mean["source"]["source_sha256"]
                    == receipt["report"]["file_sha256"]["analysis.json"]
                )
                assert [p["y"] for p in mean["points"]] == pytest.approx(
                    curves[:, :, j].mean(axis=0)
                )
                assert [p["error"] for p in mean["points"]] == pytest.approx(
                    np.asarray(trace["sem"])[:, j]
                )
                assert (review / f"gk-{component}.png").read_bytes().startswith(b"\x89PNG")
            await call(report, True)

            a, b = runs["shear_xvg"]["runs"]
            one = await call(runs | dict(shear_xvg=dict(runs=[a])))
            assert one["samples"] == 56
            _check_pressure(one, y[8:])
            # Different columns and clock units, plus an independent-looking
            # window. The pressure history still came from the first file.
            _write(other, time[:32], y[:32], [2, 1, 0], "ps")
            b["segments"][0]["window_ps"] = [0, 4.75]
            repeated = await call(runs)
            assert repeated["replica_summary_status"] == "reused_shear_source"
            assert repeated["shared_shear_history_sha256"] == [source["shear_history_sha256"]]
            assert "replica_summary" not in repeated
            a["segments"][1]["window_ps"] = [8.25, 15.75]
            await call(runs, True)
            a["segments"][1].pop("window_ps")
            changed = y[31:].copy()
            changed[0, 0] += 1
            _write(second, time[31:], changed, [2, 0, 1], "ps")
            await call(runs, True)
            await call(args | dict(observable_unit="e_nm_ps"), True)
            await call(args | dict(shear_xvg=dict(path=alternate.name)), True)
            await call(args | dict(shear_xvg=dict(path=second.name, window_ps=[0, 20])), True)
            await call(
                args | dict(shear_xvg=dict(path=second.name, expected_sha256="0" * 64)), True
            )
            await call(args | dict(variable_volume=True), True)
            alternate_args = dict(
                method="einstein_helfand",
                property="viscosity",
                project_root=str(tmp_path),
                shear_xvg=dict(path=alternate.name),
                volume_nm3=8,
                temperature_k=300,
                max_sample_gap_ps=0.5,
                fit_start_ps=0.25,
                fit_end_ps=1,
                lags_ps=[0, 0.25, 0.5, 0.75, 1],
            )
            eh = await call(alternate_args)
            assert eh["fit_slope"] == pytest.approx(np.array([1, 4, 16]) * 1.25)
            assert eh["lag_sampling"] == "interpolated_observed_origins"
            await call(alternate_args | dict(max_sample_gap_ps=0.25), True)
            original = alternate.read_text()
            for change in (
                original.replace("(bar)", "(kPa)"),
                original.replace("Pres-YZ", "Pres-XY"),
                original.replace("Time (ps)", "Lag (ps)"),
            ):
                alternate.write_text(change)
                await call(alternate_args, True)

    asyncio.run(run())
