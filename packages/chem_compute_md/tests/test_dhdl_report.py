"""Native lambda identity and sampling survive compact report generation."""

import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import build_figure
from chem_compute_md.free_energy import R_KJ_MOL_K
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_dhdl_continuations import TOOL, _fixture


def test_dhdl_report_stdio(tmp_path):
    pymbar = pytest.importorskip("pymbar")
    args, values = _fixture(tmp_path)
    entries = args["gromacs_dhdl_windows"]
    for window in entries:
        for item in [window, *window.get("continuations", [])]:
            item["path"] = Path(item["path"]).name

    async def run():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(spec, folder=None, *, execute=True, expected="ok"):
                kwargs = dict(project_root=str(tmp_path), **spec)
                if folder:
                    kwargs.update(
                        execute=execute, dhdl_report=dict(destination=folder, compact=True)
                    )
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=TOOL, arguments=kwargs),
                )
                payload = reply.structuredContent
                assert payload["status"] == expected, str(payload)[:1100]
                return payload["result"]

            # Native index one is evaluated but never sampled. Matrix row one is state two.
            unsampled = args | dict(
                gromacs_dhdl_windows=[entries[0], entries[2]], gromacs_unsampled_target_indices=[1]
            )
            before = await call(unsampled)
            assert "report" not in before
            checks = before["overlap_diagnostics"]
            assert checks["threshold_source"] == "floating_point_floor"
            assert checks["requested_threshold"] is None
            assert checks["weakest_adjacent_link_state_indices"] == [0, 2]
            assert checks["weakest_adjacent_link_row_indices"] == [0, 1]
            broken = await call(unsampled | dict(minimum_sampled_overlap=0.99), expected="blocked")
            diagnostic = broken["identifiability"]
            assert diagnostic["threshold_source"] == "explicit"
            assert diagnostic["sampled_components"] == [[0], [2]]
            assert diagnostic["weakest_adjacent_link_state_indices"] == [0, 2]
            assert diagnostic["weakest_adjacent_link_row_indices"] == [0, 1]
            # Now the native starting state is unsampled, not the middle one.
            start_target = await call(
                args
                | dict(
                    gromacs_dhdl_windows=entries[1:],
                    gromacs_unsampled_target_indices=[0],
                    minimum_sampled_overlap=0,
                )
            )
            assert start_target["overlap_diagnostics"]["threshold_source"] == "explicit"
            assert start_target["overlap_diagnostics"]["requested_threshold"] == 0
            endpoint = start_target["native_endpoints"]
            assert endpoint["state_indices"] == [0, 2] and endpoint["sampled"] == [False, True]
            assert endpoint["matrix_rows"] == [2, 1]
            assert endpoint["delta_kj_mol"] == start_target["free_energy_differences_kj_mol"][2][1]
            assert (
                endpoint["standard_uncertainty_kj_mol"] == start_target["uncertainty_kj_mol"][2][1]
            )
            assert not (tmp_path / "mbar").exists()
            await call(unsampled, "mbar", execute=False, expected="blocked")
            assert not (tmp_path / "mbar").exists()
            bad = entries[0] | dict(continuations=[dict(path="missing.xvg")])
            await call(
                unsampled | dict(gromacs_dhdl_windows=[bad, entries[2]]),
                "missing",
                expected="blocked",
            )
            assert not (tmp_path / "missing").exists()
            mbar = await call(unsampled, "mbar")
            await call(unsampled, "mbar", expected="blocked")
            ti = await call(
                {
                    k: v
                    for k, v in (args | dict(method="ti", blocks=2)).items()
                    if k != "include_sample_indices"
                },
                "ti",
            )
            bar = await call(args | dict(method="bar", blocks=2), "bar")
            return mbar, ti, bar

    mbar, ti, bar = asyncio.run(run())
    assert mbar["report"]["state_rows"] == [0, 2, 1]
    assert mbar["report"]["weakest_adjacent_sampled_native_states"] == [0, 2]
    assert "free_energy_differences_kj_mol" not in mbar
    for name, result in (("mbar", mbar), ("ti", ti), ("bar", bar)):
        root = tmp_path / name
        metadata = json.loads((root / "manifest.json").read_text())
        for path, digest in metadata["file_sha256"].items():
            assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
        with (root / "estimates.csv").open() as stream:
            table = list(csv.DictReader(stream))
        plot = json.loads((root / "dhdl.plot.json").read_text())
        assert (root / "dhdl.png").read_bytes().startswith(b"\x89PNG")
        assert sorted(
            (pt["x"], pt["y"], pt["error"])
            for dataset in plot["datasets"]
            for pt in dataset["points"]
        ) == sorted(
            (float(row["x"]), float(row["value_kj_mol"]), float(row["error_kj_mol"]))
            for row in table
        )
        # Scatter omits connecting lines; the stroke width still controls error bars.
        figure = build_figure(ScientificPlot.model_validate(plot))
        try:
            marks = figure.axes[0].collections
            assert len(marks) == len(plot["datasets"])
            for mark, dataset in zip(marks, plot["datasets"], strict=True):
                assert min(mark.get_linewidths()) > 0
                for segment, point in zip(mark.get_segments(), dataset["points"], strict=True):
                    np.testing.assert_allclose(
                        segment[:, 1], [point["y"] - point["error"], point["y"] + point["error"]]
                    )
        finally:
            figure.clear()
        assert all(row["error_kind"] for row in table)
        assert result["scientific_qualification_passed"] is False
    with (tmp_path / "mbar/windows.csv").open() as stream:
        sampled = list(csv.DictReader(stream))
    assert [row["state"] for row in sampled] == ["0", "2"]
    assert sampled[0]["duplicates_removed"] == "6"
    assert all(
        row["retained_count"] == "6" and row["time_effective_count"] == "" for row in sampled
    )
    assert [row["value_kj_mol"] for row in ti["estimates"]] == pytest.approx([4.5, 5.5, 6.5])
    assert sum(row["value_kj_mol"] for row in bar["estimates"]) == pytest.approx(
        bar["delta_kj_mol"]
    )
    assert [row["series"] for row in mbar["estimates"]] == ["Sampled", "Unsampled", "Sampled"]
    scale = 300 * R_KJ_MOL_K
    model = pymbar.MBAR(
        np.concatenate([values[0][:, 1:7], values[2][:, 1:7]], axis=1) / scale, [6, 0, 6]
    )
    solution = model.compute_free_energy_differences()
    overlap = model.compute_overlap()["matrix"]
    endpoint = mbar["native_endpoints"]
    assert endpoint["state_indices"] == [0, 2] and endpoint["matrix_rows"] == [0, 1]
    assert endpoint["sampled"] == [True, True]
    assert endpoint["delta_kj_mol"] == pytest.approx(scale * solution["Delta_f"][0, 2])
    assert endpoint["standard_uncertainty_kj_mol"] == pytest.approx(
        scale * solution["dDelta_f"][0, 2]
    )
    with (tmp_path / "mbar/state-pairs.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 9
    for row in pairs:
        i, j = int(row["from_state"]), int(row["to_state"])
        assert float(row["delta_kj_mol"]) == pytest.approx(
            scale * solution["Delta_f"][i, j], abs=1e-8
        )
        assert float(row["standard_uncertainty_kj_mol"]) == pytest.approx(
            scale * solution["dDelta_f"][i, j], abs=1e-8
        )
        assert float(row["directed_overlap"]) == pytest.approx(overlap[i, j], abs=1e-8)
    archived = json.loads((tmp_path / "mbar/analysis.json").read_text())["result"]
    assert archived["gromacs_dhdl"]["windows"][0]["segments"][-1]["selected_xvg_rows"] == [4, 5]
