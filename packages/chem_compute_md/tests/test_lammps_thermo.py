"""Recover dynamics-only physical clocks from checked, staged LAMMPS contracts."""

import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.lammps_project import inspect_deck
from chem_compute_md.lammps_thermo import summarize
from chem_compute_md.project_engine import MdProjectEngine
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_lammps_project import DECK


def _pressure(step):
    return 2 + np.cos(step * 0.07) + step / 1000


def _project(
    root,
    *,
    restart=False,
    units="real",
    drop=None,
    mismatch=False,
    clock_error=False,
    norm=False,
    column="Press",
    first_step=None,
):
    root.mkdir()
    dt = 1.25 if units == "real" else 0.00125
    deck = DECK.replace("units real", f"units {units}").replace("timestep 1", f"timestep {dt}")
    deck = deck.replace("thermo 10", "thermo 10\nthermo_style custom step time press etotal")
    if restart:
        deck = deck.replace("read_data input.data", "read_restart previous.restart").replace(
            "minimize 0 1e-8 100 200\nreset_timestep 0\n", ""
        )
        deck = deck.replace("run 100", "run 100\nrun 140")
        start = first_step if first_step is not None else 200
        blocks = [(start, start + 100), (start + 100, start + 240)]
    else:
        deck = deck.replace("dump frames", "run 20\ndump frames").replace("run 100", "run 180")
        start = 0
        blocks = [(0, 20), (20, 200)]
    if norm:
        deck = deck.replace("run 140", "thermo_modify norm yes\nrun 140")
    plan = inspect_deck(deck, ["input.data", "previous.restart"], first_step=start)
    text = f"units {units}\ntimestep {dt}\n"
    for lo, hi in blocks:
        text += "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\nStep Time Press TotEng\n"
        for step in range(lo, hi + 1, 10):
            if step == drop:
                continue
            time = step * dt + (dt if clock_error and step == 310 else 0)
            press = _pressure(step) + (10 if mismatch and step == start else 0)
            text += f"{step} {time} {press} {-step / 100}\n"
        text += f"Loop time of 1 on 1 procs for {hi - lo} steps with 2 atoms\n"
    (root / "log.lammps").write_text(text)

    class Collected:
        def analyze(self, arguments, parser):
            return parser(root, arguments)

    result = MdProjectEngine(Collected()).call(
        "analyze",
        dict(
            parameters=dict(lammps_protocol=dict(thermo_column=column)),
            _project_preparation_plan=dict(check=dict(lammps_observations=plan)),
        ),
    )
    assert result["status"] == "ok", result
    return result["thermo_inputs"]


def _read(*sources, destination=None):
    return summarize(
        [(Path(row["path"]) / "log.lammps", row["lammps_production"]) for row in sources],
        sources[0]["column"],
        0,
        destination,
    )


def test_metal_restart_and_irregular_cadence(tmp_path):
    source = _project(tmp_path / "project", restart=True, units="metal", drop=330, column="TotEng")
    result = _read(source, destination=tmp_path / "report")
    assert result["duplicates_removed"] == 1
    steps = np.arange(200, 441, 10)
    steps = steps[steps != 330]
    assert result["row_count"] == len(steps)
    assert result["mean"] == pytest.approx((-steps / 100).mean() * 96.48533212331)
    assert result["sampling_diagnostics"]["status"] == "unavailable"
    plot = json.loads((tmp_path / "report" / "thermo.plot.json").read_text())
    assert plot["kind"] == "scatter"
    np.testing.assert_allclose([p["x"] for p in plot["datasets"][0]["points"]], steps * 0.00125)


def test_cannot_splice_disagreeing_logs(tmp_path):
    source = _project(tmp_path / "first")
    for key, opts, match in [
        ("value", dict(mismatch=True), "boundary"),
        ("step", dict(first_step=220), "boundary"),
        ("time", dict(clock_error=True), "recorded Time"),
        ("clock", dict(units="metal"), "unit style"),
    ]:
        with pytest.raises(ValueError, match=match):
            _read(source, _project(tmp_path / key, restart=True, **opts))
    with pytest.raises(ValueError, match="normalization"):
        _read(_project(tmp_path / "energy", restart=True, column="TotEng", norm=True))


def test_lammps_thermo_stdio(tmp_path):
    pymbar = pytest.importorskip("pymbar")
    first = _project(tmp_path / "first")
    second = _project(tmp_path / "second", restart=True)
    args = first | dict(lammps_restarts=[second], production_start_ps=0.075)

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(*, error=None, **updates):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool="md_analysis_energy_table",
                        arguments=args | updates,
                    ),
                )
                data = response.structuredContent
                if error:
                    assert data["status"] == "error" and error in str(data["error"]), str(data)[
                        :480
                    ]
                    return
                assert data["status"] == "ok", str(data)[:800]
                return data["result"]

            measured = await call()
            assert not (tmp_path / "first" / "report").exists()
            result = await call(execute=True, thermo_report=dict(destination="report"))
            assert measured["mean"] == result["mean"]
            assert result["duplicates_removed"] == 2 and result["discarded_rows"] == 4
            assert result["lammps_runs"][0]["excluded_initial_blocks"] == 1
            assert "replica_sem" not in result
            assert result["unit"] == "bar"
            selected = np.arange(60, 441, 10)
            assert result["row_count"] == len(selected)
            assert result["mean"] == pytest.approx(_pressure(selected).mean() * 1.01325)
            diag = result["sampling_diagnostics"]
            assert diag["sample_count"] == len(selected)
            assert diag["time_step"] == pytest.approx(0.0125)
            g = pymbar.timeseries.statistical_inefficiency(_pressure(selected), fft=True, mintime=3)
            obs = diag["series"][0]
            assert obs["effective_sample_count"] == pytest.approx(len(selected) / g)
            assert obs["correlated_sem"] == pytest.approx(
                _pressure(selected).std(ddof=1) * 1.01325 * np.sqrt(g / len(selected))
            )
            root = tmp_path / "first" / "report"
            for name, sha in result["report"]["file_sha256"].items():
                assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha
            with (root / "dynamics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            all_steps = np.arange(20, 441, 10)
            np.testing.assert_array_equal([int(r["step"]) for r in rows], all_steps)
            np.testing.assert_allclose([float(r["time_ps"]) for r in rows], all_steps * 0.00125)
            np.testing.assert_allclose(
                [float(r["native_value"]) for r in rows], _pressure(all_steps)
            )
            plot = json.loads((root / "thermo.plot.json").read_text())
            pts = plot["datasets"][0]["points"]
            np.testing.assert_allclose([p["x"] for p in pts], selected * 0.00125)
            np.testing.assert_allclose([p["y"] for p in pts], _pressure(selected) * 1.01325)
            assert (root / "thermo.png").read_bytes().startswith(b"\x89PNG")
            await call(error="changed", lammps_production=first["lammps_production"] | dict(dt=2))
            with (tmp_path / "second" / "log.lammps").open("a") as f:
                f.write("# changed\n")
            await call(error="changed")

    asyncio.run(invoke())
