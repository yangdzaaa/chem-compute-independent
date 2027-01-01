"""Recover dynamics-only physical clocks from checked, staged LAMMPS contracts."""

import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.lammps_project import inspect_deck
from chem_compute_md.lammps_thermo import shear_inputs, summarize
from chem_compute_md.project_engine import MdProjectEngine
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_lammps_project import DECK


def _pressure(step):
    return 2 + np.cos(step * 0.07) + step / 1000


def _shear(step):
    return np.array([np.sin(step * 0.03), np.cos(step * 0.11), np.sin(step * 0.13) * 4])


def _project(
    root,
    *,
    restart=False,
    units="real",
    drop=None,
    mismatch=False,
    clock_error=False,
    shear=None,
    norm=False,
    column="Press",
    first_step=None,
    cell=False,
):
    root.mkdir()
    dt = 1.25 if units == "real" else 0.00125
    deck = DECK.replace("units real", f"units {units}").replace("timestep 1", f"timestep {dt}")
    deck = deck.replace("thermo 10", "thermo 10\nthermo_style custom step time press etotal")
    if cell:
        deck = deck.replace("nvt temp 300 300 100", "npt temp 300 300 100 iso 1 1 1000")
        deck = deck.replace(
            "run 180", "thermo_style custom step time press etotal vol density\nrun 180"
        )
    if shear:
        deck = deck.replace("press etotal", "press etotal pyz pxy vol pxz")
    if shear == "barostat":
        deck = deck.replace("nvt temp 300 300 100", "npt temp 300 300 100 iso 1 1 1000")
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
        if cell and lo >= 20:
            text = text.rstrip() + " Volume Density\n"
        if shear:
            text = text.rstrip() + " Pyz Pxy Volume Pxz\n"
        for step in range(lo, hi + 1, 10):
            if step == drop:
                continue
            time = step * dt + (dt if clock_error and step == 310 else 0)
            press = _pressure(step) + (10 if mismatch and step == start else 0)
            text += f"{step} {time} {press} {-step / 100}"
            if cell and lo >= 20:
                vol = 8000 + step * 4
                text += f" {vol} {2 * 39.95 / 6.02214076e23 / (vol * 1e-24)}"
            if shear:
                xy, xz, yz = _shear(step)
                if shear == "boundary" and step == start:
                    xz += 0.2
                volume = 7999 if shear == "volume" and step == 310 else 8000
                text += f" {yz} {xy} {volume} {xz}"
            text += "\n"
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
    first = _project(tmp_path / "first", shear=True)
    second = _project(tmp_path / "second", restart=True, shear=True)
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
            await _verify_transport(session, tmp_path, args, selected)
            await call(error="changed", lammps_production=first["lammps_production"] | dict(dt=2))
            with (tmp_path / "second" / "log.lammps").open("a") as f:
                f.write("# changed\n")
            await call(error="changed")

    asyncio.run(invoke())


async def _verify_transport(session, root, source, steps):
    from scipy.constants import Boltzmann

    response = await session.call_tool(
        "chem_compute_call_tool",
        dict(
            server="md-analysis",
            tool="md_analysis_transport_properties",
            arguments=dict(
                project_root=str(root),
                lammps_shear=source,
                method="green_kubo",
                property="viscosity",
                temperature_k=300,
                max_lag=6,
                execute=True,
                gk_report=dict(destination="transport"),
                curve_page=dict(limit=2),
            ),
        ),
    )
    data = response.structuredContent
    assert data["status"] == "ok", str(data)[:800]
    result = data["result"]
    assert len(result["running_estimate"]) == 2
    meta = result["shear_source"]
    assert meta["selected_rows"] == len(steps) and meta["boundary_duplicates"] == 2
    assert meta["volume_nm3"] == 8 and meta["pressure_unit"] == "atm"
    assert meta["integrator_dt_ps"] == pytest.approx(0.00125)
    assert meta["sample_interval_ps"] == pytest.approx(0.0125)
    raw = _shear(steps).T * 101325
    v = raw - raw.mean(axis=0)
    acf = np.array([(v[k:] * v[: len(v) - k]).mean(axis=0) for k in range(7)])
    expected = (
        np.cumsum((acf[1:] + acf[:-1]) * 0.5 * 1.25e-14, axis=0) * 8e-27 / (300 * Boltzmann) * 1000
    )
    saved = json.loads((root / "transport" / "analysis.json").read_text())["result"]
    assert saved["units"] == "mPa*s"
    np.testing.assert_allclose(saved["lag_ps"], np.arange(7) * 0.0125)
    np.testing.assert_allclose(saved["running_estimate"][1:], expected, rtol=1e-10)
    with (root / "transport" / "green-kubo.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 21
    np.testing.assert_allclose(
        [float(r["coefficient"]) for r in rows if float(r["lag_ps"]) > 0.07], expected[-1]
    )


def test_shear_requires_fixed_volume_and_matching_continuations(tmp_path):
    def load(*runs):
        return shear_inputs(
            [(Path(r["path"]) / "log.lammps", r["lammps_production"]) for r in runs], "Press", 0
        )

    first = _project(tmp_path / "first", shear=True)
    for label, match in [
        (None, "Pxy"),
        ("boundary", "boundary"),
        ("barostat", "fixed-cell"),
        ("volume", "Volume"),
    ]:
        second = _project(tmp_path / str(label), restart=True, shear=label)
        with pytest.raises(ValueError, match=match):
            load(first, second)
    with pytest.raises(ValueError, match="uniform"):
        load(_project(tmp_path / "missing", restart=True, shear=True, drop=310))
    measured, meta = load(_project(tmp_path / "metal", restart=True, shear=True, units="metal"))
    assert meta["pressure_to_bar"] == 1 and meta["volume_nm3"] == 8
    np.testing.assert_allclose(measured["observable"], _shear(np.arange(200, 441, 10)).T)


def test_lammps_3d_cell_recovery(tmp_path, monkeypatch):
    from chem_compute_md.thermo_log import thermo_runs

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(args):
        reply = chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_energy_table", arguments=args)
        )
        assert reply["status"] == "ok", str(reply)[:450]
        return reply["result"]

    saved = []
    vol = (8000 + np.arange(20, 201, 10) * 4) * 1e-30
    rho = 2 * 39.95 * 1e-3 / 6.02214076e23 / vol
    for units in ("real", "metal"):
        root = tmp_path / units
        source = _project(root, units=units, column="Density", cell=True)
        assert source["lammps_production"]["periodic_3d"]
        density = call(source | dict(execute=True, thermo_report=dict(destination="density")))
        volume = call(source | dict(column="Volume"))
        assert density["unit"] == "kg/m^3" and density["mean"] == pytest.approx(rho.mean())
        assert volume["unit"] == "nm^3" and volume["mean"] == pytest.approx(vol.mean() * 1e27)
        assert density["lammps_runs"][0]["excluded_initial_blocks"] == 1
        saved.append(
            dict(
                path=f"{units}/density/manifest.json",
                label=units,
                sha256=density["report"]["manifest_sha256"],
            )
        )
        log = root / "log.lammps"
        with pytest.raises(ValueError, match="periodic 3D"):
            thermo_runs(log, "Density", 200, units, production_blocks=1)
        original = log.read_text()
        log.write_text(original.replace(" Volume Density", " Volume Missing"))
        with pytest.raises(ValueError, match="missing thermo data"):
            thermo_runs(log, "Density", 200, units, production_blocks=1, periodic_3d=True)
        log.write_text("dimension 2\n" + original)
        with pytest.raises(ValueError, match="dimension"):
            thermo_runs(log, "Density", 200, units, production_blocks=1, periodic_3d=True)
        log.unlink()
    offline = call(
        dict(
            path=str(tmp_path),
            column="density_kg_m3",
            thermo_saved=saved,
            thermo_window_ps=[0.05, 0.2],
        )
    )
    assert [r["mean"] for r in offline["series"]] == pytest.approx([rho[2:15].mean()] * 2)
    restart = _project(tmp_path / "restart", restart=True, shear=True)
    with pytest.raises(ValueError, match="periodic 3D"):
        _read(restart | dict(column="Volume"))


def test_reader_rejects_log_replaced_and_restored_around_native_parse(tmp_path, monkeypatch):
    import os

    import pymatgen.io.lammps.outputs as outputs

    from chem_compute_md import thermo_log

    source = _project(tmp_path / "project")
    path = tmp_path / "project" / "log.lammps"
    original = path.read_bytes()
    altered = original.replace(str(_pressure(100)).encode(), b"999")
    assert altered != original
    native = outputs.parse_lammps_log

    checked = []
    newer = path.stat().st_mtime + 15

    def stale_parser(filename):
        snapshot = Path(filename)
        checked.append(snapshot)
        assert snapshot != path and snapshot.read_bytes() == original
        if os.name == "posix":
            assert not snapshot.stat().st_mode & 0o077
            assert not snapshot.parent.stat().st_mode & 0o077
        path.write_bytes(altered)
        try:
            return native(filename)
        finally:
            path.write_bytes(original)
            os.utime(path, (newer, newer))

    monkeypatch.setattr(outputs, "parse_lammps_log", stale_parser)
    with pytest.raises(ValueError, match="log changed"):
        _read(source, destination=tmp_path / "stale")
    assert path.read_bytes() == original
    assert not (tmp_path / "stale").exists()
    assert not checked[-1].parent.exists()

    # On a filesystem with insufficient change detection a restored source
    # must still yield the original checked values, never the replacement.
    monkeypatch.setattr(thermo_log, "_same_log", lambda *_: True)
    measured = _read(source)
    assert measured["mean"] == pytest.approx(_pressure(np.arange(20, 201, 10)).mean() * 1.01325)
    assert not checked[-1].parent.exists()

    def broken(filename):
        checked.append(Path(filename))
        raise ValueError("parser interrupted")

    monkeypatch.setattr(outputs, "parse_lammps_log", broken)
    with pytest.raises(ValueError, match="parser interrupted"):
        _read(source)
    assert not checked[-1].parent.exists()
    path.write_bytes(original.split(b"Loop time of", 1)[0])
    with pytest.raises(ValueError, match="log changed"):
        _read(source)
