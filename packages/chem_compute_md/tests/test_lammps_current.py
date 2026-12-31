"""LAMMPS real/metal atomic charge currents agree with the TRR reference signal."""

import asyncio
import hashlib
import json

import numpy as np
import pytest
from chem_compute_md.lammps_current import current_inputs
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_trr_current import (
    SPEED,
    TIMES,
    XYZ,
    _eh_cross,
    _expected,
    _gk_cross,
)
from scipy.constants import Boltzmann, elementary_charge


def _dump(i, units, reverse=False, offset=0.0):
    rows = []
    for j in [1, 0] if (i % 2 == 0) ^ reverse else [0, 1]:
        v = (SPEED[i, j].astype(float) + offset) * (0.01 if units == "real" else 10.0)
        values = [(7, 4)[j], j + 1, *(XYZ[i, j] * 10), (0.8, -0.8)[j], *v]
        rows.append(" ".join(map(str, values)) + "\n")
    return (
        f"ITEM: TIMESTEP\n{5 * i}\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: BOX BOUNDS xy xz yz pp pp pp\n-4 22 2\n0 21 -4\n0 20 1\n"
        "ITEM: ATOMS id type x y z q vx vy vz\n" + "".join(rows)
    )


def _fixture(root, units="real"):
    for name, span in (("a", range(32)), ("b", range(31, 64))):
        (root / f"{name}.dump").write_text(
            f"ITEM: UNITS\n{units}\n" + "".join(_dump(i, units, reverse=name == "b") for i in span)
        )
    native = dict(
        engine="lammps_" + units, dt=2 if units == "real" else 0.002, step_interval=5, first_step=0
    )
    return dict(
        trajectory="a.dump",
        native=native,
        expected_last_step=155,
        particles=2,
        production_start_ps=0.08,
        by_atom_type=True,
        continuations=[
            dict(trajectory="b.dump", native=native | dict(first_step=155), expected_last_step=315)
        ],
    )


@pytest.mark.parametrize("units", ["real", "metal"])
def test_current_time_and_unit_conversion(tmp_path, units):
    source = _fixture(tmp_path, units)
    result, info = current_inputs(tmp_path.joinpath, source)
    np.testing.assert_allclose(result["observable"], _expected(), rtol=1e-13)
    np.testing.assert_allclose(result["time_ps"], TIMES[8:])
    np.testing.assert_allclose(info["cell_nm"], [[2, 0, 0], [0.2, 2, 0], [-0.4, 0.1, 2]])
    assert info["volume_nm3"] == pytest.approx(8)
    assert info["selected_rows"] == 56
    assert info["segments"][1]["shared_boundary"]
    assert (
        info["segments"][0]["source_sha256"]
        == hashlib.sha256((tmp_path / "a.dump").read_bytes()).hexdigest()
    )
    np.testing.assert_allclose(
        result["current_contributors"]["type_1"], 0.8 * SPEED[8:, 0].astype(float)
    )
    # Both velocities shift equally so the collective current alone cannot catch this conflict.
    path = tmp_path / "b.dump"
    path.write_text(_dump(31, units, offset=1) + "".join(_dump(i, units) for i in range(32, 64)))
    with pytest.raises(ValueError, match="boundary"):
        current_inputs(tmp_path.joinpath, source)


@pytest.mark.parametrize(
    "old,new,error",
    [
        ("-0.8 ", "-0.7 ", "neutral"),
        ("vx vy vz", "fx fy fz", "custom dump"),
        ("pp pp pp", "pp pp ff", "periodic"),
        ("real", "metal", "units"),
        ("TIMESTEP\n10\n", "TIMESTEP\n15\n", "missing"),
        ("0 20 1\nITEM: ATOMS", "0 21 1\nITEM: ATOMS", "constant"),
    ],
)
def test_broken_dump(tmp_path, old, new, error):
    source = _fixture(tmp_path)
    path = tmp_path / "a.dump"
    text = path.read_text()
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match=error):
        current_inputs(tmp_path.joinpath, source)


def test_current_stdio(tmp_path):
    source = _fixture(tmp_path)
    tool = "md_analysis_transport_properties"
    args = skill_example("chem-md-real-compute-runbook", tool, case="lammps_current")
    assert source == args["lammps_current"]
    args["project_root"] = str(tmp_path)

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(params):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=params),
                )
                payload = reply.structuredContent
                assert payload["status"] == "ok", str(payload)[:950]
                return payload["result"]

            result = await call(args)
            assert result["current_source"]["step_range"] == [40, 315]
            assert result["running_estimate"] == []
            saved = json.loads((tmp_path / "review/analysis.json").read_text())["result"]
            x = _expected() * elementary_charge * 1e3
            x -= x.mean(axis=0)
            acf = np.array([(x[k:] * x[: len(x) - k]).mean(axis=0) for k in range(9)])
            expected = np.cumsum((acf[1:] + acf[:-1]) * 0.5e-14, axis=0) / (8e-27 * Boltzmann * 300)
            assert saved["units"] == "S/m"
            np.testing.assert_allclose(saved["running_estimate"][1:], expected, rtol=1e-10)
            a, b = 0.8 * SPEED[8:, 0].astype(float), -0.8 * SPEED[8:, 1].astype(float)
            np.testing.assert_allclose(
                result["current_decomposition"]["aggregate_cross"], _gk_cross(a, b), rtol=1e-10
            )
            params = dict(args, method="einstein_helfand", fit_start_ps=0.02, fit_end_ps=0.08)
            del params["execute"], params["gk_report"]
            eh = await call(params)
            np.testing.assert_allclose(
                eh["current_decomposition"]["aggregate_cross"], _eh_cross(a, b), rtol=1e-10
            )

    asyncio.run(invoke())


def test_project_handoff(tmp_path, monkeypatch):
    from chem_compute_md.lammps_project import (
        LammpsProjectEngine,
        inspect_deck,
        inspect_lammps_data,
    )

    # Read the same project deck and checked preparation data as a collection,
    # with a recorded constant box, two charges and all velocities.
    example = skill_example(
        "chem-md-real-compute-runbook", "md_engine_lammps_protocol_preview", case="charged_data"
    )
    deck = (
        example["deck"]
        .replace("timestep 1", "timestep 2")
        .replace("10 trace.lammpstrj id type x y z", "5 a.dump id type x y z q vx vy vz")
        .replace("run 100", "run 155")
    )
    plan = inspect_deck(deck, example["input_names"])
    data = (
        example["data_text"]
        .replace("1 1 1 1 1 1", "1 1 0.8 1 1 1")
        .replace("2 2 -1 6 6 6", "2 2 -0.8 6 6 6")
        .replace("0 20 zlo zhi", "0 20 zlo zhi\n2 -4 1 xy xz yz")
    )
    plan["input_data"] = inspect_lammps_data(data.encode(), plan)
    args = dict(
        parameters=dict(lammps_protocol={}),
        _project_preparation_plan={"check": {"lammps_observations": plan}},
    )
    (tmp_path / "log.lammps").write_text(
        "units real\nPer MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\n"
        "Step Temp\n0 298\n155 302\nLoop time of 1 on 1 procs for 155 steps with 2 atoms\n"
    )
    adapter = LammpsProjectEngine(None)
    assert "lammps_current" not in adapter.parse(tmp_path, args)
    fixture = _fixture(tmp_path)
    path = tmp_path / "a.dump"
    path.write_text(path.read_text().replace("\n7 1 ", "\n1 1 ").replace("\n4 2 ", "\n2 2 "))
    source = adapter.parse(tmp_path, args)["lammps_current"]
    assert source == {
        key: fixture[key] for key in ("particles", "expected_last_step", "native")
    } | dict(
        trajectory=str(path),
        prepared_fixed_charge_sha256=plan["input_data"]["prepared_fixed_charge_sha256"],
    )
    series, info = current_inputs(tmp_path.joinpath, source)
    assert info["step_range"] == [0, 155]
    np.testing.assert_allclose(series["observable"][8:], _expected()[:24])
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def measure(binding):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_transport_properties",
                arguments=dict(
                    project_root=str(tmp_path),
                    temperature_k=300,
                    method="green_kubo",
                    property="conductivity",
                    max_lag=8,
                    lammps_current=binding,
                ),
            )
        )

    bound = measure(source)
    assert bound["status"] == "ok", str(bound)[:500]
    assert (
        bound["result"]["current_source"]["prepared_fixed_charge_sha256"]
        == source["prepared_fixed_charge_sha256"]
    )
    raw = path.read_text()
    for changed in (
        raw.replace(" 0.8 ", " 0.4 ").replace(" -0.8 ", " -0.4 "),
        raw.replace("\n2 2 ", "\n3 2 "),
        raw.replace("\n1 1 ", "\n1 2 "),
    ):
        path.write_text(changed)
        bad = measure(source)
        assert bad["status"] == "error" and "prepared LAMMPS" in str(bad)
    path.write_text(raw.replace(" 0.8 ", " 0.4 ").replace(" -0.8 ", " -0.4 "))
    unbound = source.copy()
    del unbound["prepared_fixed_charge_sha256"]
    alternate = measure(unbound)
    assert np.max(np.abs(bound["result"]["running_estimate"])) > 0
    np.testing.assert_allclose(
        alternate["result"]["running_estimate"],
        np.array(bound["result"]["running_estimate"]) * 0.25,
    )
    # Compare fixed-charge assignments at dump precision, without substituting the data values.
    precise = data.replace(" 0.8 ", " 0.80000027 ").replace(" -0.8 ", " -0.80000027 ")
    plan["input_data"] = inspect_lammps_data(precise.encode(), plan)
    path.write_text(raw)
    rounded = adapter.parse(tmp_path, args)["lammps_current"]
    recorded, _ = current_inputs(tmp_path.joinpath, rounded)
    np.testing.assert_array_equal(recorded["observable"], series["observable"])
    plan["records_current"] = False
    assert "lammps_current" not in adapter.parse(tmp_path, args)


def test_restarted_charge_current_uses_periodic_positions_not_images(tmp_path):
    source = _fixture(tmp_path)
    path = tmp_path / "b.dump"
    original = path.read_text().splitlines()
    index = original.index("ITEM: ATOMS id type x y z q vx vy vz") + 1
    fields = original[index].split()
    x, y, z = map(float, fields[2:5])
    for shift in [0, 0.1]:
        # One c lattice vector in the *tilted* box, not a shift along z.
        fields[2:5] = map(str, (x - 4 + shift, y + 1, z + 20))
        original[index] = " ".join(fields)
        path.write_text("\n".join(original) + "\n")
        if shift:
            with pytest.raises(ValueError, match="boundary positions"):
                current_inputs(tmp_path.joinpath, source)
        else:
            result, info = current_inputs(tmp_path.joinpath, source)
            assert info["segments"][1]["periodic_restart"]
            np.testing.assert_allclose(result["observable"], _expected(), rtol=1e-13)
