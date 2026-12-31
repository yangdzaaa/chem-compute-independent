"""Recover a measured charge current without finite-differencing periodic images."""

import asyncio
import json

import numpy as np
import pytest
from chem_compute_md.trr_current import current_inputs
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from scipy.constants import Boltzmann, elementary_charge

SPEED = np.random.default_rng(270).normal(size=(64, 2, 3)).astype("f")
TIMES = np.arange(len(SPEED)) * 0.01
CELL = np.eye(3, dtype="f") * 2
XYZ = (np.array([[1.995, 0.1, 0.5], [0.2, 1.5, 1.3]]) + np.cumsum(SPEED * 0.01, axis=0)) % 2


def _write(path, indices, *, missing=None, change=False, npt=False):
    xdr = pytest.importorskip("MDAnalysis.lib.formats.libmdaxdr")
    with xdr.TRRFile(str(path), "w") as writer:
        for i in indices:
            # A translation of both ions changes their velocities but
            # cancels in the total current of a neutral electrolyte.
            v = SPEED[i].copy()
            if change and i == 31:
                v += 1
            box = CELL * 1.01 if npt and i == 30 else CELL
            writer.write(
                XYZ[i].astype("f"), None if missing == i else v, None, box, 5 * i, TIMES[i], 0, 2
            )


def _fixture(root):
    pytest.importorskip("openmm")
    (root / "ions.gro").write_text(
        "Ions\n2\n    1NA      NA    1   1.995   0.100   0.500\n"
        "    2CL      CL    2   0.200   1.500   1.300\n 2 2 2\n"
    )
    (root / "ions.top").write_text(
        "[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\n"
        "NA 11 23 0.0 A 0.26 0.1\nCL 17 35 0.0 A 0.36 0.1\n"
        "[ moleculetype ]\nNA 1\n[ atoms ]\n1 NA 1 NA NA 1 0.8 23\n"
        "[ moleculetype ]\nCL 1\n[ atoms ]\n1 CL 1 CL CL 1 -0.8 35\n"
        "[ system ]\nIons\n[ molecules ]\nNA 1\nCL 1\n"
    )
    _write(root / "first.trr", range(32))
    _write(root / "second.trr", range(31, 64))
    return dict(
        coordinate="ions.gro",
        topology="ions.top",
        paths=["first.trr", "second.trr"],
        same_atom_order=True,
        production_start_ps=0.08,
        expected_last_step=315,
        step_clock=dict(dt_ps=0.002, origin_ps=0, max_step_gap=5, first_step=0),
    )


def _expected():
    v = SPEED[8:].astype(float)
    return 0.8 * (v[:, 0] - v[:, 1])


def test_trr_velocity_layout_and_restarts(tmp_path):
    source = _fixture(tmp_path)

    def read(**updates):
        return current_inputs(tmp_path.joinpath, source | updates)

    data, info = read()
    np.testing.assert_allclose(data["observable"], _expected())
    np.testing.assert_allclose(data["time_ps"], TIMES[8:])
    assert info["segments"][1]["shared_boundary"]
    # Make actual velocity-only XDR records: keep the encoded velocities and
    # box, remove the 24-byte coordinate block and clear its length in each header.
    path = tmp_path / "first.trr"
    buf = path.read_bytes()
    assert len(buf) == 32 * 168
    path.write_bytes(
        b"".join(
            buf[i : i + 52] + bytes(4) + buf[i + 56 : i + 120] + buf[i + 144 : i + 168]
            for i in range(0, len(buf), 168)
        )
    )
    _write(tmp_path / "second.trr", range(32, 64))
    np.testing.assert_allclose(read()[0]["observable"], _expected())
    _write(tmp_path / "second.trr", range(33, 64))
    with pytest.raises(ValueError, match="missing"):
        read()
    _write(path, range(32))
    _write(tmp_path / "second.trr", range(31, 64), change=True)
    with pytest.raises(ValueError, match="boundary"):
        read()
    _write(path, range(32), npt=True)
    with pytest.raises(ValueError, match="constant"):
        read()
    _write(path, range(32), missing=3)
    with pytest.raises(ValueError, match="velocity record"):
        read()
    with pytest.raises(ValueError, match="order"):
        read(same_atom_order=False)
    top = tmp_path / "ions.top"
    text = top.read_text()
    top.write_text(text.replace("-0.8 35", "-0.7 35"))
    with pytest.raises(ValueError, match="net charge"):
        read()
    top.write_text('#include "other.itp"\n' + text)
    with pytest.raises(ValueError, match="preprocessed"):
        read()


def test_trr_current_stdio(tmp_path):
    source = _fixture(tmp_path)

    args = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_transport_properties", case="trr_current"
    )
    args["project_root"] = str(tmp_path)
    assert args["trr_current"] == source

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            reply = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_transport_properties",
                    arguments=args,
                ),
            )
            response = reply.structuredContent
            assert response["status"] == "ok", str(response)[:800]
            result = response["result"]
            assert result["running_estimate"] == []
            info = result["current_source"]
            assert info["selected_rows"] == 56 and info["row_count"] == 64
            assert info["step_range"] == [40, 315] and info["volume_nm3"] == pytest.approx(8)
            saved = json.loads((tmp_path / "review" / "analysis.json").read_text())["result"]
            x = _expected() * elementary_charge * 1e3
            x -= x.mean(axis=0)
            acf = np.array([(x[k:] * x[: len(x) - k]).mean(axis=0) for k in range(9)])
            expected = np.cumsum((acf[1:] + acf[:-1]) * 0.5e-14, axis=0) / (8e-27 * Boltzmann * 300)
            assert saved["units"] == "S/m"
            np.testing.assert_allclose(saved["lag_ps"], np.arange(9) * 0.01)
            np.testing.assert_allclose(saved["running_estimate"][1:], expected, rtol=1e-10)

    asyncio.run(invoke())
