"""Reuse engine-native selected means, without aligning clocks or pooling samples."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.gromacs_thermo import summarize
from packages.chem_compute_md.tests.test_lammps_thermo import _pressure, _project, _read


def test_pressure_across_archived_engines(tmp_path, monkeypatch):
    pytest.importorskip("pymbar")
    pytest.importorskip("pymatgen")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    log = _project(tmp_path / "real")
    first = _read(log, destination=tmp_path / "a")
    values = np.random.default_rng(23).normal(size=128) + 3
    raw = tmp_path / "pressure.xvg"
    np.savetxt(
        raw,
        np.column_stack((np.arange(128) * 0.25, values)),
        header='@ xaxis label "Time (ps)"\n@ yaxis label "(bar)"\n@ s0 legend "Pressure"',
        comments="",
    )
    second = summarize(tmp_path.joinpath, [dict(path=raw.name)], "Pressure", 1.0, tmp_path / "b")
    raw.unlink()
    (tmp_path / "real" / "log.lammps").unlink()
    for item in tmp_path.glob("*/dynamics.csv"):
        item.unlink()
    saved = [
        dict(
            label=name,
            path=f"{name}/analysis.json",
            sha256=result["report"]["file_sha256"]["analysis.json"],
        )
        for name, result in zip(["a", "b"], [first, second], strict=True)
    ]

    def call(**updates):
        args = dict(path=str(tmp_path), column="pressure_bar", thermo_saved=saved) | updates
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_energy_table", arguments=args)
        )

    assert call(column="temperature_k")["status"] == "error"
    assert call(production_start_ps=0)["status"] == "error"
    assert call(thermo_saved=[saved[0], saved[1] | dict(sha256="1" * 64)])["status"] == "error"
    reply = call(execute=True, thermo_report=dict(destination="contrast"))
    assert reply["status"] == "ok", str(reply)[:500]
    data = reply["result"]
    a, b = data["series"]
    atm = _pressure(np.arange(20, 201, 10))
    assert a["row_count"] == 19 and a["mean"] == pytest.approx(atm.mean() * 1.01325)
    assert a["correlated_sem"] is None and a["unavailable_reason"] == "too_few_samples"
    assert b["start_ps"] == 1 and b["row_count"] == 124
    assert b["mean"] == pytest.approx(values[4:].mean())
    assert b["correlated_sem"] == pytest.approx(
        values[4:].std(ddof=1) / np.sqrt(b["effective_sample_count"])
    )
    assert data["conditions"][1]["difference_from_first"] == pytest.approx(b["mean"] - a["mean"])
    assert all(c["replica_sem"] is None for c in data["conditions"])
    folder = tmp_path / "contrast"
    plot = json.loads((folder / "thermo.plot.json").read_text())
    assert plot["kind"] == "scatter" and plot["y_axis"]["unit"] == "bar"
    points = plot["datasets"][0]["points"]
    assert plot["datasets"][0]["style"]["width_pt"] > 0
    assert points[0].get("error") is None and points[1]["error"] == b["correlated_sem"]
    with (folder / "means.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["correlated_sem"] == "" and float(rows[1]["mean"]) == b["mean"]
    assert (folder / "thermo.png").read_bytes().startswith(b"\x89PNG")
