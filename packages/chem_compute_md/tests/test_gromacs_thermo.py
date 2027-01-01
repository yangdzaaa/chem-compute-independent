"""Read gmx energy Grace outputs on a physical clock, without xvg step guesses."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.gromacs_thermo import summarize


def _write(path, t, values, unit, reverse=False):
    names = ["Potential", "Total-Energy"]
    factor = {"fs": 1000, "ps": 1, "ns": 0.001}[unit]
    rows = np.array([values, values + 17])
    if reverse:
        names = names[::-1]
        rows = rows[::-1]
    np.savetxt(
        path,
        np.column_stack((np.asarray(t) * factor, *rows)),
        header=f'@ title "GROMACS Energies"\n@ xaxis label "Time ({unit})"\n@ yaxis label "(kJ/mol)"\n@TYPE xy\n@ s0 legend "{names[0]}"\n@ s1 legend "{names[1]}"',
        comments="",
    )
    return dict(path=path.name, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_short_production_window_diagnostics(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    times = np.arange(1021) * 0.25
    part = _write(tmp_path / "energy.xvg", times, -times, "fs")
    args = dict(
        path=str(tmp_path), column="Potential", production_start_ps=250.0, gromacs_energy=[part]
    )
    reply = chem_compute_call_tool(
        dict(server="md-analysis", tool="md_analysis_energy_table", arguments=args)
    )
    assert reply["status"] == "ok", str(reply)[:650]
    result = reply["result"]
    assert result["discarded_rows"] == 1000
    assert result["scientific_qualification_passed"] is False
    diagnostic = result["sampling_diagnostics"]
    assert diagnostic["sample_count"] == result["row_count"] == 21
    assert diagnostic["reason"] == "too_few_samples" and not diagnostic["series"]
    assert diagnostic["qualification"] == "not_evaluated"
    assert diagnostic["time_axis_label"] == "Time (ps)"
    assert [diagnostic["time_start"], diagnostic["time_end"]] == result["time_range_ps"] == [250, 255]
    assert "time_step" not in diagnostic


def test_multiple_segments_router(tmp_path, monkeypatch):
    pytest.importorskip("pymbar")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    times = np.arange(1029) * 0.25
    data = -320 + np.random.default_rng(2).normal(size=len(times))
    data[702] = -160
    parts = [
        _write(tmp_path / "before.xvg", times[:501], data[:501], "fs"),
        _write(tmp_path / "after.xvg", times[500:], data[500:], "ps", True),
    ]

    def call(**updates):
        args = (
            dict(
                path=str(tmp_path),
                column="Potential",
                production_start_ps=1.0,
                gromacs_energy=parts,
            )
            | updates
        )
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_energy_table", arguments=args)
        )

    reply = call(execute=True, thermo_report=dict(destination="review"))
    assert reply["status"] == "ok", str(reply)[:650]
    result = reply["result"]
    assert result["row_count"] == 1025 and result["duplicates_removed"] == 1
    assert result["mean"] == pytest.approx(data[4:].mean())
    assert result["time_range_ps"] == [1.0, 257.0]
    assert result["unit"] == "kJ/mol" and result["uniform_time"]
    assert [s["legend_index"] for s in result["gromacs_energy"]] == [0, 1]
    diagnostics = result["sampling_diagnostics"]
    assert diagnostics["sample_count"] == 1025 and diagnostics["time_step"] == 0.25
    series = diagnostics["series"][0]
    assert series["mean"] == pytest.approx(data[4:].mean())
    assert series["correlated_sem"] == pytest.approx(
        data[4:].std(ddof=1) / np.sqrt(series["effective_sample_count"])
    )
    folder = tmp_path / "review"
    with (folder / "dynamics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1029 and rows[500]["segment"] == "0" and rows[501]["source_row"] == "1"
    assert (
        "step" not in rows[0] and rows[3]["selected"] == "False" and rows[4]["selected"] == "True"
    )
    np.testing.assert_allclose([float(r["time_ps"]) for r in rows], times)
    np.testing.assert_allclose([float(r["Potential"]) for r in rows], data)
    plot = json.loads((folder / "thermo.plot.json").read_text())
    points = plot["datasets"][0]["points"]
    assert len(points) <= 1024 and max(r["y"] for r in points) == -160
    assert (folder / "thermo.png").read_bytes().startswith(b"\x89PNG")
    # The final cadence change is a real gap, not an interpolation request.
    gap = _write(tmp_path / "after.xvg", times[502:], data[502:], "ps")
    assert call()["status"] == "error"
    broken = call(
        gromacs_energy=[parts[0], gap], execute=True, thermo_report=dict(destination="gap")
    )["result"]
    assert not broken["uniform_time"] and broken["sampling_diagnostics"]["status"] == "unavailable"
    assert json.loads((tmp_path / "gap" / "thermo.plot.json").read_text())["kind"] == "scatter"


def test_reject_reset_and_ambiguous_units(tmp_path):
    t = np.arange(8) * 0.125
    first = _write(tmp_path / "first.xvg", t, t, "ps")
    path = tmp_path / "second.xvg"

    def read():
        return summarize(tmp_path.joinpath, [first, dict(path=path.name)], "Potential", 0, None)

    _write(path, t, t, "ns")
    with pytest.raises(ValueError, match="reset"):
        read()
    _write(path, t + t[-1], t, "ns")
    with pytest.raises(ValueError, match="boundary"):
        read()
    _write(path, t + 1, t, "ns")
    assert read()["time_range_ps"] == pytest.approx([0.0, 1.875])
    original = path.read_text()
    for a, b in (
        ("kJ/mol", "kcal/mol"),
        ("kJ/mol", "kJ/mol), (K"),
        ("Total-Energy", "Potential"),
        ("Time (ns)", "Step"),
    ):
        path.write_text(original.replace(a, b))
        with pytest.raises(ValueError):
            read()


@pytest.mark.parametrize(
    "column,header,unit",
    [
        ("Density", r"(kg/m\S3\N)", "kg/m^3"),
        ("Volume", "Volume (nm³)", "nm^3"),
        ("Pressure", "(bar)", "bar"),
        ("Temperature", "Temperature (K)", "K"),
    ],
)
def test_single_unit_with_timestamp(tmp_path, column, header, unit):
    path = tmp_path / "series.xvg"
    path.write_text(
        f'@ xaxis label "Time (ns)"\n@ yaxis label "{header}"\n@ s0 legend "{column}"\n0.001 51\n0.002 52\n0.003 53\n'
    )
    result = summarize(tmp_path.joinpath, [dict(path=path.name)], column, 2, None)
    assert result["mean"] == 52.5 and result["unit"] == unit
    assert result["time_range_ps"] == [2, 3]


def test_engine_energy_receipt_to_local_analysis(tmp_path, monkeypatch):
    from chem_compute_md import gromacs_runtime

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_REMOTE_SSH_TARGET", "md-fixture")
    from mcp_router_call import chem_compute_call_tool

    path = tmp_path / "out.xvg"
    spec = _write(path, [0, 1, 2], np.array([-3, -6, -9]), "ps", True)
    edr = "b" * 64
    observed = iter([edr, edr, "c" * 64])

    def transport(**request):
        assert request["tool_id"] == "md-gromacs-analyze"
        assert "-xvg xmgrace" in request["remote_command"]
        lines = [
            f"CHEM_MD_INPUT before source {edr} 12",
            f"CHEM_MD_INPUT after source {next(observed)} 12",
            spec["expected_sha256"] + "  out.xvg",
        ]
        return dict(status="completed", stdout="\n".join(lines), exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", transport)

    def analyze(selection):
        args = dict(
            remote_root=str(tmp_path),
            remote_workdir=str(tmp_path / "inputs"),
            operation="analyze",
            analysis_source_path="prod.edr",
            analysis_selection=selection,
            analysis_kind="energy",
            analysis_output_name="out.xvg",
            execute=True,
        )
        reply = chem_compute_call_tool(
            dict(server="md-engine", tool="md_engine_gromacs_run", arguments=args)
        )
        assert "result" in reply, str(reply)[:500]
        return reply["result"]

    result = analyze("Potential")
    assert result["analysis_performed"] and not result["collection_performed"]
    inputs = result["analysis_result"]["thermo_inputs"]
    assert inputs == dict(column="Potential", gromacs_energy=[spec | dict(source_edr_sha256=edr)])
    assert "column" not in analyze("12")["analysis_result"]["thermo_inputs"]
    assert "thermo_inputs" not in analyze("Potential")["analysis_result"]

    def read():
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_energy_table",
                arguments=dict(path=str(tmp_path), **inputs),
            )
        )

    data = read()["result"]
    assert data["mean"] == -6 and data["unit"] == "kJ/mol"
    assert data["gromacs_energy"][0]["source_edr_sha256"] == edr
    path.write_text(path.read_text() + "\n")
    assert read()["status"] == "error"
