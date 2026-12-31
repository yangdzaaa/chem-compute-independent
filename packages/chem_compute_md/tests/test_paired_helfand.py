"""Compare the two transport diagnostics on one file acquisition and lag grid."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_md.tests.test_lammps_current import _fixture
from packages.chem_compute_md.tests.test_shear_xvg import TOOL, _write
from packages.chem_compute_md.tests.test_trr_current import _expected
from scipy.constants import Boltzmann, elementary_charge

from chem_compute_md import lammps_current


@pytest.fixture
def router(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(**options):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=dict(project_root=str(tmp_path), method="green_kubo", **options),
            )
        )

    return call


def test_paired_current(tmp_path, monkeypatch, router):
    inputs = lammps_current.current_inputs
    reads = []

    def counted(*args):
        reads.append(1)
        return inputs(*args)

    monkeypatch.setattr(lammps_current, "current_inputs", counted)
    params = dict(
        property="conductivity",
        temperature_k=300,
        lammps_current=_fixture(tmp_path),
        paired_helfand=True,
        max_lag=12,
        blocks=2,
        curve_page=dict(offset=4, limit=1),
    )
    assert router(**params)["status"] != "ok"
    assert router(**params, plateau_window_ps=[0.02, 0.07], fit_end_ps=0.05)["status"] != "ok"
    assert reads == []
    response = router(**params, plateau_window_ps=[0.025, 0.075], plateau_tolerance=0.001)
    assert response["status"] == "ok", str(response)[:700]
    assert reads == [1]
    result = response["result"]
    pair = result["paired_helfand"]
    assert pair["lag_ps"] == result["lag_ps"] == pytest.approx([0.04])
    assert pair["origin_counts"] == [52]
    assert pair["fit_lag_bounds_ps"] == pytest.approx([0.03, 0.07])
    assert pair["fit_lag_point_count"] == 5
    assert pair["units"] == pair["current_decomposition"]["converted"]["units"] == "S/m"
    assert pair["helfand_msd_units"] == "e^2 nm^2"
    flux = _expected()
    pos = np.vstack([np.zeros(3), np.cumsum((flux[1:] + flux[:-1]) * 0.005, axis=0)])
    moment = np.array([np.mean((pos[k:] - pos[:-k]) ** 2, axis=0) for k in range(3, 8)])
    slope = np.polyfit(np.arange(3, 8) * 0.01, moment, 1)[0]
    factor = (elementary_charge * 1e-9) ** 2 / (1e-12 * 8e-27 * Boltzmann * 300)
    expected = slope * factor / 2
    np.testing.assert_allclose(pair["helfand_msd"], moment[1:2])
    np.testing.assert_allclose(pair["estimate"], expected)
    centered = flux - flux.mean(axis=0)
    acf = np.array([(centered[k:] * centered[: len(flux) - k]).mean(axis=0) for k in range(8)])
    mean = np.cumsum((acf[1:] + acf[:-1]) * 0.005, axis=0)[2:].mean(axis=0) * factor
    np.testing.assert_allclose(pair["green_kubo_plateau_mean"], mean)
    np.testing.assert_allclose(pair["estimate_minus_green_kubo"], expected - mean)


def test_pressure_drift_report(tmp_path, router):
    path = tmp_path / "pressure.xvg"
    _write(path, np.arange(64) * 0.25, np.tile([2.0, -3.0, 1.0], (64, 1)), [2, 1, 0], "ps")
    response = router(
        property="viscosity",
        temperature_k=300,
        shear_xvg=dict(path=path.name),
        volume_nm3=8,
        max_lag=8,
        paired_helfand=True,
        plateau_window_ps=[0.25, 1.25],
        curve_page=dict(limit=0),
        execute=True,
        gk_report=dict(destination="review"),
    )
    assert response["status"] == "ok", str(response)[:700]
    pair = response["result"]["paired_helfand"]
    assert pair["lag_ps"] == pair["helfand_msd"] == pair["origin_counts"] == []
    assert pair["green_kubo_plateau_mean"] == [0, 0, 0]
    assert pair["units"] == "mPa*s"
    np.testing.assert_allclose(pair["fit_support"]["log_log_exponents"], 2.0)
    # A constant pressure offset gives zero centered ACF but a quadratic raw moment.
    expected = np.array([4, 9, 1]) * 1.5 * 8e-26 / (2 * 300 * Boltzmann)
    np.testing.assert_allclose(pair["estimate_minus_green_kubo"], expected)
    path.unlink()
    bundle = tmp_path / "review"
    plot = json.loads((bundle / "helfand.plot.json").read_text())
    assert [g["value"] for g in plot["guides"]] == [0.25, 1.25]
    assert len(plot["datasets"]) == 3
    assert (bundle / "helfand.png").read_bytes().startswith(b"\x89PNG")
    with (bundle / "helfand.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["component"] == "xz"]
    assert len(rows) == 9
    for k, row in enumerate(rows):
        assert int(row["origins"]) == 64 - k
        assert row["msd_units"] == "bar^2 ps^2"
        assert (row["in_fit"] == "True") == (1 <= k <= 5)
        assert float(row["helfand_msd"]) == pytest.approx(9 * (k * 0.25) ** 2)
    archived = dict(
        path="review/analysis.json",
        sha256=response["result"]["report"]["file_sha256"]["analysis.json"],
        replica_id="first",
    )
    saved = router(
        property="viscosity", gk_saved=dict(runs=[archived]), plateau_window_ps=[1.5, 2.0]
    )
    assert saved["status"] == "ok", str(saved)[:600]
    row = saved["result"]["replicas"][0]
    assert row["result"]["plateau"]["lag_bounds_ps"] == [1.5, 2.0]
    assert "paired_helfand" not in row["result"]
    previous = row["recorded_statistics"]["paired_helfand"]
    assert previous["fit_lag_bounds_ps"] == [0.25, 1.25]
    assert "helfand_msd" not in previous


def test_rewindow_paired_replica_difference(tmp_path, router):
    from chem_compute_md.shear_xvg import load_shear
    from chem_compute_md.transport_properties import green_kubo, paired_helfand
    from packages.chem_compute_md.tests.test_gk_saved import _save

    runs = []
    expected = []
    factor = 8e-26 / (Boltzmann * 300)
    for seed in range(3):
        path = tmp_path / f"stress-{seed}.xvg"
        values = np.random.default_rng(seed).normal(loc=0.5 * seed, size=(64, 3))
        _write(path, np.arange(64) * 0.25, values, [2, 0, 1], "ps")
        options, source = load_shear(
            path,
            dict(path=path.name),
            "green_kubo",
            dict(
                property="viscosity",
                temperature_k=300,
                volume_nm3=8,
                blocks=2,
                max_lag=8,
                plateau_window_ps=[0.25, 0.75],
            ),
        )
        result = green_kubo(options)
        result["shear_source"] = source
        result["paired_helfand"] = paired_helfand(options, result)
        runs.append(_save(tmp_path, str(seed), result))
        path.unlink()
        pos = np.vstack([np.zeros(3), np.cumsum((values[1:] + values[:-1]) * 0.125, axis=0)])
        moments = [np.mean((pos[k:] - pos[:-k]) ** 2, axis=0) for k in range(4, 9)]
        estimate = np.polyfit(np.arange(4, 9) * 0.25, moments, 1)[0] * factor / 2
        x = values - values.mean(axis=0)
        acf = np.asarray([(x[: 64 - k] * x[k:]).mean(axis=0) for k in range(9)])
        mean = np.cumsum((acf[1:] + acf[:-1]) * 0.125, axis=0)[3:].mean(axis=0) * factor
        expected.append(estimate - mean)
    params = dict(
        property="viscosity",
        plateau_window_ps=[1.0, 2.0],
        paired_helfand=True,
        curve_page=dict(limit=1),
    )
    response = router(
        **params,
        gk_saved=dict(runs=runs, independent_replicas=True),
        execute=True,
        gk_report=dict(destination="comparison"),
    )
    assert response["status"] == "ok", str(response)[:600]
    saved = response["result"]
    for row, target in zip(saved["replicas"], expected, strict=True):
        new = row["result"]["paired_helfand"]
        assert new["fit_lag_bounds_ps"] == [1.0, 2.0]
        assert new["lag_ps"] == [0]
        assert "block_uncertainty" not in new
        assert "block_uncertainty" in row["recorded_statistics"]["paired_helfand"]
        np.testing.assert_allclose(new["estimate_minus_green_kubo"], target)
    diff = saved["replica_summary"]["paired_helfand"]["estimate_minus_green_kubo"]
    np.testing.assert_allclose(diff["mean"], np.mean(expected, axis=0))
    np.testing.assert_allclose(diff["sem"], np.std(expected, axis=0, ddof=1) / np.sqrt(3))
    folder = tmp_path / "comparison"
    with (folder / "paired-estimates.csv").open() as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 9
    np.testing.assert_allclose(
        [float(r["helfand_minus_green_kubo"]) for r in table], np.ravel(expected)
    )
    graph = json.loads((folder / "helfand-xy.plot.json").read_text())
    assert [len(ds["points"]) for ds in graph["datasets"]] == [9, 9, 9]
    repeated = router(
        **params,
        gk_saved=dict(
            runs=[*runs, runs[0] | dict(replica_id="copy", trajectory_ref="copy")],
            independent_replicas=True,
        ),
    )
    assert repeated["result"]["replica_summary_status"] == "reused_signal"
    assert "replica_summary" not in repeated["result"]
    original = result.pop("paired_helfand")
    for i, invalid in enumerate(
        [
            {},
            dict(helfand_msd_units="bar"),
            dict(origin_counts=[9]),
            dict(helfand_msd=original["helfand_msd"][:-1]),
        ]
    ):
        payload = dict(result)
        if invalid:
            payload["paired_helfand"] = original | invalid
        bad = _save(tmp_path, f"bad-{i}", payload)
        refused = router(**params, gk_saved=dict(runs=[bad]))
        assert refused["status"] != "ok"
