"""Check native half-step currents against velocities from committed checkpoints."""

from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.openmm_run import OpenMMProtocol, _build
from chem_compute_md.solution import _inspect_topology
from packages.chem_compute_md.tests.test_openmm_msd import ENGINE, _inputs
from packages.chem_compute_md.tests.test_shear_xvg import TOOL
from scipy.constants import Boltzmann, elementary_charge


def test_recorded_openmm_current(tmp_path, monkeypatch):
    pytest.importorskip("mdtraj")
    unit = pytest.importorskip("openmm.unit")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_router_call import chem_compute_call_tool

    args = _inputs(tmp_path)
    protocol = args["protocol"]
    with pytest.raises(ValueError, match="requires NVT"):
        OpenMMProtocol.model_validate(protocol | dict(record_current=True))
    protocol.update(
        production_steps=128, segment_steps=64, production_ensemble="nvt", record_current=True
    )

    def run(**updates):
        response = chem_compute_call_tool(
            dict(server="md-engine", tool=ENGINE, arguments=args | updates)
        )
        assert response["status"] in {"ok", "partial"}, str(response)[:800]
        return response["result"]

    assert "transport_inputs" not in run()
    complete = run()
    assert complete["status"] == "ok", str(complete)[:800]
    replay = run(max_segments=0)
    receipt = complete["transport_inputs"]
    assert replay["transport_inputs"] == receipt and not replay["execution_performed"]
    assert (
        chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_energy_table",
                arguments=complete["thermo_inputs"],
            )
        )["status"]
        == "ok"
    )

    _, setup = _inspect_topology(
        args["coordinate"], args["topology"], cutoff_nm=protocol["cutoff_nm"], prepare_run=True
    )
    native = []
    for seed in complete["replicas"]:
        sim, *_ = _build(setup, OpenMMProtocol.model_validate(protocol), seed["seed"])
        rows = []
        for segment in seed["segments"]:
            data = np.loadtxt(segment["thermo_path"], skiprows=1)
            np.testing.assert_allclose(data[:, 6], data[:, 1] - 0.0005)
            rows.append(data)
            sim.loadCheckpoint(segment["checkpoint_path"])
            v = (
                sim.context.getState(velocities=True)
                .getVelocities(asNumpy=True)
                .value_in_unit(unit.nanometer / unit.picosecond)
            )
            q = np.tile([-0.8476, 0.4238, 0.4238], 2)
            np.testing.assert_allclose(data[-1, 7:], q @ v, atol=1e-12)
            Path(segment["path"]).unlink()
            Path(segment["checkpoint_path"]).unlink()
        native.append(np.vstack(rows))

    receipt["openmm_current"]["production_start_ps"] = 0.0175
    opts = receipt | dict(max_lag=12, paired_helfand=True, plateau_window_ps=[0.006, 0.014])

    def analyze(**updates):
        return chem_compute_call_tool(
            dict(server="md-analysis", tool=TOOL, arguments=opts | updates)
        )

    assert analyze(temperature_k=390)["status"] != "ok"
    observed = analyze(execute=True, gk_report=dict(destination="transport"))
    assert observed["status"] == "ok", str(observed)[:1000]
    result = observed["result"]
    assert (
        result["replica_count"] == 2
        and result["replica_summary_status"] == "missing_trajectory_ref"
    )
    for data, row in zip(native, result["replicas"], strict=True):
        curve = row["result"]
        evidence = curve["current_source"]
        assert evidence["observed_window_ps"] == pytest.approx([0.0175, 0.1355])
        assert evidence["velocity_offset_ps"] == -0.0005
        assert evidence["selected_rows"] == 60
        current = data[4:, 7:]
        centered = current - current.mean(axis=0)
        acf = np.array([(centered[k:] * centered[: 60 - k]).mean(axis=0) for k in range(13)])
        np.testing.assert_allclose(curve["correlation"], acf, atol=1e-12)
        factor = (elementary_charge * 1e-9) ** 2 / (1e-12 * data[0, 5] * 1e-27 * Boltzmann * 300)
        mean = np.cumsum((acf[1:] + acf[:-1]) * 0.001, axis=0)[2:7].mean(axis=0) * factor
        np.testing.assert_allclose(curve["paired_helfand"]["green_kubo_plateau_mean"], mean)
    path = Path(complete["replicas"][0]["segments"][0]["thermo_path"])
    path.write_bytes(path.read_bytes() + b"\n")
    bad = analyze()
    assert bad["status"] != "ok" and "digest" in str(bad)
