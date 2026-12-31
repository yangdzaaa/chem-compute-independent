"""NVT production after a seeded NPT endpoint; restart without changing the box."""

import json
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_md.tests.test_openmm_msd import ENGINE, _inputs


def test_fixed_cell_production(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_router_call import chem_compute_call_tool

    args = _inputs(tmp_path)
    protocol = args["protocol"]
    protocol.update(production_ensemble="nvt", production_steps=80, segment_steps=40)

    def run(**updates):
        reply = chem_compute_call_tool(
            dict(server="md-engine", tool=ENGINE, arguments=args | updates)
        )
        assert reply["status"] in {"partial", "ok"}, str(reply)[:600]
        return reply["result"]

    partial = run()
    assert partial["status"] == "partial" and "thermo_inputs" not in partial, str(partial)[:700]
    complete = run()
    assert complete["status"] == "ok", str(complete)[:900]
    replay = run(max_segments=0)
    assert replay["thermo_inputs"] == complete["thermo_inputs"]
    assert not replay["files_written"] and not replay["execution_performed"]
    root = Path(args["output_dir"])
    pressure = chem_compute_call_tool(
        dict(
            server="md-analysis",
            tool="md_analysis_energy_table",
            arguments=replay["thermo_inputs"]
            | dict(column="pressure_bar", execute=True, thermo_report=dict(destination="pressure")),
        )
    )
    assert pressure["status"] == "ok", str(pressure)[:600]
    plot = json.loads((root / "pressure/thermo.plot.json").read_bytes())
    assert "NVT" in plot["title"] and not plot["guides"]
    for seed, series in zip(complete["replicas"], pressure["result"]["replicas"], strict=True):
        assert seed["new_segments"] == seed["reused_segments"] == 1
        barostat = seed["checkpoint_chain"]["barostat"]
        assert barostat["status"] == "disabled_nvt" and barostat["scheduled_attempts"] == 0
        assert barostat["restarted_at_steps"] == [48]
        assert series["target_pressure_bar"] is None and series["equilibration_pressure_bar"] == 1
        endpoint = seed["equilibration"]["endpoint_evidence"]["NPT"]
        box = np.array(endpoint["cell_nm"], dtype=np.float32)
        samples = []
        for segment in seed["segments"]:
            with md.open(segment["path"]) as reader:
                cells = reader.read()[3]
            assert len(cells) == 20 and np.all(cells == box)
            tsv = np.loadtxt(segment["thermo_path"], skiprows=1)
            np.testing.assert_allclose(tsv[:, 5], endpoint["volume_nm3"], rtol=1e-8)
            samples.extend(tsv[:, 4])
        assert np.isfinite(samples).all() and series["mean"] == pytest.approx(np.mean(samples))

    changed = run(protocol=protocol | dict(production_ensemble="npt"))
    assert all("identity" in seed["error"] for seed in changed["replicas"])
    assert not changed["execution_performed"] and not changed["files_written"]
    assert run(max_segments=0)["thermo_inputs"] == complete["thermo_inputs"]

    from chem_compute_md.openmm_run import run_openmm

    with pytest.raises(ValueError, match="umbrellas require NPT"):
        run_openmm(
            args
            | dict(execute=False, distance_umbrella=dict(distance_pair=[0, 3], center=0.2, k=1))
        )

    plain = protocol.copy()
    plain.pop("production_ensemble")
    original = args | dict(protocol=plain, output_dir=str(tmp_path / "legacy"), max_segments=2)
    npt = run_openmm(original)
    assert npt["status"] == "ok"
    for seed in npt["replicas"]:
        assert seed["input_identity"]["protocol"] == plain
        assert seed["checkpoint_chain"]["barostat"]["scheduled_attempts"] == 40
    verify = run_openmm(
        original | dict(max_segments=0, protocol=plain | dict(production_ensemble="npt"))
    )
    assert verify["thermo_inputs"] == npt["thermo_inputs"]
    assert (
        verify["replicas"][0]["interface_inputs"]["openmm_binding"]["ensemble_sha256"]
        != (replay["replicas"][0]["interface_inputs"]["openmm_binding"]["ensemble_sha256"])
    )
