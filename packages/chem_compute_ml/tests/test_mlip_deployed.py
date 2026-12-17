from __future__ import annotations

import asyncio
import json
import os
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write


@pytest.fixture
def deployed_model(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("nequip")
    from nequip.model import model_from_config
    from nequip.scripts.deploy import _compile_for_deploy

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(37)
            model = model_from_config({
                "model_builders": ["SimpleIrrepsConfig", "EnergyModel", "StressForceOutput"],
                "chemical_symbols": ["Si"], "r_max": 4.0, "num_layers": 1,
                "l_max": 1, "parity": True, "num_features": 4,
                "num_basis": 4, "invariant_layers": 1, "invariant_neurons": 8,
                "avg_num_neighbors": 2.0, "model_dtype": "float32",
            }, initialize=True)
            compiled = _compile_for_deploy(model)
        weight = tmp_path / "deployed.pth"
        torch.jit.save(compiled, str(weight), _extra_files={
            "nequip_version": "0.6.2", "r_max": "4.0", "type_names": "silicon",
            "default_dtype": "float32", "model_dtype": "float32", "allow_tf32": "0",
        })
        facts = tmp_path / "handoff.json"
        facts.write_text(json.dumps({
            "environments": [{"id": "fixture", "python": sys.executable}],
            "models": [], "native_tools": [],
        }))
        recipe = {
            "weight_ref": "nequip-fixture", "model_id": "nequip", "variant": "deployed",
            "weights_path": str(weight), "weights_sha256": sha256(weight.read_bytes()).hexdigest(),
            "python_environment": "fixture", "dtype": "float32",
            "metadata": {"implemented_species": [14], "training_scope": "untrained_test_fixture"},
        }
        catalog = tmp_path / "catalog.json"
        catalog.write_text(json.dumps({"handoff_path": str(facts), "models": [recipe]}))
        monkeypatch.setenv("CHEM_LOCAL_MODELS_CONFIG", str(catalog))
        monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
        atoms = Atoms("Si2", positions=[[0, 0, 0], [2.25, 0.2, 0.1]], cell=[8, 8, 8], pbc=True)
        atoms.set_constraint(FixAtoms(indices=[0]))
        second = atoms.copy()
        second.positions[1, 0] += 0.08
        third = atoms.copy()
        third.positions[1, 0] += 0.16
        source = tmp_path / "silicon.extxyz"
        write(source, [atoms, second, third, atoms.copy()])
        yield weight, source, atoms, recipe
    finally:
        torch.set_num_threads(threads)


def test_native_deployed_units_force_stress_and_custom_type(deployed_model):
    from chem_compute_ml.local_worker import _calculator, _observed_graph_cutoffs

    weight, _, atoms, _ = deployed_model
    payload = {
        "model_id": "nequip", "weights_path": str(weight), "device": "cpu", "threads": 1,
        "species_to_type_name": {"Si": "silicon"},
        "energy_units_to_eV": 2.0, "length_units_to_A": 1.0,
    }
    atoms.calc, version = _calculator(payload)
    assert version == "0.6.2"
    force = atoms.get_forces(apply_constraint=False)
    active = atoms.get_forces()
    np.testing.assert_array_equal(active[0], [0, 0, 0])
    assert np.linalg.norm(force[0]) > 0
    assert _observed_graph_cutoffs(atoms.calc, "nequip") == {"atom": 4.0}
    delta = 0.002
    original = atoms.positions.copy()
    energies = []
    for direction in (1, -1):
        atoms.positions[:] = original
        atoms.positions[1, 0] += direction * delta
        energies.append(atoms.get_potential_energy())
    assert force[1, 0] == pytest.approx(-(energies[0] - energies[1]) / (2 * delta), abs=2e-4)
    atoms.positions[:] = original
    stress = atoms.get_stress()
    cell = atoms.cell.copy()
    energies = []
    delta = 0.001
    for direction in (1, -1):
        strained = cell.copy()
        strained[0] *= 1 + direction * delta
        atoms.set_cell(strained, scale_atoms=True)
        energies.append(atoms.get_potential_energy())
        atoms.set_cell(cell, scale_atoms=True)
    assert stress[0] == pytest.approx((energies[0] - energies[1]) / (2 * delta * atoms.get_volume()), abs=2e-6)


def test_raw_or_corrupt_torch_checkpoint_is_never_deserialized(deployed_model, tmp_path):
    torch = pytest.importorskip("torch")
    from chem_compute_ml.local_worker import _calculator

    _, _, _, recipe = deployed_model
    raw_checkpoint = tmp_path / "raw-state.pt"
    torch.save({"state_dict": {"fixture": torch.tensor([1.0])}}, raw_checkpoint)
    for path in (raw_checkpoint, tmp_path / "truncated.pth"):
        if not path.exists():
            path.write_bytes(b"truncated")
        payload = {
            **recipe,
            "weights_path": str(path),
            "model_id": "nequip",
            "device": "cpu",
            "threads": 1,
            "species_to_type_name": {"Si": "silicon"},
            "energy_units_to_eV": 1.0,
            "length_units_to_A": 1.0,
        }
        with pytest.raises(ValueError, match="local_mlip_deployed_model_required"):
            _calculator(payload)


def test_source_stdio_deployed_scoring_and_recovery(deployed_model):
    asyncio.run(_deployed_stdio(deployed_model))


async def _deployed_stdio(case):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    weight, source, _, recipe = case
    root = Path(__file__).resolve().parents[3]
    helpers = runpy.run_path(str(root / "packages/chem_compute_core/tests/_mcp_test_helpers.py"))
    sample = helpers["skill_example"](
        "chem-ml-real-compute-runbook", "mlip_score_structure", case="deployed_nequip"
    )
    request = {**sample, "structure": str(source), "project_root": str(source.parent)}
    server = StdioServerParameters(command=sys.executable, args=[str(root / "tools/mcp/chem_mcp_server.py")], cwd=root, env={
        **os.environ, "PYTHONPATH": os.pathsep.join(map(str, sorted((root / "packages").glob("*/src")))),
        "CHEM_COMPUTE_REPO_ROOT": str(root), "CHEM_COMPUTE_PROJECT_ROOT": str(source.parent),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(source.parent), "OMP_NUM_THREADS": "1",
    })
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "mlip" in inventory.structuredContent["servers"]
        discovery = await client.call_tool("chem_compute_list_tools", {"server": "mlip", "tool": "mlip_score_structure", "detail": "full"})
        score_properties = discovery.structuredContent["tools"][0]["inputSchema"]["properties"]
        assert {
            "species_to_type_name", "energy_units_to_eV", "length_units_to_A", "record_stress"
        } <= score_properties.keys()

        async def call(arguments):
            result = await client.call_tool("chem_compute_call_tool", {"server": "mlip", "tool": "mlip_score_structure", "arguments": arguments})
            assert not result.isError, result
            return result.structuredContent["result"]

        denied = await call({k: v for k, v in request.items() if k != "species_to_type_name"})
        assert "local_nequip_species_mapping_required" in denied["blockers"]
        force_only = await call({k: v for k, v in request.items() if k != "record_stress"})
        assert force_only["status"] == "ok"
        assert "stress_tensile_ev_per_angstrom3" not in force_only["records"][0]
        started = perf_counter()
        cold = await call(request)
        cold_seconds = perf_counter() - started
        assert cold["status"] == "ok", cold
        assert len(cold["records"]) == 4
        assert sum(row["calculator_evaluations"] for row in cold["records"]) == 3
        assert cold["publication_ready"] is False
        assert len(cold["records"][0]["stress_tensile_ev_per_angstrom3"]) == 6
        assert cold["records"][3]["reused"] is True
        assert cold["records"][3]["stress_tensile_ev_per_angstrom3"] == cold["records"][0]["stress_tensile_ev_per_angstrom3"]
        started = perf_counter()
        warm = await call(request)
        warm_seconds = perf_counter() - started
        assert warm["status"] == "ok" and not warm["model_loaded"]
        assert all(row["reused"] for row in warm["records"])
        assert [row["stress_tensile_ev_per_angstrom3"] for row in warm["records"]] == [
            row["stress_tensile_ev_per_angstrom3"] for row in cold["records"]
        ]
        np.testing.assert_array_equal(cold["records"][0]["forces_ev_per_angstrom"], warm["records"][0]["forces_ev_per_angstrom"])
        for index in range(3):
            single = await call({
                **request, "all_frames": False,
                "frame_range": {"offset": index, "limit": 1},
            })
            assert single["status"] == "ok" and single["records"][0]["reused"]
            assert single["records"][0]["energy_ev"] == cold["records"][index]["energy_ev"]
            np.testing.assert_array_equal(
                single["records"][0]["forces_ev_per_angstrom"],
                cold["records"][index]["forces_ev_per_angstrom"],
            )
        original = weight.read_bytes()
        weight.write_bytes(b"truncated")
        broken = await call(request)
        assert "local_weights_sha256_mismatch" in broken["blockers"]
        weight.write_bytes(original)
        recovered = await call(request)
        assert recovered["status"] == "ok" and not recovered["model_loaded"]
        print(f"NequIP cold={cold_seconds:.3f}s warm={warm_seconds:.3f}s load={cold['model_load_seconds']:.3f}s rss={cold.get('worker_peak_rss_bytes')} bytes={len(json.dumps(cold))} sha={recipe['weights_sha256']}")
