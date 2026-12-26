from __future__ import annotations

import asyncio
import json
import os
import runpy
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write


def _compile_fixture(family, weight, force_builder="StressForceOutput"):
    import torch
    from nequip.model import model_from_config
    from nequip.scripts.deploy import _compile_for_deploy

    torch.set_num_threads(1)
    torch.manual_seed(37)
    config = {
        "model_builders": ["SimpleIrrepsConfig", "EnergyModel", force_builder],
        "chemical_symbols": ["Si"], "r_max": 4.0, "num_layers": 1,
        "l_max": 1, "parity": True, "num_features": 4,
        "num_basis": 4, "invariant_layers": 1, "invariant_neurons": 8,
        "avg_num_neighbors": 2.0, "model_dtype": "float32",
    }
    if family == "allegro":
        config.update({
            "model_builders": ["allegro.model.Allegro", force_builder],
            "parity": "o3_full", "num_tensor_features": 4, "num_bessels_per_basis": 4,
            "tensors_mixing_mode": "p", "two_body_latent_mlp_latent_dimensions": [8, 8],
            "two_body_latent_mlp_nonlinearity": "silu",
            "latent_mlp_latent_dimensions": [8, 8], "latent_mlp_nonlinearity": "silu",
            "env_embed_mlp_latent_dimensions": [], "edge_eng_mlp_latent_dimensions": [8],
        })
    model = model_from_config(config, initialize=True)
    compiled = _compile_for_deploy(model)
    torch.jit.save(compiled, weight, _extra_files={
        "nequip_version": "0.6.2", "r_max": "4.0", "type_names": "silicon", "n_species": "1",
        "default_dtype": "float32", "model_dtype": "float32", "allow_tf32": "0",
    })


@pytest.fixture(params=["nequip", "allegro"])
def deployed_model(tmp_path, monkeypatch, request):
    pytest.importorskip("torch")
    pytest.importorskip("nequip")
    family = request.param
    if family == "allegro":
        pytest.importorskip("allegro")
    weight = tmp_path / "deployed.pth"
    # Keep PyG's process-wide Torch overrides from entering the scripted graph.
    # The dedicated native deployment CLI likewise launches a fresh interpreter.
    command = (
        "import runpy, sys; "
        "runpy.run_path(sys.argv[1])['_compile_fixture'](*sys.argv[2:])"
    )
    compiled = subprocess.run(
        [sys.executable, "-c", command, __file__, family, str(weight)],
        capture_output=True, text=True, timeout=45,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    assert compiled.returncode == 0, compiled.stderr
    facts = tmp_path / "handoff.json"
    facts.write_text(json.dumps({
        "environments": [{"id": "fixture", "python": sys.executable}],
        "models": [], "native_tools": [],
    }))
    recipe = {
        "weight_ref": f"{family}-fixture", "model_id": family, "variant": "deployed",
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
    return weight, source, atoms, recipe


def test_native_deployed_units_force_stress_and_custom_type(deployed_model):
    from chem_compute_ml.local_worker import _calculator, _observed_graph_cutoffs

    weight, _, atoms, recipe = deployed_model
    family = recipe["model_id"]
    payload = {
        "model_id": family, "weights_path": str(weight), "device": "cpu", "threads": 1,
        "species_to_type_name": {"Si": "silicon"},
        "energy_units_to_eV": 2.0, "length_units_to_A": 1.0,
    }
    atoms.calc, version = _calculator(payload)
    assert version == ("0.6.2" if family == "nequip" else "0.3.0")
    force = atoms.get_forces(apply_constraint=False)
    active = atoms.get_forces()
    np.testing.assert_array_equal(active[0], [0, 0, 0])
    assert np.linalg.norm(force[0]) > 0
    assert _observed_graph_cutoffs(atoms.calc, family) == {"atom": 4.0}
    delta = 0.002
    original = atoms.positions.copy()
    energies = []
    for direction in (1, -1):
        atoms.positions[:] = original
        atoms.positions[1, 0] += direction * delta
        energies.append(atoms.get_potential_energy())
    assert force[1, 0] == pytest.approx(
        -(energies[0] - energies[1]) / (2 * delta), abs=2e-4, rel=1e-4,
    )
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
            "model_id": recipe["model_id"],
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


def test_cell_determinant_preserves_signed_volume_and_derivatives():
    torch = pytest.importorskip("torch")
    from chem_compute_ml.local_worker import _cell_determinant

    cell = torch.tensor([[3.0, 0.1, 1.0], [1.5, 4.0, 0.2], [0.4, -0.5, 5.0]], dtype=torch.float32)
    batch = torch.stack([cell, cell.flip(0)]).requires_grad_()
    observed, reference = _cell_determinant(batch), torch.linalg.det(batch)
    torch.testing.assert_close(observed, reference)
    torch.testing.assert_close(
        torch.autograd.grad(observed.sum(), batch)[0], torch.autograd.grad(reference.sum(), batch)[0],
    )


def test_registered_mace_and_sevennet_cpu_smoke_via_stdio(tmp_path):
    from chem_compute_ml.local_catalog import read_catalog

    catalog = read_catalog()
    refs = ("mace/mpa-existing", "7net-0-11jul2024")
    for ref in refs:
        recipe = catalog["models"].get(ref)
        if not recipe or not Path(recipe["weights_path"]).is_file():
            pytest.skip(f"registered local weight unavailable: {ref}")
    asyncio.run(_registered_model_stdio(tmp_path, refs))


async def _registered_model_stdio(tmp_path, refs):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    root = Path(__file__).resolve().parents[3]
    helpers = runpy.run_path(str(root / "packages/chem_compute_core/tests/_mcp_test_helpers.py"))
    mace_float32_example = helpers["skill_example"](
        "chem-ml-real-compute-runbook", "mlip_score_structure", case="registered_mace_float32"
    )
    mace_mps_example = helpers["skill_example"](
        "chem-ml-real-compute-runbook", "mlip_score_structure",
        case="registered_mace_mps_fallback", reference="methods.md",
    )
    atoms = Atoms("Si2", positions=[[0, 0, 0], [2.38, 0.13, 0.06]], cell=[9, 9, 9], pbc=True)
    source = tmp_path / "registered-model-smoke.extxyz"
    write(source, atoms)
    server = helpers["router_stdio_parameters"](tmp_path)
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "mlip" in inventory.structuredContent["servers"]
        discovery = await client.call_tool(
            "chem_compute_list_tools", {"server": "mlip", "tool": "mlip_score_structure", "detail": "full"}
        )
        schema = discovery.structuredContent["tools"][0]["inputSchema"]["properties"]
        assert schema["device"]["enum"] == ["cpu", "mps", "cuda"]
        assert schema["dtype"]["enum"] == ["float32", "float64"]
        assert schema["mps_fallback"]["type"] == "boolean"
        for ref in refs:
            base = {
                "execution_site": "local", "structure": str(source),
                "project_root": str(tmp_path), "weight_ref": ref, "threads": 1,
                "dry_run": False, "record_stress": True,
            }

            async def score(device, mps_fallback=False, *, ref=ref, base=base):
                options = (
                    {"dtype": "float32"}
                    if device == "mps"
                    else {}
                )
                return await client.call_tool("chem_compute_call_tool", {
                    "server": "mlip", "tool": "mlip_score_structure",
                    "arguments": {
                        **base, "device": device, "mps_fallback": mps_fallback, **options,
                    },
                })

            response = await score("cpu")
            assert not response.isError, response
            result = response.structuredContent["result"]
            assert result is not None, json.dumps(response.structuredContent, default=str)
            assert result["status"] == "ok", (ref, result)
            assert result["device"] == "cpu"
            assert result["package_version"]
            assert len(result["records"]) == 1
            assert result["records"][0]["forces_ev_per_angstrom"]
            assert result["publication_ready"] is False
            assert result["selection"]["applicability"]["calibrated_accuracy"] == "insufficient_evidence"
            if ref == "mace/mpa-existing":
                fallback_args = {
                    **mace_mps_example, "structure": str(source), "project_root": str(tmp_path),
                    "expected_weight_sha256": result["selection"]["weights_sha256"],
                }
                preview = await client.call_tool("chem_compute_call_tool", {
                    "server": "mlip", "tool": "mlip_score_structure",
                    "arguments": {**fallback_args, "dry_run": True},
                })
                planned = preview.structuredContent["result"]
                assert planned["status"] == "preview" and not planned["process_started"], planned
                assert planned["device"] == "mps" and planned["selection"]["mps_fallback"]
                assert planned["requested_threads"] == 1 and planned["input_sha256"] == result["input_sha256"]
                invalid = await client.call_tool("chem_compute_call_tool", {
                    "server": "mlip", "tool": "mlip_score_structure",
                    "arguments": {**fallback_args, "dry_run": True, "device": "cpu"},
                })
                assert invalid.structuredContent["result"]["blockers"] == [
                    "local_mps_fallback_requires_mps_device",
                ]
                cpu_args = {**fallback_args, "device": "cpu", "mps_fallback": False}
                for key, value in mace_float32_example.items():
                    if key != "structure":
                        assert cpu_args[key] == value
                precision_result = await client.call_tool("chem_compute_call_tool", {
                    "server": "mlip", "tool": "mlip_score_structure", "arguments": cpu_args,
                })
                assert not precision_result.isError, precision_result
                precision_score = precision_result.structuredContent["result"]
                assert precision_score["status"] == "ok", precision_score
                assert precision_score["selection"]["dtype"] == "float32"
                assert precision_score["device"] == precision_score["requested_device"] == "cpu"
                assert not precision_score["mps_fallback"]
                assert np.isfinite(precision_score["records"][0]["stress_tensile_ev_per_angstrom3"]).all()
                energy_delta = abs(
                    precision_score["records"][0]["energy_ev"] - result["records"][0]["energy_ev"]
                )
                force_delta = np.asarray(
                    precision_score["records"][0]["forces_ev_per_angstrom"], dtype=float
                ) - np.asarray(result["records"][0]["forces_ev_per_angstrom"], dtype=float)
                force_rmse = float(np.sqrt(np.mean(force_delta**2)))
                assert np.isfinite(energy_delta) and np.isfinite(force_rmse)
                print(f"{ref}: CPU float64-vs-float32 |dE|={energy_delta:.3g} eV, force RMSE={force_rmse:.3g} eV/angstrom")
            if os.environ.get("CHEM_COMPUTE_TEST_CPU_ONLY") == "1":
                continue
            accelerated = await score("mps")
            assert not accelerated.isError, accelerated
            accelerated_result = accelerated.structuredContent["result"]
            if (accelerated_result.get("worker_error") or {}).get("error") == "local_mlip_mps_device_unavailable":
                continue
            assert accelerated_result["status"] == "ok", accelerated_result
            assert accelerated_result["selection"]["mps_fallback"] is False
            assert accelerated_result["device"] == "mps"
            assert accelerated_result["runtime_resources"]["environment"]["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
            cpu = (precision_score if ref == "mace/mpa-existing" else result)["records"][0]
            gpu = accelerated_result["records"][0]
            assert gpu["evaluated_device"] == "mps"
            assert gpu["energy_ev"] == pytest.approx(cpu["energy_ev"], abs=1e-4)
            for field, tolerance in (
                ("forces_ev_per_angstrom", 1e-4), ("stress_tensile_ev_per_angstrom3", 3e-6),
            ):
                np.testing.assert_allclose(gpu[field], cpu[field], rtol=0, atol=tolerance)
            if ref == "mace/mpa-existing":
                fallback_args["checkpoint"] = True
                fallback = await client.call_tool("chem_compute_call_tool", {
                    "server": "mlip", "tool": "mlip_score_structure", "arguments": fallback_args,
                })
            else:
                fallback = await score("mps", mps_fallback=True)
            assert not fallback.isError, fallback
            fallback_result = fallback.structuredContent["result"]
            assert fallback_result["selection"]["mps_fallback"] is True
            if ref == "mace/mpa-existing":
                assert fallback_result["status"] == "ok", fallback_result
            if fallback_result["status"] == "ok":
                assert fallback_result["requested_device"] == "mps"
                assert fallback_result["device"] == "mps"
                assert fallback_result["mps_fallback"] is True
                assert fallback_result["runtime_resources"]["environment"]["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
                assert len(fallback_result["records"]) == 1
                if ref == "mace/mpa-existing":
                    assert fallback_result["runtime_resources"]["mace_node_energy_dtype"] == "float32"
                    warmed = await client.call_tool("chem_compute_call_tool", {
                        "server": "mlip", "tool": "mlip_score_structure", "arguments": fallback_args,
                    })
                    cache = warmed.structuredContent["result"]
                    assert cache["status"] == "ok" and not cache["model_loaded"], cache
                    assert cache["device"] == "mps"
                    assert cache["runtime_resources"]["mace_node_energy_dtype"] == "float32"
                    assert cache["records"][0]["evaluated_device"] == "mps"
                    fallback_energy_delta = abs(
                        fallback_result["records"][0]["energy_ev"]
                        - precision_score["records"][0]["energy_ev"]
                    )
                    fallback_force_delta = np.asarray(
                        fallback_result["records"][0]["forces_ev_per_angstrom"], dtype=float
                    ) - np.asarray(
                        precision_score["records"][0]["forces_ev_per_angstrom"], dtype=float
                    )
                    fallback_force_rmse = float(np.sqrt(np.mean(fallback_force_delta**2)))
                    assert fallback_energy_delta < 1e-4
                    assert fallback_force_rmse < 1e-4
                    np.testing.assert_allclose(
                        fallback_result["records"][0]["stress_tensile_ev_per_angstrom3"],
                        precision_score["records"][0]["stress_tensile_ev_per_angstrom3"], atol=3e-6,
                    )
                    print(
                        f"MACE CPU-f32-vs-MPS with fallback allowed |dE|="
                        f"{fallback_energy_delta:.3g} eV, force RMSE="
                        f"{fallback_force_rmse:.3g} eV/angstrom"
                    )
                else:
                    assert fallback_result["device"] == "mps"
                    cpu, mixed = result["records"][0], fallback_result["records"][0]
                    assert mixed["geometry"]["species"] == cpu["geometry"]["species"]
                    assert mixed["energy_ev"] == pytest.approx(cpu["energy_ev"], abs=3e-5)
                    np.testing.assert_allclose(
                        mixed["forces_ev_per_angstrom"], cpu["forces_ev_per_angstrom"], atol=3e-5,
                    )
                    np.testing.assert_allclose(
                        mixed["stress_tensile_ev_per_angstrom3"],
                        cpu["stress_tensile_ev_per_angstrom3"], atol=3e-6,
                    )
                    print(
                        f"SevenNet MPS with fallback allowed dE={abs(mixed['energy_ev'] - cpu['energy_ev']):.3g} eV, "
                        f"CPU/MPS model load {result['model_load_seconds']:.3f}/"
                        f"{fallback_result['model_load_seconds']:.3f}s, "
                        f"RSS {result['worker_peak_rss_bytes']}/{fallback_result['worker_peak_rss_bytes']} B"
                    )
                fallback_outcome = "ok"
            else:
                fallback_outcome = json.dumps(fallback_result.get("worker_error", {}), default=str)
            assert fallback_result["status"] == "ok", fallback_result
            print(f"{ref}: cpu=ok mps_no_fallback=ok mps_fallback_allowed={fallback_outcome}")


async def _deployed_stdio(case):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    weight, source, _, recipe = case
    root = Path(__file__).resolve().parents[3]
    helpers = runpy.run_path(str(root / "packages/chem_compute_core/tests/_mcp_test_helpers.py"))
    sample = helpers["skill_example"](
        "chem-ml-real-compute-runbook", "mlip_score_structure", case="deployed_nequip"
    )
    request = {
        **sample, "weight_ref": recipe["weight_ref"],
        "expected_weight_sha256": recipe["weights_sha256"],
        "structure": str(source), "project_root": str(source.parent),
    }
    server = helpers["router_stdio_parameters"](
        source.parent, CHEM_LOCAL_MODELS_CONFIG=os.environ["CHEM_LOCAL_MODELS_CONFIG"]
    )
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "mlip" in inventory.structuredContent["servers"]
        discovery = await client.call_tool("chem_compute_list_tools", {"server": "mlip", "tool": "mlip_score_structure", "detail": "full"})
        score_properties = discovery.structuredContent["tools"][0]["inputSchema"]["properties"]
        assert {
            "device", "species_to_type_name", "energy_units_to_eV", "length_units_to_A", "record_stress"
        } <= score_properties.keys()
        assert score_properties["device"]["enum"] == ["cpu", "mps", "cuda"]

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
        assert cold["device"] == "cpu"
        assert len(cold["records"]) == 4
        assert sum(row["calculator_evaluations"] for row in cold["records"]) == 3
        assert cold["publication_ready"] is False
        deployment = cold["records"][0]["deployment"]
        assert deployment["species_to_type_name"] == {"Si": "silicon"}
        assert deployment["deployed_nequip_version"] == "0.6.2"
        assert deployment["deployed_model_dtype"] == "float32"
        assert len(cold["records"][0]["stress_tensile_ev_per_angstrom3"]) == 6
        assert cold["records"][3]["reused"] is True
        assert cold["records"][3]["stress_tensile_ev_per_angstrom3"] == cold["records"][0]["stress_tensile_ev_per_angstrom3"]
        started = perf_counter()
        warm = await call(request)
        warm_seconds = perf_counter() - started
        assert warm["status"] == "ok" and not warm["model_loaded"]
        assert all(row["reused"] for row in warm["records"])
        assert warm["records"][0]["deployment"] == deployment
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
        try:
            weight.write_bytes(b"truncated")
            broken = await call(request)
            assert "local_weights_sha256_mismatch" in broken["blockers"]
        finally:
            weight.write_bytes(original)
        recovered = await call(request)
        assert recovered["status"] == "ok" and not recovered["model_loaded"]
        assert recovered["selection"]["weights_sha256"] == recipe["weights_sha256"]
        print(f"{recipe['model_id']} cold={cold_seconds:.3f}s warm={warm_seconds:.3f}s "
              f"load={cold['model_load_seconds']:.3f}s rss={cold.get('worker_peak_rss_bytes')} "
              f"bytes={len(json.dumps(cold))} sha={recipe['weights_sha256']}")
