"""Source-MCP execution of the installed ASE calculators on short paths."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    ROOT,
    portable_test_binding,
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_ml.tests.test_mlip_deployed import deployed_model  # noqa: F401

from mcp import ClientSession


@pytest.mark.parametrize("weight_ref", ["mace/mpa-existing", "7net-0-11jul2024"])
def test_registered_native_md_and_neb(tmp_path, weight_ref):
    from chem_compute_ml.local_catalog import read_catalog

    recipe = read_catalog()["models"].get(weight_ref)
    if not recipe or not Path(recipe["weights_path"]).is_file():
        pytest.skip(f"missing registered weights: {weight_ref}")
    asyncio.run(_run(tmp_path.resolve(), recipe))


def test_deployed_model_native_md_and_neb(deployed_model):  # noqa: F811
    weight, _, _, recipe = deployed_model
    asyncio.run(_run(weight.parent.resolve(), recipe, catalog=os.environ["CHEM_LOCAL_MODELS_CONFIG"]))


def test_native_force_only_stress_rejection_and_recovery(tmp_path):
    pytest.importorskip("nequip")
    root = tmp_path.resolve()
    weight = root / "force-only.pth"
    compile_code = (
        "import runpy, sys; runpy.run_path(sys.argv[1])['_compile_fixture'](*sys.argv[2:])"
    )
    compiled = subprocess.run(
        [sys.executable, "-c", compile_code, str(Path(__file__).with_name("test_mlip_deployed.py")),
         "nequip", str(weight), "ForceOutput"],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    assert compiled.returncode == 0, compiled.stderr
    facts = root / "handoff.json"
    facts.write_text(json.dumps({
        "environments": [{"id": "fixture", "python": sys.executable}], "models": [], "native_tools": [],
    }))
    recipe = {
        "weight_ref": "nequip-force-only", "model_id": "nequip", "variant": "deployed",
        "weights_path": str(weight), "weights_sha256": sha256(weight.read_bytes()).hexdigest(),
        "python_environment": "fixture", "dtype": "float32",
        "metadata": {"implemented_species": [14], "training_scope": "untrained_test_fixture"},
    }
    catalog = root / "catalog.json"
    catalog.write_text(json.dumps({"handoff_path": str(facts), "models": [recipe]}))
    asyncio.run(_run(root, recipe, catalog=str(catalog), stressless=True))


async def _run(root, recipe, *, catalog=None, stressless=False):
    skill = "chem-ml-real-compute-runbook"
    skills_root = root / "references"
    (skills_root / skill).mkdir(parents=True)
    portable = portable_test_binding()
    base = portable[1] / "skills" if portable else ROOT / ".codex" / "skills"
    (skills_root / skill / "SKILL.md").symlink_to(base / skill / "references" / "methods.md")
    request = skill_example(
        skill, "ml_train_mlp", case="registered_mlp_nvt", skills_root=skills_root,
    )["request"]
    model = request["model"]
    model.update(weight_ref=recipe["weight_ref"], expected_weight_sha256=recipe["weights_sha256"])
    family = recipe["model_id"]
    if family != "mace":
        model.pop("dtype")
    if family in {"nequip", "allegro"}:
        model.update(species_to_type_name={"Si": "silicon"}, energy_units_to_eV=1, length_units_to_A=1)
    env = {} if catalog is None else {"CHEM_LOCAL_MODELS_CONFIG": catalog}
    first = root / "first"
    first.mkdir()
    server = router_stdio_parameters(root, **env)
    async with stdio_client(server) as stream, ClientSession(*stream) as client:
        await client.initialize()
        servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "ml-train" in servers.structuredContent["servers"]
        listing = await client.call_tool("chem_compute_list_tools", {
            "server": "ml-train", "tools": ["ml_train_mlp", "mlp_read_receipt"], "detail": "full",
        })
        schema = listing.structuredContent["tools"][0]["inputSchema"]
        assert schema["$defs"]["RegisteredMlpModel"]["properties"]["device"]["enum"] == [
            "cpu", "mps", "cuda",
        ]
        relax_model = schema["$defs"]["RelaxOperation"]["properties"]["model"]
        assert any(
            option.get("$ref", "").endswith("/RegisteredMlpModel")
            for option in relax_model.get("anyOf", [])
        )

        async def run(query, *, inspect=False, output=first, compact=True, schema_error=False):
            started = perf_counter()
            args = {
                "project_root": str(root), "artifact_read_root": str(root), "request": query,
            }
            if not inspect:
                args.update(output_dir=str(output), compact=compact)
            response = await client.call_tool("chem_compute_call_tool", {
                "server": "ml-train", "tool": "mlp_read_receipt" if inspect else "ml_train_mlp",
                "arguments": args,
            })
            if schema_error:
                result = response.structuredContent
                assert not result["handler_executed"] and result["status"] == "error", result
                return result["error"], perf_counter() - started
            assert response.structuredContent["handler_executed"], response.structuredContent
            return response.structuredContent["result"], perf_counter() - started

        async def detail(receipt, section):
            result, _ = await run(
                {"operation": "inspect", "receipt": receipt, "section": section}, inspect=True,
            )
            assert result["status"] == "ok", result
            return result["value"]

        if stressless:
            failure, _ = await run(request)
            assert failure["code"] == "registered_mlp_stress_unavailable", failure
            variable_relax = skill_example(
                skill, "ml_train_mlp", case="registered_mlp_variable_relax", skills_root=skills_root,
            )["request"]
            variable_relax["model"] = model
            relax_failure, _ = await run(variable_relax)
            assert relax_failure["code"] == "registered_mlp_stress_unavailable", relax_failure
            recovered, _ = await run({
                **request, "settings": {**request["settings"], "record_stress": False},
            })
            assert recovered["status"] == "ok" and recovered["stress_convention"] is None
            frames = (await detail(recovered["receipt"], "frames"))["items"]
            assert all("stress_tensile_ev_per_angstrom3" not in row for row in frames)
            return
        wrong = {**request, "model": {**model, "expected_weight_sha256": "0" * 64}}
        failure, _ = await run(wrong)
        assert failure["code"] == "selected_weight_fingerprint_mismatch", failure
        all_md, cold = await run({**request, "steps": 4})
        assert all_md["status"] == "ok", all_md
        assert all_md["device"] == "cpu" and all_md["calculator_evaluations"] == 5
        md_first, _ = await run(request)
        md_tail, _ = await run({**request, "previous": md_first["receipt"]})
        assert md_tail["status"] == "ok", md_tail
        continuous_state = await detail(all_md["receipt"], "checkpoint")
        resumed_state = await detail(md_tail["receipt"], "checkpoint")
        assert resumed_state["rng_state"] == continuous_state["rng_state"]
        assert resumed_state["run_sha256"] == continuous_state["run_sha256"]
        for key in ("positions_angstrom", "momenta_ase"):
            np.testing.assert_allclose(resumed_state[key], continuous_state[key], rtol=0, atol=1e-8)
        assert md_tail["momenta_restored"] and md_tail["random_state"]["used_for_thermostat"]
        samples = (await detail(all_md["receipt"], "frames"))["items"]
        assert [row["step"] for row in samples] == list(range(5))
        assert all(len(row["stress_tensile_ev_per_angstrom3"]) == 6 for row in samples)
        assert all(row["momenta_ase"][0] == [0, 0, 0] for row in samples)
        replay, warm = await run({**request, "steps": 4})
        assert replay["reused"] and replay["receipt"] == all_md["receipt"]

        if family == "mace":
            variable_relax = skill_example(
                skill, "ml_train_mlp", case="registered_mlp_variable_relax", skills_root=skills_root,
            )["request"]
            variable_relax["model"] = model
            relaxed, _ = await run(variable_relax)
            assert relaxed["status"] in {"ok", "partial"}, relaxed
            assert relaxed["cell_mode"] == "variable"
            assert relaxed["stress_convention"] == "tensile_positive_eV_per_angstrom3_no_kinetic_term"
            relaxed_frames = (await detail(relaxed["receipt"], "frames"))["items"]
            assert len(relaxed_frames[0]["stress_tensile_ev_per_angstrom3"]) == 6
            charged_settings = {**request["settings"], "electronic_state": {"charge": 1, "multiplicity": 2}}
            charged, _ = await run({**request, "settings": charged_settings})
            assert charged["code"] == "registered_mlp_cannot_condition_electronic_state"
            npt, _ = await run(
                {**request, "settings": {**request["settings"], "ensemble": "npt"}}, schema_error=True,
            )
            assert npt["code"] == "schema_validation_failed", npt
            dense_settings = deepcopy(request["settings"])
            dense_settings["geometry"]["cell_angstrom"] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            dense, _ = await run({**request, "settings": dense_settings})
            assert dense["code"] == "cell_too_dense_for_backend", dense
            settings = {
                **{key: val for key, val in request["settings"].items()
                   if key not in {"temperature_k", "friction_per_fs"}},
                "ensemble": "nve", "max_nve_drift_ev_per_mobile_atom": 1e-4,
            }
            nve, _ = await run({**request, "settings": settings})
            assert nve["status"] == "ok" and nve["max_nve_abs_drift_ev_per_mobile_atom"] < 1e-4
            stopped, _ = await run({
                **request, "settings": {**settings, "max_step_displacement_angstrom": 1e-10},
            })
            assert stopped["status"] == "stopped" and stopped["end_step"] == 0
            assert stopped["stop"]["code"] == "step_displacement_limit_exceeded"

        geometry = request["settings"]["geometry"]
        final = deepcopy(geometry)
        final["positions_angstrom"][1] = [2.55, 0.25, 0.06]
        neb = {
            "operation": "neb", "model": model, "steps": 2,
            "settings": {
                "initial": geometry, "final": final, "trajectory_id": "silicon-path",
                "parent_id": "silicon-pair", "fixed_indices": [0], "internal_images": 3,
                "electronic_state": request["settings"]["electronic_state"],
                "fmax_ev_per_angstrom": 1e-6, "steps": 2,
            },
        }
        whole, _ = await run(neb)
        assert whole["status"] == "ok" and whole["completed_steps"] == 2, whole
        assert whole["calculator_evaluations"] == 11
        band, _ = await run({**neb, "steps": 1})
        next_band, _ = await run({**neb, "steps": 1, "previous": band["receipt"]})
        assert next_band["status"] == "ok", next_band
        whole_path = (await detail(whole["receipt"], "neb_path"))["items"]
        resumed_path = (await detail(next_band["receipt"], "neb_path"))["items"]
        for before, after in zip(whole_path, resumed_path, strict=True):
            np.testing.assert_allclose(
                before["geometry"]["positions_angstrom"], after["geometry"]["positions_angstrom"],
                rtol=0, atol=1e-8,
            )
            np.testing.assert_allclose(
                before["raw_forces_ev_per_angstrom"], after["raw_forces_ev_per_angstrom"],
                rtol=0, atol=1e-6,
            )
        full, _ = await run(neb, compact=False)
        assert full["reused"] and full["receipt"] == whole["receipt"] and "path" not in whole
        compact_bytes, full_bytes = (len(json.dumps(row)) for row in (whole, full))
        assert compact_bytes < full_bytes
        print(f"{family}: CPU NVT cold/warm {cold:.3f}/{warm:.3f}s; "
              f"NEB {whole['calculator_evaluations']} evaluations, {compact_bytes}/{full_bytes} reply bytes")

        if family not in {"mace", "sevennet"}:
            weight = Path(recipe["weights_path"])
            original = weight.read_bytes()
            try:
                weight.write_bytes(original[:-16])
                damaged, _ = await run(neb)
                assert damaged["code"] == "registered_mlp_recipe_unavailable"
                assert "local_weights_sha256_mismatch" in damaged["detail"]
            finally:
                weight.write_bytes(original)
            restored, _ = await run(neb)
            assert restored["receipt"] == whole["receipt"] and restored["reused"]
            return
        mixed = {**request, "model": {**model, "device": "mps", "mps_fallback": True}}
        on_mps, elapsed = await run({**mixed, "steps": 4})
        if on_mps["status"] != "ok" and "local_mlip_mps_device_unavailable" in str(on_mps):
            return
        assert on_mps["status"] == "ok" and on_mps["device"] == "mps", on_mps
        assert on_mps["model_identity"]["requested_device"] == "mps"
        accelerated = (await detail(on_mps["receipt"], "frames"))["items"]
        for cpu, gpu in zip(samples, accelerated, strict=True):
            assert gpu["potential_energy_ev"] == pytest.approx(cpu["potential_energy_ev"], abs=1e-4)
            np.testing.assert_allclose(
                gpu["geometry"]["positions_angstrom"], cpu["geometry"]["positions_angstrom"], atol=1e-6,
            )
            np.testing.assert_allclose(
                gpu["stress_tensile_ev_per_angstrom3"], cpu["stress_tensile_ev_per_angstrom3"],
                atol=2e-6,
            )
        crossed, _ = await run({**mixed, "previous": md_first["receipt"]})
        assert crossed["code"] == "checkpoint_run_mismatch", crossed
        mixed_neb = {**neb, "model": mixed["model"]}
        gpu_band, gpu_time = await run(mixed_neb)
        assert gpu_band["status"] == "ok" and gpu_band["device"] == "mps", gpu_band
        gpu_path = (await detail(gpu_band["receipt"], "neb_path"))["items"]
        for cpu, gpu in zip(whole_path, gpu_path, strict=True):
            assert gpu["energy_ev"] == pytest.approx(cpu["energy_ev"], abs=1e-4)
            np.testing.assert_allclose(
                gpu["raw_forces_ev_per_angstrom"], cpu["raw_forces_ev_per_angstrom"],
                rtol=0, atol=1e-4,
            )
        if family == "mace":
            strict, _ = await run({**mixed, "model": {**mixed["model"], "mps_fallback": False}})
            if strict["status"] != "ok":
                assert "linalg_det" in str(strict), strict
        print(f"{family}: MPS NVT {elapsed:.3f}s, "
              f"{on_mps['cpu_fallback_operators']}, CPU {cold:.3f}s; "
              f"NEB model evaluation {whole['inference_seconds']:.3f}/"
              f"{gpu_band['inference_seconds']:.3f}s CPU/MPS, MPS call {gpu_time:.3f}s")
