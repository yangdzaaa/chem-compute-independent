"""Exercise the local ML workflow via the actual source router and model environments."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixScaled
from ase.io import read, write
from chem_compute_ml.local_catalog import file_digest, read_catalog
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

from mcp import ClientSession

SKILL = "chem-ml-real-compute-runbook"
SCORE = "mlip_score_structure"
RELAX = "mlip_relax_short"
PROJECT = "chem_compute_project_submit"


def _registered(ref):
    try:
        recipe = read_catalog()["models"].get(ref)
    except FileNotFoundError:
        pytest.skip("No local model catalog")
    if not recipe or not Path(recipe["weights_path"]).exists() or not Path(recipe["python"]).is_file():
        pytest.skip(f"Registered runtime unavailable: {ref}")
    return recipe


def _silicon():
    return Atoms(
        "Si2", positions=[[0, 0, 0], [1.46, 1.36, 1.36]],
        cell=[[0, 2.715, 2.715], [2.715, 0, 2.715], [2.715, 2.715, 0]], pbc=True,
    )


@asynccontextmanager
async def _client(root, **env):
    # Keep the project's SQLite task authority outside the input directory.
    server = router_stdio_parameters(
        root, CHEM_COMPUTE_EVIDENCE_ROOT=str(root.parent), HF_HUB_OFFLINE="1", **env,
    )
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "mlip" in inventory.structuredContent["servers"]
        discovery = await client.call_tool("chem_compute_list_tools", {
            "server": "mlip", "tools": [RELAX, SCORE, "mlip_compare_model_agreement"], "detail": "input",
        })
        fields = {x["name"]: x["inputSchema"]["properties"] for x in discovery.structuredContent["tools"]}
        assert ".traj" in fields[RELAX]["output"]["description"]
        assert "record_stress" in fields[SCORE] and "expected_input_sha256" in fields[SCORE]
        assert "result_rows" in fields["mlip_compare_model_agreement"]
        yield client


async def _call(client, tool, **args):
    response = await client.call_tool("chem_compute_call_tool", {
        "server": "mlip", "tool": tool, "arguments": args,
    })
    assert not response.isError, response
    receipt = response.structuredContent
    assert not receipt["stage_response"]["scientific_qualification_passed"]
    assert receipt.get("result"), receipt
    return receipt["result"]


@pytest.mark.parametrize("ref", ["m3gnet-mp-2021.2.8-pes", "mattersim-v1.0.0-1M"])
def test_native_local_energy_response(tmp_path, ref):
    recipe = _registered(ref)
    project = tmp_path / "silicon"
    project.mkdir()
    request = skill_example(SKILL, SCORE, case="local_response")
    atoms = _silicon()
    atoms.set_cell(1.02 * atoms.cell.array, scale_atoms=True)
    frames = [atoms]
    h = 0.002
    for sign in (-1, 1):
        moved = atoms.copy()
        moved.positions[1, 0] += sign * h
        frames.append(moved)
    for sign in (-1, 1):
        strained = atoms.copy()
        strained.set_cell(atoms.cell.array @ np.diag([1 + sign * h, 1, 1]), scale_atoms=True)
        frames.append(strained)
    write(project / request["structure"], frames)
    request.update(weight_ref=ref, expected_weight_sha256=recipe["weights_sha256"], project_root=str(project))

    async def run():
        async with _client(project) as client:
            return await _call(client, SCORE, **request)

    result = asyncio.run(run())
    assert result["status"] == "ok" and result["new_frames"] == 5, result
    rows = result["records"]
    energies = [row["energy_ev"] for row in rows]
    force_x = -(energies[2] - energies[1]) / (2 * h)
    stress_xx = (energies[4] - energies[3]) / (2 * h * atoms.get_volume())
    # Absolute tolerances are for this float32 central difference only.
    assert abs(stress_xx) > 0.005
    assert rows[0]["forces_ev_per_angstrom"][1][0] == pytest.approx(force_x, abs=0.003)
    assert rows[0]["stress_tensile_ev_per_angstrom3"][0] == pytest.approx(stress_xx, abs=1e-4)


def test_project_preview_preserves_registered_weight_namespace(tmp_path):
    ref = "mace/mh-1"
    _registered(ref)
    project = tmp_path / "preview"
    project.mkdir()
    write(project / "POSCAR", _silicon(), format="vasp")

    async def run():
        async with _client(project) as client:
            args = skill_example(SKILL, PROJECT, case="local_weight_preview")
            args.update(project_root=str(project), submit_arguments={"weight_ref": ref})
            preview = (await client.call_tool(PROJECT, args)).structuredContent
            assert preview["status"] == "preview", preview.get("blockers")
            assert preview["details"]["submission"]["selection"]["weight_ref"] == ref
            args["submit_arguments"]["weight_ref"] = "../weights/mace.pt"
            blocked = (await client.call_tool(PROJECT, args)).structuredContent
            assert blocked["status"] == "blocked" and not blocked["execution_performed"]

    asyncio.run(run())


def test_scaled_handoff_and_local_submit(tmp_path):
    request = skill_example(SKILL, RELAX, case="scaled_constraints")
    recipe = _registered(request["weight_ref"])
    project = tmp_path / "project"
    project.mkdir()
    atoms = _silicon()
    atoms.positions[1, 1] += 0.13
    atoms.set_constraint([FixAtoms(indices=[0]), FixScaled(1, mask=[False, True, True])])
    source = project / request["structure"]
    write(source, atoms, format="vasp", direct=False)
    request.update(project_root=str(project), output="relaxed-POSCAR.traj", expected_input_sha256=file_digest(source),
                   expected_weight_sha256=recipe["weights_sha256"])
    asyncio.run(_handoff(project, request, atoms))


async def _handoff(project, request, atoms):
    async with _client(project) as client:
        project_request = skill_example(SKILL, PROJECT, case="local_weight_preview")
        project_request["project_root"] = str(project)
        assert PROJECT in {t.name for t in (await client.list_tools()).tools}
        response = (await client.call_tool(PROJECT, project_request)).structuredContent
        assert response["status"] == "preview" and not response["execution_performed"], response
        assert response["details"]["submission"]["selection"]["weight_ref"] == request["weight_ref"]
        for key in ("model_id", "weight_reff"):
            typo = (await client.call_tool(PROJECT, dict(
                project_request, task_id=f"wrong-{key}", submit_arguments={key: "sevennet"},
            ))).structuredContent
            assert f"local_mlip_unsupported_parameter:{key}" in typo["blockers"]
            assert not typo["execution_performed"]
        panel = dict(project_request["parameters"], weight_refs=[request["weight_ref"], "chgnet-0.3.0"])
        invalid = (await client.call_tool(PROJECT, dict(
            project_request, task_id="invalid-panel", parameters=panel,
        ))).structuredContent
        assert "local_mlip_unsupported_parameter:weight_refs" in invalid["blockers"]
        project_request["parameters"]["weight_ref"] = "chgnet-0.3.0"
        conflict = (await client.call_tool(PROJECT, dict(project_request, task_id="conflict"))).structuredContent
        assert "local_mlip_argument_conflict:weight_ref" in conflict["blockers"]
        assert not conflict["execution_performed"]
        invalid = await _call(client, RELAX, **dict(request, output="lost.extxyz"))
        assert invalid["blockers"] == ["local_constraints_require_ase_traj_output"]
        assert not (project / "lost.extxyz").exists()
        score = {k: v for k, v in request.items() if k not in {"output", "steps", "fmax"}}
        bad = await _call(client, SCORE, **dict(score, expected_weight_sha256="0"*64))
        assert bad["blockers"] == ["selected_weight_fingerprint_mismatch"]
        initial = await _call(client, SCORE, **score)
        relaxed = await _call(client, RELAX, **request)
        assert relaxed["status"] == "ok" and relaxed["initial_scores_reused"] == 1, relaxed
        output = project / request["output"]
        endpoint = read(output, format="traj")
        assert endpoint.calc is None and endpoint.info["label_status"] == "unlabeled"
        assert relaxed["output_sha256"] == file_digest(output)
        assert np.allclose(atoms.positions[0], endpoint.positions[0])
        # Cartesian POSCAR coordinates still use Direct selective dynamics.
        # The free lattice vector points along y + z, perpendicular to x.
        assert endpoint.get_scaled_positions()[1, 1:] == pytest.approx(atoms.get_scaled_positions()[1, 1:])
        displacement = endpoint.positions[1] - atoms.positions[1]
        assert displacement[0] == pytest.approx(0.0)
        assert displacement[1] == pytest.approx(displacement[2])
        assert abs(displacement[1]) > 1e-5
        score.update(structure=relaxed["output"], expected_input_sha256=relaxed["output_sha256"])
        final = await _call(client, SCORE, **score)
        for receipt in (initial, relaxed, final):
            row = receipt["records"][0]
            assert row["mask_basis"] == "direct"
            assert row["active_mask"] == [[False]*3, [True, False, False]]
            assert row["active_forces_ev_per_angstrom"][1][0] == pytest.approx(0.0)
        assert final["records"][0]["energy_ev"] == pytest.approx(relaxed["records"][0]["energy_ev"])
        np.testing.assert_allclose(
            final["records"][0]["forces_ev_per_angstrom"],
            relaxed["records"][0]["forces_ev_per_angstrom"], atol=2e-5,
        )
        warm = await _call(client, SCORE, **dict(
            score, max_new_frames=0, result_view="summary", atomic_archive=True,
        ))
        assert not warm["model_loaded"] and warm["reused_frames"] == 1
        archive = warm["atomic_archive"]
        lookup = skill_example(SKILL, "mlip_compare_model_agreement", case="atomic_page")["arguments"]
        lookup["atomic_detail_page"].update(
            sha256=archive["sha256"], index_sha256=archive["index_sha256"], candidate_id="frame-0",
        )
        page = await _call(client, "mlip_compare_model_agreement", **lookup)
        assert page["positions_angstrom"] == endpoint.positions.tolist()
        assert page["forces_ev_per_angstrom"] == final["records"][0]["forces_ev_per_angstrom"]
        assert page["active_forces_ev_per_angstrom"] == final["records"][0]["active_forces_ev_per_angstrom"]
        project_score = dict(project_request, task_id="rescore-endpoint", execute=True, parameters={
            "operation": "score", "structure": output.name, "threads": 1, "checkpoint": True,
            "expected_input_sha256": relaxed["output_sha256"], "max_new_frames": 0,
            "expected_weight_sha256": request["expected_weight_sha256"],
        })
        submitted = (await client.call_tool(PROJECT, project_score)).structuredContent
        assert submitted["execution_performed"] and submitted["source_mode"] == "real.local", submitted
        replay = submitted["details"]["submission"]
        assert replay["input_sha256"] == relaxed["output_sha256"]
        assert replay["reused_frames"] == 1 and not replay["model_loaded"]
        assert replay["records"][0]["energy_ev"] == final["records"][0]["energy_ev"]
        assert (await _call(client, RELAX, **request))["blockers"] == ["local_output_exists"]


def test_missing_local_environment_and_weight_recovery(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    write(project / "probe.extxyz", _silicon())
    request = skill_example(SKILL, SCORE, case="local_response")
    weight = tmp_path / "weight"
    weight.write_bytes(b"unloaded")
    handoff = tmp_path / "handoff.json"
    config = tmp_path / "catalog.json"
    config.write_text(json.dumps({"handoff_path": str(handoff)}))
    entry = dict(
        id=request["weight_ref"], family="matgl", environment="missing", weight_path=str(weight),
        weight_sha256=file_digest(weight), installation_receipt="fixture",
    )
    handoff.write_text(json.dumps({
        "models": [entry], "native_tools": [],
        "environments": [{"id": "missing", "python": str(tmp_path / "unavailable")}],
    }))

    async def run():
        async with _client(project, CHEM_LOCAL_MODELS_CONFIG=str(config)) as client:
            failed = await _call(client, SCORE, **request)
            assert failed["blockers"] == ["local_mlip_runtime_unavailable"]
            assert not failed["process_started"] and not failed["execution_completed"]
            query = skill_example(SKILL, "mlip_runtime_profile", case="local_family_availability")
            check = await _call(client, "mlip_runtime_profile", **dict(query, verify_weights=True))
            assert check["families"]["matgl"]["package"]["missing"]["status"] == "runtime_missing"
            assert check["families"]["matgl"]["weight_and_package_count"] == 0
            facts = json.loads(handoff.read_text())
            facts["models"].append(dict(entry, id="orphan", environment="no-interpreter"))
            facts["environments"].append(dict(id="current", python=sys.executable))
            facts["models"].append(dict(entry, id="isolated", environment="current"))
            handoff.write_text(json.dumps(facts))
            check = await _call(client, "mlip_runtime_profile", **query)
            family = check["families"]["matgl"]
            assert family["weight_count"] == 3
            assert family["package"]["no-interpreter"]["status"] == "runtime_missing"
            failed = await _call(client, SCORE, **dict(request, weight_ref="orphan"))
            assert failed["blockers"] == ["local_mlip_runtime_unavailable"]
            assert not failed["process_started"]
            if family["package"]["current"]["status"] == "package_missing":
                # With checkpoints the worker resolves the distribution version
                # before loading model bytes, even for a zero-frame retry.
                unavailable = await _call(client, SCORE, **dict(
                    request, weight_ref="isolated", checkpoint=True, max_new_frames=0,
                ))
                assert unavailable["blockers"] == ["local_mlip_dependency_unavailable"]
                assert unavailable["worker_error"]["error_type"] == "PackageNotFoundError"
                assert unavailable["process_started"] and not unavailable["execution_completed"]
            weight.write_bytes(b"changed")
            changed = await _call(client, SCORE, **request)
            assert changed["blockers"] == ["local_weights_sha256_mismatch"]
            weight.write_bytes(b"unloaded")
            assert (await _call(client, SCORE, **dict(request, dry_run=True)))["status"] == "preview"

    asyncio.run(run())
