"""Exercise source stdio MLP workflows with isolated synthetic labels."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import pytest
from ase.io import read
from chem_compute_ml.aligned_validation import digest as comparison_digest
from chem_compute_ml.mlp_aimd import AIMD_SCHEMA, _aimd_digest
from chem_compute_ml.mlp_fitting import GenerationTolerance, _compare_generations
from chem_compute_ml.mlp_fitting_data import (
    MlpGeometry,
    MlpLabeledFrame,
    canonical_labels,
    geometry_key,
)

from chem_compute_ml import mlp_workflow

ROOT = Path(__file__).resolve().parents[3]
STATE = {"charge": 0, "multiplicity": 1}
SETTINGS = {
    "seed": 11,
    "epochs": 4,
    "learning_rate": 0.004,
    "force_weight": 1,
    "min_distance_angstrom": 1.4,
}


def _geom(distance):
    return {
        "symbols": ["Na", "Cl"],
        "pbc": [True, True, True],
        "cell_angstrom": [[9, 0, 0], [0, 9, 0], [0, 0, 9]],
        "positions_angstrom": [[0, 0, 0], [distance, 0, 0]],
    }


def _manifest(distances, origin="fixture"):
    rows = []
    for index, distance in enumerate(distances):
        geometry = _geom(distance)
        source = {"task_ref": f"独立轨迹-{origin}-{index}", "source_kind": "synthetic"}
        frame_id = _aimd_digest({"geometry": geometry, "source": source})
        rows.append(
            {
                "frame_id": frame_id,
                "filename": f"{frame_id}.extxyz",
                "geometry_sha256": _aimd_digest(geometry),
                "geometry": geometry,
                "source": source,
                "atom_index_base": 0,
            }
        )
    return {"schema_version": AIMD_SCHEMA, "frames": rows}


def _label(frame, index):
    geometry = deepcopy(frame["geometry"])
    distance = geometry["positions_angstrom"][1][0] - geometry["positions_angstrom"][0][0]
    force = 0.5 * (distance - 2.56)
    geometry["symbols"].reverse()
    geometry["positions_angstrom"].reverse()
    geometry["positions_angstrom"][0][0] += 9
    return {
        "frame_id": frame["frame_id"],
        "method_ref": "synthetic-harmonic",
        "task_ref": f"DFT-fixture-{index}",
        "artifact_sha256": hashlib.sha256(str(index).encode()).hexdigest(),
        "scf_status": "converged",
        "source_kind": "synthetic",
        **geometry,
        "forces_ev_per_angstrom": [[-force, 0, 0], [force, 0, 0]],
        "energy_ev": 0.25 * (distance - 2.56) ** 2,
        "energy_kind": "electronic_free_energy_ev",
        "source_to_label_atom_index": [1, 0],
    }


def _environment():
    return {
        "PYTHONPATH": os.pathsep.join(map(str, sorted((ROOT / "packages").glob("*/src")))),
        "CHEM_COMPUTE_REPO_ROOT": str(ROOT),
        "CHEM_COMPUTE_AUTHORITY_DB": "",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _md_bind(manifest, labels):
    # Use the existing MD domain binder across its serialized handoff.
    command = (
        "import json, sys; from chem_compute_md.aimd_sampling_export import bind_aimd_dft_labels; "
        "manifest, labels = json.load(sys.stdin); "
        "print(json.dumps(bind_aimd_dft_labels(manifest, labels, method_ref='synthetic-harmonic', "
        "energy_kind='electronic_free_energy_ev')))"
    )
    process = subprocess.run(
        [sys.executable, "-c", command],
        input=json.dumps([manifest, labels]),
        capture_output=True,
        text=True,
        env={**os.environ, **_environment()},
        cwd=ROOT,
        timeout=20,
    )
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


def _md_export(project):
    command = r"""
import json, sys
from pathlib import Path
from chem_compute_md.aimd_trajectory import ingest_aimd_trajectory
from chem_compute_md.aimd_sampling_export import export_aimd_frames
root = Path(sys.argv[1])
frames = []
for index, distance in enumerate((2.42, 2.78, 2.53)):
    source = root / f'synthetic-{index}.xyz'
    source.write_text(f'2\n i = 1, time = 1, E = -2\nNa 0 0 0\nCl {distance} 0 0\n')
    store = root / f'trajectory-{index}.sqlite'
    ingest_aimd_trajectory(store, [dict(
        format='cp2k_xyz', path=str(source), fixed_cell_angstrom=[[9, 0, 0], [0, 9, 0], [0, 0, 9]],
        source_kind='synthetic', task_ref=f'AIMD源-{index}', method_ref='synthetic-trajectory',
    )])
    exported = export_aimd_frames(store, {'minimum_spacing_fs': 1}, root / f'export-{index}')
    assert exported['status'] == 'ok', exported
    frames.extend(exported['frames'])
print(json.dumps({'schema_version': 'chem.compute.md.aimd-relabel.v1', 'frames': frames}))
"""
    process = subprocess.run(
        [sys.executable, "-c", command, str(project)],
        capture_output=True,
        text=True,
        env={**os.environ, **_environment()},
        check=True,
        cwd=ROOT,
        timeout=20,
    )
    return json.loads(process.stdout)


def _source(path, report):
    value = json.dumps(report, ensure_ascii=False).encode()
    path.write_bytes(value)
    return {"path": str(path), "sha256": hashlib.sha256(value).hexdigest()}


def _change_segment_candidate(ref, project, *, reorder=False):
    envelope = json.loads(Path(ref["path"]).read_bytes())
    segment = envelope["result"]
    candidate = segment["relabel_candidates"][0]
    geometry = candidate["geometry"]
    if reorder:
        geometry["species"].reverse()
        geometry["positions_angstrom"].reverse()
    else:
        geometry["positions_angstrom"][1][0] += 0.007
    candidate["geometry_sha256"] = geometry_key(MlpGeometry.model_validate(geometry).to_ase())
    segment["relabel_candidates_sha256"] = mlp_workflow.digest(segment["relabel_candidates"])
    envelope["result_sha256"] = mlp_workflow.digest(segment)
    return _source(project / f"test-segment-reordered-{reorder}.json", envelope)


def _import(project, manifest, splits, *, filename, feedback=None, base_index=0, stress=False):
    labels = [_label(frame, base_index + index) for index, frame in enumerate(manifest["frames"])]
    report = _md_bind(manifest, labels)
    report_ref = _source(project / filename, report)
    bindings = []
    for i, (frame, label, split) in enumerate(zip(manifest["frames"], labels, splits, strict=True)):
        row = {
            "frame_id": frame["frame_id"],
            "parent_id": frame.get("parent_id", f"parent-{base_index + i}"),
            "trajectory_id": frame.get("trajectory_id", f"trajectory-{base_index + i}"),
            "split": split,
            "electronic_state": STATE,
        }
        if stress:
            row["stress"] = {
                "artifact_sha256": label["artifact_sha256"],
                "stress": [2, 0, 0, 0, 0, 0],
                "stress_unit": "kbar",
                "stress_sign": "pressure_positive",
            }
            if i % 2:
                row["stress"].update(
                    stress=[-0.2, 0, 0, 0, 0, 0], stress_unit="GPa", stress_sign="tensile_positive"
                )
        bindings.append(row)
    return {
        "operation": "import_aimd",
        "report": report_ref,
        "bindings": bindings,
        "energy_reference": "fixture-zero",
        "feedback_plan": feedback,
    }


def _dynamics(model, ensemble="nve"):
    geometry = _geom(2.52)
    geometry["species"] = geometry.pop("symbols")
    options = {"max_nve_drift_ev_per_mobile_atom": 0.001}
    if ensemble == "nvt":
        options = {"temperature_k": 120, "friction_per_fs": 0.025}
    return {
        "operation": "dynamics",
        "model": model,
        "steps": 5,
        "settings": {
            "trajectory_id": "md-synth-1",
            "parent_id": "training-parent",
            "geometry": geometry,
            "ensemble": ensemble,
            "seed": 42,
            "timestep_fs": 0.4,
            "fixed_indices": [0],
            "initial_momenta_ase": [[0, 0, 0], [0.8, 0, 0]],
            "electronic_state": STATE,
            "max_active_force_ev_per_angstrom": 10,
            "max_step_displacement_angstrom": 0.1,
            "max_temperature_k": 1200,
            "candidate_stride": 1,
            **options,
        },
    }


async def _md_event_selections(client, project):
    discovered = await client.call_tool(
        "chem_compute_list_tools",
        {"server": "md-analysis", "tool": "md_analysis_aimd", "detail": "full"},
    )
    assert "PairEvent" in discovered.structuredContent["tools"][0]["inputSchema"]["$defs"]

    async def call(request, *, execute=False):
        routed = await client.call_tool(
            "chem_compute_call_tool",
            {
                "server": "md-analysis",
                "tool": "md_analysis_aimd",
                "arguments": {
                    "project_root": str(project),
                    "execute": execute,
                    "request": {"store_path": "event.sqlite", **request},
                },
            },
        )
        result = routed.structuredContent["result"]
        assert result is not None and result["status"] == "ok", routed.structuredContent
        return result

    segments = []
    for index, distances in enumerate(((2.91, 2.86, 2.79), (2.66, 2.63, 2.65))):
        path = project / f"event-{index}.xyz"
        path.write_text(
            "".join(
                f"2\n i = {step}, time = {step}, E = -2\nNa 0 0 0\nCl {distance} 0 0\n"
                for step, distance in enumerate(distances, 1)
            )
        )
        segments.append(
            {
                "path": str(path),
                "format": "cp2k_xyz",
                "step_offset": 3 * index,
                "time_offset_fs": 3 * index,
                "source_kind": "synthetic",
                "method_ref": "synthetic-event",
                "task_ref": f"event-segment-{index}",
                "trajectory_id": "aimd-event-chain",
                "fixed_cell_angstrom": _geom(2)["cell_angstrom"],
            }
        )
    await call({"operation": "ingest", "segments": segments}, execute=True)
    selections = []
    for index, windows in enumerate(((2, 0), (0, 2))):
        selection = await call(
            {
                "operation": "select",
                "detail": "full",
                "options": {
                    "per_stratum": 6,
                    "max_frames": 6,
                    "minimum_spacing_fs": 0.5,
                    "pair_event": {
                        "atoms": [0, 1],
                        "enter_angstrom": 2.7,
                        "leave_angstrom": 2.82,
                        "before_fs": windows[0],
                        "after_fs": windows[1],
                    },
                },
            }
        )
        assert {row["pair_event"]["step"] for row in selection["frames"]} == {4}
        selections.append(_source(project / f"event-selection-{index}.json", selection))
    return selections


async def _wire_flow(project, evidence, import_req):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    server = StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / "tools/mcp/chem_mcp_server.py")],
        cwd=ROOT,
        env={
            **_environment(),
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        },
    )
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        available = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "ml-train" in available.structuredContent["servers"]
        tools = await client.call_tool(
            "chem_compute_list_tools",
            {
                "server": "ml-train",
                "tools": ["ml_train_mlp", "mlp_read_receipt"],
                "detail": "full",
            },
        )
        assert [
            tool["annotations"]["readOnlyHint"] for tool in tools.structuredContent["tools"]
        ] == [False, True]
        assert all("$defs" in tool["inputSchema"] for tool in tools.structuredContent["tools"])

        async def call(request, *, inspect=False, connection=client):
            name = "mlp_read_receipt" if inspect else "ml_train_mlp"
            arguments = {
                "project_root": str(project),
                "artifact_read_root": str(evidence),
                "request": request,
            }
            if not inspect:
                arguments["output_dir"] = str(evidence)
            routed = await connection.call_tool(
                "chem_compute_call_tool",
                {"server": "ml-train", "tool": name, "arguments": arguments},
            )
            assert not routed.isError, routed
            reply = routed.structuredContent
            assert reply["handler_executed"] is True, reply
            return reply["result"]

        imported = await call(import_req)
        helper = runpy.run_path(str(ROOT / "packages/chem_compute_core/tests/_mcp_test_helpers.py"))
        revision = helper["skill_example"](
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="revise_dataset"
        )["request"]
        revision["frames"]["imports"] = [imported["receipt"]]
        dataset = await call(revision)
        assert dataset["checked_labels"] == dataset["frame_count"] == 3
        assert "entries" not in dataset
        stored = mlp_workflow._decode(Path(dataset["receipt"]["path"]).read_bytes())["result"]
        shard_sha = next(iter(stored["shards"].values()))["sha256"]
        shard_path = evidence / f"mlp-dataset-shard-{shard_sha}.json"
        shard = shard_path.read_bytes()
        shard_path.unlink()
        restored = await call(revision)
        assert restored["receipt"] == dataset["receipt"] and restored["reused"]
        assert restored["files_written"] and restored["dataset_shard_bytes_restored"] == len(shard)
        assert shard_path.read_bytes() == shard
        shard_path.write_bytes(shard[:-1])
        assert (await call(revision))["code"] == "mlp_dataset_shard_digest_mismatch"
        assert shard_path.read_bytes() == shard[:-1]
        shard_path.write_bytes(shard)
        assert not (await call(revision))["files_written"]
        old_identity = next(iter(stored["identities"].values()))
        old_index_file = evidence / f"mlp-dataset-shard-{old_identity['sha256']}.json"
        old_index = old_index_file.read_bytes()
        old_index_file.unlink()
        recovered_index = await call(revision)
        assert recovered_index["receipt"] == dataset["receipt"]
        assert recovered_index["dataset_shard_bytes_restored"] == len(old_index)
        assert old_index_file.read_bytes() == old_index
        duplicate = await call({**revision, "previous": dataset["receipt"]})
        assert duplicate["checked_labels"] == 0 and duplicate["duplicate_labels"] == 3
        assert duplicate["shard_bytes_written"] == 0
        assert duplicate["dataset_sha256"] == dataset["dataset_sha256"]
        index = await call(
            {
                "operation": "inspect",
                "receipt": dataset["receipt"],
                "section": "dataset_labels",
            },
            inspect=True,
        )
        edit = index["value"]["items"][0]
        bad_removal = {
            "operation": "revise_dataset",
            "previous": dataset["receipt"],
            "expected_labels": {edit["frame_id"]: "0" * 64},
            "remove": [edit["frame_id"]],
        }
        assert (await call(bad_removal))["code"] == "mlp_dataset_label_pin_mismatch"
        bad_removal["expected_labels"][edit["frame_id"]] = edit["label_sha256"]
        async with (
            stdio_client(server) as (peer_read, peer_write),
            ClientSession(peer_read, peer_write) as peer,
        ):
            await peer.initialize()
            inventory = await peer.call_tool("chem_compute_list_servers", {"compact": True})
            assert "ml-train" in inventory.structuredContent["servers"]
            discovered = await peer.call_tool(
                "chem_compute_list_tools",
                {"server": "ml-train", "tool": "ml_train_mlp", "detail": "full"},
            )
            assert discovered.structuredContent["tools"][0]["inputSchema"]["required"]
            relax_settings = discovered.structuredContent["tools"][0]["inputSchema"]["$defs"][
                "RelaxationSettings"
            ]["properties"]
            assert relax_settings["cell_mode"]["enum"] == ["fixed", "variable"]
            assert relax_settings["stress_fmax_ev_per_angstrom3"]["anyOf"][0]["exclusiveMinimum"] == 0
            removed, repeated_removal = await asyncio.gather(
                call(bad_removal), call(bad_removal, connection=peer)
            )
        assert removed["receipt"] == repeated_removal["receipt"]
        assert sorted((removed["reused"], repeated_removal["reused"])) == [False, True]
        assert removed["frame_count"] == 2 and removed["removed_labels"] == 1
        assert not (await call(revision))["files_written"]
        diff = helper["skill_example"](
            "chem-ml-real-compute-runbook", "mlp_read_receipt", case="dataset_diff"
        )["request"]
        diff.update(
            receipt=removed["receipt"],
            compare_dataset=dataset["receipt"],
            dataset_split=edit["split"],
        )
        changes = (await call(diff, inspect=True))["value"]
        assert changes["total"] == 1 and changes["items"] == [{
            "frame_id": edit["frame_id"],
            "split": edit["split"],
            "before_label_sha256": edit["label_sha256"],
            "after_label_sha256": None,
            "change": "removed",
        }]
        diff["compare_dataset"] = {**dataset["receipt"], "sha256": "0" * 64}
        assert (await call(diff, inspect=True))["code"] == "mlp_source_digest_mismatch"
        diff["compare_dataset"] = dataset["receipt"]
        assert (await call(diff, inspect=True))["value"] == changes
        unchanged = (await call({**diff, "receipt": dataset["receipt"]}, inspect=True))["value"]
        assert unchanged["total"] == unchanged["shard_bytes_read"] == 0
        imported_page = await call(
            {"operation": "inspect", "receipt": imported["receipt"], "section": "frames"},
            inspect=True,
        )
        earlier_label = next(
            row for row in imported_page["value"]["items"] if row["frame_id"] == edit["frame_id"]
        )
        different_split = "test" if edit["split"] == "train" else "train"
        branch_revision = await call({
            "operation": "revise_dataset",
            "frames": {"inline": [{**earlier_label, "split": different_split}]},
        })
        cross_branch = await call({**diff, "receipt": branch_revision["receipt"]}, inspect=True)
        assert any(
            row["frame_id"] == edit["frame_id"] and row["change"] == "removed"
            for row in cross_branch["value"]["items"]
        )
        current = (await call({
            "operation": "inspect", "receipt": dataset["receipt"],
            "section": "dataset_export", "dataset_split": "test",
        }, inspect=True))["value"]
        assert current["total"] == 1
        label = current["items"][0]
        assert label["frame"]["force_unit"] == "eV/angstrom"
        assert mlp_workflow.digest(label["frame"]) == label["label_sha256"]
        assert imported["status"] == "ok", imported
        assert imported["frames_count"] == 3 and "frames" not in imported
        fit_request = {
            "operation": "fit",
            "frames": {"imports": [imported["receipt"]]},
            "settings": {**SETTINGS, "stress_weight": 5},
        }
        started = perf_counter()
        fit = await call(fit_request)
        cold = perf_counter() - started
        assert fit["status"] == "ok", fit
        assert fit["optimizer_steps"] == 2 * SETTINGS["epochs"]
        read_labels = await call(
            {"operation": "inspect", "receipt": imported["receipt"], "section": "frames"},
            inspect=True,
        )
        selected = {
            "dataset": dataset["receipt"],
            "frame_ids": [row["frame_id"] for row in read_labels["value"]["items"]],
        }
        from_revision = await call({**fit_request, "frames": selected})
        assert from_revision["model_sha256"] == fit["model_sha256"]
        assert from_revision["validation"]["metrics"] == fit["validation"]["metrics"]
        from_duplicate = await call(
            {**fit_request, "frames": {**selected, "dataset": duplicate["receipt"]}}
        )
        assert from_duplicate["reused"] and from_duplicate["receipt"] == from_revision["receipt"]
        assert from_duplicate["dataset_shard_bytes_read"] > 0
        selected["dataset"] = removed["receipt"]
        assert (await call({**fit_request, "frames": selected}))[
            "code"
        ] == "mlp_dataset_frame_missing"
        audit = await call(
            {
                "operation": "inspect",
                "receipt": fit["receipt"],
                "section": "label_audit",
            },
            inspect=True,
        )
        items = audit["value"]["items"]
        assert {item["input_stress_sign"] for item in items} == {
            "pressure_positive",
            "tensile_positive",
        }
        assert {item["source"]["upstream_energy_kind"] for item in items} == {
            "electronic_free_energy_ev"
        }
        for item in items:
            assert item["source"]["upstream_source_to_label_atom_index"] == [1, 0]
            assert item["residual_energy_ev_per_atom"] == pytest.approx(item["total_energy_ev"] / 2)
            assert item["stress_tensile_ev_per_angstrom3"][0] == pytest.approx(-0.2 / 160.21766208)
        assert fit["files_written"] is True and "artifact" not in fit
        started = perf_counter()
        reused = await call(fit_request)
        warm = perf_counter() - started
        assert (
            reused["receipt"] == fit["receipt"] and reused["reused"] and not reused["files_written"]
        )
        assert len(json.dumps(reused)) < 5000
        assert fit["execution_performed"] and not reused["execution_performed"]
        duplicated_ref = {**fit_request, "frames": {"imports": [imported["receipt"]] * 2}}
        assert (await call(duplicated_ref))["receipt"] == fit["receipt"]
        print(
            f"CHGNet stdio fit {cold:.3f}s, receipt reuse {warm:.3f}s, compact {len(json.dumps(reused))} bytes"
        )
        model = {"receipt": fit["receipt"], "model_sha256": fit["model_sha256"]}
        killed_fit_request = {
            **fit_request, "settings": {**fit_request["settings"], "seed": 404},
        }
        await _kill_after_weight_publication(server, project, evidence, killed_fit_request)
        recovered_fit = await call(killed_fit_request)
        assert recovered_fit["status"] == "ok" and recovered_fit["training_reused"]
        assert recovered_fit["training_checkpoint_io"]["write_seconds"] is None
        assert recovered_fit["training_checkpoint_io"]["bytes"] > 0
        assert recovered_fit["phase_seconds"]["reload"] >= 0
        assert recovered_fit["training_recovery"] == {
            "optimizer_state_persisted": False,
            "model_weights_persisted": True,
            "numpy_rng_state_persisted": False,
            "torch_rng_state_persisted": False,
            "data_permutation_replayable": True,
            "recovery_boundary": "completed_training_stage",
            "interruption_before_boundary": "restart_full_optimization",
        }
        epoch_example = helper["skill_example"](
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="epoch_checkpoint"
        )["request"]
        epoch_request = {**epoch_example, **fit_request, "checkpoint_every_epochs": 2}
        checkpoint = await _kill_after_weight_publication(
            server, project, evidence, epoch_request, prefix="mlp-fit-epoch-"
        )
        original = checkpoint.read_bytes()
        try:
            checkpoint.write_bytes(original[:-10])
            assert (await call(epoch_request))["code"] == "invalid_mlp_json"
        finally:
            checkpoint.write_bytes(original)
        resumed_fit = await call(epoch_request)
        assert resumed_fit["status"] == "ok", resumed_fit
        assert resumed_fit["training_recovery"]["resumed_epochs"] == 2
        assert resumed_fit["model_sha256"] == fit["model_sha256"]
        assert resumed_fit["epoch_weighted_mse"] == fit["epoch_weighted_mse"]
        assert resumed_fit["validation"]["metrics"] == fit["validation"]["metrics"]
        assert resumed_fit["optimizer_checkpoint"]["path"].endswith("-004.json")
        scheduled_request = {
            **epoch_request,
            "settings": {
                **epoch_request["settings"],
                "learning_rate_decay": {"step_size_epochs": 2, "gamma": 0.5},
            },
        }
        await _kill_after_weight_publication(
            server, project, evidence, scheduled_request, prefix="mlp-fit-epoch-"
        )
        scheduled_fit = await call(scheduled_request)
        assert scheduled_fit["status"] == "ok", scheduled_fit
        assert scheduled_fit["training_recovery"]["resumed_epochs"] == 2
        assert scheduled_fit["training_recovery"]["learning_rate_schedule"] == "step_lr"
        scheduled_final = json.loads(Path(scheduled_fit["optimizer_checkpoint"]["path"]).read_bytes())
        assert scheduled_final["result"]["scheduler"]["last_epoch"] == 4
        assert scheduled_final["result"]["scheduler"]["_last_lr"] == [SETTINGS["learning_rate"] * 0.25]
        relaxation_request = helper["skill_example"](
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="relax_fitted"
        )["request"]
        relaxation_request["model"] = model
        relaxation = await call(relaxation_request)
        assert relaxation["status"] in {"ok", "partial"}, relaxation
        variable_cell_request = helper["skill_example"](
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="relax_variable_cell"
        )["request"]
        variable_cell_request["model"] = model
        variable_cell = await call(variable_cell_request)
        assert variable_cell["status"] in {"ok", "partial"}, variable_cell
        variable_cell_page = await call(
            {"operation": "inspect", "receipt": variable_cell["receipt"], "section": "frames"},
            inspect=True,
        )
        variable_row = variable_cell_page["value"]["items"][0]
        assert variable_row["cell_mode"] == "variable"
        assert len(variable_row["stress_tensile_ev_per_angstrom3"]) == 6
        assert variable_row["stress_max_abs_ev_per_angstrom3"] >= 0
        final_page = await call(
            {"operation": "inspect", "receipt": relaxation["receipt"], "section": "frames"},
            inspect=True,
        )
        final_geometry = final_page["value"]["items"][0]["geometry"]
        assert final_geometry["cell_angstrom"] == relaxation_request["settings"]["geometry"]["cell_angstrom"]
        assert final_geometry["positions_angstrom"][0] == [0, 0, 0]
        assert len(final_page["value"]["items"][0]["raw_forces_ev_per_angstrom"]) == 2
        handoff = _dynamics(model, "nvt")
        handoff["settings"].update(geometry=final_geometry, fixed_indices=[0], trajectory_id="relaxed-seed")
        assert (await call(handoff))["status"] == "ok"
        denied_relax = {
            **relaxation_request,
            "settings": {**relaxation_request["settings"], "fixed_indices": [0, 1]},
        }
        assert (await call(denied_relax))["code"] == "no_mobile_atoms"
        assert (await call(relaxation_request))["reused"]
        scoring = await call({
            "operation": "score",
            "model": model,
            "electronic_state": STATE,
            "geometries": [final_geometry, {**final_geometry, "positions_angstrom": final_geometry["positions_angstrom"][::-1],
                          "species": final_geometry["species"][::-1]}, final_geometry],
        })
        assert (scoring["loads"], scoring["evaluated_frames"], scoring["reused_frames"]) == (1, 2, 1)
        assert scoring["device"] == "cpu"

        validation_input = _import(
            project,
            _manifest([2.60, 3.9], "external"),
            ["test", "test"],
            filename="external.json",
            base_index=30,
            stress=True,
        )
        validation_input["bindings"][0]["metal_group"] = "held-metal"
        validation_input["bindings"][0]["rotation_group"] = "held-rotation"
        external = await call(validation_input)
        calibration_input = _import(
            project,
            _manifest([2.57, 2.65, 2.51], "calibration"),
            ["validation", "test", "test"],
            filename="calibration.json",
            base_index=520,
        )
        calibration_input["bindings"][0]["metal_group"] = "dataset-only-metal"
        calibration_labels = await call(calibration_input)
        calibration_call = helper["skill_example"](
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="force_calibration"
        )["request"]
        calibration_call.update(model=model, frames={"imports": [calibration_labels["receipt"]]})
        scarce = await call(calibration_call)
        assert scarce["force_calibration"]["force_error_bound_ev_per_angstrom"] is None
        calibrated = await call(
            {
                **calibration_call,
                "force_calibration": {**calibration_call["force_calibration"], "coverage": 0.5},
            }
        )
        assert calibrated["status"] == "ok", calibrated
        assert calibrated["force_calibration"]["calibration_groups"] == 1
        assert calibrated["force_calibration"]["test_groups"] == 2
        assert calibrated["force_calibration"]["evidence_kinds"] == ["synthetic"]
        assert calibrated["force_calibration"]["test_coverage_95pct_interval"] is not None
        assert "stratum_coverage" not in calibrated["force_calibration"]
        quantity_coverage = calibrated["force_calibration"]["coverage_by_quantity"]
        assert quantity_coverage["energy_ev_per_atom"]["calibration_groups"] == 1
        assert quantity_coverage["energy_ev_per_atom"]["error_bound"] is not None
        assert quantity_coverage["stress_ev_per_angstrom3"]["unsupported_groups"] == {
            "validation": 1,
            "test": 2,
        }
        strata = await call(
            {"operation": "inspect", "receipt": calibrated["receipt"],
             "section": "calibration_stratum_coverage"},
            inspect=True,
        )
        composition_rows = [
            row for row in strata["value"]["items"]
            if row["category"] == "composition" and row["quantity"] == "force_ev_per_angstrom"
        ]
        assert composition_rows and all(
            "out_of_calibration_stratum" in row for row in composition_rows
        )
        independent = await call(
            {"operation": "validate", "frames": {"imports": [external["receipt"]]}, "model": model}
        )
        assert independent["status"] == "partial", independent
        assert independent["records_count"] == 2
        issue = independent["frame_failures"]["neighbor_distance_outside_training_domain"]
        assert issue["count"] == 1
        failure = await call(
            dict(operation="inspect", receipt=independent["receipt"], section="records",
                 offset=issue["first_offset"], limit=1),
            inspect=True,
        )
        assert failure["value"]["items"][0]["code"] == "neighbor_distance_outside_training_domain"
        stratified = await call(
            {
                "operation": "inspect",
                "receipt": independent["receipt"],
                "section": "evaluation_metrics",
            },
            inspect=True,
        )
        strata = stratified["value"]["test"]
        assert strata["overall"]["attempted"] == 2 and strata["overall"]["outside_support"] == 1
        assert strata["by_trajectory"]["trajectory-31"]["energy_rmse_ev_per_atom"] is None
        leaked = await call(
            {"operation": "validate", "frames": {"imports": [imported["receipt"]]}, "model": model}
        )
        assert leaked["code"] in {
            "evaluation_overlaps_prior_dataset",
            "validation_must_exclude_training_split",
        }
        bad_state = await call(
            {
                "operation": "score",
                "model": model,
                "electronic_state": {"charge": 1, "multiplicity": 2},
                "geometries": [_dynamics(model)["settings"]["geometry"]],
            }
        )
        assert bad_state["code"] == "score_electronic_state_mismatch"
        scored = await call(
            {
                "operation": "score",
                "model": model,
                "electronic_state": STATE,
                "geometries": [_dynamics(model)["settings"]["geometry"]],
            }
        )
        assert scored["status"] == "ok", scored
        assert scored["records_count"] == scored["loads"] == 1

        for ensemble, seed in (("nve", 17), ("nve", 42), ("nvt", 17), ("nvt", 42)):
            request = _dynamics(model, ensemble)
            request["settings"].update(
                seed=seed,
                initial_momenta_ase=None,
                initial_temperature_k=120,
                record_stress=True,
            )
            first = await call(request)
            continued = await call({**request, "previous": first["receipt"]})
            whole = await call({**request, "steps": 10})
            assert first["status"] == continued["status"] == whole["status"] == "ok", (
                first,
                continued,
                whole,
            )
            assert continued["end_step"] == 10
            assert continued["checkpoint_sha256"] == whole["checkpoint_sha256"]
            assert continued["random_state"] == {
                "algorithm": "PCG64",
                "restored": True,
                "used_for_thermostat": ensemble == "nvt",
            }
            assert first["random_state"]["restored"] is False
            assert continued["momenta_restored"] and not first["momenta_restored"]
            assert continued["expected_sampled_frames"] == continued["frames_count"] == 5
            assert continued["sampled_temperature"]["sample_count"] == 5
            if ensemble == "nve":
                assert continued["max_nve_abs_drift_ev_per_mobile_atom"] < 0.001
            replayed_step = await call(
                {
                    "operation": "score",
                    "model": model,
                    "electronic_state": STATE,
                    "trajectory_frame": {"receipt": continued["receipt"], "step": 7},
                }
            )
            assert replayed_step["status"] == "ok", replayed_step
            assert replayed_step["trajectory_frame"]["energy_delta_ev"] == pytest.approx(
                0, abs=1e-7
            )
            raw_frame = await call(
                {
                    "operation": "inspect",
                    "receipt": continued["receipt"],
                    "section": "frames",
                    "offset": 1,
                    "limit": 1,
                },
                inspect=True,
            )
            selected_step = raw_frame["value"]["items"][0]
            replay_stress = await call(
                {
                    "operation": "inspect",
                    "receipt": replayed_step["receipt"],
                    "section": "records",
                    "limit": 1,
                },
                inspect=True,
            )
            assert selected_step["momenta_ase"][0] == [0, 0, 0]
            assert selected_step["stress_tensile_ev_per_angstrom3"] == pytest.approx(
                replay_stress["value"]["items"][0]["stress_ev_per_angstrom3"],
                abs=1e-8,
            )
            page = await call(
                {
                    "operation": "inspect",
                    "receipt": continued["receipt"],
                    "section": "trajectory_extxyz",
                    "offset": 1,
                    "limit": 2,
                },
                inspect=True,
            )
            assert page["status"] == "ok"
            assert [
                a.info["md_step"]
                for a in read(io.StringIO(page["value"]["extxyz"]), ":", format="extxyz")
            ] == [7, 8]
        # Match the original restart identity for the rest of the fixture.
        first = await call(_dynamics(model, "nvt"))
        continued = await call({**_dynamics(model, "nvt"), "previous": first["receipt"]})

        prior_geometry = await call(
            {
                "operation": "inspect",
                "receipt": first["receipt"],
                "section": "frames",
                "offset": 5,
                "limit": 1,
            },
            inspect=True,
        )
        fork = _dynamics(model, "nvt")
        fork.update(previous=first["receipt"], restart_mode="fork", steps=2)
        fork["settings"].update(
            geometry=prior_geometry["value"]["items"][0]["geometry"],
            seed=19,
            timestep_fs=0.28,
            trajectory_id="distinct-fork",
        )
        branch = await call(fork)
        assert branch["status"] == "ok", branch
        assert branch["segment_start_step"] == 0 and branch["end_step"] == 2
        assert branch["forked_from"]["checkpoint_sha256"] == first["checkpoint_sha256"]
        assert not branch["random_state"]["restored"]
        assert (await call({**fork, "restart_mode": "continue"}))[
            "code"
        ] == "checkpoint_run_mismatch"
        example = helper["skill_example"](
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="trajectory_frame"
        )
        example["project_root"] = str(project)
        example["artifact_read_root"] = example["output_dir"] = str(evidence)
        example["request"]["model"] = model
        example["request"]["trajectory_frame"]["receipt"] = first["receipt"]
        assert example["request"]["operation"] == "score"
        reply = await client.call_tool(
            "chem_compute_call_tool",
            {"server": "ml-train", "tool": "ml_train_mlp", "arguments": example},
        )
        replayed = reply.structuredContent["result"]
        assert replayed["status"] == "ok" and not replayed["publication_ready"]
        assert replayed["trajectory_frame"]["step"] == 5
        assert replayed["trajectory_frame"]["energy_delta_ev"] == pytest.approx(0, abs=1e-7)
        replay_request = example["request"]
        assert (await call(replay_request))["reused"] is True
        bad_frame = {**replay_request["trajectory_frame"], "step": 6}
        assert (await call({**replay_request, "trajectory_frame": bad_frame}))["code"] == (
            "mlp_trajectory_step_not_saved"
        )
        records = await call(
            {
                "operation": "inspect",
                "receipt": replayed["receipt"],
                "section": "records",
            },
            inspect=True,
        )
        recomputed = records["value"]["items"][0]
        assert len(recomputed["forces_ev_per_angstrom"]) == 2
        assert len(recomputed["stress_ev_per_angstrom3"]) == 6
        candidates = await call(
            {"operation": "inspect", "receipt": first["receipt"], "section": "relabel_candidates"},
            inspect=True,
        )
        candidate = next(row for row in candidates["value"]["items"] if row["step"] == 5)
        assert recomputed["model_sha256"] == candidate["model_sha256"]
        assert recomputed["ordered_geometry_sha256"] == mlp_workflow.digest(candidate["geometry"])
        # Independent, synthetic x-only harmonic reference in the original atom order.
        x, y = candidate["geometry"]["positions_angstrom"]
        delta = y[0] - x[0] - 2.56
        label = dict(
            frame_id=candidate["candidate_id"], parent_id=candidate["parent_id"],
            trajectory_id=candidate["trajectory_id"], split="test", geometry=candidate["geometry"],
            energy=0.25 * delta**2, energy_unit="eV", force_basis="raw", force_unit="eV/angstrom",
            forces=[[0.5 * delta, 0, 0], [-0.5 * delta, 0, 0]],
            source=dict(
                evidence_kind="synthetic", source_ref="harmonic-x", source_version="v1",
                source_sha256=comparison_digest(candidate), source_frame_index=5,
                method_ref="harmonic", energy_reference="minimum", energy_kind="total_energy",
                electronic_converged=True, electronic_state=STATE,
            ),
        )
        bundle = dict(
            candidate=candidate, label=label,
            state=dict(charge=0, magnetic_state="nonmagnetic", active_mask=[[False] * 3, [True] * 3]),
            score=dict(model_sha256=candidate["model_sha256"], record=recomputed),
        )
        mapped = dict(
            comparison_group="NaCl", candidate_id=candidate["candidate_id"],
            trajectory_reference=dict(bundle, expected_sha256=comparison_digest(bundle)),
            atom_map=[0, 1], normal=[1, 0, 0], near_zero_ev_per_angstrom=1e-5,
            geometry_tolerance_angstrom=1e-6,
        )
        measured = await client.call_tool(
            "chem_compute_call_tool",
            dict(server="mlip", tool="mlip_compare_model_agreement",
                 arguments=dict(result_rows=[], aligned_frames=[mapped])),
        )
        comparison = measured.structuredContent["result"]["aligned"]
        assert comparison["frames"][0]["geometry_checked"]
        assert comparison["frames"][0]["reason"] == "unverified_magnetic_state"
        assert comparison["summary"]["qualification"]["comparable"] == 0

        plan = await call(
            {
                "operation": "plan_relabel",
                "segments": [first["receipt"], continued["receipt"], first["receipt"]],
                "budget": {
                    "max_candidates": 4,
                    "budget": 1.2,
                    "cost_per_label": 0.6,
                    "cost_unit": "fixture",
                },
            }
        )
        assert plan["manifest"]["frames_count"] == 2 and plan["manifest"]["pool_count"] == 10
        detail = await call(
            {"operation": "inspect", "receipt": plan["receipt"], "section": "manifest"},
            inspect=True,
        )
        manifest = detail["value"]
        selection = await call(
            {
                "operation": "inspect",
                "receipt": plan["receipt"],
                "section": "relabel_extxyz",
            },
            inspect=True,
        )
        exported = read(io.StringIO(selection["value"]["extxyz"]), ":", format="extxyz")
        assert [atoms.info["aimd_frame_id"] for atoms in exported] == [
            row["frame_id"] for row in manifest["frames"]
        ]
        returned = {**manifest, "frames": manifest["frames"][:1]}
        feedback = _import(
            project,
            returned,
            ["train"],
            filename="feedback.json",
            feedback=plan["receipt"],
            base_index=51,
        )
        labels = await call(feedback)
        assert labels["status"] == "partial", labels
        assert labels["missing_frame_ids"] == [manifest["frames"][1]["frame_id"]]
        no_labels = await call(
            _import(
                project,
                {**manifest, "frames": []},
                [],
                filename="pending.json",
                feedback=plan["receipt"],
            )
        )
        assert no_labels["status"] == "empty" and len(no_labels["missing_frame_ids"]) == 2
        second_batch = _import(
            project,
            {**manifest, "frames": manifest["frames"][1:]},
            ["train"],
            filename="feedback-second.json",
            feedback=plan["receipt"],
            base_index=52,
        )
        second_batch["bindings"][0]["sample_weight"] = 2.5
        combined = await call({**second_batch, "previous_import": labels["receipt"]})
        assert combined["status"] == "ok" and combined["frames_count"] == 2
        assert (await call({**second_batch, "previous_import": labels["receipt"]}))["reused"]
        conflict = _import(
            project,
            returned,
            ["train"],
            filename="conflicting-feedback.json",
            feedback=plan["receipt"],
            base_index=101,
        )
        assert (await call({**conflict, "previous_import": combined["receipt"]}))["code"] == (
            "aimd_previous_label_conflict"
        )
        resumed_plan = await call(
            {
                "operation": "plan_relabel",
                "segments": [first["receipt"], continued["receipt"]],
                "previous_plans": [plan["receipt"]],
                "budget": {
                    "max_candidates": 1,
                    "budget": 1.2,
                    "cost_per_label": 0.6,
                    "cost_unit": "fixture",
                },
            }
        )
        details = await call(
            {
                "operation": "inspect",
                "receipt": resumed_plan["receipt"],
                "section": "manifest",
            },
            inspect=True,
        )
        assert details["value"]["frames"][0]["step"] == 3
        already_labeled = await call(
            {
                "operation": "plan_relabel",
                "segments": [first["receipt"], continued["receipt"]],
                "known_labels": [combined["receipt"]],
                "budget": {
                    "max_candidates": 1,
                    "budget": 1.2,
                    "cost_per_label": 0.6,
                    "cost_unit": "fixture",
                },
            }
        )
        known_page = await call(
            {
                "operation": "inspect",
                "receipt": already_labeled["receipt"],
                "section": "manifest_frames",
            },
            inspect=True,
        )
        assert known_page["value"]["items"][0]["step"] == 3
        assert known_page["value"]["next_offset"] is None
        assert (
            await call(
                {
                    **second_batch,
                    "feedback_plan": resumed_plan["receipt"],
                    "previous_import": labels["receipt"],
                }
            )
        )["code"] == ("aimd_feedback_label_outside_plan")
        newer_test = await call(
            _import(
                project,
                _manifest([2.68], "newer"),
                ["test"],
                filename="newer.json",
                base_index=60,
            )
        )
        round_two = await call(
            {
                "operation": "fit",
                "initial": model,
                "independent_holdouts": [independent["receipt"]],
                "settings": SETTINGS,
                "frames": {
                    "imports": [
                        {**imported["receipt"], "splits": ["train"]},
                        labels["receipt"],
                        combined["receipt"],
                        newer_test["receipt"],
                    ]
                },
            }
        )
        assert round_two["status"] == "ok", round_two
        assert round_two["training_frames"] == 4
        assert round_two["model_sha256"] != model["model_sha256"]
        descendant = {"receipt": round_two["receipt"], "model_sha256": round_two["model_sha256"]}
        regression_example = helper["skill_example"](
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="generation_regression"
        )
        paired_request = {
            **regression_example["request"],
            "model": descendant,
            "frames": {"imports": [external["receipt"]]},
            "previous_evaluation": independent["receipt"],
        }
        paired = await call(paired_request)
        assert paired["status"] == "partial", paired
        assert paired["generation_comparison"]["common_supported_frames"] == 1
        assert paired["generation_comparison"]["diagnosis"] in {
            "incomplete_comparison",
            "regression_detected",
        }
        details = await call(
            {
                "operation": "inspect",
                "receipt": paired["receipt"],
                "section": "generation_comparison",
            },
            inspect=True,
        )
        assert details["value"]["status_counts"] == {"ok_to_ok": 1, "blocked_to_blocked": 1}
        assert details["value"]["frames"]["items"][0]["label_sha256"]
        by_trajectory = await call(
            {
                "operation": "inspect",
                "receipt": paired["receipt"],
                "section": "generation_trajectories",
                "limit": 1,
            },
            inspect=True,
        )
        assert by_trajectory["value"]["total"] == 2 and by_trajectory["value"]["next_offset"] == 1
        assert by_trajectory["value"]["items"][0]["common_supported_frames"] in {0, 1}
        invalid_pair = await call(
            {**paired_request, "frames": {"imports": [newer_test["receipt"]]}}
        )
        assert invalid_pair["code"] == "mlp_generation_evaluation_dataset_mismatch"
        altered_labels = deepcopy(validation_input)
        stress_label = altered_labels["bindings"][0]["stress"]
        stress_label["stress_sign"] = "tensile_positive"
        reimported = await call(altered_labels)
        assert reimported["status"] == "ok" and not reimported["reused"]
        assert reimported["receipt"] != external["receipt"]
        invalid_stress_pair = await call(
            {**paired_request, "frames": {"imports": [reimported["receipt"]]}}
        )
        assert invalid_stress_pair["code"] == "mlp_generation_evaluation_dataset_mismatch"
        rollback = evidence / "rollback"
        rollback.mkdir()
        rollback_reply = await client.call_tool(
            "chem_compute_call_tool",
            {
                "server": "ml-train",
                "tool": "ml_train_mlp",
                "arguments": {
                    "project_root": str(project),
                    "artifact_read_root": str(evidence),
                    "output_dir": str(rollback),
                    "request": {
                        "operation": "validate",
                        "model": model,
                        "frames": paired_request["frames"],
                    },
                },
            },
        )
        restored = rollback_reply.structuredContent["result"]
        assert restored["execution_performed"] and restored["model_sha256"] == model["model_sha256"]
        assert restored["evaluation_sha256"] == independent["evaluation_sha256"]
        assert restored["metrics"] == independent["metrics"]
        audit = await call(
            {
                "operation": "inspect",
                "receipt": round_two["receipt"],
                "section": "label_audit",
            },
            inspect=True,
        )
        assert sum(item["sample_weight"] == 2.5 for item in audit["value"]["items"]) == 1
        exploration = _dynamics(descendant, "nvt")
        exploration["settings"].update(trajectory_id="disagreement-coverage", seed=11)
        exploration = await call(exploration)
        plan_example = helper["skill_example"](
            "chem-ml-real-compute-runbook",
            "ml_train_mlp",
            case="disagreement_plan",
        )
        plan_example.update(project_root=str(project), output_dir=str(evidence))
        plan_example["request"].update(
            segments=[first["receipt"], exploration["receipt"]],
            comparison_models=[model, descendant],
            protected_models=[descendant],
        )
        event_binding = plan_example["request"].pop("aimd_events")[0]
        event_limit = plan_example["request"].pop("max_event_candidates")
        selections = await _md_event_selections(client, project)
        event_request = {
            **plan_example["request"],
            "max_event_candidates": event_limit,
            "aimd_events": [
                {
                    **event_binding,
                    "selection": ref,
                    "parent_id": "aimd-event-parent",
                    "trajectory_id": "aimd-event-chain",
                }
                for ref in selections
            ],
        }
        merged = await call(event_request)
        assert merged["status"] == "ok", merged
        counts = merged["manifest"]["comparison"]
        assert counts["selected_event_frames"] == 1 and counts["eligible_event_frames"] >= 3
        merged_page = await call(
            {"operation": "inspect", "receipt": merged["receipt"], "section": "manifest_frames"},
            inspect=True,
        )
        merging = merged_page["value"]["items"]
        assert [row["selection_reason"] for row in merging] == [
            "aimd_event_window",
            "disagreement_window",
        ]
        assert merging[0]["step"] == merging[0]["pair_event"]["step"] == 4
        assert "force_disagreement_ev_per_angstrom" not in merging[0]
        reversed_event_request = {
            **event_request,
            "aimd_events": event_request["aimd_events"][::-1],
        }
        reversed_events = await call({**reversed_event_request, "reuse_scoring": merged["receipt"]})
        reversed_page = await call(
            {
                "operation": "inspect",
                "receipt": reversed_events["receipt"],
                "section": "manifest_frames",
            },
            inspect=True,
        )
        assert reversed_page["value"] == merged_page["value"]
        assert reversed_events["manifest"]["comparison"]["model_loads"] == 0
        assert reversed_events["manifest"]["comparison"]["reused_scored_candidates"] == 4
        assert "scoring" not in reversed_events["manifest"]
        protected_event = await call(
            {
                **event_request,
                "aimd_events": [
                    {**row, "parent_id": "parent-30"} for row in event_request["aimd_events"]
                ],
            }
        )
        assert protected_event["manifest"]["excluded_protected_holdout"] >= 3
        assert protected_event["manifest"]["comparison"]["selected_event_frames"] == 0
        same_metal = await call(
            {
                **event_request,
                "aimd_events": [
                    {**row, "metal_group": "held-metal"} for row in event_request["aimd_events"]
                ],
            }
        )
        assert same_metal["manifest"]["excluded_protected_holdout"] >= 3
        assert same_metal["manifest"]["comparison"]["selected_event_frames"] == 0
        holdout_segment = await call(
            {
                **_dynamics(model, "nvt"),
                "settings": {
                    **_dynamics(model, "nvt")["settings"],
                    "metal_group": "held-metal",
                },
            }
        )
        assert holdout_segment["status"] == "ok"
        broad_plan = await call({
            "operation": "plan_relabel",
            "segments": [holdout_segment["receipt"]],
            "comparison_models": [model, descendant],
            "budget": event_request["budget"],
        })
        assert broad_plan["status"] == "empty"
        assert broad_plan["manifest"]["excluded_protected_holdout"] > 0
        calibration_revision = await call(
            {**revision, "frames": {"imports": [calibration_labels["receipt"]]}}
        )
        dataset_protected = await call(
            {
                **event_request,
                "known_datasets": [calibration_revision["receipt"]],
                "aimd_events": [
                    {**row, "metal_group": "dataset-only-metal"}
                    for row in event_request["aimd_events"]
                ],
            }
        )
        assert dataset_protected["manifest"]["excluded_protected_holdout"] >= 3
        assert dataset_protected["manifest"]["comparison"]["selected_event_frames"] == 0
        direct_protection = await call({
            **event_request,
            "known_labels": [calibration_labels["receipt"]],
            "aimd_events": [
                {**row, "metal_group": "dataset-only-metal"} for row in event_request["aimd_events"]
            ],
        })
        assert direct_protection["manifest"]["excluded_protected_holdout"] >= 3
        assert direct_protection["manifest"]["comparison"]["selected_event_frames"] == 0
        mixed = {"schema_version": AIMD_SCHEMA, "frames": merging}
        partial = _import(
            project,
            mixed,
            ["train", "train"],
            filename="event-backfill.json",
            base_index=300,
            feedback=merged["receipt"],
        )
        report = json.loads(Path(partial["report"]["path"]).read_text())
        missing_id = merging[1]["frame_id"]
        removed = next(row for row in report["accepted"] if row["frame_id"] == missing_id)
        report["accepted"] = [row for row in report["accepted"] if row["frame_id"] != missing_id]
        report["status"] = "partial"
        report["missing_frame_ids"] = [removed["frame_id"]]
        partial["bindings"] = [
            row for row in partial["bindings"] if row["frame_id"] != removed["frame_id"]
        ]
        partial["report"] = _source(project / "event-incomplete.json", report)
        pending = await call(partial)
        assert pending["status"] == "partial", pending
        assert pending["missing_frame_ids"] == [removed["frame_id"]]
        retry_plan = await call(
            {
                **event_request,
                "previous_plans": [merged["receipt"]],
                "retry_feedback": pending["receipt"],
                "budget": {**event_request["budget"], "budget": 1},
            }
        )
        assert retry_plan["status"] == "ok" and retry_plan["manifest"]["retried_frames"] == 1
        assert retry_plan["manifest"]["retry_feedback_counts"] == {
            "accepted_in_prior_round": 1,
            "missing_in_prior_round": 1,
            "rejected_in_prior_round": 0,
            "selected_from_missing": 1,
            "selected_from_rejected": 0,
        }
        assert retry_plan["manifest"]["comparison"]["predictions_attempted"] == 0
        retry_page = await call(
            {
                "operation": "inspect",
                "receipt": retry_plan["receipt"],
                "section": "manifest_frames",
            },
            inspect=True,
        )
        assert [row["frame_id"] for row in retry_page["value"]["items"]] == [removed["frame_id"]]
        stale_plan = await call({
            "operation": "plan_relabel",
            "segments": event_request["segments"],
            "budget": {**event_request["budget"], "budget": 1},
            "previous_plans": [merged["receipt"]],
            "retry_feedback": pending["receipt"],
        })
        stale_page = await call(
            {"operation": "inspect", "receipt": stale_plan["receipt"], "section": "manifest_frames"},
            inspect=True,
        )
        stale = stale_page["value"]["items"][0]
        assert stale["frame_id"] == removed["frame_id"]
        assert "force_disagreement_ev_per_angstrom" not in stale
        assert stale["prior_disagreement"]["model_sha256"] == sorted([
            model["model_sha256"], descendant["model_sha256"],
        ])
        retry = {
            **partial,
            "previous_import": pending["receipt"],
            "report": _source(
                project / "event-completion.json",
                {**report, "accepted": [removed], "missing_frame_ids": []},
            ),
            "bindings": [
                {
                    "frame_id": removed["frame_id"],
                    "parent_id": removed["frame"]["parent_id"],
                    "trajectory_id": removed["frame"]["trajectory_id"],
                    "split": "train",
                    "electronic_state": STATE,
                }
            ],
        }
        completed = await call(retry)
        assert completed["status"] == "ok" and completed["frames_count"] == 2, completed
        assert (await call(retry))["reused"]
        wrong_source = deepcopy(report)
        wrong_source.update(accepted=[deepcopy(removed)], missing_frame_ids=[])
        label = wrong_source["accepted"][0]["label"]
        label["artifact_refs"] = {"path": {"sha256": "0" * 64}}
        denied_source = await call(
            {**retry, "report": _source(project / "event-wrong-source.json", wrong_source)}
        )
        assert denied_source["code"] == "aimd_label_source_digest_mismatch"
        stress = {
            "artifact_sha256": removed["label"]["artifact_sha256"],
            "stress": [0.0] * 6,
            "stress_unit": "kbar",
            "stress_sign": "pressure_positive",
            "label_frame_index": 1,
        }
        bad_stress = {**retry, "bindings": [{**retry["bindings"][0], "stress": stress}]}
        assert (await call(bad_stress))["code"] == "aimd_stress_source_frame_mismatch"
        stress["label_frame_index"] = 0
        corrected_feedback = await call(bad_stress)
        assert corrected_feedback["status"] == "ok" and corrected_feedback["frames_count"] == 2
        recovered_label = await call(
            _import(
                project,
                {"schema_version": AIMD_SCHEMA, "frames": retry_page["value"]["items"]},
                ["train"],
                filename="retry-recovered.json",
                feedback=retry_plan["receipt"],
                base_index=701,
            )
        )
        assert recovered_label["status"] == "ok" and recovered_label["frames_count"] == 1
        stale_binding = await call(
            _import(
                project,
                {"schema_version": AIMD_SCHEMA, "frames": [stale]},
                ["train"],
                filename="retry-prior-disagreement.json",
                feedback=stale_plan["receipt"],
                base_index=702,
            )
        )
        assert stale_binding["status"] == "ok", stale_binding
        appended = await call(
            {
                **revision,
                "previous": dataset["receipt"],
                "frames": {"imports": [pending["receipt"], recovered_label["receipt"]]},
            }
        )
        assert appended["checked_labels"] == 2 and appended["frame_count"] == 5
        repeated = await call(
            {
                **revision,
                "previous": appended["receipt"],
                "frames": {"imports": [recovered_label["receipt"]]},
            }
        )
        assert (
            repeated["checked_labels"] == 0
            and repeated["dataset_sha256"] == appended["dataset_sha256"]
        )
        agreement_reply = await client.call_tool(
            "chem_compute_call_tool",
            {
                "server": "ml-train",
                "tool": "ml_train_mlp",
                "arguments": plan_example,
            },
        )
        diversified = agreement_reply.structuredContent["result"]
        assert diversified["status"] == "ok", diversified
        comparison = diversified["manifest"]["comparison"]
        assert comparison["model_loads"] == 2 and comparison["predictions_evaluated"] == 8
        assert comparison["uncertainty_calibration"] == "not_assessed"
        selected_page = await call(
            {
                "operation": "inspect",
                "receipt": diversified["receipt"],
                "section": "manifest_frames",
            },
            inspect=True,
        )
        selected_frames = selected_page["value"]["items"]
        assert {row["trajectory_id"] for row in selected_frames} == {
            "md-synth-1",
            "disagreement-coverage",
        }
        assert all(row["force_disagreement_ev_per_angstrom"] >= 0 for row in selected_frames)
        assert (await call(plan_example["request"]))["reused"]
        high_threshold = await call(
            {
                **plan_example["request"],
                "local": {
                    **plan_example["request"]["local"],
                    "force_disagreement_ev_per_angstrom": 1e6,
                },
            }
        )
        assert high_threshold["status"] == "empty"
        assert high_threshold["manifest"]["comparison"]["disagreement_trigger_steps"] == 0
        dense = await call(
            {
                **plan_example["request"],
                "segments": [exploration["receipt"]],
                "local": {
                    **plan_example["request"]["local"],
                    "minimum_geometry_rmsd_angstrom": 0.1,
                },
            }
        )
        assert dense["manifest"]["frames_count"] == 1
        assert dense["manifest"]["comparison"]["excluded_near_duplicates"] > 0
        failed_label = _label(selected_frames[0], 122)
        failed_label["scf_status"] = "failed"
        selection_manifest = {"schema_version": AIMD_SCHEMA, "frames": selected_frames}
        rejected_report = _md_bind(selection_manifest, [failed_label])
        feedback = await call(
            {
                "operation": "import_aimd",
                "report": _source(project / "rejected-feedback.json", rejected_report),
                "bindings": [],
                "energy_reference": "fixture-zero",
                "feedback_plan": diversified["receipt"],
            }
        )
        assert feedback["status"] == "empty"
        assert feedback["rejected"][0]["frame_id"] == selected_frames[0]["frame_id"]
        replacement = await call(
            {
                **plan_example["request"],
                "previous_plans": [diversified["receipt"]],
            }
        )
        assert replacement["status"] == "ok"
        replacement_page = await call(
            {
                "operation": "inspect",
                "receipt": replacement["receipt"],
                "section": "manifest_frames",
            },
            inspect=True,
        )
        assert {row["frame_id"] for row in replacement_page["value"]["items"]}.isdisjoint(
            row["frame_id"] for row in selected_frames
        )
        chosen = max(selected_frames, key=lambda row: row["force_disagreement_ev_per_angstrom"])
        labeled_disagreement = _import(
            project,
            {"schema_version": AIMD_SCHEMA, "frames": [chosen]},
            ["train"],
            filename="weighted-disagreement.json",
            feedback=diversified["receipt"],
            base_index=124,
        )
        labeled_disagreement["bindings"][0]["sample_weight"] = 3
        bad_electronic_state = deepcopy(labeled_disagreement)
        bad_electronic_state["bindings"][0]["electronic_state"] = {"charge": 1, "multiplicity": 2}
        assert (await call(bad_electronic_state))["code"] == (
            "aimd_feedback_identity_or_training_split_mismatch"
        )
        weighted = await call(labeled_disagreement)
        assert weighted["status"] == "partial" and weighted["frames_count"] == 1
        invalid_models = {**plan_example["request"], "comparison_models": [model, model]}
        assert (await call(invalid_models))[
            "code"
        ] == "relabel_comparison_models_must_be_distinct_and_match_state"
        assert (await call({**replay_request, "model": descendant}))["code"] == (
            "mlp_trajectory_model_or_state_mismatch"
        )
        held_segment = _dynamics(descendant, "nvt")
        held_segment["settings"]["parent_id"] = "parent-30"
        held_segment = await call(held_segment)
        assert held_segment["status"] == "ok", held_segment
        excluded = await call(
            {
                "operation": "plan_relabel",
                "segments": [held_segment["receipt"]],
                "protected_models": [descendant],
                "budget": {
                    "max_candidates": 4,
                    "budget": 1.2,
                    "cost_per_label": 0.6,
                    "cost_unit": "fixture",
                },
            }
        )
        assert excluded["status"] == "empty", excluded
        assert excluded["manifest"]["excluded_protected_holdout"] == 5
        protected_as_train = await call(
            _import(
                project,
                _manifest([2.60], "renamed"),
                ["train"],
                filename="renamed-holdout.json",
                base_index=70,
            )
        )
        third_test = await call(
            _import(
                project,
                _manifest([2.72], "third"),
                ["test"],
                filename="third-test.json",
                base_index=80,
            )
        )
        third = {
            "operation": "fit",
            "initial": descendant,
            "settings": SETTINGS,
            "frames": {"imports": [protected_as_train["receipt"], third_test["receipt"]]},
        }
        denied = await call(third)
        assert denied["code"] == "fine_tune_overlaps_prior_holdout"
        third["frames"]["imports"][0] = combined["receipt"]
        third["frames"]["imports"].append(weighted["receipt"])
        changed_zero = {
            **third,
            "settings": {**third["settings"], "atomic_reference_ev": {"Na": -1, "Cl": -1}},
        }
        assert (await call(changed_zero))["code"] == "fine_tune_reference_mismatch"
        fitted_third = await call(third)
        assert (
            fitted_third["status"] == "ok"
            and fitted_third["model_sha256"] != descendant["model_sha256"]
        )
        audit_third = await call(
            {
                "operation": "inspect",
                "receipt": fitted_third["receipt"],
                "section": "label_audit",
            },
            inspect=True,
        )
        assert any(
            row["frame_id"] == chosen["frame_id"] and row["sample_weight"] == 3
            for row in audit_third["value"]["items"]
        )
        third_model = {
            "receipt": fitted_third["receipt"],
            "model_sha256": fitted_third["model_sha256"],
        }
        third_evaluation = await call(
            {**paired_request, "model": third_model, "previous_evaluation": paired["receipt"]}
        )
        assert third_evaluation["evaluation_sha256"] == paired["evaluation_sha256"]
        assert (
            third_evaluation["generation_comparison"]["previous_model_sha256"]
            == descendant["model_sha256"]
        )
        skipped_generation = await call({**paired_request, "model": third_model})
        assert skipped_generation["code"] == "mlp_evaluation_not_previous_generation"
        await _check_force_reuse(
            client,
            call,
            project,
            evidence,
            plan_example["request"],
            diversified,
            third_model,
            helper,
        )
        broken_model = json.loads(Path(third_model["receipt"]["path"]).read_text())
        broken_artifact = broken_model["result"]["artifact"]
        broken_artifact["weights_f32le_base64"] = "broken!!"
        broken_sha = mlp_workflow.digest(broken_artifact)
        broken_model["result"]["model_sha256"] = broken_sha
        broken_model["result_sha256"] = mlp_workflow.digest(broken_model["result"])
        copied_model = _source(project / "corrupt-weights.json", broken_model)
        failure = await call(
            {
                **plan_example["request"],
                "comparison_models": [
                    model,
                    {
                        "receipt": copied_model,
                        "model_sha256": broken_sha,
                    },
                ],
            }
        )
        assert failure["code"] == "invalid_weight_encoding"
        assert "receipt" not in failure
        partial_model = await call(
            {
                **plan_example["request"],
                "comparison_models": [model, {"receipt": copied_model, "model_sha256": broken_sha}],
                "isolate_model_failures": True,
            }
        )
        assert partial_model["status"] == "partial"
        assert partial_model["manifest"]["comparison"]["failed_models"] == {
            broken_sha: "invalid_weight_encoding",
        }
        resumed_plan = await call(
            {
                **plan_example["request"],
                "comparison_models": [model, third_model],
                "scoring_sources": [partial_model["receipt"], diversified["receipt"]],
            }
        )
        assert resumed_plan["status"] == "ok", resumed_plan
        assert resumed_plan["manifest"]["comparison"]["model_loads"] == 1
        assert resumed_plan["manifest"]["comparison"]["predictions_attempted"] == 4
        assert _stored_forces(resumed_plan["receipt"]) == _stored_forces(
            (await call({**plan_example["request"], "comparison_models": [model, third_model]}))[
                "receipt"
            ]
        )
        shard_plan = plan_example["request"]
        shards = [
            (
                await call(
                    {
                        **shard_plan,
                        "segments": [ref],
                        "budget": {**shard_plan["budget"], "max_scored_candidates": 2},
                    }
                )
            )["receipt"]
            for ref in shard_plan["segments"]
        ]
        merged_scores = await call({**shard_plan, "scoring_sources": shards})
        merged_counts = merged_scores["manifest"]["comparison"]
        assert merged_counts["predictions_attempted"] == 0
        assert merged_counts["reused_model_frame_predictions"] == 8
        assert _stored_forces(merged_scores["receipt"]) == _stored_forces(diversified["receipt"])
        fallback = await call(replay_request)
        assert fallback["reused"] and fallback["model_sha256"] == model["model_sha256"]

        boundary_request = _dynamics(model, "nvt")
        boundary_request["settings"]["geometry"]["positions_angstrom"][1][0] = 3.12995
        boundary_request["settings"].update(
            capture_boundary=True,
            candidate_stride=None,
            record_stress=True,
            timestep_fs=0.3,
            trajectory_id="support-exit",
            initial_momenta_ase=[[0, 0, 0], [2.5, 0, 0]],
        )
        stopped = await call(boundary_request)
        assert stopped["status"] == "stopped", stopped
        assert stopped["stop"]["code"] == "neighbor_distance_outside_training_domain"
        boundary_plan = {
            **plan_example["request"],
            "segments": [stopped["receipt"]],
            "comparison_models": [model, descendant],
            "local": plan_example["request"]["local"],
        }
        after_exit = await call(boundary_plan)
        assert after_exit["manifest"]["comparison"]["support_boundary_frames"] == 2
        boundary_page = await call(
            {
                "operation": "inspect",
                "receipt": after_exit["receipt"],
                "section": "manifest_frames",
            },
            inspect=True,
        )
        assert [row["selection_reason"] for row in boundary_page["value"]["items"]] == [
            "before_support_exit",
            "rejected_support_exit",
        ]
        points = boundary_page["value"]["items"]
        assert points[0]["step"] == stopped["end_step"]
        assert points[1]["step"] == stopped["stop"]["rejected_step"]
        trajectory_request = _dynamics(third_model, "nvt")
        trajectory_request["settings"].update(timestep_fs=0.02, candidate_stride=None)
        large = await call({**trajectory_request, "steps": 500})
        assert large["status"] == "ok" and large["frames_count"] == 501, large
        modified_segment = await call(
            {**_dynamics(model, "nvt"), "previous": first["receipt"], "steps": 4}
        )
        assert modified_segment["status"] == "ok" and modified_segment["end_step"] == 9
        assert modified_segment["receipt"] != continued["receipt"]
        corrupt_copy = json.loads(Path(first["receipt"]["path"]).read_text())
        corrupt_copy["result"]["checkpoint"]["rng_state"]["state"] = "0" * 32
        bad_checkpoint = _source(project / "corrupt-checkpoint.json", corrupt_copy)
        assert (await call({**_dynamics(model, "nvt"), "previous": bad_checkpoint}))["code"] == (
            "mlp_receipt_result_digest_mismatch"
        )

        # Verify the source again on a warm request.
        Path(import_req["report"]["path"]).write_text("{")
        truncated = await call(import_req)
        assert truncated["code"] == "mlp_source_digest_mismatch"
        changed = await call({**fit_request, "settings": {**fit_request["settings"], "seed": 12}})
        assert (
            changed["status"] == "ok"
            and changed["receipt"] != fit["receipt"]
            and not changed["reused"]
        )
        cross_process_plan = {
            **plan_example["request"],
            "segments": [modified_segment["receipt"], exploration["receipt"]],
            "reuse_scoring": diversified["receipt"],
        }
        tail_request = {**_dynamics(model, "nvt"), "previous": first["receipt"], "steps": 3}
        tail = await call(tail_request)
        assert tail["end_step"] == 8 and tail["momenta_restored"]
        Path(tail["receipt"]["path"]).unlink()
        pending_fit = {**third, "settings": {**SETTINGS, "seed": 43}}
        return large["receipt"], cross_process_plan, tail_request, tail, pending_fit


def _stored_forces(receipt):
    return json.loads(Path(receipt["path"]).read_bytes())["result"]["manifest"]["scoring"]


async def _check_force_reuse(client, call, project, evidence, request, baseline, new_model, helper):
    before = _stored_forces(baseline["receipt"])
    model_swap = {**request, "comparison_models": [request["comparison_models"][0], new_model]}
    cases = [("model", model_swap, 1, 4)]
    inserted = _dynamics(request["comparison_models"][0], "nvt")
    inserted["settings"].update(trajectory_id="inserted-segment", seed=73)
    inserted["steps"] = 1
    extra = await call(inserted)
    assert extra["status"] == "ok", extra
    cases.extend(
        [
            (
                "segment_insert",
                {
                    **request,
                    "segments": [extra["receipt"], *request["segments"]],
                    "budget": {**request["budget"], "max_scored_candidates": 5},
                },
                2,
                2,
            ),
            (
                "segment_delete",
                {
                    **request,
                    "segments": request["segments"][:1],
                    "budget": {**request["budget"], "max_scored_candidates": 2},
                },
                0,
                0,
            ),
            ("segment_reorder", {**request, "segments": request["segments"][::-1]}, 0, 0),
        ]
    )
    for reorder in (False, True):
        candidate_segment = _change_segment_candidate(
            request["segments"][0], project, reorder=reorder
        )
        cases.append(
            (
                "atom_order" if reorder else "geometry",
                {**request, "segments": [candidate_segment, *request["segments"][1:]]},
                2,
                2,
            )
        )
    for label, case, loads, attempts in cases:
        started = perf_counter()
        incremental = await call({**case, "reuse_scoring": baseline["receipt"]})
        elapsed = perf_counter() - started
        assert incremental["status"] == "ok", incremental
        changed = incremental["manifest"]["comparison"]
        assert changed["model_loads"] == loads
        if loads:
            assert changed["torch_threads"] == 1
        assert changed["predictions_attempted"] == attempts
        full = await call(case)
        total = full["manifest"]["comparison"]["predictions_attempted"]
        assert changed["reused_model_frame_predictions"] == total - attempts
        assert _stored_forces(incremental["receipt"]) == _stored_forces(full["receipt"])
        print(
            f"MLP {label} change wall {elapsed:.4f}s, "
            f"load {changed['load_seconds']:.4f}s, inference {changed['inference_seconds']:.4f}s, "
            f"source I/O {incremental['source_read_seconds']:.4f}s; {attempts}/{total} predictions"
        )
    same_name = project / "test-chgnet-fit.json"
    old_model = request["comparison_models"][1]
    same_name.write_bytes(Path(old_model["receipt"]["path"]).read_bytes())
    old_ref = {**old_model, "receipt": {**old_model["receipt"], "path": str(same_name)}}
    alias_request = {**request, "comparison_models": [request["comparison_models"][0], old_ref]}
    alias = await call({**alias_request, "reuse_scoring": baseline["receipt"]})
    assert alias["manifest"]["comparison"]["predictions_attempted"] == 0
    same_name.write_bytes(Path(new_model["receipt"]["path"]).read_bytes())
    stale = await call({**alias_request, "reuse_scoring": baseline["receipt"]})
    assert stale["code"] == "mlp_source_digest_mismatch"
    new_ref = {**new_model, "receipt": {**new_model["receipt"], "path": str(same_name)}}
    current = await call(
        {
            **model_swap,
            "comparison_models": [request["comparison_models"][0], new_ref],
            "reuse_scoring": baseline["receipt"],
        }
    )
    assert current["manifest"]["comparison"]["model_loads"] == 1
    assert _stored_forces(current["receipt"]) == _stored_forces((await call(model_swap))["receipt"])

    published = await client.call_tool(
        "chem_compute_call_tool",
        {
            "server": "ml-train",
            "tool": "ml_train_mlp",
            "arguments": {
                "project_root": str(project),
                "output_dir": str(evidence),
                "publish_scoring_pages": True,
                "request": request,
            },
        },
    )
    indexed = published.structuredContent["result"]
    assert indexed["reused"] and not indexed["execution_performed"]
    assert indexed["receipt"] == baseline["receipt"]
    sample = helper["skill_example"](
        "chem-ml-real-compute-runbook", "mlp_read_receipt", case="scoring_forces"
    )
    sample.update(
        project_root=str(project),
        artifact_read_root=str(evidence),
        scoring_index=indexed["scoring_index"],
    )
    sample["request"]["receipt"] = baseline["receipt"]

    async def read_page():
        routed = await client.call_tool(
            "chem_compute_call_tool",
            {"server": "ml-train", "tool": "mlp_read_receipt", "arguments": sample},
        )
        return routed.structuredContent["result"]

    started = perf_counter()
    cold = await read_page()
    assert cold["integrity_scope"] == "indexed_blocks"
    cold_wall = perf_counter() - started
    first = cold["value"]
    assert first["total"] == 8 and first["next_offset"] == 2
    assert first["force_convention"] == "raw_cartesian_ev_per_angstrom_in_input_atom_order"
    sample["cold_read"] = False
    warmed = await read_page()
    assert warmed["value"] == first
    started = perf_counter()
    warm = await read_page()
    assert warm["value"] == first
    print(
        f"MLP force page cold {cold_wall:.4f}s, warm {perf_counter() - started:.4f}s, "
        f"{len(json.dumps(first))} bytes"
    )
    records = list(first["items"])
    page = first
    while page["next_offset"] is not None:
        sample["request"]["offset"] = page["next_offset"]
        page = (await read_page())["value"]
        records.extend(page["items"])
    assert {
        (row["model_sha256"], row["geometry_sha256"]): row["forces_ev_per_angstrom"]
        for row in records
    } == {
        (sha, key): prediction["forces_ev_per_angstrom"]
        for sha, batch in before.items()
        for key, prediction in batch.items()
    }

    index = json.loads(Path(indexed["scoring_index"]["path"]).read_bytes())
    block = evidence / f"mlp-force-page-{index['blocks'][0]}.json"
    block_bytes = block.read_bytes()
    try:
        block.write_bytes(block_bytes[:-5])
        fallback = await read_page()
        assert fallback["integrity_scope"] == "receipt_fallback" and fallback["value"] == page
    finally:
        block.write_bytes(block_bytes)
    assert (await read_page())["integrity_scope"] == "indexed_blocks"
    sample.pop("scoring_index")

    path = Path(baseline["receipt"]["path"])
    original = path.read_bytes()
    try:
        path.write_bytes(original[:-16])
        assert (await read_page())["code"] == "mlp_source_digest_mismatch"
    finally:
        path.write_bytes(original)
    assert (await read_page())["value"] == page

    envelope = json.loads(original)
    manifest = envelope["result"]["manifest"]
    manifest["comparison"]["force_convention"] = "hartree_per_bohr"
    envelope["result_sha256"] = mlp_workflow.digest(envelope["result"])
    wrong_unit = _source(project / "test-cache-wrong-unit.json", envelope)
    assert (await call({**request, "reuse_scoring": wrong_unit}))["code"] == (
        "mlp_relabel_scoring_provenance_mismatch"
    )
    manifest["comparison"]["force_convention"] = first["force_convention"]
    first_batch = next(iter(manifest["scoring"].values()))
    first_batch[next(iter(first_batch))]["forces_ev_per_angstrom"][0] = [1, 2]
    envelope["result_sha256"] = mlp_workflow.digest(envelope["result"])
    bad_vector = _source(project / "test-cache-wrong-shape.json", envelope)
    repaired = await call({**request, "reuse_scoring": bad_vector})
    diagnostics = repaired["manifest"]["comparison"]
    assert diagnostics["invalid_cached_predictions"] == diagnostics["model_loads"] == 1
    assert diagnostics["predictions_attempted"] == 1
    assert _stored_forces(repaired["receipt"]) == before
    assert _stored_forces((await call(request))["receipt"]) == before
    changed_state = json.loads(Path(new_model["receipt"]["path"]).read_bytes())
    state_result = changed_state["result"]
    state_result["artifact"]["electronic_state"] = {"charge": 1, "multiplicity": 2}
    state_result["model_sha256"] = mlp_workflow.digest(state_result["artifact"])
    changed_state["result_sha256"] = mlp_workflow.digest(state_result)
    wrong_state = {
        "receipt": _source(project / "test-model-other-state.json", changed_state),
        "model_sha256": state_result["model_sha256"],
    }
    denied = await call(
        {
            **request,
            "comparison_models": [request["comparison_models"][0], wrong_state],
            "reuse_scoring": baseline["receipt"],
        }
    )
    assert denied["code"] == "relabel_comparison_models_must_be_distinct_and_match_state"


async def _kill_after_weight_publication(
    server, project, evidence, request, *, prefix="mlp-training-"
):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    # Kill only this fixture's server after its immutable checkpoint has been linked.
    injected = """
import os, runpy, signal, sys
from pathlib import Path
from chem_compute_ml import mlp_workflow
original = mlp_workflow.publish_new_bytes
def publish(path, payload, **kwargs):
    written = original(path, payload, **kwargs)
    if path.name.startswith(os.environ["MLP_TEST_KILL_PREFIX"]):
        os.kill(os.getpid(), signal.SIGKILL)
    return written
mlp_workflow.publish_new_bytes = publish
del sys.argv[0]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    fault = StdioServerParameters(
        command=server.command, args=["-c", injected, *server.args], cwd=server.cwd,
        env={**server.env, "MLP_TEST_KILL_PREFIX": prefix},
    )
    before = set(evidence.glob(f"{prefix}*.json"))
    async with stdio_client(fault) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        available = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "ml-train" in available.structuredContent["servers"]
        discovered = await client.call_tool(
            "chem_compute_list_tools",
            {"server": "ml-train", "tool": "ml_train_mlp", "detail": "full"},
        )
        assert discovered.structuredContent["tools"][0]["inputSchema"]["required"]
        from mcp.shared.exceptions import McpError

        with pytest.raises(McpError, match="Connection closed"):
            await client.call_tool(
                "chem_compute_call_tool",
                {
                    "server": "ml-train", "tool": "ml_train_mlp",
                    "arguments": {
                        "project_root": str(project), "output_dir": str(evidence),
                        "artifact_read_root": str(evidence), "request": request,
                    },
                },
            )
    new_checkpoints = set(evidence.glob(f"{prefix}*.json")) - before
    assert len(new_checkpoints) == 1
    checkpoint = new_checkpoints.pop()
    envelope = json.loads(checkpoint.read_bytes())
    if prefix == "mlp-training-":
        assert envelope["result"]["training_completed"]
    elif prefix == "mlp-fit-step-":
        assert envelope["operation"] == "fit_step" and envelope["update"] == 1
    else:
        assert envelope["operation"] == "fit_epoch" and envelope["epoch"] == 2
    assert not (evidence / f"mlp-fit-{envelope['request_sha256']}.json").exists()
    return checkpoint


def test_source_stdio_sevennet_training_recovery_and_feedback(tmp_path):
    pytest.importorskip("sevenn")
    project = tmp_path.resolve() / "project"
    evidence = tmp_path.resolve() / "evidence"
    project.mkdir()
    evidence.mkdir()
    args = _import(
        project, _manifest([2.23, 2.48, 2.70, 2.80, 2.59]),
        ["train", "train", "train", "validation", "test"],
        filename="sevennet-labels.json", stress=True,
    )
    asyncio.run(_sevennet_workflow(project, evidence, args))


async def _sevennet_workflow(project, evidence, import_request):
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_ml.tests._mlp_methods import method_arguments

    from mcp import ClientSession, StdioServerParameters

    # The interruption fixture injects a fault into this source server only.
    server = StdioServerParameters(
        command=sys.executable, args=[str(ROOT / "tools/mcp/chem_mcp_server.py")], cwd=ROOT,
        env={**_environment(), "CHEM_COMPUTE_PROJECT_ROOT": str(project),
             "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence.parent)},
    )
    example = method_arguments(
        "sevennet_step_checkpoint", project, evidence, evidence, skills_root=ROOT / ".codex" / "skills",
    )
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        available = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "ml-train" in available.structuredContent["servers"]
        discovery = await client.call_tool("chem_compute_list_tools", {
            "server": "ml-train", "tools": ["ml_train_mlp", "mlp_read_receipt"], "detail": "full",
        })
        schema = discovery.structuredContent["tools"][0]["inputSchema"]
        assert schema["$defs"]["FitSettings"]["properties"]["backend"]["enum"] == ["chgnet", "sevennet"]
        assert "checkpoint_every_steps" in schema["$defs"]["FitOperation"]["properties"]
        assert "ase_labels" in schema["$defs"]["FrameSet"]["properties"]

        async def call(request, *, inspect=False, **options):
            args = {**example, "request": request, **options}
            if inspect:
                args.pop("output_dir")
            response = await client.call_tool("chem_compute_call_tool", {
                "server": "ml-train", "tool": "mlp_read_receipt" if inspect else "ml_train_mlp",
                "arguments": args,
            })
            assert not response.isError, response
            assert response.structuredContent["handler_executed"]
            return response.structuredContent["result"]

        imported = await call(import_request)
        label_page = await call(
            {"operation": "inspect", "receipt": imported["receipt"], "section": "frames"},
            inspect=True,
        )
        ase_labels = _ase_partitions(project, label_page["value"]["items"])
        fit = example["request"]
        (imported_ref,) = fit["frames"]["imports"]
        imported_ref.update(imported["receipt"])
        from_ase = {**fit, "frames": {"ase_labels": ase_labels}}
        wrong = deepcopy(ase_labels)
        source = Path(wrong[0]["path"])
        invalid = project / "pressure-sign.extxyz"
        invalid.write_text(source.read_text().replace("stress=", "stress_sign=pressure_positive stress=", 1))
        checksum = hashlib.sha256(invalid.read_bytes()).hexdigest()
        wrong[0].update(path=str(invalid), sha256=checksum)
        for binding in wrong[0]["bindings"]:
            binding["source"].update(source_sha256=checksum)
        invalid_fit = await call({**fit, "frames": {"ase_labels": wrong}})
        assert invalid_fit["code"] == "extxyz_label_convention_mismatch"
        assert invalid_fit["detail"] == "stress_sign"
        incorrect = deepcopy(ase_labels)
        conflicting = project / "wrong-source.extxyz"
        conflicting.write_text(source.read_text().replace("energy=", "aimd_frame_id=other energy=", 1))
        checksum = hashlib.sha256(conflicting.read_bytes()).hexdigest()
        incorrect[0].update(path=str(conflicting), sha256=checksum)
        for binding in incorrect[0]["bindings"]:
            binding["source"].update(source_sha256=checksum)
        mismatch = await call({**fit, "frames": {"ase_labels": incorrect}})
        assert mismatch["code"] == "extxyz_label_provenance_mismatch"
        assert mismatch["detail"] == "aimd_frame_id"
        assert (await call({
            **from_ase, "frames": {"ase_labels": [{**ase_labels[0], "sha256": "a" * 64}, *ase_labels[1:]]},
        }))["code"] == "mlp_source_digest_mismatch"
        with_ase = await call(from_ase)
        assert with_ase["status"] == "ok", with_ase
        repeat_ase = await call(from_ase)
        assert repeat_ase["reused"] and repeat_ase["receipt"] == with_ase["receipt"]
        checkpoint = await _kill_after_weight_publication(
            server, project, evidence, fit, prefix="mlp-fit-step-",
        )
        checkpoint_bytes = checkpoint.read_bytes()
        pin = {"path": str(checkpoint), "sha256": hashlib.sha256(checkpoint_bytes).hexdigest()}
        assert (await call(fit, optimizer_resume={**pin, "sha256": "0" * 64}))["code"] == (
            "mlp_step_checkpoint_pin_mismatch"
        )
        foreign_labels = await call(_import(
            project, _manifest([2.24, 2.48, 2.70, 2.80, 2.59], origin="replacement"),
            ["train", "train", "train", "validation", "test"],
            filename="replacement.json", base_index=100, stress=True,
        ))
        assert (await call(
            {**fit, "frames": {"imports": [foreign_labels["receipt"]]}}, optimizer_resume=pin,
        ))["code"] == "mlp_step_checkpoint_binding_mismatch"
        later = checkpoint.with_name(checkpoint.name.replace("-0001.json", "-0002.json"))
        damaged = checkpoint_bytes[:31]
        later.write_bytes(damaged)
        try:
            assert (await call(fit))["code"] == "invalid_mlp_json"
            recovery = evidence.parent / "rollback"
            recovery.mkdir()
            rolled_back = await call(fit, output_dir=str(recovery), optimizer_resume=pin)
            assert rolled_back["status"] == "ok", rolled_back
            assert rolled_back["training_recovery"]["resumed_optimizer_steps"] == 1
            assert rolled_back["optimizer_checkpoint_io"]["checkpoints_written"] == 8
            assert rolled_back["optimizer_checkpoint_io"]["read_bytes"] == len(checkpoint_bytes)
            recovered_pin = rolled_back["optimizer_checkpoint"]
            replayed = await call(fit, output_dir=str(recovery), optimizer_resume=recovered_pin)
            assert replayed["reused"] and replayed["receipt"] == rolled_back["receipt"]
            assert later.read_bytes() == damaged
        finally:
            later.unlink()
        started = perf_counter()
        resumed = await call(fit, optimizer_resume=pin)
        resume_seconds = perf_counter() - started
        assert resumed["status"] == "ok", resumed
        assert resumed["training_recovery"]["resumed_optimizer_steps"] == 1
        recovery_io = resumed["optimizer_checkpoint_io"]
        assert recovery_io["read_bytes"] == len(checkpoint_bytes)
        assert recovery_io["checkpoints_written"] == 8
        assert resumed["optimizer_steps"] == 9
        started = perf_counter()
        continuous = await call({k: v for k, v in fit.items() if k != "checkpoint_every_steps"})
        fresh_seconds = perf_counter() - started
        assert continuous["model_sha256"] == resumed["model_sha256"]
        assert rolled_back["model_sha256"] == resumed["model_sha256"]
        assert rolled_back["epoch_weighted_mse"] == resumed["epoch_weighted_mse"]
        assert continuous["epoch_weighted_mse"] == resumed["epoch_weighted_mse"]
        assert with_ase["epoch_weighted_mse"] == resumed["epoch_weighted_mse"]
        started = perf_counter()
        repeated = await call(fit, optimizer_resume=pin)
        warm_seconds = perf_counter() - started
        assert repeated["receipt"] == resumed["receipt"] and repeated["reused"]
        print(f"SevenNet fit {fresh_seconds:.3f}s, resumed {resume_seconds:.3f}s, warm {warm_seconds:.3f}s, "
              f"step checkpoint {len(checkpoint_bytes)} B, reply {len(json.dumps(resumed))} B")

        model = {"receipt": resumed["receipt"], "model_sha256": resumed["model_sha256"]}
        peer_fit = await call({
            **fit, "settings": {**fit["settings"], "seed": 22},
        })
        peer = {"receipt": peer_fit["receipt"], "model_sha256": peer_fit["model_sha256"]}
        score = {"operation": "score", "model": model, "electronic_state": STATE,
                 "geometries": [_dynamics(model)["settings"]["geometry"]]}
        ranked = await call(score, compact=False)
        assert ranked["status"] == "ok", ranked
        outside = deepcopy(score)
        outside["geometries"][0]["positions_angstrom"][1][0] = 3.3
        unsupported = await call(outside, compact=False)
        assert unsupported["records"][0]["code"] == "neighbor_distance_outside_training_domain"
        wrong = {**model, "model_sha256": peer["model_sha256"]}
        assert (await call({**score, "model": wrong}))["code"] == "mlp_model_provenance_mismatch"

        dynamics = _dynamics(model)
        dynamics["settings"]["record_stress"] = True
        head = await call({**dynamics, "steps": 2})
        tail = await call({**dynamics, "steps": 3, "previous": head["receipt"]})
        whole = await call(dynamics)
        assert tail["status"] == whole["status"] == "ok", (tail, whole)
        assert tail["checkpoint_sha256"] == whole["checkpoint_sha256"]
        assert whole["max_nve_abs_drift_ev_per_mobile_atom"] < 1e-5
        nvt = _dynamics(model, "nvt")
        thermostat_head = await call({**nvt, "steps": 2})
        thermostat_tail = await call({**nvt, "steps": 3, "previous": thermostat_head["receipt"]})
        thermostat_whole = await call(nvt)
        assert thermostat_tail["checkpoint_sha256"] == thermostat_whole["checkpoint_sha256"]
        assert thermostat_tail["random_state"]["restored"] is True
        assert thermostat_tail["momenta_restored"] is True
        replay = await call({
            "operation": "score", "model": model, "electronic_state": STATE,
            "trajectory_frame": {"receipt": whole["receipt"], "step": 5},
        }, compact=False)
        assert replay["trajectory_frame"]["energy_delta_ev"] == pytest.approx(0, abs=1e-10)
        plan = await call({
            "operation": "plan_relabel", "segments": [whole["receipt"]],
            "comparison_models": [model, peer],
            "budget": {"max_candidates": 1, "budget": 1, "cost_per_label": 1, "cost_unit": "label"},
        }, compact=False)
        assert plan["status"] == "ok", plan
        assert plan["manifest"]["comparison"]["model_loads"] == 2
        manifest = plan["manifest"]
        feedback = await call(_import(
            project, manifest, ["train"], filename="sevennet-feedback.json",
            feedback=plan["receipt"], base_index=50, stress=True,
        ))
        assert feedback["status"] == "ok", feedback
        test = await call(_import(
            project, _manifest([2.57], origin="independent"), ["test"],
            filename="sevennet-test.json", base_index=90, stress=True,
        ))
        test_frames = {"imports": [test["receipt"]]}
        before = await call({"operation": "validate", "model": model, "frames": test_frames})
        assert before["status"] == "ok", before
        update = {
            **fit, "initial": model, "independent_holdouts": [before["receipt"]],
        }
        training = [{**imported["receipt"], "splits": ["train"]}, feedback["receipt"]]
        denied = await call({**update, "frames": {"imports": [*training, test["receipt"]]}})
        assert denied["code"] == "evaluation_overlaps_prior_dataset", denied
        fresh = await call(_import(
            project, _manifest([2.62], origin="audit"), ["test"],
            filename="sevennet-audit.json", base_index=91, stress=True,
        ))
        newer = await call({**update, "frames": {"imports": [*training, fresh["receipt"]]}})
        assert newer["status"] == "ok" and newer["model_sha256"] != model["model_sha256"], newer
        after = await call({
            "operation": "validate", "frames": test_frames,
            "model": {"receipt": newer["receipt"], "model_sha256": newer["model_sha256"]},
            "previous_evaluation": before["receipt"],
        })
        assert after["status"] == "ok", after
        assert after["scientific_qualification"] == "not_assessed"


def _ase_partitions(project, rows):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    files = []
    for split in ("train", "validation", "test"):
        labels = [row for row in rows if row["split"] == split]
        path = project / f"sevennet-{split}.extxyz"
        structures = []
        for row in labels:
            atoms, energy, forces, stress = canonical_labels(MlpLabeledFrame.model_validate(row))
            atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces, stress=stress)
            structures.append(atoms)
        write(path, structures)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        bindings = [
            {
                **{field: row[field] for field in ("frame_id", "parent_id", "trajectory_id", "split")},
                "source": {
                    **row["source"], "source_ref": path.name, "source_sha256": sha,
                    "source_frame_index": index,
                },
            }
            for index, row in enumerate(labels)
        ]
        files.append({"path": str(path), "sha256": sha, "bindings": bindings})
    return files


async def _read_large_trajectory(project, evidence, receipt, plan, tail_request, lost_tail, fit):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    # Fresh process, with no model load. The stateless offset pages bind the same receipt hash.
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / "tools/mcp/chem_mcp_server.py")],
        cwd=ROOT,
        env={
            **_environment(),
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        },
    )
    started = perf_counter()
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "ml-train" in inventory.structuredContent["servers"]
        schema = await client.call_tool(
            "chem_compute_list_tools",
            {"server": "ml-train", "tool": "mlp_read_receipt", "detail": "full"},
        )
        assert schema.structuredContent["tools"][0]["annotations"]["readOnlyHint"]
        ready = perf_counter()
        offset, steps = 0, []
        response_bytes = []
        while offset is not None:
            reply = await client.call_tool(
                "chem_compute_call_tool",
                {
                    "server": "ml-train",
                    "tool": "mlp_read_receipt",
                    "arguments": {
                        "project_root": str(project),
                        "artifact_read_root": str(evidence),
                        "request": {
                            "operation": "inspect",
                            "receipt": receipt,
                            "section": "frames",
                            "offset": offset,
                            "limit": 128,
                        },
                    },
                },
            )
            page = reply.structuredContent["result"]["value"]
            response_bytes.append(len(json.dumps(page)))
            assert page["total"] == 501 and len(page["items"]) <= 128
            steps.extend(row["step"] for row in page["items"])
            offset = page["next_offset"]
        assert steps == list(range(501))
        assert max(response_bytes) < 256_000
        print(
            f"MLP reader fresh process and discovery {ready - started:.3f}s; "
            f"501 frames in four pages {perf_counter() - ready:.3f}s, "
            f"largest page {max(response_bytes)} bytes"
        )
        async with (
            stdio_client(server) as (reader2, writer2),
            ClientSession(reader2, writer2) as other,
        ):
            await other.initialize()
            inventory = await other.call_tool("chem_compute_list_servers", {"compact": True})
            assert "ml-train" in inventory.structuredContent["servers"]
            for active in (client, other):
                listing = await active.call_tool(
                    "chem_compute_list_tools",
                    {
                        "server": "ml-train",
                        "tool": "ml_train_mlp",
                        "detail": "full",
                    },
                )
                assert listing.structuredContent["tools"][0]["inputSchema"]["$defs"][
                    "PlanOperation"
                ]
            tool_request = {
                "server": "ml-train",
                "tool": "ml_train_mlp",
                "arguments": {
                    "project_root": str(project),
                    "output_dir": str(evidence),
                    "request": plan,
                },
            }
            started = perf_counter()
            replies = await asyncio.gather(
                client.call_tool("chem_compute_call_tool", tool_request),
                other.call_tool("chem_compute_call_tool", tool_request),
            )
            results = [reply.structuredContent["result"] for reply in replies]
            assert all(result["status"] == "ok" for result in results), results
            assert results[0]["receipt"] == results[1]["receipt"]
            assert sorted(result["execution_performed"] for result in results) == [False, True]
            cold = perf_counter() - started
            started = perf_counter()
            replay = await other.call_tool("chem_compute_call_tool", tool_request)
            assert replay.structuredContent["result"]["reused"]
            counts = results[0]["manifest"]["comparison"]
            assert 0 < counts["reused_scored_candidates"] < counts["attempted_candidates"]
            assert counts["predictions_attempted"] == (
                counts["attempted_candidates"] - counts["reused_scored_candidates"]
            ) * len(counts["model_sha256"])
            print(
                f"MLP cross-process changed segment {cold:.3f}s, reuse {perf_counter() - started:.3f}s; "
                f"{counts['model_loads']} model loads and {counts['predictions_attempted']} prediction attempts"
            )
            fresh_plan = {
                **tool_request,
                "arguments": {
                    **tool_request["arguments"],
                    "compact": False,
                    "request": {
                        key: value for key, value in plan.items() if key != "reuse_scoring"
                    },
                },
            }
            started = perf_counter()
            full_reply = await client.call_tool("chem_compute_call_tool", fresh_plan)
            full = full_reply.structuredContent["result"]
            assert full["manifest"]["comparison"]["predictions_attempted"] == 8
            assert full["status"] == "ok"
            scoped = await other.call_tool(
                "chem_compute_call_tool",
                {**tool_request, "arguments": {**tool_request["arguments"], "compact": False}},
            )
            incremental = scoped.structuredContent["result"]
            assert incremental["manifest"]["frames"] == full["manifest"]["frames"]
            for result in (incremental, full):
                assert "scoring" not in result["manifest"]
            assert _stored_forces(incremental["receipt"]) == _stored_forces(full["receipt"])
            print(
                f"MLP complete plan and equality check {perf_counter() - started:.3f}s; "
                f"incremental compact {len(json.dumps(results[0]))} bytes"
            )
            source_path = Path(plan["reuse_scoring"]["path"])
            original = source_path.read_bytes()
            try:
                source_path.write_bytes(original[:-16])
                invalid = await client.call_tool("chem_compute_call_tool", tool_request)
                assert invalid.structuredContent["result"]["code"] == "mlp_source_digest_mismatch"
                fallback = await other.call_tool("chem_compute_call_tool", fresh_plan)
                assert (
                    fallback.structuredContent["result"]["manifest"]["frames"]
                    == full["manifest"]["frames"]
                )
            finally:
                source_path.write_bytes(original)
            recovered_plan = await client.call_tool("chem_compute_call_tool", tool_request)
            assert recovered_plan.structuredContent["result"]["receipt"] == results[0]["receipt"]
            output_path = Path(results[0]["receipt"]["path"])
            complete_output = output_path.read_bytes()
            try:
                output_path.write_bytes(complete_output[: len(complete_output) // 2])
                rejected_output = await other.call_tool("chem_compute_call_tool", tool_request)
                assert rejected_output.structuredContent["result"]["code"] == "invalid_mlp_json"
                assert output_path.read_bytes() == complete_output[: len(complete_output) // 2]
                cold_output = evidence / "force-plan-recovery"
                cold_output.mkdir()
                rebuilt = await client.call_tool(
                    "chem_compute_call_tool",
                    {
                        **fresh_plan,
                        "arguments": {
                            **fresh_plan["arguments"],
                            "artifact_read_root": str(evidence),
                            "output_dir": str(cold_output),
                        },
                    },
                )
                rebuilt_result = rebuilt.structuredContent["result"]
                assert rebuilt_result["status"] == "ok" and rebuilt_result["execution_performed"]
                assert _stored_forces(rebuilt_result["receipt"]) == _stored_forces(full["receipt"])
            finally:
                output_path.write_bytes(complete_output)
            recovery = {
                **tool_request,
                "arguments": {**tool_request["arguments"], "request": tail_request},
            }
            recovered_reply = await other.call_tool("chem_compute_call_tool", recovery)
            recovered = recovered_reply.structuredContent["result"]
            assert recovered["status"] == "ok" and not recovered["reused"]
            assert recovered["segment_start_step"] == 5 and recovered["completed_steps"] == 3
            assert recovered["checkpoint_sha256"] == lost_tail["checkpoint_sha256"]
            assert recovered["frames_sha256"] == lost_tail["frames_sha256"]
            replay_reply = await client.call_tool("chem_compute_call_tool", recovery)
            assert replay_reply.structuredContent["result"]["receipt"] == recovered["receipt"]
            assert replay_reply.structuredContent["result"]["reused"]
            fit_request = {
                **tool_request,
                "arguments": {**tool_request["arguments"], "request": fit},
            }
            started = perf_counter()
            replies = await asyncio.gather(
                client.call_tool("chem_compute_call_tool", fit_request),
                other.call_tool("chem_compute_call_tool", fit_request),
            )
            fits = [reply.structuredContent["result"] for reply in replies]
            assert all(row["status"] == "ok" for row in fits), fits
            assert fits[0]["receipt"] == fits[1]["receipt"]
            executions = [row for row in fits if row["execution_performed"]]
            assert len(executions) == 1
            assert executions[0]["training_frames"] == 3
            assert executions[0]["optimizer_steps"] == 3 * SETTINGS["epochs"]
            print(
                f"MLP simultaneous fine-tune {perf_counter() - started:.3f}s; "
                f"{len(executions)} actual fit, {executions[0]['optimizer_steps']} optimizer steps"
            )
            first_fit = fits[0]
            Path(first_fit["receipt"]["path"]).unlink()
            pinned = {
                **fit_request,
                "arguments": {**fit_request["arguments"], "training_checkpoint_sha256": "0" * 64},
            }
            wrong = (await other.call_tool("chem_compute_call_tool", pinned)).structuredContent[
                "result"
            ]
            assert wrong["code"] == "mlp_training_checkpoint_pin_mismatch"
            pinned["arguments"]["training_checkpoint_sha256"] = first_fit["training_receipt"][
                "sha256"
            ]
            resumed = (await other.call_tool("chem_compute_call_tool", pinned)).structuredContent[
                "result"
            ]
            assert resumed["status"] == "ok" and resumed["training_reused"]
            assert resumed["training_receipt"] == first_fit["training_receipt"]
            assert resumed["model_sha256"] == first_fit["model_sha256"]
            assert resumed["validation"]["metrics"] == first_fit["validation"]["metrics"]


def test_source_stdio_mlp_full_workflow(tmp_path):
    pytest.importorskip("chgnet")
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    request = _import(
        project,
        _md_export(project),
        ["train", "train", "test"],
        filename="labels.json",
        stress=True,
    )
    artifacts = asyncio.run(_wire_flow(project, evidence, request))
    asyncio.run(_read_large_trajectory(project, evidence, *artifacts))


def _dataset_frame(i):
    geometry = _geom(2 + i * 0.00001)
    geometry["species"] = geometry.pop("symbols")
    return {
        "frame_id": f"frame-{i}",
        "parent_id": f"parent-{i}",
        "trajectory_id": f"trajectory-{i}",
        "split": "train",
        "geometry": geometry,
        "source": {
            "evidence_kind": "synthetic",
            "source_ref": f"source-{i}",
            "source_sha256": mlp_workflow.digest(i),
            "source_frame_index": 0,
            "source_version": "analytic.v1",
            "method_ref": "harmonic",
            "energy_reference": "fixed",
            "energy_kind": "total_energy",
            "electronic_converged": True,
            "electronic_state": STATE,
        },
        "energy": 0.1,
        "energy_unit": "eV",
        "forces": [[0.2, 0, 0], [-0.2, 0, 0]],
        "force_unit": "eV/angstrom",
        "force_basis": "raw",
    }


def test_dataset_revision_large_single_label_change_and_leakage(tmp_path):
    from chem_compute_ml.mlp_dataset import (
        dataset_bucket,
        publish_dataset_shards,
        read_dataset_shards,
        revise_dataset,
        revise_published_dataset,
    )
    from chem_compute_ml.mlp_fitting_data import MlpError

    frame = _dataset_frame

    for size in (1000, 10000):
        frames = [frame(i) for i in range(size)]
        started = perf_counter()
        baseline = revise_dataset(frames, None, {}, ())
        cold = perf_counter() - started
        candidate = deepcopy(frames[size // 2])
        candidate["energy"] += 0.05
        frame_id = candidate["frame_id"]
        pin = baseline["entries"][frame_id]["label_sha256"]
        started = perf_counter()
        patched = revise_dataset([candidate], baseline, {frame_id: pin}, ())
        warm = perf_counter() - started
        assert patched["checked_labels"] == 1
        assert (
            patched["entries"][frames[-1]["frame_id"]]
            is baseline["entries"][frames[-1]["frame_id"]]
        )
        assert patched["parent_dataset_sha256"] == baseline["dataset_sha256"]
        frames[size // 2] = candidate
        assert patched["dataset_sha256"] == revise_dataset(frames, None, {}, ())["dataset_sha256"]
        assert patched["dataset_sha256"] != baseline["dataset_sha256"]
        if size == 10_000:
            extra = {"operation": "revise_dataset", "request_sha256": "0" * 64}
            started = perf_counter()
            baseline_bytes = mlp_workflow.json_bytes(
                {
                    **extra,
                    "version": mlp_workflow.VERSION,
                    "result_sha256": mlp_workflow.digest(patched),
                    "result": patched,
                }
            )
            double_encode = perf_counter() - started
            started = perf_counter()
            actual = mlp_workflow._receipt_bytes(patched, **extra)
            single_encode = perf_counter() - started
            assert actual == baseline_bytes
            print(
                f"MLP dataset publication {len(actual)} bytes, {double_encode:.4f}s to {single_encode:.4f}s"
            )
        print(
            f"MLP dataset {size} labels, cold {cold:.3f}s, one correction {warm:.3f}s, one label recalculated"
        )
    with mlp_workflow.PinnedOutputDirectory(tmp_path) as directory:
        started = perf_counter()
        refs, initial_bytes = publish_dataset_shards(baseline, directory, None, baseline["entries"])
        initial_write = perf_counter() - started
        index = {
            **{key: value for key, value in baseline.items() if key not in {"entries", "retired"}},
            "shards": refs,
        }
        started = perf_counter()
        revised_refs, changed_bytes = publish_dataset_shards(patched, directory, index, [frame_id])
        revision_write = perf_counter() - started
        changed = [bucket for bucket in refs if refs[bucket] != revised_refs[bucket]]
        assert changed == [dataset_bucket(frame_id)]
        assert changed_bytes < initial_bytes // 100
        revised_index = {**index, "shards": revised_refs}
        started = perf_counter()
        selected, read_bytes = read_dataset_shards(
            revised_index, directory, mlp_workflow._decode, frame_ids=[frame_id]
        )
        read_time = perf_counter() - started
        assert selected["entries"][frame_id]["frame"] == candidate
        assert read_bytes == changed_bytes
        original = tmp_path / f"mlp-dataset-shard-{revised_refs[changed[0]]['sha256']}.json"
        payload = original.read_bytes()
        original.write_bytes(payload[:-1])
        with pytest.raises(MlpError, match="mlp_dataset_shard_digest_mismatch"):
            read_dataset_shards(
                revised_index, directory, mlp_workflow._decode, frame_ids=[frame_id]
            )
        unaffected_id = next(
            row["frame_id"] for row in frames if dataset_bucket(row["frame_id"]) != changed[0]
        )
        with ThreadPoolExecutor(max_workers=2) as pool:

            def unaffected(ref, selected_id):
                with mlp_workflow.PinnedOutputDirectory(tmp_path) as reader:
                    return read_dataset_shards(
                        ref, reader, mlp_workflow._decode, frame_ids=[selected_id]
                    )[0]

            intact = pool.submit(unaffected, revised_index, unaffected_id)
            rolled_back = pool.submit(unaffected, index, frame_id)
            assert unaffected_id in intact.result()["entries"]
            assert rolled_back.result()["entries"][frame_id] == baseline["entries"][frame_id]
        original.write_bytes(payload)
        recovered, _ = read_dataset_shards(
            revised_index, directory, mlp_workflow._decode, frame_ids=[frame_id]
        )
        assert recovered["entries"][frame_id]["frame"] == candidate
        print(
            f"MLP sharded publication {initial_bytes} to {changed_bytes} bytes, "
            f"initial {initial_write:.4f}s, revision {revision_write:.4f}s, selected read {read_time:.4f}s"
        )
    train = {**frame(0), "metal_group": "Na", "rotation_group": "rotation"}
    holdout = {**frame(1), "split": "test", "metal_group": "Na"}
    with pytest.raises(MlpError, match="cross_split_metal_leakage"):
        revise_dataset([train, holdout], None, {}, ())
    with pytest.raises(MlpError, match="cross_split_rotation_leakage"):
        revise_dataset(
            [train, {**holdout, "metal_group": "Na-2", "rotation_group": "rotation"}],
            None,
            {},
            (),
        )
    independent = {**holdout, "metal_group": "reserved"}
    version = revise_dataset([train, independent], None, {}, ())
    changed_source = deepcopy(independent)
    changed_source["source"]["origin_trajectory_ref"] = "renamed-mother"
    with pytest.raises(MlpError, match="mlp_dataset_frame_identity_changed"):
        revise_dataset(
            [changed_source],
            version,
            {independent["frame_id"]: version["entries"][independent["frame_id"]]["label_sha256"]},
            (),
        )
    pin = version["entries"][independent["frame_id"]]["label_sha256"]
    removed = revise_dataset([], version, {independent["frame_id"]: pin}, [independent["frame_id"]])
    assert removed["withdrawn_frame_count"] == 1
    with pytest.raises(MlpError, match="cross_split_metal_leakage"):
        revise_dataset([{**frame(3), "metal_group": "reserved"}], removed, {}, ())
    same_geometry = {
        **frame(4),
        "geometry": deepcopy(train["geometry"]),
    }
    same_geometry["geometry"]["species"].reverse()
    same_geometry["geometry"]["positions_angstrom"].reverse()
    with pytest.raises(MlpError, match="mlp_dataset_duplicate_periodic_geometry"):
        revise_dataset([same_geometry], version, {}, ())
    with mlp_workflow.PinnedOutputDirectory(tmp_path) as directory:
        legacy_refs, _ = publish_dataset_shards(version, directory, None, version["entries"])
        legacy = {
            "dataset_version": "chem.compute.ml.labeled-dataset.v2",
            "dataset_sha256": version["dataset_sha256"],
            "shards": {
                bucket: {key: value for key, value in ref.items() if key != "splits"}
                for bucket, ref in legacy_refs.items()
            },
        }
        upgraded, legacy_read, _ = revise_published_dataset(
            [], legacy, {}, (), directory, mlp_workflow._decode
        )
        assert upgraded["parent_dataset_sha256"] == legacy["dataset_sha256"]
        assert upgraded["identity_index_bytes_written"] > 0
        assert legacy_read == sum(ref["bytes"] for ref in legacy_refs.values())
        assert not upgraded["changed_shards"]
        with pytest.raises(MlpError, match="cross_split_metal_leakage"):
            revise_published_dataset(
                [{**frame(3), "metal_group": "reserved"}], upgraded, {}, (),
                directory, mlp_workflow._decode,
            )
        revision, _, _ = revise_published_dataset(
            frames, None, {}, (), directory, mlp_workflow._decode
        )
        damaged_id = next(
            row["frame_id"] for row in frames if dataset_bucket(row["frame_id"]) != dataset_bucket(frame_id)
        )
        damaged_ref = revision["shards"][dataset_bucket(damaged_id)]["sha256"]
        damaged_file = tmp_path / f"mlp-dataset-shard-{damaged_ref}.json"
        old_bytes = damaged_file.read_bytes()
        damaged_file.write_bytes(old_bytes[:-1])
        changed = {**candidate, "energy": 0.25}
        changed_pin = mlp_workflow.digest(candidate)
        next_revision, read, index_read = revise_published_dataset(
            [changed], revision, {frame_id: changed_pin}, (), directory, mlp_workflow._decode
        )
        assert read == revision["shards"][dataset_bucket(frame_id)]["bytes"]
        assert index_read == next_revision["identity_index_bytes_written"] == 0
        assert next_revision["changed_shards"] == [dataset_bucket(frame_id)]
        assert next_revision["shards"][dataset_bucket(damaged_id)] == revision["shards"][dataset_bucket(damaged_id)]
        with pytest.raises(MlpError, match="mlp_dataset_shard_digest_mismatch"):
            read_dataset_shards(next_revision, directory, mlp_workflow._decode, frame_ids=[damaged_id])
        damaged_file.write_bytes(old_bytes)
        original, _ = read_dataset_shards(revision, directory, mlp_workflow._decode, frame_ids=[frame_id])
        updated, _ = read_dataset_shards(next_revision, directory, mlp_workflow._decode, frame_ids=[frame_id])
        assert original["entries"][frame_id]["frame"] == candidate
        assert updated["entries"][frame_id]["frame"] == changed
        wrong_source = {**frame(20_001), "source": frames[4]["source"]}
        with pytest.raises(MlpError, match="duplicate_source_frame"):
            revise_published_dataset(
                [wrong_source], next_revision, {}, (), directory, mlp_workflow._decode
            )
        corrected = deepcopy(changed)
        corrected["source"]["source_sha256"] = "f" * 64
        recorrected, _, _ = revise_published_dataset(
            [corrected], next_revision, {frame_id: mlp_workflow.digest(changed)}, (),
            directory, mlp_workflow._decode,
        )
        misplaced = {**frame(20_001), "source": changed["source"]}
        with pytest.raises(MlpError, match="duplicate_source_frame"):
            revise_published_dataset(
                [misplaced], recorrected, {}, (), directory, mlp_workflow._decode
            )
        print(
            f"Indexed MLP edit read {read} of {sum(ref['bytes'] for ref in revision['shards'].values())} label bytes, "
            f"wrote {next_revision['shard_bytes_written']} label bytes"
        )


def test_repartition_keeps_unchanged_neighbors_of_withdrawn_labels():
    from chem_compute_ml.mlp_dataset import _prepare_dataset_shards, dataset_bucket

    entries = {f"f{i}": {"frame": {"split": "train"}} for i in range(1024)}
    document = {"entries": entries, "retired": {}}
    refs, _ = _prepare_dataset_shards(document, None, entries)
    same_bucket = [key for key in entries if dataset_bucket(key) == dataset_bucket("f0")]
    assert len(same_bucket) > 1
    document["retired"]["f0"] = entries.pop("f0")
    revised, pending = _prepare_dataset_shards(document, {"shards": refs}, ["f0"])
    assert len(pending) == 1
    shard = json.loads(next(iter(pending.values())))
    assert set(shard["entries"]) == set(same_bucket) - {"f0"}
    assert set(shard["retired"]) == {"f0"}
    rebuilt, _ = _prepare_dataset_shards(document, None, entries.keys() | {"f0"})
    assert revised == rebuilt


def test_indexed_revision_at_100000_frames(tmp_path):
    from chem_compute_ml.mlp_dataset import read_dataset_shards, revise_published_dataset

    size = 100_000
    original = _dataset_frame(size // 2)
    candidate = {**original, "energy": 0.25}
    frame_id = candidate["frame_id"]
    decode = mlp_workflow._decode
    with mlp_workflow.PinnedOutputDirectory(tmp_path) as directory:
        started = perf_counter()
        initial, _, _ = revise_published_dataset(
            [_dataset_frame(i) for i in range(size)], None, {}, (), directory, decode
        )
        initialized = perf_counter()
        revised, read, identities = revise_published_dataset(
            [candidate], initial, {frame_id: mlp_workflow.digest(original)}, (), directory, decode
        )
        revised_at = perf_counter()
        selected, _ = read_dataset_shards(revised, directory, decode, frame_ids=[frame_id])
        assert selected["entries"][frame_id]["frame"] == candidate
        assert revised["frame_count"] == initial["frame_count"] == size
        assert revised["parent_dataset_sha256"] == initial["dataset_sha256"]
        assert len(revised["changed_shards"]) == 1
        assert read < initial["shard_bytes_written"] / 100 and identities == 0
        del selected
        baseline_started = perf_counter()
        full, full_bytes = read_dataset_shards(initial, directory, decode)
        baseline_result = mlp_workflow.digest(full["entries"][frame_id]["frame"])
        full_seconds = perf_counter() - baseline_started
        assert baseline_result == mlp_workflow.digest(original)
        assert full_bytes == initial["shard_bytes_written"]
        del full
        print(
            f"MLP {size} frames initial {(initialized - started):.3f}s, "
            f"label {initial['shard_bytes_written']} B, index {initial['identity_index_bytes_written']} B. "
            f"Correction {(revised_at - initialized):.4f}s, read {read} B, "
            f"write {revised['shard_bytes_written']} B. Previous full read {full_seconds:.3f}s."
        )


def test_calibration_group_coverage_detects_directional_noise():
    from chem_compute_ml.mlp_calibration import ForceCalibration, summarize_force_calibration
    from chem_compute_ml.mlp_fitting_data import MlpLabeledFrame, canonical_labels

    options = ForceCalibration(
        coverage=0.5,
        near_zero_ev_per_angstrom=0.01,
        force_bin_boundary_ev_per_angstrom=0.5,
        coordination_cutoff_angstrom=3,
    )
    rows = []
    for i, split in enumerate(("validation", "validation", "test", "test")):
        geometry = _geom(2.5 + 0.01 * i)
        geometry["species"] = geometry.pop("symbols")
        row = MlpLabeledFrame.model_validate(
            {
                "frame_id": str(i),
                "parent_id": str(i),
                "trajectory_id": str(i),
                "split": split,
                "geometry": geometry,
                "source": {
                    "evidence_kind": "synthetic",
                    "source_ref": str(i),
                    "source_sha256": mlp_workflow.digest(i),
                    "source_frame_index": 0,
                    "source_version": "analytic.v1",
                    "method_ref": "harmonic",
                    "energy_reference": "fixed",
                    "energy_kind": "total_energy",
                    "electronic_converged": True,
                },
                "energy": 0,
                "energy_unit": "eV",
                "forces": [[0, 0, 0], [-1, 0, 0]],
                "force_unit": "eV/angstrom",
                "force_basis": "raw",
            }
        )
        rows.append((row, canonical_labels(row)))
    exact = [{"status": "ok", "forces_ev_per_angstrom": [[0, 0, 0], [-1, 0, 0]]} for _ in rows]
    perturbed = [*exact[:-1], {"status": "ok", "forces_ev_per_angstrom": [[0, 0, 0], [0, -1, 0]]}]
    accurate = summarize_force_calibration(rows, exact, options)
    noisy = summarize_force_calibration(rows, perturbed, options)
    assert noisy["force_error_bound_ev_per_angstrom"] == 0
    assert accurate["test_coverage"] == 1 and noisy["test_coverage"] == 0.5
    chlorine = next(
        row
        for row in noisy["strata"]
        if (row["split"], row["category"], row["key"]) == ("test", "element", "Cl")
    )
    assert chlorine["mean_angle_error_degrees"] == pytest.approx(45)
    sodium = next(
        row
        for row in noisy["strata"]
        if (row["split"], row["category"], row["key"]) == ("test", "element", "Na")
    )
    assert sodium["direction_atoms"] == 0 and sodium["near_zero_reference_atoms"] == 2
    repeated = rows[1][0].model_copy(update={"geometry": rows[0][0].geometry})
    dependent = [rows[0], (repeated, canonical_labels(repeated)), *rows[2:]]
    one_geometry = summarize_force_calibration(dependent, exact, options)
    assert one_geometry["calibration_groups"] == 1
    assert one_geometry["test_groups"] == 2
    with pytest.raises(ValueError, match="mlp_calibration_cross_split_dependency"):
        changed_split = repeated.model_copy(update={"split": "test"})
        summarize_force_calibration(
            [rows[0], (changed_split, canonical_labels(changed_split)), *rows[2:]],
            exact,
            options,
        )


def test_force_page_cache_is_bounded_and_cold_reads_leave_it_untouched(tmp_path):
    cache = mlp_workflow._inspection_document
    cache.cache_clear()

    def receipt(index, batches):
        manifest = {
            "comparison": {
                "scoring_version": mlp_workflow.DISAGREEMENT_VERSION,
                "force_convention": mlp_workflow.FORCE_SCORING_CONVENTION,
                "model_sha256": list(batches),
            },
            "scoring": batches,
        }
        result = {"manifest": manifest}
        return _source(
            tmp_path / f"cached-{index}.json",
            {
                "version": mlp_workflow.VERSION,
                "operation": "plan_relabel",
                "request_sha256": f"{index:064x}",
                "result": result,
                "result_sha256": mlp_workflow.digest(result),
            },
        )

    def read_page(ref, *, cold=False, offset=0, index=None):
        start = perf_counter()
        result = mlp_workflow.inspect_mlp_workflow(
            {
                "project_root": str(tmp_path),
                "cold_read": cold,
                "scoring_index": index,
                "request": {
                    "operation": "inspect",
                    "receipt": ref,
                    "section": "scoring_forces",
                    "limit": 128,
                    "offset": offset,
                },
            },
            project=tmp_path,
        )
        assert result["status"] == "ok", result
        return result, perf_counter() - start

    def page(ref, **options):
        return read_page(ref, **options)[0]["value"]

    try:
        fixtures = [
            receipt(
                i, {"a" * 64: {"b" * 64: {"energy_ev": i, "forces_ev_per_angstrom": [[i, 0, 0]]}}}
            )
            for i in range(5)
        ]
        for ref in fixtures:
            page(ref)
        assert cache.cache_info().currsize == 4 and cache.cache_info().misses == 5
        returned = page(fixtures[-1])
        assert cache.cache_info().hits == 1
        returned["items"][0]["forces_ev_per_angstrom"][0][0] = -1
        assert page(fixtures[-1])["items"][0]["forces_ev_per_angstrom"][0][0] == 4
        page(fixtures[0])
        assert cache.cache_info().misses == 6
        before = cache.cache_info()
        page(fixtures[-1], cold=True)
        assert cache.cache_info() == before
        large_forces = [[0.12345678901234567, 0.23456789012345678, 0.34567890123456789]] * 128
        large = receipt(
            6,
            {
                f"{model:064x}": {
                    f"{geometry:064x}": {"energy_ev": 0, "forces_ev_per_angstrom": large_forces}
                    for geometry in range(64)
                }
                for model in range(4)
            },
        )
        raw = Path(large["path"]).read_bytes()
        large_doc = json.loads(raw)
        with mlp_workflow.PinnedOutputDirectory(tmp_path) as directory:
            index, written = mlp_workflow._publish_scoring_index(
                directory,
                large_doc["result"]["manifest"],
                large["sha256"],
                large_doc["request_sha256"],
            )
            assert written
        cold, cold_seconds = read_page(large, cold=True, offset=15, index=index)
        warm, warm_seconds = read_page(large, offset=15, index=index)
        direct, direct_seconds = read_page(large, cold=True, offset=15)
        assert cold["integrity_scope"] == "indexed_blocks"
        assert cold["value"] == warm["value"] == direct["value"]
        blocks = json.loads(Path(index["path"]).read_bytes())["blocks"]
        damaged = tmp_path / f"mlp-force-page-{blocks[1]}.json"
        block = damaged.read_bytes()
        try:
            damaged.write_bytes(block[:-8])
            unaffected, _ = read_page(large, index=index)
            recovered, _ = read_page(large, offset=15, index=index)
            assert unaffected["integrity_scope"] == "indexed_blocks"
            assert recovered["integrity_scope"] == "receipt_fallback"
            assert recovered["value"] == direct["value"]
        finally:
            damaged.write_bytes(block)
        print(
            f"MLP large force pages, receipt {len(raw)} bytes, reply "
            f"{len(json.dumps(direct['value']))} bytes, indexed cold {cold_seconds:.4f}s, "
            f"indexed repeat {warm_seconds:.4f}s, whole receipt {direct_seconds:.4f}s"
        )
        assert Path(large["path"]).stat().st_size > mlp_workflow.MAX_CACHED_INSPECTION_BYTES
        first = page(large)
        assert first["total"] == 256 and first["next_offset"] == 16
        assert len(first["items"]) == 16 and len(json.dumps(first)) < 160_000
        last = page(large, cold=True, offset=255)
        assert (
            last["next_offset"] is None and len(last["items"][0]["forces_ev_per_angstrom"]) == 128
        )
        assert cache.cache_info() == before
    finally:
        cache.cache_clear()


def test_generation_comparison_keeps_trajectory_regression_and_support_loss():
    base = {
        "frame_id": "first",
        "parent_id": "parent",
        "trajectory_id": "short",
        "label_sha256": "a" * 64,
        "status": "ok",
        "energy_error_ev_per_atom": -0.25,
        "force_rmse_ev_per_angstrom": 0.5,
    }
    second = {**base, "frame_id": "second", "energy_error_ev_per_atom": 0.5}
    third = {**base, "frame_id": "third", "trajectory_id": "lost"}
    lost = {
        key: value
        for key, value in third.items()
        if key
        not in {
            "energy_error_ev_per_atom",
            "force_rmse_ev_per_angstrom",
        }
    }
    lost.update(status="blocked", code="neighbor_distance_outside_training_domain")
    previous = {"model_sha256": "b" * 64, "records": [base, second, third]}
    current = [
        {**base, "energy_error_ev_per_atom": 0.5},
        {**second, "energy_error_ev_per_atom": -0.375},
        lost,
    ]
    result = _compare_generations(
        current,
        previous,
        GenerationTolerance(energy_ev_per_atom=0.03, stress_ev_per_angstrom3=0),
    )
    assert result["diagnosis"] == "regression_detected"
    assert result["common_supported_frames"] == 2 and result["regressed_trajectories"] == 2
    unsupported, short = result["trajectories"]
    assert unsupported["lost_supported_frames"] == 1
    assert short["tolerances_exceeded"] == ["energy_ev_per_atom"]
    assert short["error_changes"]["energy_error_ev_per_atom"] == {
        "pairs": 2,
        "mean_absolute_error_delta": 0.0625,
    }
    assert short["error_changes"]["stress_rmse_ev_per_angstrom3"]["pairs"] == 0
    assert result["frames"][2]["absolute_error_delta"] == {}

    partial = [{**base, "stress_rmse_ev_per_angstrom3": 0.01}, second]
    prior = {**previous, "records": partial}
    mixed = _compare_generations(partial, prior, GenerationTolerance(stress_ev_per_angstrom3=0))
    assert mixed["diagnosis"] == "incomplete_comparison"
    assert mixed["paired_frames"] == {
        "stress_ev_per_angstrom3": 1, "energy_ev_per_atom": 2, "force_ev_per_angstrom": 2
    }
    energy = _compare_generations(partial, prior, GenerationTolerance(energy_ev_per_atom=0))
    assert energy["diagnosis"] == "within_declared_tolerances"


def test_independent_receipts_in_same_directory_can_run_together(tmp_path, monkeypatch):
    from threading import Barrier

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    request = _import(tmp_path, _manifest([2.59]), ["train"], filename="labels.json")
    evidence = tmp_path / "results"
    evidence.mkdir()
    barrier = Barrier(2, timeout=2)
    perform = mlp_workflow._perform

    def overlap(*args, **kwargs):
        barrier.wait()
        return perform(*args, **kwargs)

    monkeypatch.setattr(mlp_workflow, "_perform", overlap)

    def run(reference):
        return mlp_workflow.run_mlp_workflow({
            "project_root": str(tmp_path),
            "output_dir": str(evidence),
            "request": {**request, "energy_reference": reference},
        }, project=tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run, ["first", "second"])
    assert a["status"] == b["status"] == "ok", (a, b)
    assert a["receipt"] != b["receipt"]
    assert {path.name for path in evidence.iterdir()} == {
        Path(row["receipt"]["path"]).name for row in (a, b)
    }


def test_recovery_concurrency_and_pinned_scopes(tmp_path, monkeypatch):
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    request = _import(project, _manifest([2.59]), ["train"], filename="labels.json")
    arguments = {"project_root": str(project), "output_dir": str(evidence), "request": request}
    publish = mlp_workflow.publish_new_bytes

    def fault(*args, **kwargs):
        raise OSError("injected staging fault")

    monkeypatch.setattr(mlp_workflow, "publish_new_bytes", fault)
    failed = mlp_workflow.run_mlp_workflow(arguments, project=project)
    assert failed["status"] == "failed" and list(evidence.iterdir()) == []
    monkeypatch.setattr(mlp_workflow, "publish_new_bytes", publish)

    def run():
        return mlp_workflow.run_mlp_workflow(arguments, project=project)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run) for _ in range(2)]
        a, b = [future.result() for future in futures]
    assert a["receipt"] == b["receipt"]
    assert sorted([a["files_written"], b["files_written"]]) == [False, True]
    assert len(list(evidence.iterdir())) == 1
    assert run()["reused"]
    second = {**arguments, "request": {**request, "energy_reference": "changed"}}

    def fault_after_commit(*args, **kwargs):
        publish(*args, **kwargs)
        raise OSError("injected interruption after publication")

    monkeypatch.setattr(mlp_workflow, "publish_new_bytes", fault_after_commit)
    lost_response = mlp_workflow.run_mlp_workflow(second, project=project)
    assert lost_response["status"] == "failed" and len(list(evidence.iterdir())) == 2
    monkeypatch.setattr(mlp_workflow, "publish_new_bytes", publish)
    recovered = mlp_workflow.run_mlp_workflow(second, project=project)
    assert recovered["reused"] and recovered["receipt"] != a["receipt"]
    receipt_path = Path(a["receipt"]["path"])
    receipt_path.write_text("{")
    assert run()["code"] == "invalid_mlp_json"
    assert receipt_path.read_text() == "{"
    link = tmp_path / "foreign"
    link.symlink_to(evidence, target_is_directory=True)
    assert (
        mlp_workflow.run_mlp_workflow({**arguments, "output_dir": str(link)}, project=project)[
            "status"
        ]
        != "ok"
    )


@pytest.mark.parametrize("lost_stage", ["training", "fit", "evaluate"])
def test_fitting_replay_after_lost_publication_acknowledgement(tmp_path, monkeypatch, lost_stage):
    pytest.importorskip("chgnet")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    source = _import(
        tmp_path, _manifest([2.48, 2.67]), ["train", "test"], filename="fit-input.json"
    )
    paths = {"project_root": str(tmp_path), "output_dir": str(tmp_path)}
    imported = mlp_workflow.run_mlp_workflow({**paths, "request": source}, project=tmp_path)
    assert imported["status"] == "ok", imported
    fit = {
        **paths,
        "request": {
            "operation": "fit",
            "settings": SETTINGS,
            "frames": {"imports": [imported["receipt"]]},
        },
    }
    publish = mlp_workflow.publish_new_bytes
    from chem_compute_ml import mlp_fitting

    train = mlp_fitting._train
    evaluate = mlp_fitting._evaluate
    calls = []

    def lose_ack(*args, **kwargs):
        publish(*args, **kwargs)
        if args[0].name.startswith(f"mlp-{lost_stage}-"):
            raise OSError("injected loss after receipt was committed")

    def count_training(*args, **kwargs):
        calls.append(True)
        return train(*args, **kwargs)

    monkeypatch.setattr(mlp_workflow, "publish_new_bytes", lose_ack)
    monkeypatch.setattr(mlp_fitting, "_train", count_training)
    if lost_stage == "evaluate":

        def interrupted_evaluation(*args, **kwargs):
            raise RuntimeError("injected evaluation failure")

        monkeypatch.setattr(mlp_fitting, "_evaluate", interrupted_evaluation)
    assert mlp_workflow.run_mlp_workflow(fit, project=tmp_path)["status"] == "failed"
    monkeypatch.setattr(mlp_workflow, "publish_new_bytes", publish)
    monkeypatch.setattr(mlp_fitting, "_evaluate", evaluate)
    replay = mlp_workflow.run_mlp_workflow(fit, project=tmp_path)
    assert replay["status"] == "ok" and calls == [True]
    assert replay["reused"] == (lost_stage == "fit")
    assert replay["training_reused"] == (lost_stage != "fit")
    checkpoint = Path(replay["training_receipt"]["path"]).read_bytes()
    assert hashlib.sha256(checkpoint).hexdigest() == replay["training_receipt"]["sha256"]
    assert json.loads(checkpoint)["result"]["model_sha256"] == replay["model_sha256"]
    fresh = {
        **fit,
        "request": {**fit["request"], "settings": {**SETTINGS, "seed": SETTINGS["seed"] + 1}},
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(mlp_workflow.run_mlp_workflow, fresh, project=tmp_path) for _ in range(2)
        ]
        a, b = [future.result() for future in futures]
    assert a["receipt"] == b["receipt"] and len(calls) == 2
    assert sorted([a["execution_performed"], b["execution_performed"]]) == [False, True]
    if lost_stage == "training":
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
        environment_changed = mlp_workflow.run_mlp_workflow(fit, project=tmp_path)
        assert environment_changed["status"] == "ok" and not environment_changed["training_reused"]
        assert environment_changed["receipt"] != replay["receipt"] and len(calls) == 3
        assert environment_changed["training_environment"]["device"] == "cpu"
        assert environment_changed["training_environment"]["threads"]["OPENBLAS_NUM_THREADS"] == "2"


def test_partial_aimd_import_keeps_raw_forces_and_distinct_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    manifest = _manifest([2.48, 2.54, 2.65])
    good, failed, missing = manifest["frames"]
    label = _label(good, 0)
    report = _md_bind(manifest, [label, dict(_label(failed, 1), scf_status="failed")])
    assert report["status"] == "partial"
    request = dict(
        operation="import_aimd",
        report=_source(tmp_path / "partial.json", report),
        bindings=[dict(frame_id=good["frame_id"], parent_id="parent", trajectory_id="segment",
                       split="train", electronic_state=STATE)],
        energy_reference="fixture-zero",
    )
    arguments = dict(project_root=str(tmp_path), output_dir=str(tmp_path), request=request)
    imported = mlp_workflow.run_mlp_workflow(arguments, project=tmp_path)
    assert imported["status"] == "partial"
    result = json.loads(Path(imported["receipt"]["path"]).read_bytes())["result"]
    assert result["missing_frame_ids"] == [missing["frame_id"]]
    assert [row["frame_id"] for row in result["rejected"]] == [failed["frame_id"]]
    frame, = result["frames"]
    assert frame["frame_id"] == good["frame_id"]
    assert frame["forces"] == label["forces_ev_per_angstrom"][::-1]
    assert (frame["force_basis"], frame["force_unit"]) == ("raw", "eV/angstrom")
    replay = mlp_workflow.run_mlp_workflow(arguments, project=tmp_path)
    assert replay["reused"] and replay["receipt"] == imported["receipt"]


@pytest.mark.parametrize(
    "fault,code",
    [
        ("wrong_mapping", "aimd_label_atom_mapping_invalid"),
        ("wrong_force", "aimd_label_mapped_forces_mismatch"),
        ("boolean_force", "aimd_label_invalid_force_component"),
        ("string_mapped_force", "aimd_label_invalid_force_component"),
        ("boolean_energy", "aimd_label_invalid_energy"),
        ("contradictory_scf", "aimd_label_method_or_scf_mismatch"),
        ("wrong_geometry", "aimd_label_geometry_changed"),
        ("wrong_stress_hash", "aimd_stress_source_digest_mismatch"),
        ("wrong_stress_step", "aimd_stress_source_frame_mismatch"),
        ("wrong_spin", "invalid_charge_multiplicity_for_composition"),
        ("magnetic_order", "resolved_magnetic_order_unsupported"),
        ("unknown_evidence", "aimd_label_source_unknown"),
        ("wrong_energy_unit", "aimd_label_units_mismatch"),
        ("duplicated_source", "duplicate_source_frame"),
    ],
)
def test_label_contract_failures(tmp_path, monkeypatch, fault, code):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    project, output = tmp_path / "project", tmp_path / "output"
    project.mkdir()
    output.mkdir()
    manifest = _manifest([2.51])
    frame = manifest["frames"][0]
    label = _label(frame, 100)
    accepted = {
        "frame_id": frame["frame_id"],
        "frame": frame,
        "label": label,
        "mapped_forces_ev_per_angstrom": deepcopy(label["forces_ev_per_angstrom"][::-1]),
    }
    report = {
        "schema_version": AIMD_SCHEMA,
        "energy_kind": label["energy_kind"],
        "method_ref": label["method_ref"],
        "status": "ok",
        "accepted": [accepted],
        "rejected": [],
        "missing_frame_ids": [],
        "force_units": "eV/angstrom",
        "energy_units": "eV",
    }
    binding = {
        "frame_id": frame["frame_id"],
        "parent_id": "parent",
        "trajectory_id": "trajectory",
        "split": "train",
        "electronic_state": STATE,
    }
    match fault:
        case "boolean_force":
            label["forces_ev_per_angstrom"][0][0] = True
            accepted["mapped_forces_ev_per_angstrom"][1][0] = 1.0
        case "string_mapped_force":
            vector = accepted["mapped_forces_ev_per_angstrom"][0]
            vector[0] = str(vector[0])
        case "boolean_energy":
            label["energy_ev"] = False
        case "contradictory_scf":
            label["electronic_converged"] = False
        case "wrong_mapping":
            label["source_to_label_atom_index"] = [0, 1]
        case "wrong_force":
            accepted["mapped_forces_ev_per_angstrom"][0][0] += 0.1
        case "wrong_geometry":
            label["positions_angstrom"][1][1] += 0.1
        case "wrong_stress_hash" | "wrong_stress_step":
            binding["stress"] = {
                "artifact_sha256": (
                    "0" * 64 if fault == "wrong_stress_hash" else label["artifact_sha256"]
                ),
                "label_frame_index": 1,
                "stress": [0] * 6,
                "stress_unit": "GPa",
                "stress_sign": "tensile_positive",
            }
        case "wrong_spin":
            binding["electronic_state"] = {"charge": 0, "multiplicity": 2}
        case "magnetic_order":
            binding["electronic_state"] = {**STATE, "magnetic_state": "antiferromagnetic"}
        case "unknown_evidence":
            label["source_kind"] = "unknown"
        case "wrong_energy_unit":
            report["energy_units"] = "hartree"
        case "duplicated_source":
            duplicate = _manifest([2.57])["frames"][0]
            same_source = {**_label(duplicate, 100)}
            report["accepted"].append(
                {
                    "frame_id": duplicate["frame_id"],
                    "frame": duplicate,
                    "label": same_source,
                    "mapped_forces_ev_per_angstrom": deepcopy(
                        same_source["forces_ev_per_angstrom"][::-1]
                    ),
                }
            )
    source = _source(project / "invalid-label.json", report)
    request = {
        "operation": "import_aimd",
        "report": source,
        "bindings": [{**binding, "frame_id": row["frame_id"]} for row in report["accepted"]],
        "energy_reference": "ref",
    }
    result = mlp_workflow.run_mlp_workflow(
        {"project_root": str(project), "output_dir": str(output), "request": request},
        project=project,
    )
    assert result["code"] == code
    assert list(output.iterdir()) == []
