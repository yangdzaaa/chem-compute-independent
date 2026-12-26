"""Exercise the MLP handoff with isolated native CP2K and PWscf calculations."""

import asyncio
import hashlib
import io
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from ase import units
from ase.io.extxyz import read_extxyz, write_xyz
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_md.tests.test_aimd_local_run import _absolute_segment, _engine
from packages.chem_compute_md.tests.test_aimd_mcp import _call, _ok
from packages.chem_compute_ml.tests._mlp_methods import method_arguments

from mcp import ClientSession

STATE = {"charge": 0, "multiplicity": 1}


@pytest.mark.parametrize("engine", ["cp2k", "qe"])
def test_native_aimd_static_labels_and_sevennet_feedback(tmp_path, engine):
    pytest.importorskip("sevenn")
    root = tmp_path.resolve()
    project = root / "project"
    project.mkdir()
    template = skill_example(
        "chem-md-real-compute-runbook", "md_engine_aimd_run", case="local-aimd-prepare",
        reference="cases.md",
    )
    template["project_root"] = str(project)
    protocol = template["protocol"]

    def stage(path):
        data = path.read_bytes()
        (project / path.name).write_bytes(data)
        return {"path": path.name, "sha256": hashlib.sha256(data).hexdigest()}

    if engine == "cp2k":
        exe = os.environ.get("CHEM_COMPUTE_TEST_CP2K")
        data = os.environ.get("CHEM_COMPUTE_TEST_CP2K_DATA")
        if not exe or not data:
            pytest.skip("set CHEM_COMPUTE_TEST_CP2K and CHEM_COMPUTE_TEST_CP2K_DATA")
        protocol["expected_version"] = os.environ.get("CHEM_COMPUTE_TEST_CP2K_VERSION", "7.1")
        for field, name in [("basis", "BASIS_MOLOPT"), ("potential", "GTH_POTENTIALS")]:
            protocol["method"][field] = stage(Path(data) / name)
        method_identity = protocol["method"]["potential"]["sha256"]
    else:
        exe = os.environ.get("CHEM_COMPUTE_TEST_PW_X")
        potential = os.environ.get("CHEM_COMPUTE_TEST_H_UPF")
        if not exe or not potential:
            pytest.skip("set CHEM_COMPUTE_TEST_PW_X and CHEM_COMPUTE_TEST_H_UPF")
        protocol["expected_version"] = os.environ.get("CHEM_COMPUTE_TEST_QE_VERSION", "7.6")
        upf = stage(Path(potential))
        protocol["method"] = {
            "engine": "qe", "cutoff_ry": 35, "density_cutoff_ry": 280,
            "kinds": {"H": {"mass_amu": 1.008, "potential": upf}},
        }
        method_identity = upf["sha256"]
    protocol["method_ref"] = f"{engine}-h2-{method_identity}"
    server = router_stdio_parameters(
        project, CHEM_COMPUTE_EVIDENCE_ROOT=str(root),
        PATH=str(Path(exe).parent) + os.pathsep + os.defpath,
        HWLOC_COMPONENTS="-darwin", VECLIB_MAXIMUM_THREADS="1",
    )
    asyncio.run(_exercise(server, project, root, template, engine))


async def _exercise(server, project, root, template, engine):
    started = perf_counter()
    method = template["protocol"]["method_ref"]
    output = root / "fit"
    output.mkdir()
    sample = method_arguments("native_static_label", project, root, output)
    sample_feedback = method_arguments("single_point_feedback", project, root, output)
    sample_mace = method_arguments("mace_dataset_partition", project, root)
    sample_neb = method_arguments("neb_reaction_path", project, root, output)
    sample_neb_plan = method_arguments("neb_disagreement_relabel", project, root, output)
    async with stdio_client(server) as stream, ClientSession(*stream) as client:
        await client.initialize()
        servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert {"md-engine", "md-analysis", "ml-train"} <= set(servers.structuredContent["servers"])
        discovery = await client.call_tool("chem_compute_list_tools", {
            "selections": {"md-engine": ["md_engine_aimd_run"], "md-analysis": ["md_analysis_aimd"],
                           "ml-train": ["ml_train_mlp", "mlp_read_receipt"]},
            "detail": "full",
        })
        schemas = {row["name"]: row["inputSchema"] for row in discovery.structuredContent["tools"]}
        assert len(schemas) == 4
        assert "SinglePointFeedback" in schemas["ml_train_mlp"]["$defs"]
        assert "NebOperation" in schemas["ml_train_mlp"]["$defs"]
        assert "dataset_mace_extxyz" in (
            schemas["mlp_read_receipt"]["$defs"]["InspectOperation"]["properties"]["section"]["enum"]
        )
        assert "neb_candidates" in (
            schemas["mlp_read_receipt"]["$defs"]["InspectOperation"]["properties"]["section"]["enum"]
        )

        async def ml(request, *, inspect=False):
            tool = "mlp_read_receipt" if inspect else "ml_train_mlp"
            args = {**(sample_mace if inspect else sample), "request": request}
            reply = await client.call_tool("chem_compute_call_tool", {
                "server": "ml-train", "tool": tool, "arguments": args,
            })
            assert reply.structuredContent["handler_executed"], reply.structuredContent
            return reply.structuredContent["result"]

        runs = 0

        async def calculate(run_id, task, geometry, **options):
            nonlocal runs
            ready = {**template, "protocol": {**template["protocol"], "task": task,
                                                "geometry": geometry, **options}}
            prepared = _ok(await _engine(client, ready))
            assert prepared["executable_available"], prepared
            run = _ok(await _engine(client, {
                **ready, "operation": "run", "run_id": run_id, "execute": True,
                "expected_input_sha256": prepared["input_sha256"],
            }))
            assert run["state"] == "finished" and run["exit_code"] == 0, run
            store = f"{run_id}.db"
            _ok(await _call(client, root, "ingest", execute=True, store_path=store,
                            segments=[_absolute_segment(run)]))
            runs += 1
            return store

        async def single_point(frame, name, order=(0, 1)):
            geometry = {key: frame["geometry"][key]
                        for key in ("symbols", "cell_angstrom", "positions_angstrom")}
            for key in ("symbols", "positions_angstrom"):
                geometry[key] = [geometry[key][index] for index in order]
            store = await calculate(name, "single_point", geometry)
            label = _ok(await _call(
                client, root, "label", store_path=store, detail="full", label_step=0,
                frame_id=frame["frame_id"], source_to_label_atom_index=list(order),
                energy_kind="potential_ev",
            ))
            assert label["source_kind"] == "native_output" and label["scf_status"] == "converged"
            assert np.isfinite(label["stress_ev_per_angstrom3"]).all()
            np.testing.assert_allclose(np.sum(label["forces_ev_per_angstrom"], axis=0), 0, atol=0.1)
            return label, store

        async def trajectory(name, distance, steps, split):
            geometry = deepcopy(template["protocol"]["geometry"])
            geometry["positions_angstrom"] = [[2.5, 3, 3], [2.5 + distance, 3, 3]]
            options = {}
            if engine == "qe":
                # Pin the initial state. QE's temperature-only initialization can
                # change the H2 holdout itself across invocations. Opposite
                # velocities give zero COM motion and 3/2 kBT for this pair.
                speed = float(np.sqrt(1.5 * units.kB * 80 / 1.008) * units.fs)
                options["initial_velocities_angstrom_fs"] = [[0, speed, 0], [0, -speed, 0]]
            md_store = await calculate(name, "md", geometry, steps=2,
                                       timestep_fs=0.5, temperature_k=80, **options)
            reply = await _call(
                client, root, "select", store_path=md_store, execute=True, destination=f"select-{name}",
                detail="full", options={"static_steps": steps, "static_geometry_format": engine,
                                        "converged_only": True},
            )
            assert reply["status"] == "ok", json.dumps(reply, indent=2)
            selection = reply["result"]
            labels = []
            for frame in selection["frames"]:
                _, store = await single_point(frame, f"{name}-label-{frame['step']}")
                labels.append({"frame_id": frame["frame_id"], "label_step": 0,
                               "label_store_path": store, "source_to_label_atom_index": [0, 1]})
            bound = _ok(await _call(
                client, root, "bind", store_path=md_store, execute=True, destination=f"labels-{name}",
                detail="full", selection_manifest_path=selection["manifest_path"],
                selection_manifest_sha256=selection["manifest_sha256"], method_ref=method,
                energy_kind="potential_ev", labels=labels,
                mlp_backfill={"split": split, "energy_reference": method, "require_stress_tensor": True},
            ))
            assert len(bound["accepted"]) == len(steps), bound
            return await import_report(bound, split)

        def persist(document, name):
            path = root / f"{name}-{runs}.json"
            data = json.dumps(document, allow_nan=False).encode()
            path.write_bytes(data)
            return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}

        def bind(frame, split):
            return {
                "frame_id": frame["frame_id"], "split": split, "electronic_state": STATE,
                "parent_id": frame.get("parent_id") or frame["source"]["trajectory_id"],
                "trajectory_id": frame.get("trajectory_id") or frame["source"]["trajectory_id"],
            }

        async def import_report(report, split):
            request = {
                **sample["request"],
                "report": persist(report, "report"),
                "bindings": [bind(row["frame"], split) for row in report["accepted"]],
                "energy_reference": method,
            }
            if split == "train":
                wrong = {**report, "stress_sign": "pressure_positive"}
                assert (await ml({**request, "report": persist(wrong, "wrong-sign")}))[
                    "code"
                ] == "aimd_native_stress_convention_mismatch"
                label = report["accepted"][0]["label"]
                pressure = [-x / (0.1 * units.GPa) for x in label["stress_ev_per_angstrom3"]]
                stress = {
                    "artifact_sha256": label["artifact_sha256"], "stress": pressure,
                    "stress_unit": "kbar", "stress_sign": "pressure_positive",
                }
                bindings = request["bindings"]
                matching = [{**bindings[0], "stress": stress}, *bindings[1:]]
                assert (await ml({**request, "bindings": matching}))["status"] == "ok"
                stress["stress_sign"] = "tensile_positive"
                assert (await ml({**request, "bindings": matching}))[
                    "code"
                ] == "aimd_native_stress_value_mismatch"
            result = await ml(request)
            assert result["status"] == "ok", result
            assert result["frame_order"] == "time_geometry_v1"
            page = await ml({"operation": "inspect", "receipt": result["receipt"], "section": "frames"},
                            inspect=True)
            originals = {row["frame_id"]: row["label"] for row in report["accepted"]}
            for row in page["value"]["items"]:
                original = originals[row["frame_id"]]
                assert row["source"]["evidence_kind"] == "native"
                assert row["source"]["source_sha256"] == original["artifact_sha256"]
                assert row["source"].get("upstream_force_source") == original["force_source"]
                assert row["stress"] == original["stress_ev_per_angstrom3"]
                assert row["forces"] == original["forces_ev_per_angstrom"]
            assert len(page["value"]["items"]) == len(originals)
            return result["receipt"], page["value"]["items"]

        train, rows = await trajectory("train", 0.85, [1, 2] if engine == "cp2k" else [0, 1], "train")
        test, validation_rows = await trajectory("heldout", 0.92, [1], "test")
        validation, independent_rows = await trajectory("validation", 0.78, [1], "test")
        settings = {"backend": "sevennet", "seed": 9, "epochs": 4,
                    "learning_rate": 0.006, "force_weight": 1, "stress_weight": 10,
                    "min_distance_angstrom": 0.45, "atomic_reference_ev": {"H": -13.6}}
        fit = {"operation": "fit", "frames": {"imports": [train, test]}, "settings": settings}
        model = await ml(fit)
        assert model["status"] == "ok", model
        assert model["validation"]["metrics"]["test"]["overall"]["stress_label_frames"] == 1
        model_ref = {"receipt": model["receipt"], "model_sha256": model["model_sha256"]}
        peer = await ml({**fit, "settings": {**settings, "seed": 10}})
        peer_ref = {"receipt": peer["receipt"], "model_sha256": peer["model_sha256"]}
        evaluation = await ml({"operation": "validate", "model": model_ref,
                               "frames": {"imports": [validation]}})
        assert evaluation["status"] == "ok", evaluation

        neb_settings = sample_neb["request"]["settings"]
        for endpoint in ("initial", "final"):
            for key in ("species", "pbc"):
                assert neb_settings[endpoint][key] == rows[0]["geometry"][key]
            np.testing.assert_allclose(
                neb_settings[endpoint]["cell_angstrom"], rows[0]["geometry"]["cell_angstrom"],
                rtol=0, atol=1e-5,
            )
        neb_settings.update({
            "internal_images": 2,
            "fmax_ev_per_angstrom": 1e-12,
            "max_step_angstrom": 0.01,
        })
        neb_request = {**sample_neb["request"], "model": model_ref}
        neb_full = await ml({**neb_request, "steps": 4})
        neb_first = await ml({**neb_request, "steps": 2})
        assert neb_full["status"] == "ok", neb_full
        assert neb_first["status"] == "ok", neb_first
        assert "path" not in neb_full and neb_full["path_count"] == 4
        neb_second = await ml({
            **neb_request, "steps": 2, "previous": neb_first["receipt"],
        })
        assert neb_full["status"] == neb_second["status"] == "ok", (neb_full, neb_second)
        assert neb_full["checkpoint_sha256"] == neb_second["checkpoint_sha256"]
        assert neb_full["path_sha256"] == neb_second["path_sha256"]
        assert neb_full["completed_steps"] == 4 and neb_second["completed_steps"] == 2
        neb_page = await ml({
            "operation": "inspect", "receipt": neb_second["receipt"],
            "section": "neb_candidates",
        }, inspect=True)
        assert len(neb_page["value"]["items"]) == 2

        for slot, fitted in zip(
            sample_neb_plan["request"]["comparison_models"], (model_ref, peer_ref), strict=True,
        ):
            assert slot.keys() == fitted.keys()
            slot["receipt"].update(fitted["receipt"])
            slot["model_sha256"] = fitted["model_sha256"]
        if engine == "cp2k":
            protected_band = await ml({
                **neb_request, "steps": 1,
                "settings": {**neb_request["settings"], "parent_id": independent_rows[0]["parent_id"]},
            })
            assert protected_band["status"] == "ok", protected_band
            rejected_plan = await ml({
                **sample_neb_plan["request"], "neb_paths": [protected_band["receipt"]],
                "known_labels": [validation],
            })
            assert rejected_plan["status"] == "empty", rejected_plan
            assert rejected_plan["manifest"]["excluded_protected_holdout"] == 2
            assert rejected_plan["manifest"]["comparison"]["predictions_attempted"] == 0
        neb_plan = await ml({
            **sample_neb_plan["request"],
            "neb_paths": [neb_second["receipt"]],
            "known_labels": [train, test, validation],
            "local": {"force_disagreement_ev_per_angstrom": 0, "window_steps": 1},
        })
        assert neb_plan["status"] == "ok", neb_plan
        neb_manifest = await ml({
            "operation": "inspect", "receipt": neb_plan["receipt"], "section": "manifest_frames",
        }, inspect=True)
        neb_frame = neb_manifest["value"]["items"][0]
        assert neb_frame["source"]["source_kind"] == "mlp_neb"
        assert neb_frame["time_fs"] is None and neb_frame["path_triggers"]
        assert neb_frame["force_disagreement_ev_per_angstrom"] >= 0
        neb_label, _ = await single_point(neb_frame, "neb-feedback")
        neb_feedback = await ml({
            **sample_feedback["request"],
            "energy_reference": method,
            "feedback_plan": neb_plan["receipt"],
            "bindings": [bind(neb_frame, "train")],
            "single_point_feedback": {
                **sample_feedback["request"]["single_point_feedback"], "method_ref": method,
                "labels": [persist(neb_label, "neb-feedback-label")],
            },
        })
        assert neb_feedback["status"] == "ok", neb_feedback

        geometry = deepcopy(rows[0]["geometry"])
        geometry["positions_angstrom"][1][0] += 0.045
        await _sevennet_equivariance(ml, model_ref, geometry)
        dynamics_request = {
            "operation": "dynamics", "model": model_ref, "steps": 3,
            "settings": {"trajectory_id": "sevennet-nve", "parent_id": "sevennet-h2",
                         "geometry": geometry, "electronic_state": STATE, "ensemble": "nve",
                         "timestep_fs": 0.1, "seed": 15, "initial_temperature_k": 20,
                         "record_stress": True, "candidate_stride": 1,
                         "max_active_force_ev_per_angstrom": 100,
                         "max_step_displacement_angstrom": 0.05, "max_temperature_k": 1000,
                         "max_nve_drift_ev_per_mobile_atom": 0.001},
        }
        dynamics = await ml(dynamics_request)
        assert dynamics["status"] == "ok", dynamics
        assert dynamics["frames_count"] == 4
        assert dynamics["max_nve_abs_drift_ev_per_mobile_atom"] < 0.001
        if engine == "cp2k":
            await _nvt_replay(ml, dynamics_request)
        plan = await ml({
            "operation": "plan_relabel", "segments": [dynamics["receipt"]],
            "comparison_models": [model_ref, peer_ref], "known_labels": [train, test, validation],
            "budget": {"max_candidates": 2, "budget": 2, "cost_per_label": 1, "cost_unit": "label"},
        })
        assert plan["status"] == "ok", plan
        inspected = await ml({"operation": "inspect", "receipt": plan["receipt"], "section": "manifest_frames"},
                             inspect=True)
        frame, second = inspected["value"]["items"]
        label, _ = await single_point(frame, "feedback-static", (1, 0))
        feedback_request = {
            **sample_feedback["request"],
            "energy_reference": method,
            "feedback_plan": plan["receipt"],
            "bindings": [bind(frame, "train")],
            "single_point_feedback": {
                "method_ref": method, "energy_kind": "potential_ev",
                "labels": [persist(label, "feedback")],
            },
        }
        misplaced = {**label, "source_to_label_atom_index": [0, 1]}
        fault = {
            **feedback_request,
            "single_point_feedback": {
                **feedback_request["single_point_feedback"],
                "labels": [persist(misplaced, "wrong-order")],
            },
        }
        assert (await ml(fault))["code"] == "aimd_label_geometry_changed"
        assert (await ml({
            **feedback_request, "bindings": [bind(frame, "test")],
        }))["code"] == "aimd_feedback_identity_or_training_split_mismatch"
        assert (await ml({
            **feedback_request, "single_point_feedback": {
                **feedback_request["single_point_feedback"], "method_ref": "independent-reference",
            },
        }))["code"] == "aimd_label_method_or_scf_mismatch"
        feedback = await ml(feedback_request)
        assert feedback["status"] == "partial", feedback
        assert feedback["missing_frame_ids"] == [second["frame_id"]]
        feedback_rows = await ml(
            {"operation": "inspect", "receipt": feedback["receipt"], "section": "frames"},
            inspect=True,
        )
        mapped = feedback_rows["value"]["items"][0]
        assert mapped["source"]["upstream_source_to_label_atom_index"] == [1, 0]
        assert mapped["forces"] == label["forces_ev_per_angstrom"][::-1]
        assert mapped["stress"] == label["stress_ev_per_angstrom3"]
        second_label, _ = await single_point(second, "feedback-static-next")
        previous_import = feedback["receipt"]
        feedback = await ml({
            **feedback_request,
            "bindings": [bind(second, "train")],
            "previous_import": previous_import,
            "single_point_feedback": {
                **feedback_request["single_point_feedback"],
                "labels": [persist(second_label, "feedback-next")],
            },
        })
        assert feedback["status"] == "ok" and feedback["frames_count"] == 2, feedback
        audit, _ = await trajectory("audit", 0.99, [1], "test")
        retrain = await ml({
            **fit, "initial": model_ref, "independent_holdouts": [evaluation["receipt"]],
            "frames": {"imports": [train, feedback["receipt"], neb_feedback["receipt"], audit]},
        })
        assert retrain["status"] == "ok", retrain
        replay = await ml({
            "operation": "validate",
            "model": {"receipt": retrain["receipt"], "model_sha256": retrain["model_sha256"]},
            "previous_evaluation": evaluation["receipt"], "frames": {"imports": [validation]},
            "regression_tolerance": {"force_ev_per_angstrom": 0.25},
        })
        assert replay["status"] == "ok", replay
        assert replay["evaluation_sha256"] == evaluation["evaluation_sha256"]
        assert replay["metrics"]["test"]["overall"]["evaluated"] == 1
        assert replay["generation_comparison"]["diagnosis"] == "regression_detected"
        decision = replay["generation_comparison"]["force_handoff"]
        assert decision["decision"] == "retain_previous"
        assert decision["model_sha256"] == model_ref["model_sha256"]
        assert decision["exceeded_splits"] == ["test"]
        score = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="force_handoff",
        )["request"]
        score.update(geometries=[independent_rows[0]["geometry"]], electronic_state=STATE)
        score["model"].update(model_ref, force_comparison=replay["receipt"])
        approved = await ml(score)
        assert approved["status"] == "ok", approved
        records = await ml({
            "operation": "inspect", "receipt": approved["receipt"], "section": "records",
        }, inspect=True)
        forces = np.asarray(records["value"]["items"][0]["forces_ev_per_angstrom"])
        rmse = np.sqrt(np.mean((forces - independent_rows[0]["forces"]) ** 2))
        assert rmse == pytest.approx(decision["by_split"]["test"]["previous_rmse_ev_per_angstrom"])
        score["model"].update(receipt=retrain["receipt"], model_sha256=retrain["model_sha256"])
        assert (await ml(score))["code"] == "mlp_force_handoff_model_mismatch"
        print(f"{engine}: NEB {neb_full['accepted_band_image_evaluations']} image evaluations in "
              f"{neb_full['wall_seconds']:.3f}s, final {neb_full['neb_fmax_ev_per_angstrom']:.4g} eV/Å, "
              f"holdout before/after {evaluation['metrics']['test']['overall']} / "
              f"{replay['metrics']['test']['overall']}")
        if engine == "cp2k":
            await _mace_comparison(ml, root, sample_mace, train, validation_rows, validation, evaluation)
        print(f"{engine}: {runs} native runs, complete MLP handoff {perf_counter() - started:.2f} s, "
              f"NVE drift {dynamics['max_nve_abs_drift_ev_per_mobile_atom']:.3g} eV/mobile atom")


async def _nvt_replay(ml, nve):
    settings = {
        **nve["settings"], "trajectory_id": "sevennet-nvt", "ensemble": "nvt",
        "temperature_k": 80, "friction_per_fs": 0.05, "fixed_indices": [0],
        "max_nve_drift_ev_per_mobile_atom": None,
    }
    seed_checkpoints = []
    for seed in (15, 16):
        request = {**nve, "settings": {**settings, "seed": seed}}
        whole = await ml({**request, "steps": 4})
        first = await ml({**request, "steps": 2})
        tail = await ml({**request, "steps": 2, "previous": first["receipt"]})
        assert whole["status"] == first["status"] == tail["status"] == "ok", (whole, first, tail)
        assert tail["checkpoint_sha256"] == whole["checkpoint_sha256"]
        assert tail["momenta_restored"]
        assert tail["random_state"] == {
            "algorithm": "PCG64", "restored": True, "used_for_thermostat": True,
        }
        page = await ml({
            "operation": "inspect", "receipt": tail["receipt"], "section": "frames",
        }, inspect=True)
        samples = page["value"]["items"]
        assert [row["step"] for row in samples] == [3, 4]
        for row in samples:
            assert row["momenta_ase"][0] == [0, 0, 0]
            assert len(row["stress_tensile_ev_per_angstrom3"]) == 6
        seed_checkpoints.append(whole["checkpoint_sha256"])
    assert len(set(seed_checkpoints)) == 2


async def _sevennet_equivariance(ml, model, geometry):
    angle = 0.31
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    positions = np.asarray(geometry["positions_angstrom"])
    transformed = {
        **geometry,
        "positions_angstrom": (positions[::-1] @ rotation.T).tolist(),
        "cell_angstrom": (np.asarray(geometry["cell_angstrom"]) @ rotation.T).tolist(),
    }
    request = {
        "operation": "score", "model": model, "electronic_state": STATE,
        "geometries": [geometry, transformed, geometry],
    }
    scored = await ml(request)
    assert scored["status"] == "ok", scored
    assert scored["loads"] == scored["reused_frames"] == 1
    assert scored["evaluated_frames"] == 2
    page = await ml({
        "operation": "inspect", "receipt": scored["receipt"], "section": "records",
    }, inspect=True)
    baseline, rotated, replay = page["value"]["items"]
    assert {**replay, "index": 0} == baseline
    assert rotated["energy_ev"] == pytest.approx(baseline["energy_ev"], abs=3e-6)
    np.testing.assert_allclose(
        rotated["forces_ev_per_angstrom"],
        np.asarray(baseline["forces_ev_per_angstrom"])[::-1] @ rotation.T,
        atol=3e-6,
    )
    initial_stress = voigt_6_to_full_3x3_stress(baseline["stress_ev_per_angstrom3"])
    np.testing.assert_allclose(
        voigt_6_to_full_3x3_stress(rotated["stress_ev_per_angstrom3"]),
        rotation @ initial_stress @ rotation.T,
        atol=1e-8,
    )


async def _mace_comparison(ml, root, example, train, validation_rows, test, sevennet):
    dataset = await ml({
        "operation": "revise_dataset",
        "frames": {
            "imports": [train, test],
            "inline": [{**row, "split": "validation"} for row in validation_rows],
        },
    })
    assert dataset["status"] == "ok", dataset
    work = root / "mace"
    work.mkdir()
    request = {**example["request"], "receipt": dataset["receipt"]}
    assert (await ml({**request, "dataset_split": None}, inspect=True))["code"] == "invalid_input"
    wrong = {**request, "receipt": {**dataset["receipt"], "sha256": "0" * 64}}
    assert (await ml(wrong, inspect=True))["code"] == "mlp_source_digest_mismatch"
    for split, count in (("train", 2), ("validation", 1), ("test", 1)):
        query = {**request, "dataset_split": split, "limit": 1}
        start = perf_counter()
        pages = []
        for offset in range(count):
            page = (await ml({**query, "offset": offset}, inspect=True))["value"]
            assert page["total"] == count and page["split"] == split
            assert page["next_offset"] == (offset + 1 if offset + 1 < count else None)
            assert page["missing_stress_frames"] == 0
            text = page["extxyz"]
            assert hashlib.sha256(text.encode()).hexdigest() == page["extxyz_sha256"]
            atoms = next(read_extxyz(io.StringIO(text)))
            row = (await ml(
                {**query, "offset": offset, "section": "dataset_export"}, inspect=True,
            ))["value"]["items"][0]
            assert atoms.info["label_digest"] == f"sha256:{row['label_sha256']}"
            label = row["frame"]
            assert atoms.get_chemical_symbols() == label["geometry"]["species"]
            assert atoms.info["REF_energy"] == label["energy"]
            assert atoms.info["config_weight"] == label.get("sample_weight", 1)
            np.testing.assert_allclose(atoms.arrays["REF_forces"], label["forces"], rtol=0, atol=5e-9)
            np.testing.assert_array_equal(atoms.info["REF_stress"], label["stress"])
            pages.append(page)
        cold = perf_counter() - start
        start = perf_counter()
        assert (await ml(query, inspect=True))["value"] == pages[0]
        warm = perf_counter() - start
        data = "".join(page["extxyz"] for page in pages).encode()
        (work / f"{split}.xyz").write_bytes(data)
        print(f"MACE {split}: {count} frames, {len(data)} B, prepare {cold:.3f} s, replay {warm:.3f} s")

    python = os.environ.get("CHEM_COMPUTE_TEST_MACE_PYTHON")
    if python:
        model_sha, energy, forces, stress = await asyncio.to_thread(_native_mace, python, work, sevennet)
        await _mace_serving(python, work, model_sha, energy, forces, stress)
    nequip_python = os.environ.get("CHEM_COMPUTE_TEST_NEQUIP_PYTHON")
    if nequip_python:
        weight, sha = await asyncio.to_thread(_native_nequip, nequip_python, work)
        catalog, reference = _test_model_catalog(nequip_python, weight, sha, "nequip", "deployed")
        server = router_stdio_parameters(work, CHEM_LOCAL_MODELS_CONFIG=str(catalog))
        async with stdio_client(server) as stream, ClientSession(*stream) as client:
            await client.initialize()
            await _trained_path_probe(client, work, {
                "weight_ref": reference, "expected_weight_sha256": sha,
                "species_to_type_name": {"H": "H"}, "energy_units_to_eV": 1, "length_units_to_A": 1,
            })


def _test_model_catalog(python, weight, model_sha, family, variant):
    facts = weight.parent / "handoff.json"
    facts.write_text(json.dumps({
        "environments": [{"id": "native-test", "python": python}],
        "models": [], "native_tools": [],
    }))
    reference = f"{family}/native-h2-replay"
    catalog = weight.parent / "catalog.json"
    catalog.write_text(json.dumps({
        "handoff_path": str(facts),
        "models": [{
            "weight_ref": reference, "model_id": family, "variant": variant,
            "weights_path": str(weight), "weights_sha256": model_sha,
            "python_environment": "native-test", "dtype": "float64" if family == "mace" else "float32",
            "metadata": {"implemented_species": [1], "training_scope": "h2_software_validation"},
        }],
    }))
    return catalog, reference


async def _trained_path_probe(client, work, model):
    inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
    assert "ml-train" in inventory.structuredContent["servers"]
    schema = await client.call_tool("chem_compute_list_tools", {
        "server": "ml-train", "tool": "ml_train_mlp", "detail": "full",
    })
    assert "RegisteredMlpModel" in schema.structuredContent["tools"][0]["inputSchema"]["$defs"]
    atoms = next(read_extxyz(io.StringIO((work / "test.xyz").read_text())))
    initial = {
        "species": atoms.get_chemical_symbols(), "positions_angstrom": atoms.positions.tolist(),
        "cell_angstrom": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
    }
    final = deepcopy(initial)
    final["positions_angstrom"][1][0] += 0.05
    final["positions_angstrom"][1][1] += 0.10
    result = await client.call_tool("chem_compute_call_tool", {
        "server": "ml-train", "tool": "ml_train_mlp",
        "arguments": {
            "project_root": str(work), "output_dir": str(work),
            "request": {
                "operation": "neb", "model": {**model, "min_distance_angstrom": 0.45},
                "steps": 1,
                "settings": {
                    "initial": initial, "final": final, "trajectory_id": "fitted-h2-path",
                    "parent_id": "fitted-h2-train-replay", "internal_images": 2,
                    "fixed_indices": [0], "electronic_state": STATE, "fmax_ev_per_angstrom": 1e-6,
                },
            },
        },
    })
    value = result.structuredContent["result"]
    assert value["status"] == "ok" and value["completed_steps"] == 1, value
    assert value["model_identity"]["weights_sha256"] == model["expected_weight_sha256"]
    assert value["calculator_evaluations"] == 6
    print(f"{model['weight_ref']}: trained NEB {value['wall_seconds']:.3f}s, "
          f"{value['calculator_evaluations']} image evaluations")


async def _mace_serving(python, work, model_sha, energy, forces, stress):
    source = work / "probe.xyz"
    catalog, reference = _test_model_catalog(python, work / "h2.model", model_sha, "mace", "generic")
    server = router_stdio_parameters(work, CHEM_LOCAL_MODELS_CONFIG=str(catalog))
    async with stdio_client(server) as stream, ClientSession(*stream) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "mlip" in inventory.structuredContent["servers"]
        schema = await client.call_tool("chem_compute_list_tools", {
            "server": "mlip", "tool": "mlip_score_structure", "detail": "full",
        })
        assert "expected_weight_sha256" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]
        args = {
            "project_root": str(work), "structure": str(source), "execution_site": "local",
            "weight_ref": reference, "dry_run": False, "device": "cpu", "threads": 1,
            "record_stress": True, "expected_weight_sha256": model_sha,
            "frame_range": {"offset": 0, "limit": 1},
        }

        async def score(**options):
            start = perf_counter()
            reply = await client.call_tool("chem_compute_call_tool", {
                "server": "mlip", "tool": "mlip_score_structure", "arguments": {**args, **options},
            })
            assert reply.structuredContent["handler_executed"], reply.structuredContent
            return reply.structuredContent["result"], perf_counter() - start

        wrong, _ = await score(expected_weight_sha256="0" * 64)
        assert wrong["status"] == "failed", wrong
        assert "selected_weight_fingerprint_mismatch" in wrong["blockers"]
        cpu, elapsed = await score()
        assert cpu["status"] == "ok", cpu
        row = cpu["records"][0]
        assert row["energy_ev"] == pytest.approx(energy, abs=1e-10)
        np.testing.assert_allclose(row["forces_ev_per_angstrom"], forces, rtol=0, atol=5e-9)
        np.testing.assert_allclose(row["stress_tensile_ev_per_angstrom3"], stress, rtol=0, atol=1e-10)
        print(f"MACE CPU deployed {elapsed:.3f}s, load {cpu['model_load_seconds']:.3f}s, "
              f"RSS {cpu['worker_peak_rss_bytes']} B, reply {len(json.dumps(cpu))} B")
        await _trained_path_probe(client, work, {
            "weight_ref": reference, "expected_weight_sha256": model_sha,
        })
        if os.environ.get("CHEM_COMPUTE_TEST_CPU_ONLY") == "1":
            return
        native, _ = await score(device="mps", dtype="float32")
        if native["status"] != "ok":
            error = native["worker_error"]["error"]
            if error == "local_mlip_mps_device_unavailable":
                return
            pytest.fail(str(native))
        assert native["device"] == "mps"
        np.testing.assert_allclose(
            native["records"][0]["stress_tensile_ev_per_angstrom3"], stress, rtol=0, atol=2e-7,
        )
        mixed, elapsed = await score(device="mps", dtype="float32", mps_fallback=True)
        assert mixed["status"] == "ok", mixed
        assert mixed["device"] == mixed["requested_device"] == "mps"
        assert mixed["runtime_resources"]["environment"]["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
        assert mixed["runtime_resources"]["mace_node_energy_dtype"] == "float32"
        accelerated = mixed["records"][0]
        assert accelerated["energy_ev"] == pytest.approx(energy, abs=5e-5)
        np.testing.assert_allclose(accelerated["forces_ev_per_angstrom"], forces, rtol=0, atol=2e-5)
        np.testing.assert_allclose(
            accelerated["stress_tensile_ev_per_angstrom3"], stress, rtol=0, atol=2e-7,
        )
        print(f"MACE MPS with fallback allowed {elapsed:.3f}s, load {mixed['model_load_seconds']:.3f}s, "
              f"RSS {mixed['worker_peak_rss_bytes']} B, |dE|={abs(accelerated['energy_ev'] - energy):.3g} eV")


def _native_mace(python, work, sevennet):
    train_time = _run_native(
        python, work, "-m",
        "mace.cli.run_train", "--name=h2", "--train_file=train.xyz", "--valid_file=validation.xyz",
        "--device=cpu", "--seed=9", "--max_num_epochs=4", "--batch_size=1",
        "--valid_batch_size=1", "--num_interactions=1", "--hidden_irreps=4x0e", "--max_ell=1",
        "--r_max=3", "--E0s={1: -13.6}", "--loss=stress", "--energy_weight=1",
        "--forces_weight=1", "--stress_weight=10", "--energy_key=REF_energy",
        "--forces_key=REF_forces", "--stress_key=REF_stress",
    )
    model = work / "h2.model"
    model_data = model.read_bytes()
    model_sha = hashlib.sha256(model_data).hexdigest()
    label = next(read_extxyz(io.StringIO((work / "test.xyz").read_text())))
    baseline = label.copy()
    baseline.info.clear()
    checks = [baseline]
    h = 2e-4
    for sign in (-1, 1):
        moved = baseline.copy()
        moved.positions[1, 0] += sign * h
        checks.append(moved)
    for sign in (-1, 1):
        strained = baseline.copy()
        strained.set_cell(baseline.cell * (1 + sign * h), scale_atoms=True)
        checks.append(strained)
    with (work / "probe.xyz").open("w") as stream:
        write_xyz(stream, checks)
    # This file came from the isolated, synchronous training process above.
    assert hashlib.sha256(model.read_bytes()).hexdigest() == model_sha
    inference_time = _run_native(
        python, work, "-m",
        "mace.cli.eval_configs", "--device=cpu", "--batch_size=1", "--compute_stress",
        "--configs=probe.xyz", "--model=h2.model", "--output=predictions.xyz",
    )
    predictions = list(read_extxyz(io.StringIO((work / "predictions.xyz").read_text()), slice(None)))
    assert len(predictions) == 5
    energies = [atoms.info["MACE_energy"] for atoms in predictions]
    forces = predictions[0].arrays["MACE_forces"]
    stress = np.asarray(predictions[0].info["MACE_stress"]).reshape(3, 3)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-8)
    np.testing.assert_allclose(forces[1, 0], -(energies[2] - energies[1]) / (2 * h), atol=1e-5)
    np.testing.assert_allclose(
        np.trace(stress), (energies[4] - energies[3]) / (2 * h * label.get_volume()), atol=1e-6,
    )
    mace = (
        abs(energies[0] - label.info["REF_energy"]) / len(label),
        np.sqrt(np.mean((forces - label.arrays["REF_forces"]) ** 2)),
        np.sqrt(np.mean((full_3x3_to_voigt_6_stress(stress) - label.info["REF_stress"]) ** 2)),
    )
    assert np.isfinite(mace).all()
    metrics = sevennet["metrics"]["test"]["overall"]
    print(f"MACE {model_sha[:12]} {len(model_data)} model bytes; "
          f"train {train_time:.2f} s; reload+score five {inference_time:.2f} s; "
          f"test E/F/S error {mace}; SevenNet {metrics}")
    return model_sha, energies[0], forces, full_3x3_to_voigt_6_stress(stress)


def _run_native(python, work, *args):
    started = perf_counter()
    result = subprocess.run(
        [python, *args], cwd=work, capture_output=True, text=True, timeout=100,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
             "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"[-14000:]
    return perf_counter() - started


def _native_nequip(python, work):
    key_map = {"REF_energy": "total_energy", "REF_forces": "forces", "REF_stress": "stress"}
    training = work / "nequip"
    training.mkdir()
    config = {
        "root": str(training), "run_name": "h2", "device": "cpu",
        "seed": 9, "dataset_seed": 9, "model_dtype": "float32", "default_dtype": "float32",
        "allow_tf32": False, "chemical_symbols": ["H"], "r_max": 3.0, "l_max": 1,
        "parity": True, "num_layers": 1, "num_features": 4, "num_basis": 4,
        "invariant_layers": 1, "invariant_neurons": 8, "avg_num_neighbors": 1.0,
        "model_builders": ["SimpleIrrepsConfig", "EnergyModel", "PerSpeciesRescale", "StressForceOutput"],
        "per_species_rescale_shifts": [-13.6],
        "dataset": "ase", "dataset_file_name": str(work / "train.xyz"), "dataset_key_mapping": key_map,
        "validation_dataset": "ase", "validation_dataset_file_name": str(work / "validation.xyz"),
        "validation_dataset_key_mapping": key_map,
        "loss_coeffs": {"total_energy": 1.0, "forces": 1.0, "stress": 10.0},
        "n_train": 2, "n_val": 1, "max_epochs": 4, "learning_rate": 0.005,
        "batch_size": 1, "validation_batch_size": 1,
    }
    (training / "config.yaml").write_text(json.dumps(config))
    train = _run_native(python, training, "-m", "nequip.scripts.train", "config.yaml")
    deploy = _run_native(
        python, training, "-m", "nequip.scripts.deploy", "build", "--train-dir", "h2", "h2-deployed.pth",
    )
    weight = training / "h2-deployed.pth"
    weight_sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    reload = _run_native(
        python, training,
        "-c",
        """
import hashlib, json, sys
from pathlib import Path
from ase.io import read
from nequip.ase import NequIPCalculator

weight, source = map(Path, sys.argv[1:3])
assert hashlib.sha256(weight.read_bytes()).hexdigest() == sys.argv[3]
atoms = read(source)
atoms.calc = NequIPCalculator.from_deployed_model(
    weight, device="cpu", species_to_type_name={"H": "H"},
)
Path("score.json").write_text(json.dumps({
    "energy": float(atoms.get_potential_energy()),
    "forces": atoms.get_forces(apply_constraint=False).tolist(),
    "stress": atoms.get_stress().tolist(),
}, allow_nan=False))
""",
        str(weight), str(work / "test.xyz"), weight_sha,
    )
    pred = json.loads((training / "score.json").read_bytes())
    label = next(read_extxyz(io.StringIO((work / "test.xyz").read_text())))
    forces = np.asarray(pred["forces"])
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-6)
    errors = (
        abs(pred["energy"] - label.info["REF_energy"]) / len(label),
        np.sqrt(np.mean((forces - label.arrays["REF_forces"]) ** 2)),
        np.sqrt(np.mean((pred["stress"] - label.info["REF_stress"]) ** 2)),
    )
    assert np.isfinite(errors).all()
    print(f"NequIP {weight_sha[:12]} train {train:.2f} s, deploy {deploy:.2f} s, "
          f"reload {reload:.2f} s, test E/F/S error {errors}")
    return weight, weight_sha
