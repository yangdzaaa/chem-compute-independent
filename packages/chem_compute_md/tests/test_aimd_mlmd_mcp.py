"""Exercise native MLMD samples, periodic contacts and mapped static backfill."""

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from ase import units
from ase.calculators.lj import LennardJones
from ase.io import read
from chem_compute_ml.mlp_dynamics import DynamicsRequest, _run_segment, trajectory_segment_extxyz
from chem_compute_ml.mlp_fitting_data import labeled_frames_from_extxyz
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import TOOL, _call, _ok, _router


def _samples(paths):
    request = DynamicsRequest(
        trajectory_id="surface-contact", parent_id="site", ensemble="nve",
        geometry=dict(
            species=["H", "Pt", "H", "O"],
            positions_angstrom=[[3, 2, 3], [0, 0, 0], [5, 4, 4], [7.92, 0, 0]],
            cell_angstrom=np.diag([10, 10, 10]).tolist(), pbc=[True] * 3,
        ),
        timestep_fs=1, seed=17, fixed_indices=[1],
        initial_momenta_ase=[[0, 0, 0]] * 3 + [[0.01 * 15.999 / units.fs, 0, 0]],
        sample_stride=2, candidate_stride=2, max_active_force_ev_per_angstrom=10,
        max_step_displacement_angstrom=0.2, max_temperature_k=4000,
        max_nve_drift_ev_per_mobile_atom=0.01,
    )
    result = {}
    for path in paths:
        result = _run_segment(
            request, LennardJones(epsilon=1e-5), "a" * 64, {"ase": "fixture"},
            ("synthetic",), 7, result.get("checkpoint"), result.get("checkpoint_sha256"), 0,
        )
        assert result["status"] == "ok"
        path.write_text(trajectory_segment_extxyz(result))
    return result


def _static(tmp_path, poscar):
    atoms = read(poscar, format="vasp")
    assert atoms.get_chemical_symbols() == ["Pt", "O", "H", "H"]
    labels = "".join(f"<rc><c>{s}</c></rc>" for s in atoms.get_chemical_symbols())

    def rows(data):
        return "".join(f"<v>{x} {y} {z}</v>" for x, y, z in data)

    coords = atoms.get_scaled_positions()
    coords[1, 0] -= 1  # same oxygen in the adjacent periodic image
    forces = np.arange(12).reshape((4, 3)) / 10
    (tmp_path / "static.xml").write_text(f"""<modeling>
<atominfo><array name="atoms"><set>{labels}</set></array></atominfo>
<incar><i name="IBRION">-1</i></incar><calculation>
<energy><i name="e_fr_energy">-2</i></energy>
<scstep><energy><i name="e_fr_energy">-2</i></energy></scstep>
<structure><crystal><varray name="basis">{rows(atoms.cell)}</varray></crystal>
<varray name="positions">{rows(coords)}</varray></structure>
<varray name="forces">{rows(forces)}</varray></calculation></modeling>""")
    (tmp_path / "static.OUTCAR").write_text(
        "Iteration 1(1)\naborting loop because EDIFF is reached\nfree energy TOTEN = -2\n"
    )
    return forces


def test_mlmd_contact_relabels_only_the_verified_static_geometry(tmp_path):
    def example(case):
        return skill_example("chem-md-real-compute-runbook", TOOL, case=case) | {
            "project_root": str(tmp_path)
        }

    ingest, select = example("mlmd-selection-ingest"), example("mlmd-contact-vasp")
    segments = ingest["request"]["segments"]
    paths = [tmp_path / spec["path"] for spec in segments]
    second = _samples(paths)
    store = ingest["request"]["store_path"]

    async def exercise():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert "mlmd_extxyz" in str(schema.structuredContent)

            async def submit(args):
                response = await client.call_tool(
                    "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=args)
                )
                return _ok(response.structuredContent)

            initial = await submit(ingest)
            assert initial["frame_count"] == 8 and not initial["discontinuities"]
            assert (await submit(ingest))["normalized_source_frames_read"] == 0
            info = _ok(await _call(client, tmp_path, "inspect", store_path=store))
            origin = info["segments"]["items"][1]["companions"]["mlmd"]
            assert origin["model_sha256"] == second["model_sha256"]
            assert origin["fixed_indices"] == [1] and not origin["checkpoint_chain_verified"]
            mother = _ok(await _call(client, tmp_path, "frame", store_path=store, step=0))
            assert mother["velocities_angstrom_per_fs"][3][0] == pytest.approx(0.01)
            assert mother["scf"] == "unknown" and mother["forces_ev_per_angstrom"] is None
            assert "mlp_energy_ev" in mother["thermo"] and "potential_ev" not in mother["thermo"]
            chosen = await submit(select)
            assert chosen["selected_frame_count"] == 1
            assert chosen["mlmd"]["potential_energy_origin"] == "model_prediction_not_dft"
            frame = json.loads(Path(chosen["manifest_path"]).read_text())["frames"][0]
            assert frame["step"] == frame["time_fs"] == 10
            assert frame["source"]["segment"] == frame["source"]["source_frame"] == 1
            assert frame["pair_event"]["second_atom_image_shift"] == [-1, 0, 0]
            assert frame["geometry"]["pbc"] == [True] * 3
            static = frame["static_geometry"]
            mapping = static["source_to_label_atom_index"]
            assert mapping == [2, 0, 3, 1]
            assert static["label_to_source_atom_index"] == [1, 3, 0, 2]
            forces = _static(tmp_path, tmp_path / "contact-static" / static["filename"])
            _ok(await _call(
                client, tmp_path, "ingest", store_path="static.db", execute=True,
                segments=[dict(format="vasprun_xml", path="static.xml", log_path="static.OUTCAR",
                               source_kind="synthetic", task_ref="static", method_ref="pbe",
                               expected_last_step=1)],
            ))

            async def bind(indices, **changes):
                return await _call(
                    client, tmp_path, "bind", store_path=store,
                    selection_manifest_path="contact-static/manifest.json",
                    selection_manifest_sha256=chosen["manifest_sha256"],
                    method_ref="pbe", energy_kind="electronic_free_energy_ev",
                    labels=[dict(frame_id=frame["frame_id"], label_step=1,
                                 source_to_label_atom_index=indices, label_store_path="static.db")],
                    **changes,
                )

            wrong = await bind([3, 0, 2, 1])  # same elements, exchanged hydrogens
            assert "changed geometry" in wrong["result"]["rejected"][0]["reason"]
            good = _ok(await bind(
                mapping, execute=True, destination="backfill",
                mlp_backfill=dict(split="train", energy_reference="synthetic-static"),
            ))
            name = good["accepted"][0]["filename"]
            binding = good["mlp_bindings"][name]
            trained = labeled_frames_from_extxyz(
                (tmp_path / "backfill" / name).read_text(), binding["source"]["source_sha256"],
                [binding],
            )[0]
            assert trained["energy"] == -2
            assert np.asarray(trained["forces"]) == pytest.approx(forces[mapping])
            assert trained["trajectory_id"] == "surface-contact"

    asyncio.run(exercise())


def test_mlmd_gap_is_not_a_contact_or_a_single_point(tmp_path):
    from chem_compute_md.aimd_sampling_export import (
        aimd_dft_label_from_store,
        export_aimd_frames,
    )
    from chem_compute_md.aimd_trajectory import ingest_aimd_trajectory

    def request(case):
        return skill_example("chem-md-real-compute-runbook", TOOL, case=case)["request"]

    segments = request("mlmd-selection-ingest")["segments"]
    paths = [tmp_path / spec["path"] for spec in segments]
    second = _samples(paths)
    first, last = [spec | {"path": str(path)} for spec, path in zip(segments, paths, strict=True)]
    original = paths[1].read_text()
    samples = original.splitlines(keepends=True)
    store = tmp_path / "contact.db"
    # Drop step 8. At step 10 the pair is close, but there is no contiguous
    # observation of the transition from outside to inside.
    paths[1].write_text("".join(samples[6:]))
    result = ingest_aimd_trajectory(store, [first, last])
    assert result["frame_count"] == 7 and result["discontinuities"] == 1
    options = request("mlmd-contact-vasp")["options"]
    selection = export_aimd_frames(store, options, destination=tmp_path / "gap")
    assert selection["pair_event_count"] == 0 and not selection["frames"]
    for invalid in (["H", "Pt"], ["O", "H", "Pt", "H"]):
        with pytest.raises(ValueError, match="each selected element"):
            export_aimd_frames(
                store, options | {"vasp_species_order": invalid}, destination=tmp_path / "bad"
            )
    paths[1].write_text("".join(samples[:6]))
    single = tmp_path / "one.db"
    assert ingest_aimd_trajectory(single, [last | {"expected_last_step": 8}])["frame_count"] == 1
    with pytest.raises(ValueError, match="single-point"):
        aimd_dft_label_from_store(
            single, 8, "a" * 64, energy_kind="potential_ev",
            source_to_label_atom_index=[0, 1, 2, 3],
        )

    for index, (broken, reason) in enumerate((
        (original.replace("time_fs=8.0", "time_fs=0.008"), "integration clock"),
        (original.replace("a" * 64, "b" * 64), "MLMD model"),
        (original.replace("parent_id=site", "parent_id=another"), "MLMD model"),
        (original.replace("trajectory_id=surface-contact", "trajectory_id=other"), "trajectory_id"),
        (trajectory_segment_extxyz(second, candidates_only=True), "complete unlabeled"),
        ("".join(samples[:-1]), "incomplete MLMD"),
    )):
        paths[1].write_text(broken)
        status = ingest_aimd_trajectory(tmp_path / f"broken-{index}.db", [first, last])
        assert status["status"] == "partial" and status["frame_count"] == 4
        assert reason in status["error"]["message"]
