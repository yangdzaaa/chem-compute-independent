"""Source stdio MCP workflow and handoff to the MLP reader."""

import asyncio
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from math import pi, sin
from pathlib import Path

import pytest
from ase.io import read
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import router_stdio_parameters

from mcp import ClientSession

CELL = [[6, 0, 0], [1.5, 5, 0], [0, 0, 6]]
TOOL = "md_analysis_aimd"


@asynccontextmanager
async def _router(project):
    server = router_stdio_parameters(project, PYTHONDONTWRITEBYTECODE="1")
    async with stdio_client(server) as stream, ClientSession(*stream) as client:
        await client.initialize()
        yield client


async def _call(client, project, operation, *, execute=False, **args):
    response = await client.call_tool(
        "chem_compute_call_tool",
        dict(
            server="md-analysis",
            tool=TOOL,
            arguments=dict(
                project_root=str(project),
                execute=execute,
                request=dict(operation=operation, **args),
            ),
        ),
    )
    return response.structuredContent


def _cp2k(path, steps):
    with path.open("w") as target:
        for index in steps:
            target.write(f"1\ni = {index}, time = {index}, E = -2\nH 3 0 0\n")


def _vasp(project, *, name="label", fraction=0.5):
    xml = project / f"{name}.xml"
    outcar = project / f"{name}.OUTCAR"
    basis = "".join(f"<v>{' '.join(map(str, row))}</v>" for row in CELL)
    xml.write_text(f"""<modeling>
<atominfo><array name="atoms"><set><rc><c>H</c></rc></set></array></atominfo>
<incar><i name="IBRION">-1</i></incar>
<calculation>
<energy><i name="e_fr_energy">-2</i></energy>
<scstep><energy><i name="e_fr_energy">-2</i></energy></scstep>
<structure><crystal><varray name="basis">{basis}</varray></crystal>
<varray name="positions"><v>{fraction} 0 0</v></varray></structure>
<varray name="forces"><v>0.1 -0.2 0.3</v></varray>
<varray name="stress"><v>10 1 2</v><v>1 20 3</v><v>2 3 30</v></varray>
</calculation>
</modeling>""")
    outcar.write_text(
        "Iteration 1(1)\naborting loop because EDIFF is reached\nfree energy TOTEN = -2\n"
    )
    return dict(
        format="vasprun_xml",
        path=xml.name,
        log_path=outcar.name,
        task_ref="dft-task-1" if name == "label" else f"dft-{name}",
        method_ref="vasp-pbe-v1",
        source_kind="synthetic",
        expected_last_step=1,
    )


def _segment(path, *, last, **updates):
    return dict(
        format="cp2k_xyz",
        path=path.name,
        expected_last_step=last,
        fixed_cell_angstrom=CELL,
        task_ref="aimd-task",
        method_ref="cp2k-pbe-v1",
        source_kind="synthetic",
        **updates,
    )


def _ok(response):
    assert response["status"] == "ok", response
    return response["result"]


def test_native_label_rejects_corrupt_or_concatenated_evidence(tmp_path):
    async def run():
        async with _router(tmp_path) as client:
            spec = _vasp(tmp_path)
            path = tmp_path / spec["log_path"]
            original = path.read_text()
            for suffix in (
                "free energy TOTEN = -2E*** eV\n",
                "free energy TOTEN = -2 hartree\n",
                "vasp.6.4.1\n",
                "Iteration 1(1)\n",
            ):
                path.write_text(original + suffix)
                rejected = await _call(
                    client, tmp_path, "ingest", execute=True, store_path="label.db", segments=[spec]
                )
                assert rejected["result"]["status"] == "failed", rejected
                assert rejected["result"]["frame_count"] == 0
                assert Path(rejected["result"]["error"]["path"]).name == path.name
            path.write_text(original)
            _ok(await _call(
                client, tmp_path, "ingest", execute=True, store_path="label.db", segments=[spec]
            ))
            assert _ok(await _call(client, tmp_path, "frame", store_path="label.db", step=1))[
                "scf"
            ] == "converged"
            # Model a sealed index from before the native log checks. The source
            # bytes have not changed, so comparing hashes alone misses this case.
            with sqlite3.connect(tmp_path / "label.db") as db:
                db.execute(
                    "UPDATE segments SET audit=json_set(audit, '$.parser_version', ?)",
                    ("chem.compute.md.aimd-trajectory.v1",),
                )
            db.close()
            ingest = dict(execute=True, store_path="label.db", segments=[spec])
            legacy = _ok(await _call(client, tmp_path, "ingest", **ingest))
            assert legacy["parser_refresh_from_segment"] == 0
            assert legacy["normalized_source_frames_read"] == 0
            label = dict(
                store_path="label.db", frame_id="a" * 64, label_step=1,
                energy_kind="electronic_free_energy_ev", source_to_label_atom_index=[0],
            )
            stale = await _call(client, tmp_path, "label", **label)
            assert "replace_changed_suffix" in stale["result"]["message"]
            refreshed = _ok(await _call(
                client, tmp_path, "ingest", **ingest, replace_changed_suffix=True
            ))
            assert refreshed["normalized_source_frames_read"] == 1
            assert "parser_refresh_from_segment" not in refreshed
            _ok(await _call(client, tmp_path, "label", **label))
            reused = _ok(await _call(
                client, tmp_path, "ingest", **ingest, replace_changed_suffix=True
            ))
            assert reused["normalized_source_frames_read"] == 0

    asyncio.run(run())


def test_standalone_label_and_bind_require_same_calculation_mode(tmp_path):
    async def run():
        async with _router(tmp_path) as client:
            for mode in ("0", "2"):
                segment = _vasp(tmp_path, name=f"moving-{mode}")
                xml = tmp_path / segment["path"]
                xml.write_text(xml.read_text().replace(">-1</i>", f">{mode}</i>"))
                store = f"moving-{mode}.db"
                _ok(await _call(
                    client, tmp_path, "ingest", execute=True, store_path=store, segments=[segment]
                ))
                frame = _ok(await _call(client, tmp_path, "frame", store_path=store, step=1))
                assert frame["scf"] == "converged"
                result = await _call(
                    client, tmp_path, "label", store_path=store, frame_id="a" * 64,
                    label_step=1, energy_kind="electronic_free_energy_ev",
                    source_to_label_atom_index=[0],
                )
                assert result["status"] != "ok"
                assert "single-point" in result["result"]["message"]

    asyncio.run(run())


def test_aimd_tool_selection_to_mlp_and_project_scope(tmp_path):
    from chem_compute_ml.mlp_fitting_data import MlpError, labeled_frames_from_extxyz

    project = (tmp_path / "project").resolve()
    project.mkdir()
    outside = tmp_path / "outside.xyz"
    first, restart = project / "first.xyz", project / "restart.xyz"
    _cp2k(first, [0, 1, 2])
    _cp2k(restart, [0, 2])
    _cp2k(outside, [0])
    (project / "link.xyz").symlink_to(outside)
    label_segment = _vasp(project)
    segments = [
        _segment(first, last=2, trajectory_id="mother-1"),
        _segment(restart, last=2, step_offset=2, time_offset_fs=2, trajectory_id="mother-1"),
    ]

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", detail="full", tool=TOOL)
            )
            description = schema.structuredContent["tools"][0]["inputSchema"]
            assert set(description["properties"]["request"]["discriminator"]["mapping"]) == {
                "ingest",
                "inspect",
                "inspect_engine_run",
                "frame",
                "analyze",
                "bias_evidence",
                "integrate_blue_moon",
                "ipi_centroid",
                "vibrations",
                "compare_vibrations",
                "displacement",
                "export_window",
                "select",
                "label",
                "bind",
            }
            assert description["$defs"]["Segment"]["additionalProperties"] is False
            assert "velocity_unit" in description["$defs"]["Segment"]["properties"]
            assert "pair_event" in description["$defs"]["SelectionOptions"]["properties"]
            assert "check_integrity" in description["$defs"]["Inspect"]["properties"]

            denied = await _call(client, project, "ingest", store_path="run.db", segments=segments)
            assert denied["status"] != "ok"
            assert not (project / "run.db").exists()
            for path in ("link.xyz", "../outside.xyz", str(outside)):
                denied = await _call(
                    client,
                    project,
                    "ingest",
                    store_path="run.db",
                    execute=True,
                    segments=[dict(segments[0], path=path)],
                )
                assert denied["status"] != "ok", denied
                assert not (project / "run.db").exists()

            cold = _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="run.db",
                    execute=True,
                    segments=segments[:1],
                )
            )
            increment = _ok(
                await _call(
                    client, project, "ingest", store_path="run.db", execute=True, segments=segments
                )
            )
            warm = _ok(
                await _call(
                    client, project, "ingest", store_path="run.db", execute=True, segments=segments
                )
            )
            assert cold["committed_segments_added"] == 1
            assert increment["cached_segments"] == 1
            assert (
                warm["cached_segments"],
                warm["files_written"],
                warm["frame_count"],
                warm["discontinuities"],
            ) == (2, False, 4, 1)
            page = _ok(
                await _call(
                    client,
                    project,
                    "inspect",
                    store_path="run.db",
                    segment_limit=1,
                    segment_offset=1,
                )
            )
            assert page["segments"]["items"][0]["overlap_frames"] == 1
            assert page["segments"]["items"][0]["source"]["time_offset_fs"] == 2
            frame = _ok(
                await _call(client, project, "frame", store_path="run.db", step=4, atom_limit=1)
            )
            assert (frame["scf"], frame["time_fs"], frame["units"]["positions"]) == (
                "unknown",
                4,
                "angstrom",
            )
            assert frame["native_step"] == 2
            absent = await _call(client, project, "frame", store_path="run.db", step=3)
            assert absent["status"] != "ok"
            summary = _ok(await _call(client, project, "analyze", store_path="run.db"))
            detail = _ok(
                await _call(client, project, "analyze", store_path="run.db", detail="full")
            )
            assert summary["source_segment_count"] == 2 and "source_segments" not in summary
            assert len(detail["source_segments"]) == 2
            selected = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="run.db",
                    destination="selected",
                    options={"minimum_spacing_fs": 1},
                    execute=True,
                )
            )
            assert selected["files_written"] and selected["selected_frame_count"] == 1
            assert "geometry" not in selected["frames"][0]
            duplicate = await _call(
                client,
                project,
                "select",
                store_path="run.db",
                destination="selected",
                options={"minimum_spacing_fs": 1},
                execute=True,
            )
            assert duplicate["status"] != "ok"
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="label.db",
                    execute=True,
                    segments=[label_segment],
                )
            )
            frame_id = selected["frames"][0]["frame_id"]
            raw_label = _ok(
                await _call(
                    client,
                    project,
                    "label",
                    store_path="label.db",
                    frame_id=frame_id,
                    label_step=1,
                    energy_kind="electronic_free_energy_ev",
                    source_to_label_atom_index=[0],
                    detail="full",
                )
            )
            assert raw_label["scf_status"] == "converged"
            spec = dict(
                store_path="run.db",
                selection_manifest_path="selected/manifest.json",
                selection_manifest_sha256=selected["manifest_sha256"],
                method_ref="vasp-pbe-v1",
                energy_kind="electronic_free_energy_ev",
            )
            loc = dict(
                frame_id=frame_id,
                label_step=1,
                label_store_path="label.db",
                expected_artifact_sha256=raw_label["artifact_sha256"],
            )
            bad = await _call(
                client,
                project,
                "bind",
                **spec,
                labels=[dict(loc, source_to_label_atom_index=[1])],
            )
            assert bad["result"]["rejected"][0]["reason"].endswith("permutation")
            wrong_source = await _call(
                client,
                project,
                "bind",
                **spec,
                labels=[
                    dict(loc, expected_artifact_sha256="0" * 64, source_to_label_atom_index=[0])
                ],
            )
            assert "artifact hash differs" in wrong_source["result"]["rejected"][0]["reason"]
            label_hashes = {
                role: receipt["sha256"] for role, receipt in raw_label["artifact_refs"].items()
            }
            wrong_side_file = await _call(
                client,
                project,
                "bind",
                **spec,
                labels=[
                    dict(
                        loc,
                        source_to_label_atom_index=[0],
                        expected_artifact_hashes=label_hashes | {"log_path": "0" * 64},
                    )
                ],
            )
            assert "artifact manifest differs" in wrong_side_file["result"]["rejected"][0]["reason"]
            trained = _ok(
                await _call(
                    client,
                    project,
                    "bind",
                    **spec,
                    labels=[
                        dict(
                            loc,
                            source_to_label_atom_index=[0],
                            expected_artifact_hashes=label_hashes,
                        )
                    ],
                    mlp_backfill={
                        "split": "train",
                        "energy_reference": "vasp-electronic-free-energy",
                    },
                    destination="training",
                    execute=True,
                )
            )
            accepted = trained["accepted"][0]
            filename = accepted["filename"]
            assert trained["accepted_count"] == 1
            binding = trained["mlp_bindings"][filename]
            source = binding["source"]
            assert binding["trajectory_id"] == "mother-1"
            trained_text = (project / "training" / filename).read_text()
            loaded = labeled_frames_from_extxyz(trained_text, source["source_sha256"], [binding])
            for replacement in (
                {"frame_id": "other-frame"},
                {"split": "test"},
                {"trajectory_id": "other-mother"},
                {"source": {**source, "energy_reference": "other-reference"}},
                {"source": {**source, "method_ref": "other-method"}},
                {"source": {**source, "energy_kind": "total_energy"}},
                {"source": {**source, "evidence_kind": "native"}},
            ):
                with pytest.raises(MlpError, match="extxyz_label_provenance_mismatch"):
                    labeled_frames_from_extxyz(
                        trained_text, source["source_sha256"], [binding | replacement]
                    )
            assert loaded[0]["energy"] == -2
            assert loaded[0]["forces"] == [[0.1, -0.2, 0.3]]
            assert loaded[0]["stress_sign"] == "tensile_positive"
            assert loaded[0]["stress"][3] == pytest.approx(-0.3 / 160.21766208)
            from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

            example = skill_example("chem-md-real-compute-runbook", TOOL, case="feedback")
            request = example["request"]
            assert request["operation"] == "select"
            assert not example.get("execute")
            example["project_root"] = str(project)
            feedback = request["feedback"]
            feedback["selection_manifest_sha256"] = selected["manifest_sha256"]
            feedback["training_manifest_sha256"] = trained["manifest_sha256"]
            reply = await client.call_tool(
                "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=example)
            )
            next_batch = _ok(reply.structuredContent)
            assert next_batch["selected_frame_count"] == 2
            assert next_batch["feedback"]["accepted_count"] == 1
            assert next_batch["omitted"]["feedback_previously_sampled"] == 1
            assert selected["frames"][0]["step"] not in {
                frame["step"] for frame in next_batch["frames"]
            }
            bad_feedback = await _call(
                client,
                project,
                "select",
                store_path="run.db",
                options=request["options"],
                feedback=dict(feedback, split="test"),
            )
            assert "feedback split disagrees" in bad_feedback["result"]["message"]
            accepted_retry = await _call(
                client,
                project,
                "select",
                store_path="run.db",
                options=request["options"],
                feedback=dict(feedback, retry_steps=[selected["frames"][0]["step"]]),
            )
            assert "without accepted labels" in accepted_retry["result"]["message"]
            second = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="run.db",
                    options=request["options"],
                    feedback=feedback,
                    destination="selected-2",
                    execute=True,
                )
            )
            successful, failed = second["frames"]
            waiting = await _call(
                client,
                project,
                "bind",
                **(
                    spec
                    | dict(
                        selection_manifest_path="selected-2/manifest.json",
                        selection_manifest_sha256=second["manifest_sha256"],
                    )
                ),
                labels=[
                    dict(loc, frame_id=successful["frame_id"], source_to_label_atom_index=[0]),
                    dict(
                        loc,
                        frame_id=failed["frame_id"],
                        source_to_label_atom_index=[0],
                        label_store_path="not-collected.db",
                    ),
                ],
            )
            assert waiting["status"] == "partial"
            assert waiting["result"]["accepted_count"] == 1
            assert waiting["result"]["rejected"][0]["frame_id"] == failed["frame_id"]
            wrong_method = _vasp(project, name="wrong-method")
            wrong_method["method_ref"] = "vasp-other-method"
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="wrong-method.db",
                    segments=[wrong_method],
                    execute=True,
                )
            )
            second_bind = await _call(
                client,
                project,
                "bind",
                **(
                    spec
                    | dict(
                        selection_manifest_path="selected-2/manifest.json",
                        selection_manifest_sha256=second["manifest_sha256"],
                    )
                ),
                labels=[
                    dict(loc, frame_id=successful["frame_id"], source_to_label_atom_index=[0]),
                    dict(
                        loc,
                        frame_id=failed["frame_id"],
                        source_to_label_atom_index=[0],
                        label_store_path="wrong-method.db",
                        expected_artifact_sha256=None,
                    ),
                ],
                mlp_backfill=dict(
                    split="train",
                    energy_reference="vasp-electronic-free-energy",
                    previous_manifest_path="training/manifest.json",
                    previous_manifest_sha256=trained["manifest_sha256"],
                ),
                destination="training-2",
                execute=True,
            )
            assert second_bind["status"] == "partial"
            second_training = second_bind["result"]
            assert second_training["accepted_count"] == 1
            assert second_training["rejected"][0]["frame_id"] == failed["frame_id"]
            assert "method or energy convention" in second_training["rejected"][0]["reason"]
            assert not (project / "training-2" / failed["filename"]).exists()
            alternate = project / "coordinate-copy.xyz"
            alternate.write_bytes(first.read_bytes())
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="copied.db",
                    execute=True,
                    segments=[dict(segments[0], path=alternate.name), segments[1]],
                )
            )
            still_pinned = dict(
                selection_manifest_path="selected-2/manifest.json",
                selection_manifest_sha256=second["manifest_sha256"],
                training_manifest_path="training-2/manifest.json",
                training_manifest_sha256=second_training["manifest_sha256"],
                split="train",
                retry_steps=[failed["step"]],
            )
            drifted = await _call(
                client,
                project,
                "select",
                store_path="copied.db",
                options=request["options"],
                feedback=still_pinned,
            )
            assert "feedback frame source changed" in drifted["result"]["message"]
            copied_selection = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="copied.db",
                    destination="copied-selection",
                    options=request["options"],
                    execute=True,
                )
            )
            copied_bind = await _call(
                client,
                project,
                "bind",
                **(
                    spec
                    | dict(
                        store_path="copied.db",
                        selection_manifest_path="copied-selection/manifest.json",
                        selection_manifest_sha256=copied_selection["manifest_sha256"],
                    )
                ),
                labels=[
                    dict(
                        loc,
                        frame_id=copied_selection["frames"][0]["frame_id"],
                        source_to_label_atom_index=[0],
                    )
                ],
                mlp_backfill=dict(
                    split="train",
                    energy_reference="vasp-electronic-free-energy",
                    previous_manifest_path="training-2/manifest.json",
                    previous_manifest_sha256=second_training["manifest_sha256"],
                ),
            )
            assert "accepted MLP frame source changed" in copied_bind["result"]["message"]
            retry = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="feedback-disagreement"
            )
            retry["project_root"] = str(project)
            retry_input = retry["request"]["feedback"]
            retry_input.update(
                selection_manifest_sha256=second["manifest_sha256"],
                training_manifest_sha256=second_training["manifest_sha256"],
                retry_steps=[failed["step"]],
            )
            score = retry_input["force_disagreement"]["scores"][0]

            async def submit_retry():
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=retry),
                    )
                ).structuredContent

            score["step"] = successful["step"]
            denied = await submit_retry()
            assert "scores require explicit retry steps" in denied["result"]["message"]
            assert not (project / "selected-3").exists()
            score["step"] = failed["step"]
            third = _ok(await submit_retry())
            assert third["feedback"]["force_disagreement"]["unit"] == "eV/angstrom"
            scored = next(row for row in third["frames"] if row["step"] == failed["step"])
            assert scored["force_disagreement_ev_per_angstrom"] == 0.25
            assert third["feedback"]["selected_retry_steps"] == [failed["step"]]
            assert third["feedback"]["retry_evidence"] == [
                dict(
                    step=failed["step"],
                    frame_id=failed["frame_id"],
                    status="rejected",
                    reason=second_training["rejected"][0]["reason"],
                )
            ]
            drifted_label = _vasp(project, name="drifted-label")
            drifted_label["task_ref"] = label_segment["task_ref"]
            revised_xml = project / drifted_label["path"]
            revised_xml.write_text(revised_xml.read_text().replace("0.1 -0.2 0.3", "0.4 -0.2 0.3"))
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="drifted-label.db",
                    segments=[drifted_label],
                    execute=True,
                )
            )
            drifted_input = spec | dict(
                selection_manifest_path="selected-3/manifest.json",
                selection_manifest_sha256=third["manifest_sha256"],
            )
            previous_binding = dict(
                split="train",
                energy_reference="vasp-electronic-free-energy",
                previous_manifest_path="training-2/manifest.json",
                previous_manifest_sha256=second_training["manifest_sha256"],
            )
            drifted_bind = await _call(
                client,
                project,
                "bind",
                **drifted_input,
                labels=[
                    dict(
                        loc,
                        frame_id=failed["frame_id"],
                        label_store_path="drifted-label.db",
                        source_to_label_atom_index=[0],
                        expected_artifact_sha256=None,
                    )
                ],
                mlp_backfill=previous_binding,
            )
            assert (
                "DFT task source artifacts changed"
                in drifted_bind["result"]["rejected"][0]["reason"]
            )
            third_bind = await _call(
                client,
                project,
                "bind",
                **(
                    spec
                    | dict(
                        selection_manifest_path="selected-3/manifest.json",
                        selection_manifest_sha256=third["manifest_sha256"],
                    )
                ),
                labels=[dict(loc, frame_id=failed["frame_id"], source_to_label_atom_index=[0])],
                mlp_backfill=dict(
                    split="train",
                    energy_reference="vasp-electronic-free-energy",
                    previous_manifest_path="training-2/manifest.json",
                    previous_manifest_sha256=second_training["manifest_sha256"],
                ),
                destination="training-3",
                execute=True,
            )
            third_training = third_bind["result"]
            assert third_training["accepted_count"] == 1
            repair_example = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="single-label-repair"
            )
            repair_example["project_root"] = str(project)
            payload = repair_example["request"]
            payload["selection_manifest_sha256"] = second["manifest_sha256"]
            payload["labels"][0]["frame_id"] = failed["frame_id"]
            payload["mlp_backfill"]["previous_manifest_sha256"] = second_training["manifest_sha256"]
            payload["mlp_backfill"]["reuse_frame_ids"] = [successful["frame_id"]]

            async def repair_one():
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=repair_example),
                    )
                ).structuredContent

            original = project / "training-2" / successful["filename"]
            contents = original.read_text()
            original.write_text(contents + "\n")
            bad_reuse = await repair_one()
            assert "reused binding artifact hash differs" in bad_reuse["result"]["message"]
            assert not (project / "single-label-repair").exists()
            original.write_text(contents)
            stress_check = payload["labels"][0]["expected_stress"]
            tensile = stress_check["tensor_ev_per_angstrom3"]
            stress_check["tensor_ev_per_angstrom3"] = [-component for component in tensile]
            repair_example["execute"] = False
            payload["destination"] = None
            bad_stress = await repair_one()
            assert bad_stress["status"] == "partial"
            assert bad_stress["result"]["accepted_count"] == 0
            assert (
                "expected tensile-positive tensor" in bad_stress["result"]["rejected"][0]["reason"]
            )
            stress_check["tensor_ev_per_angstrom3"] = tensile
            repair_example["execute"] = True
            payload["destination"] = "single-label-repair"
            repaired = _ok(await repair_one())
            assert repaired["label_stores_read"] == 1
            assert repaired["accepted_count"] == len(repaired["reused_labels"]) == 1
            reused = repaired["reused_labels"][0]
            assert Path(reused["path"]) == original
            assert reused["frame_id"] == successful["frame_id"]
            assert not (project / "single-label-repair" / successful["filename"]).exists()
            recycled = labeled_frames_from_extxyz(
                contents, reused["binding"]["source"]["source_sha256"], [reused["binding"]]
            )
            assert recycled[0]["split"] == "train"
            scalar_only = _vasp(project, name="scalar-only")
            xml = project / scalar_only["path"]
            contents_without_stress = xml.read_text().replace(
                '<varray name="stress"><v>10 1 2</v><v>1 20 3</v><v>2 3 30</v></varray>', ""
            )
            xml.write_text(contents_without_stress)
            scalar = project / "scalar.csv"
            scalar.write_text("step,time_fs,pressure\n1,0,2\n")
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="scalar.db",
                    execute=True,
                    segments=[
                        dict(
                            scalar_only,
                            pressure_path=scalar.name,
                            pressure_unit="GPa",
                            pressure_kind="hydrostatic_stress",
                        )
                    ],
                )
            )
            missing_stress = await _call(
                client,
                project,
                "bind",
                **(
                    spec
                    | dict(
                        selection_manifest_path="selected-2/manifest.json",
                        selection_manifest_sha256=second["manifest_sha256"],
                    )
                ),
                labels=[
                    dict(
                        loc,
                        frame_id=failed["frame_id"],
                        label_store_path="scalar.db",
                        source_to_label_atom_index=[0],
                        expected_artifact_sha256=None,
                    )
                ],
                mlp_backfill=dict(
                    split="train",
                    energy_reference="vasp-electronic-free-energy",
                    require_stress_tensor=True,
                ),
            )
            assert missing_stress["result"]["accepted_count"] == 0
            assert "tensor stress evidence" in missing_stress["result"]["rejected"][0]["reason"]
            carry = skill_example("chem-md-real-compute-runbook", TOOL, case="carry-forward-labels")
            carry["project_root"] = str(project)
            carry_request = carry["request"]
            carry_request["selection_manifest_sha256"] = second["manifest_sha256"]
            carry_backfill = carry_request["mlp_backfill"]
            carry_backfill["previous_manifest_sha256"] = repaired["manifest_sha256"]
            carry_backfill["reuse_frame_ids"] = [successful["frame_id"], failed["frame_id"]]

            async def carry_labels(**overrides):
                args = carry | {"request": carry_request | overrides}
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=args),
                    )
                ).structuredContent

            failed_path = project / "single-label-repair" / failed["filename"]
            failed_contents = failed_path.read_text()
            failed_path.write_text(failed_contents.replace("-2.0", "-3.0", 1) + "\n")
            denied = await carry_labels()
            assert "reused binding artifact hash differs" in denied["result"]["message"]
            assert not (project / "carried-labels").exists()
            failed_path.write_text(failed_contents)
            for change, reason in (
                ({"split": "test"}, "mother or split"),
                ({"energy_reference": "different-reference"}, "reference or method"),
                ({"reuse_frame_ids": [successful["frame_id"]] * 2}, "distinct frame IDs"),
            ):
                denied = await carry_labels(mlp_backfill=carry_backfill | change)
                assert reason in denied["result"]["message"]
                assert not (project / "carried-labels").exists()
            carried = _ok(await carry_labels())
            assert carried["label_stores_read"] == carried["accepted_count"] == 0
            sources = {}
            for item in carried["reused_labels"]:
                readback = labeled_frames_from_extxyz(
                    Path(item["path"]).read_text(),
                    item["binding"]["source"]["source_sha256"],
                    [item["binding"]],
                )[0]
                assert readback["trajectory_id"] == "mother-1" and readback["split"] == "train"
                assert readback["frame_id"] == item["frame_id"]
                sources[item["frame_id"]] = item["manifest_sha256"]
            assert sources == {
                successful["frame_id"]: second_training["manifest_sha256"],
                failed["frame_id"]: repaired["manifest_sha256"],
            }
            correction = _vasp(project, name="corrected-dft")
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="corrected.db",
                    execute=True,
                    segments=[correction],
                )
            )
            withdraw = carry_backfill | dict(
                previous_manifest_path="carried-labels/manifest.json",
                previous_manifest_sha256=carried["manifest_sha256"],
                reuse_frame_ids=[successful["frame_id"]],
                retract_frame_ids=[failed["frame_id"]],
            )
            replacement = dict(
                frame_id=failed["frame_id"],
                label_store_path="label.db",
                label_step=1,
                source_to_label_atom_index=[0],
            )
            reply = await carry_labels(
                destination="corrected", mlp_backfill=withdraw, labels=[replacement]
            )
            assert "DFT task was withdrawn" in reply["result"]["message"]
            assert not (project / "corrected").exists()
            result = _ok(
                await carry_labels(
                    destination="corrected",
                    mlp_backfill=withdraw,
                    labels=[replacement | {"label_store_path": "corrected.db"}],
                )
            )
            assert result["retracted_frame_ids"] == [failed["frame_id"]]
            assert result["label_stores_read"] == 1
            for item in result["reused_labels"]:
                assert item["frame_id"] == successful["frame_id"]
            binding = result["mlp_bindings"][failed["filename"]]
            reloaded = labeled_frames_from_extxyz(
                (project / "corrected" / failed["filename"]).read_text(),
                binding["source"]["source_sha256"],
                [binding],
            )
            assert reloaded[0]["split"] == "train"
            assert reloaded[0]["frame_id"] == failed["frame_id"]
            removed = await carry_labels(
                destination="withdrawn",
                mlp_backfill=withdraw,
            )
            assert removed["status"] == "partial"
            withdrawn = removed["result"]
            assert withdrawn["retracted_frame_ids"] == [failed["frame_id"]]
            assert withdrawn["label_stores_read"] == 0
            assert (project / "carried-labels" / "manifest.json").is_file()
            prior_feedback = dict(
                selection_manifest_path="selected-2/manifest.json",
                selection_manifest_sha256=second["manifest_sha256"],
                training_manifest_path="carried-labels/manifest.json",
                training_manifest_sha256=carried["manifest_sha256"],
                split="train",
            )
            paging = dict(
                store_path="run.db",
                options=dict(minimum_spacing_fs=1, max_frames=1),
                frame_page={"limit": 1},
            )
            cached_before = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    execute=True,
                    cache_selection=True,
                    feedback=prior_feedback,
                    **paging,
                )
            )
            revised_feedback = prior_feedback | dict(
                training_manifest_path="withdrawn/manifest.json",
                training_manifest_sha256=withdrawn["manifest_sha256"],
                retry_steps=[failed["step"]],
            )
            rejected_pin = await _call(
                client,
                project,
                "select",
                feedback=revised_feedback,
                expected_evidence_sha256=cached_before["evidence_sha256"],
                **paging,
            )
            assert "evidence changed" in rejected_pin["result"]["message"]
            retry = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="retry-only-selection"
            ) | {"project_root": str(project)}
            retry["request"]["feedback"].update(revised_feedback)
            response = await client.call_tool(
                "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=retry)
            )
            next_batch = _ok(response.structuredContent)
            assert next_batch["feedback"]["retry_evidence"][0]["status"] == "retracted"
            assert next_batch["candidate_rows_scanned"] == 1
            assert [frame["step"] for frame in next_batch["frames"]] == [failed["step"]]
            paging["options"] = retry["request"]["options"]
            reopened = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    feedback=revised_feedback,
                    expected_evidence_sha256=next_batch["evidence_sha256"],
                    **paging,
                )
            )
            assert (
                reopened["selection_cache"] == "hit" and reopened["frames"] == next_batch["frames"]
            )
            for folder, receipt, row in (
                ("training-2", second_training, successful),
                ("training-3", third_training, failed),
            ):
                item = receipt["mlp_bindings"][row["filename"]]
                readback = labeled_frames_from_extxyz(
                    (project / folder / row["filename"]).read_text(),
                    item["source"]["source_sha256"],
                    [item],
                )
                assert (
                    readback[0]["trajectory_id"] == "mother-1" and readback[0]["split"] == "train"
                )
                assert readback[0]["frame_id"] == row["frame_id"]
            for split, reason in (
                ("test", "different MLP split"),
                ("train", "previous MLP iteration"),
            ):
                refused = await _call(
                    client,
                    project,
                    "bind",
                    **spec,
                    labels=[dict(loc, source_to_label_atom_index=[0])],
                    mlp_backfill=dict(
                        split=split,
                        energy_reference="vasp-electronic-free-energy",
                        previous_manifest_path="training/manifest.json",
                        previous_manifest_sha256=trained["manifest_sha256"],
                    ),
                )
                assert reason in refused["result"]["rejected"][0]["reason"]
            for variant in ("renamed", "reencoded", "independent"):
                mother = f"{variant}-mother"
                path = project / f"{mother}.xyz"
                contents = first.read_bytes()
                if variant == "reencoded":
                    contents = contents.replace(b"H 3 0 0", b"H 3.0000 0 0")
                elif variant == "independent":
                    contents = contents.replace(b"H 3 0 0", b"H 2.4 0 0")
                path.write_bytes(contents)
                cache = f"{mother}.db"
                origin = _segment(path, last=2, trajectory_id=mother)
                if variant == "independent":
                    origin["task_ref"] = "independent-aimd-task"
                _ok(
                    await _call(
                        client,
                        project,
                        "ingest",
                        execute=True,
                        store_path=cache,
                        segments=[origin],
                    )
                )
                batch = _ok(
                    await _call(
                        client,
                        project,
                        "select",
                        execute=True,
                        store_path=cache,
                        destination=mother,
                        options=dict(first_step=0, last_step=0, minimum_spacing_fs=1, max_frames=1),
                    )
                )
                frame = batch["frames"][0]
                assert frame["time_fs"] == 0
                label_cache = loc["label_store_path"]
                if variant == "independent":
                    label_cache = "independent-label.db"
                    label = _vasp(project, name="independent-label", fraction=0.4)
                    _ok(
                        await _call(
                            client,
                            project,
                            "ingest",
                            execute=True,
                            store_path=label_cache,
                            segments=[label],
                        )
                    )
                handoff = await _call(
                    client,
                    project,
                    "bind",
                    execute=True,
                    destination=f"{mother}-training",
                    **(
                        spec
                        | dict(
                            store_path=cache,
                            selection_manifest_path=f"{mother}/manifest.json",
                            selection_manifest_sha256=batch["manifest_sha256"],
                        )
                    ),
                    labels=[
                        dict(
                            loc,
                            frame_id=frame["frame_id"],
                            label_store_path=label_cache,
                            source_to_label_atom_index=[0],
                            expected_artifact_sha256=None,
                        )
                    ],
                    mlp_backfill=dict(
                        split="test",
                        energy_reference="vasp-electronic-free-energy",
                        previous_manifest_path="training-3/manifest.json",
                        previous_manifest_sha256=third_training["manifest_sha256"],
                    ),
                )
                artifact = project / f"{mother}-training" / frame["filename"]
                if variant != "independent":
                    assert handoff["status"] == "partial"
                    evidence = "coordinate artifact" if variant == "renamed" else "source task"
                    assert (
                        f"{evidence} already belongs" in handoff["result"]["rejected"][0]["reason"]
                    )
                    assert not artifact.exists()
                else:
                    result = _ok(handoff)
                    item = result["mlp_bindings"][frame["filename"]]
                    row = labeled_frames_from_extxyz(
                        artifact.read_text(), item["source"]["source_sha256"], [item]
                    )[0]
                    assert row["trajectory_id"] == mother and row["split"] == "test"
            with pytest.raises(MlpError, match="extxyz_digest_mismatch"):
                labeled_frames_from_extxyz(trained_text + "\n", source["source_sha256"], [binding])
            unlabeled = (project / "selected" / filename).read_text()
            digest = hashlib.sha256(unlabeled.encode()).hexdigest()
            with pytest.raises(MlpError, match="extxyz_energy_or_raw_forces_missing"):
                labeled_frames_from_extxyz(
                    unlabeled,
                    digest,
                    [dict(binding, source=dict(source, source_sha256=digest))],
                )
            tampered = project / "tampered.json"
            document = json.loads((project / "selected" / "manifest.json").read_bytes())
            document["frames"][0]["filename"] = "../outside.xyz"
            tampered.write_text(json.dumps(document))
            denied = await _call(
                client,
                project,
                "bind",
                **(
                    spec
                    | dict(
                        selection_manifest_path=tampered.name,
                        selection_manifest_sha256=hashlib.sha256(tampered.read_bytes()).hexdigest(),
                    )
                ),
                labels=[dict(loc, source_to_label_atom_index=[0])],
                destination="tampered-output",
                execute=True,
            )
            assert denied["status"] != "ok"
            assert not (project / "tampered-output").exists()

            before = (project / "run.db").stat().st_mtime_ns
            first.write_text(first.read_text().replace("H 3 0 0", "H 4 0 0"))
            stale = await _call(client, project, "inspect", store_path="run.db")
            assert stale["result"]["blockers"] == ["committed_source_changed"]
            assert (project / "run.db").stat().st_mtime_ns == before

    asyncio.run(run())


def _xdatcar(path, rows):
    with path.open("w") as handle:
        for step, x_length in rows:
            handle.write(
                f"VASP AIMD\n1\n{x_length} 0 0\n1.5 5 0\n0 0 6\nH\n1\n"
                f"Direct configuration= {step}\n0.5 0 0\n"
            )


def test_aimd_vasp_mcp_truncated_restart_and_concurrent_recovery(tmp_path):
    project = tmp_path.resolve()
    input_path, restart = project / "XDATCAR", project / "XDATCAR.restart"
    _xdatcar(input_path, [(1, 6), (2, 6)])
    _xdatcar(restart, [(1, 6)])
    with restart.open("a") as handle:
        handle.write("Direct configuration= 2\n")
    base = dict(
        format="vasp_xdatcar",
        path=input_path.name,
        expected_last_step=2,
        timestep_fs=1,
        method_ref="vasp-md-pbe",
        source_kind="synthetic",
    )
    new = dict(base, path=restart.name, step_offset=1, time_offset_fs=1)
    unrelated = project / "unrelated.db"
    unrelated.touch()
    previous = unrelated.stat().st_mtime_ns
    unsafe_sidecar = project / "blocked.db-journal"
    unsafe_sidecar.symlink_to(unrelated)

    async def submit():
        async with _router(project) as client:
            return _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="run.db",
                    segments=[base, new],
                    execute=True,
                )
            )

    async def run():
        async with _router(project) as client:
            for name in ("unrelated.db", "blocked.db"):
                blocked = await _call(
                    client,
                    project,
                    "ingest",
                    store_path=name,
                    segments=[base],
                    execute=True,
                )
                assert blocked["status"] != "ok"
            assert not (project / "blocked.db").exists()
            assert unrelated.stat().st_size == 0 and unrelated.stat().st_mtime_ns == previous
            partial = await _call(
                client, project, "ingest", store_path="run.db", segments=[base, new], execute=True
            )
            assert partial["status"] == "partial"
            assert partial["result"]["error"]["code"] == "truncated_frame"
            assert partial["result"]["frame_count"] == 2
            _xdatcar(restart, [(1, 6), (2, 7)])
            results = await asyncio.gather(submit(), submit())
            assert sorted(result["committed_segments_added"] for result in results) == [0, 1]
            assert all(result["frame_count"] == 3 and result["variable_cell"] for result in results)
            inspected = _ok(await _call(client, project, "inspect", store_path="run.db"))
            assert inspected["segments"]["items"][1]["overlap_frames"] == 1
            assert inspected["segments"]["items"][1]["cell_changed"] is True
            frame = _ok(await _call(client, project, "frame", store_path="run.db", step=3))
            assert (frame["native_step"], frame["time_fs"], frame["scf"]) == (2, 3, "unknown")
            assert frame["cell_angstrom"][0][0] == 7
            assert frame["positions_angstrom"] == [[3.5, 0.0, 0.0]]
            assert sorted(path.name for path in project.glob(".aimd-*")) == []

    asyncio.run(run())


def test_aimd_long_mcp_reply_and_warm_hash_check(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    first, source = project / "first.xyz", project / "restart.xyz"
    tail, pressure = project / "tail.xyz", project / "tail-pressure.csv"
    half = 50_000
    _cp2k(first, range(half))
    _cp2k(source, range(half + 1))
    _cp2k(tail, range(4))
    pressure.write_text("step,time_fs,pressure\n0,0,1000\n1,1,1000\n2,2,1000\n")
    base = [
        _segment(first, last=half - 1),
        _segment(source, last=half, step_offset=half - 1, time_offset_fs=half - 1),
    ]
    suffix = _segment(
        tail,
        last=3,
        first_native_step=0,
        step_offset=2 * half - 1,
        time_offset_fs=2 * half - 1,
        pressure_path=pressure.name,
        pressure_unit="bar",
        pressure_kind="thermodynamic",
    )

    async def repair():
        async with _router(project) as independent:
            return await _call(
                independent,
                project,
                "ingest",
                store_path="long.db",
                execute=True,
                replace_changed_suffix=True,
                start_segment=1,
                segments=[base[1], suffix],
            )

    async def run():
        async with _router(project) as client:
            args = dict(store_path="long.db", segments=base, execute=True)
            cold = _ok(await _call(client, project, "ingest", **args))
            warm = _ok(await _call(client, project, "ingest", **args))
            assert cold["frame_count"] == warm["frame_count"] == 100_000
            assert warm["cached_segments"] == 2 and warm["files_written"] is False
            assert cold["recomputed_source_frames"] == 100_001
            assert warm["recomputed_source_frames"] == 0
            partial = await _call(
                client,
                project,
                "ingest",
                **dict(args, start_segment=2, segments=[dict(suffix, allow_partial_tail=True)]),
            )
            assert partial["status"] == "partial"
            assert partial["result"]["pending_tail"]["code"] == "incomplete_companion_tail"
            with pressure.open("a") as handle:
                handle.write("3,3,1000\n")
            sealed = _ok(
                await _call(
                    client, project, "ingest", **dict(args, start_segment=2, segments=[suffix])
                )
            )
            assert sealed["frame_count"] == 100_003 and sealed["committed_segments_updated"] == 1
            assert sealed["recomputed_source_frames"] == 1
            result = _ok(await _call(client, project, "analyze", store_path="long.db"))
            assert result["frames"] == 100_003
            assert result["observables"]["reported_thermodynamic_pressure_gpa"] == dict(
                observations=3, mean=pytest.approx(0.1), sample_sd=0
            )
            assert len(json.dumps(result).encode()) < 6000
            selected = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="long.db",
                    options=dict(minimum_spacing_fs=25, per_stratum=5, seed=11),
                )
            )
            assert selected["selected_frame_count"] == 5
            assert len(json.dumps(selected).encode()) < 5000
            example = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="representative-frame-page"
            )
            example["project_root"] = str(project)
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert (
                "frame_page"
                in schema.structuredContent["tools"][0]["inputSchema"]["$defs"]["Select"][
                    "properties"
                ]
            )

            async def page(**updates):
                args = example | {"request": example["request"] | updates}
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=args),
                    )
                ).structuredContent

            first_page = _ok(await page())
            token = first_page["evidence_sha256"]
            pages = [first_page]
            for offset in (2, 4):
                pages.append(
                    _ok(
                        await page(
                            frame_page={"offset": offset, "limit": 2},
                            expected_evidence_sha256=token,
                        )
                    )
                )
            assert pages[-1]["frame_page"]["next_offset"] is None
            assert all(item["selected_frame_count"] == 5 for item in pages)
            combined = [row["frame_id"] for item in pages for row in item["frames"]]
            unpaged = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="long.db",
                    options=example["request"]["options"],
                )
            )
            assert combined == [row["frame_id"] for row in unpaged["frames"]]
            wrong = await page(
                options=example["request"]["options"] | {"seed": 1}, expected_evidence_sha256=token
            )
            assert "evidence changed" in wrong["result"]["message"]
            original = source.read_bytes()
            old = source.stat()
            with source.open("r+b") as handle:
                offset = source.stat().st_size - len(b"H 3 0 0\n")
                handle.seek(offset)
                handle.write(b"H 2 0 0\n")
            os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns))
            stale = await _call(client, project, "analyze", store_path="long.db")
            assert stale["result"]["blockers"] == ["committed_source_changed"]
            rejected = await repair()
            assert rejected["result"]["error"]["code"] == "restart_overlap_conflict"
            source.write_bytes(original)
            assert _ok(await _call(client, project, "analyze", store_path="long.db")) == result
            complete_pressure = pressure.read_text()
            pressure.write_text(complete_pressure.rsplit("\n", 2)[0] + "\n")
            truncated = await repair()
            assert "missing pressure" in truncated["result"]["error"]["message"]
            assert truncated["result"]["ingest_attempt"]["rolled_back"] is True
            assert truncated["result"]["ingest_attempt"]["normalized_source_frames_read"] == 3
            assert truncated["result"]["ingest_attempt"]["last_committed_step"] == 100_002
            pressure.write_text(complete_pressure)
            pos = b"H 3 0 0"
            second = original.index(pos, original.index(pos) + len(pos))
            source.write_bytes(original[:second] + b"H 2 0 0" + original[second + len(pos) :])
            pressure.write_text(
                "step,time_fs,pressure\n0,0,1000\n1,1,1000\n2,2.01,1500\n3,3,2000\n"
            )
            rejected = await repair()
            assert "companion time differs" in rejected["result"]["error"]["message"]
            pressure.write_text("step,time_fs,pressure\n0,0,1000\n1,1,1000\n2,2,1500\n3,3,2000\n")
            repaired = [_ok(reply) for reply in await asyncio.gather(repair(), repair())]
            assert sorted(reply["recomputed_source_frames"] for reply in repaired) == [0, 50_005]
            assert all(reply["frame_count"] == 100_003 for reply in repaired)
            pressure.write_text("step,time_fs,pressure\n0,0,1000\n1,1,1000\n2,2,1500\n3,3,2500\n")
            example = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="sealed-suffix-recovery"
            )
            reply = await client.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool=TOOL,
                    arguments=example | {"project_root": str(project)},
                ),
            )
            tail_only = _ok(reply.structuredContent)
            assert tail_only["recomputed_source_frames"] == 4
            rebuilt = _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="full.db",
                    execute=True,
                    segments=[*base, suffix],
                )
            )
            assert rebuilt["recomputed_source_frames"] == 100_005
            first_step = half
            for step in (first_step, 2 * half - 1, 2 * half + 2):
                one = _ok(await _call(client, project, "frame", store_path="long.db", step=step))
                other = _ok(await _call(client, project, "frame", store_path="full.db", step=step))
                assert one == dict(other, store_path=one["store_path"])
                if step == first_step:
                    assert one["positions_angstrom"] == [[2, 0, 0]]
            left = _ok(await _call(client, project, "analyze", store_path="long.db"))
            right = _ok(await _call(client, project, "analyze", store_path="full.db"))
            assert left == dict(right, store_path=left["store_path"])
            assert left["observables"]["reported_thermodynamic_pressure_gpa"][
                "mean"
            ] == pytest.approx(1 / 6)

    asyncio.run(run())


def test_aimd_dense_selection_pages_keep_ordinals_and_compact_wire(tmp_path):
    from ase import units
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    xyz = project / "strata.xyz"
    with xyz.open("w") as stream:
        for step in range(10_000):
            energy = (-150 + (step % 99) + 0.5) / units.Hartree
            stream.write(f"1\ni={step}, time={step}, E={energy:.16g}\nH 3 0 0\n")
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="representative-frame-page")
    example["project_root"] = str(project)
    options = dict(example["request"]["options"], edges=list(range(-150, -50)), per_stratum=20)
    segment = _segment(xyz, last=9_999)

    async def page(client, offset, limit, pin=None, *, materialize=False, settings=options):
        request = example["request"] | dict(
            options=settings,
            frame_page={"offset": offset, "limit": limit},
            expected_evidence_sha256=pin,
            cache_selection=materialize,
        )
        reply = await client.call_tool(
            "chem_compute_call_tool",
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=example | {"request": request, "execute": materialize},
            ),
        )
        assert len(reply.model_dump_json().encode()) < 50_000
        return reply.structuredContent

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            select = schema.structuredContent["tools"][0]["inputSchema"]["$defs"]["Select"]
            assert select["properties"]["cache_selection"]["default"] is False
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="long.db",
                    execute=True,
                    segments=[segment],
                )
            )
            uncached = _ok(await page(client, 0, 3))
            assert uncached["selection_cache"] == "uncached" and not uncached["files_written"]
            first = _ok(await page(client, 0, 3, materialize=True))
            assert first["selection_cache"] == "materialized" and first["files_written"]
            assert first["candidate_rows_scanned"] == 10_000
            assert first["frames"] == uncached["frames"]
            assert first["selected_frame_count"] == 1_980
            pin = first["evidence_sha256"]

        async with _router(project) as client:
            last = _ok(await page(client, 1_978, 3, pin))
            assert last["selection_cache"] == "hit" and not last["files_written"]
            assert last["candidate_rows_scanned"] == 0
            assert len(last["frames"]) == 2 and last["frame_page"]["next_offset"] is None
            assert last["frames"][0]["step"] > first["frames"][-1]["step"]
            assert _ok(await page(client, 0, 3, pin))["frames"] == first["frames"]
            assert _ok(await page(client, 10**30, 1, pin))["frames"] == []
            changed = await page(client, 0, 1, pin, settings=options | {"minimum_spacing_fs": 2})
            assert "evidence changed" in changed["result"]["message"]
            with sqlite3.connect(project / "long.db") as connection:
                connection.execute(
                    "UPDATE aimd_selection_cache SET payload='{}' WHERE evidence=? AND ordinal=?",
                    (pin, 1979),
                )
            damaged = await page(client, 1979, 1, pin)
            assert "selection_cache_damaged" in damaged["result"]["message"]
            repaired = _ok(await page(client, 1979, 1, pin, materialize=True))
            assert repaired["selection_cache"] == "materialized"
            assert repaired["frames"] == last["frames"][-1:]
            with xyz.open("a") as handle:
                handle.write("1\ni=10000, time=10000, E=-2\nH 3 0 0\n")
            stale = await page(client, 0, 1, pin)
            assert stale["result"]["blockers"] == ["committed_source_changed"]
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="long.db",
                    execute=True,
                    segments=[segment | {"expected_last_step": 10_000}],
                    replace_changed_suffix=True,
                )
            )
            assert "evidence changed" in (await page(client, 0, 1, pin))["result"]["message"]
            fresh = _ok(await page(client, 0, 1, materialize=True))
            assert fresh["evidence_sha256"] != pin

    asyncio.run(run())


def test_aimd_skill_velocity_health_and_index_recovery(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    _cp2k(project / "run-pos.xyz", range(3))
    velocity = project / "run-vel.xyz"
    velocity.write_text("".join(f"1\ni={step}, time={step}\nH 10 0 0\n" for step in range(3)))
    (project / "pressure.csv").write_text("step,time_fs,pressure\n0,0,1000\n1,1,1000\n2,2,1000\n")
    interface = project / "interface.xyz"
    interface.write_text(
        "".join(
            f"2\ni={step}, time={step}, E=-2\nO 0 0 0\nH {distance} 0 0\n"
            for step, distance in enumerate((2.4, 5.8, 5.7, 2.4))
        )
    )
    cases = {
        case: skill_example("chem-md-real-compute-runbook", TOOL, case=case)
        for case in ("ingest-velocity", "npt-health", "pair-neighborhood")
    }
    assert cases["ingest-velocity"]["request"]["operation"] == "ingest"
    assert cases["npt-health"]["request"]["operation"] == "analyze"

    async def invoke(client, case, *, store=None):
        example = cases[case]
        arguments = {**example, "project_root": str(project)}
        if store is not None:
            arguments["request"] = {**example["request"], "store_path": store}
        reply = await client.call_tool(
            "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=arguments)
        )
        return reply.structuredContent

    async def run():
        async with _router(project) as client:
            original = velocity.read_text()
            velocity.write_text(original.replace("i=1, time=1", "i=1, time=1.25"))
            invalid = await invoke(client, "ingest-velocity")
            assert "companion time differs" in invalid["result"]["error"]["message"]
            velocity.write_text(original)
            assert _ok(await invoke(client, "ingest-velocity"))["frame_count"] == 3
            frame = _ok(await _call(client, project, "frame", store_path="run.db", step=1))
            assert frame["velocities_angstrom_per_fs"] == [[0.01, 0.0, 0.0]]
            health = _ok(await invoke(client, "npt-health"))
            assert health["schema_version"] == "chem.compute.md.aimd-sampling.v2"
            assert health["ensemble_health"]["pressure_mean_within_limit"] is True
            assert health["ensemble_health"]["drift_energy"] is None
            assert health["ensemble_health"]["kinetic_degrees_of_freedom"] == 3
            assert health["ensemble_health"]["dynamics_context"]["thermostat"] == "CSVR"
            assert (
                health["ensemble_health"]["dynamics_context"]["evidence_ref"] == "fixture-input-md"
            )
            contradictory = await _call(
                client,
                project,
                "analyze",
                store_path="run.db",
                options=cases["npt-health"]["request"]["options"]
                | {"kinetic_degrees_of_freedom": 2},
            )
            assert "constraint and COM" in contradictory["result"]["message"]
            from ase import units
            from ase.data import atomic_masses

            energy = 0.5 * atomic_masses[1] * (0.01 / units.fs) ** 2
            assert health["observables"]["velocity_temperature_k"]["mean"] == pytest.approx(
                2 * energy / (3 * units.kB)
            )
            assert health["observables"]["mass_density_g_cm3"]["mean"] == pytest.approx(
                atomic_masses[1] * units._amu * 1e27 / 512
            )
            with sqlite3.connect(project / "run.db") as connection:
                connection.execute("PRAGMA writable_schema=ON")
                connection.execute(
                    "UPDATE sqlite_schema SET sql=? WHERE name='frames_by_segment'",
                    (
                        "CREATE INDEX frames_by_segment ON frames(segment, native_step, source_frame)",
                    ),
                )
            async with _router(project) as second:
                reports = await asyncio.gather(
                    *(
                        _call(peer, project, "inspect", store_path="run.db", check_integrity=True)
                        for peer in (client, second)
                    )
                )
            assert all(report["result"]["integrity"] == "failed" for report in reports), reports
            assert (
                _ok(await invoke(client, "ingest-velocity", store="rebuilt.db"))["frame_count"] == 3
            )
            checked = _ok(
                await _call(
                    client, project, "inspect", store_path="rebuilt.db", check_integrity=True
                )
            )
            assert checked["integrity"] == "ok"
            rebuilt = _ok(await invoke(client, "npt-health", store="rebuilt.db"))
            assert rebuilt["observables"] == health["observables"]
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="interface.db",
                    segments=[_segment(interface, last=3)],
                    execute=True,
                )
            )
            selected = _ok(await invoke(client, "pair-neighborhood"))
            assert selected["pair_event_count"] == 2
            assert [item["step"] for item in selected["frames"]] == [0, 1, 2, 3]
            assert selected["frames"][1]["pair_event"]["second_atom_image_shift"] == [-1, 0, 0]

    asyncio.run(run())


def test_replayed_event_observations_are_excluded_without_background_contamination(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    original, replica = project / "original.xyz", project / "renamed-replica.xyz"
    text = "".join(
        f"2\ni={step}, time={step}, E=-2\nO 0 0 0\nH {distance} 0 0\n"
        for step, distance in enumerate((2.4, 5.8, 5.7, 2.4, 2.4, 2.4, 2.4))
    )
    original.write_text(text)
    replica.write_text(text)
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="replayed-event-exclusion")
    example["project_root"] = str(project)
    options = example["request"]["options"]
    prior = example["request"]["prior_event_selections"][0]

    async def run():
        async with _router(project) as client:
            assert (
                "md-analysis"
                in (
                    await client.call_tool("chem_compute_list_servers", {"compact": True})
                ).structuredContent["servers"]
            )
            definitions = (
                await client.call_tool(
                    "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
                )
            ).structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "prior_event_selections" in definitions["Select"]["properties"]
            reference = _segment(original, last=6, trajectory_id="original")
            alias = _segment(replica, last=6, trajectory_id="renamed", step_offset=20)
            for store, segment in (("original.db", reference), ("interface-copy.db", alias)):
                _ok(
                    await _call(
                        client,
                        project,
                        "ingest",
                        execute=True,
                        store_path=store,
                        segments=[segment],
                    )
                )
            published = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    execute=True,
                    store_path="original.db",
                    destination="baseline-events",
                    options=options,
                )
            )
            assert published["pair_event_count"] == 2
            assert (
                len(
                    {
                        frame["pair_event"]["event_observation_sha256"]
                        for frame in published["frames"]
                        if "pair_event" in frame
                    }
                )
                == 2
            )

            async def submit():
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=TOOL, arguments=example),
                )
                return reply.structuredContent

            bad = await submit()
            assert "prior_event_manifest_hash_or_size_mismatch" in bad["result"]["message"]
            prior["manifest_sha256"] = published["manifest_sha256"]
            replay = _ok(await submit())
            assert replay["duplicate_event_observations"] == 2
            assert replay["omitted"]["prior_event_observation"] == 5
            assert [row["step"] for row in replay["frames"]] == [25, 26]
            assert all(row["event_cohort"] == "background" for row in replay["frames"])
            replica.write_text(text.replace("E=-2", "E=-3", 1))
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="interface-copy.db",
                    segments=[alias],
                    replace_changed_suffix=True,
                )
            )
            distinct = _ok(await submit())
            assert distinct["duplicate_event_observations"] == 0
            assert [row["step"] for row in distinct["frames"]] == list(range(20, 27))
            assert {row["event_cohort"] for row in distinct["frames"]} == {
                "before",
                "observation",
                "after",
                "background",
            }
            for row in distinct["frames"]:
                if event := row.get("pair_event"):
                    assert (
                        row["event_cohort"]
                        == {
                            -1: "before",
                            0: "observation",
                            1: "after",
                        }[event["relative_time_fs"]]
                    )

    asyncio.run(run())


def test_aimd_skill_spectrum_and_hydrogen_bond_source(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    vasp_head = "VASP AIMD\n1\n10 0 0\n0 10 0\n0 0 10\nH\n1\n"
    (project / "XDATCAR").write_text(
        vasp_head + "Direct configuration= 0\n0.5 0 0\nDirect configuration= 1\n0.6 0 0\n"
    )
    contcar = project / "CONTCAR"
    contcar.write_text(vasp_head + "Direct\n0.625 0 0\n\n0.125 0 0\n")
    oscillator, hbond, restart = (
        project / name for name in ("oscillator.xyz", "hbond.xyz", "hbond-restart.xyz")
    )
    with oscillator.open("w") as target:
        for step in range(67):
            target.write(f"1\ni={step}, time={step}\nH {3 + 0.1 * sin(2 * pi * step / 16)} 0 0\n")
    for source, points in ((hbond, (2.4, 3.0, 2.4)), (restart, (2.4, 3.0, 3.0, 2.4))):
        with source.open("w") as target:
            for step, x in enumerate(points):
                target.write(f"3\ni={step}, time={step}, E=-2\nO 0.3 0 0\nH 4.4 0 0\nO {x} 0 0\n")

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            schemas = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", detail="full", tool=TOOL)
            )
            definitions = schemas.structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "velocity_contcar_path" in definitions["Segment"]["properties"]
            assert "replace_changed_suffix" in definitions["Ingest"]["properties"]
            assert "VibrationOptions" in definitions and "InterfaceEvent" in definitions
            assert "sparse_companions" in definitions["Segment"]["properties"]
            assert "event_clip_max_frames" in definitions["SelectionOptions"]["properties"]

            async def invoke(current):
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool=TOOL,
                        arguments=current | {"project_root": str(project)},
                    ),
                )
                return reply.structuredContent

            raw = skill_example("chem-md-real-compute-runbook", TOOL, case="vasp-snapshot-velocity")
            bad = await invoke(raw)
            assert (
                bad["result"]["error"]["message"] == "VASP velocity snapshot coordinates disagree"
            )
            contcar.write_text(vasp_head + "Direct\n0.6 0 0\n\n0.125 0 0\n")
            assert _ok(await invoke(raw))["frame_count"] == 2
            frame = _ok(
                await _call(client, project, "frame", store_path="vasp-velocity.db", step=1)
            )
            assert frame["velocity_source"] == "vasp_contcar"
            assert frame["velocities_angstrom_per_fs"] == [[0.125, 0, 0]]
            for case, source, count, cell in (
                ("velocity-spectrum", oscillator, 67, CELL),
                ("hydrogen-bond-neighborhood", hbond, 3, [[5, 0, 0], [0, 6, 0], [0, 0, 7]]),
            ):
                args = skill_example("chem-md-real-compute-runbook", TOOL, case=case)
                store = args["request"]["store_path"]
                segment = _segment(source, last=count - 1)
                segment["fixed_cell_angstrom"] = cell
                segments = [segment]
                if source == hbond:
                    segments.append(
                        dict(
                            segment,
                            path=restart.name,
                            expected_last_step=3,
                            time_offset_fs=2,
                            step_offset=2,
                        )
                    )
                _ok(
                    await _call(
                        client,
                        project,
                        "ingest",
                        execute=True,
                        store_path=store,
                        segments=segments,
                    )
                )
                result = _ok(await invoke(args))
                assert result["scientific_qualification"] == "not_evaluated"
                if source == oscillator:
                    spectrum = result["spectrum"]
                    assert spectrum["complete_blocks"] == 1
                    assert spectrum["block_page"]["items"][0]["first_step"] == 1
                    assert spectrum["block_page"]["items"][0]["last_step"] == 64
                    density = spectrum["density_per_thz"]["items"]
                    assert spectrum["frequencies_thz"]["items"][density.index(max(density))] == 62.5
                    assert sum(density) * spectrum["frequency_bin_width_thz"] == pytest.approx(1)
                    assert result["samples"][0]["source_frames"][0]["step"] == 0
                    assert spectrum["groups"]["items"][0]["label"] == "H"
                    assert spectrum["groups"]["items"][0]["density_per_thz"]["items"] == density
                    next_request = args["request"] | {
                        "bin_offset": 4,
                        "bin_limit": 5,
                        "expected_evidence_sha256": result["evidence_sha256"],
                        "options": args["request"]["options"] | {"sample_offset": 2},
                    }
                    following = _ok(await invoke(args | {"request": next_request}))
                    assert following["evidence_sha256"] == result["evidence_sha256"]
                    assert following["samples"][0]["step"] == 3
                    assert following["spectrum"]["density_per_thz"]["items"] == density[4:9]
                    wrong_source = await invoke(
                        args
                        | {
                            "request": next_request
                            | {
                                "options": next_request["options"]
                                | {
                                    "velocity_source": "reported",
                                    "displacement_bound_angstrom": None,
                                },
                            }
                        }
                    )
                    assert "evidence changed" in wrong_source["result"]["message"]
                    rejected_options = args["request"]["options"] | {"sampling_interval_fs": 0.5}
                    other = _ok(
                        await invoke(
                            args | {"request": args["request"] | {"options": rejected_options}}
                        )
                    )
                    assert other["spectrum"]["status"] == "insufficient_uniform_blocks"
                    assert other["spectrum"]["continuity_or_cadence_breaks"] == 64
                else:
                    assert result["interface_event_count"] == 1
                    assert [item["step"] for item in result["frames"]] == [2, 3, 4, 5]
                    event = result["frames"][-1]["interface_event"]
                    assert event["before_source"]["native_step"] == 2
                    assert event["before_source"]["segment"] == 0
                    assert event["confirmation_source"]["native_step"] == 2
                    assert event["confirmation_source"]["segment"] == 1
                    assert event["selected_source"]["native_step"] == 3
                    assert result["event_clips"] == [
                        dict(event_step=4, filename="event-4.extxyz", frame_count=4)
                    ]
                    manifest = json.loads((project / "hbond-clips/manifest.json").read_bytes())
                    clip = project / "hbond-clips/event-4.extxyz"
                    assert (
                        manifest["file_sha256"][clip.name]
                        == hashlib.sha256(clip.read_bytes()).hexdigest()
                    )
                    observed = read(clip, index=":")
                    for atoms, origin in zip(
                        observed, manifest["event_clips"][0]["frames"], strict=True
                    ):
                        source_frame = _ok(
                            await _call(
                                client, project, "frame", store_path=store, step=origin["step"]
                            )
                        )
                        assert atoms.info["aimd_step"] == source_frame["step"]
                        assert origin["source"] == {
                            key: source_frame[key]
                            for key in ("segment", "native_step", "source_frame")
                        }
                        assert (
                            manifest["source_segments"][origin["source"]["segment"]]["artifacts"]
                            == source_frame["artifacts"]
                        )
                        assert atoms.positions.flatten().tolist() == pytest.approx(
                            [value for row in source_frame["positions_angstrom"] for value in row]
                        )
                        assert atoms.cell.array.tolist() == source_frame["cell_angstrom"]
                        assert all(atoms.pbc)
                    too_small = args["request"] | {"destination": "clip-too-small"}
                    too_small["options"] = too_small["options"] | {"event_clip_max_frames": 2}
                    rejected = await invoke(args | {"request": too_small})
                    assert rejected["status"] != "ok"
                    assert "event_clip_geometry_budget_exceeded" in rejected["result"]["message"]
                    assert not (project / "clip-too-small").exists()
                    example = skill_example(
                        "chem-md-real-compute-runbook", TOOL, case="event-window-page"
                    )
                    page = _ok(await invoke(example))
                    assert page["frames"] == [] and page["event_page"]["count"] == 1
                    witness = page["event_page"]["items"][0]
                    assert witness["observation"]["step"] == 4
                    assert witness["nearest_before"]["step"] == 3
                    assert witness["nearest_after"]["step"] == 5
                    assert witness["observed_before_at_least"] == 2
                    after = _ok(
                        await invoke(
                            example
                            | {
                                "request": example["request"]
                                | {
                                    "event_page": {"offset": 1, "limit": 1},
                                    "expected_evidence_sha256": page["evidence_sha256"],
                                }
                            }
                        )
                    )
                    assert after["event_page"]["items"] == []

    asyncio.run(run())


@pytest.mark.parametrize("engine", ["cp2k", "vasp"])
def test_aimd_async_watermark_and_sparse_output_cadence(tmp_path, engine):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    pressure = project / "async-pressure.csv"
    velocity = project / "async-vel.xyz"
    pressure.write_text("step,time_fs,pressure\n")
    velocity.write_text("1\ni=0, time=0\nH 0.1 0 0\n1\ni=2, time=2\nH 0.2 0 0")
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="asynchronous-watermark")
    args["project_root"] = str(project)
    spec = args["request"]["segments"][0]
    if engine == "cp2k":
        _cp2k(project / spec["path"], range(4))
    else:
        xdat = project / "XDATCAR"
        _xdatcar(xdat, [(i, 6) for i in range(4)])
        spec.pop("fixed_cell_angstrom")
        spec.update(format="vasp_xdatcar", path=xdat.name, timestep_fs=1)

    async def run():
        async with _router(project) as client:

            async def submit():
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=args),
                    )
                ).structuredContent

            first = await submit()
            assert first["status"] == "partial", first
            assert first["result"]["frame_count"] == 0
            assert first["result"]["complete_frame_watermark"]["pending_native_step"] == 0
            pressure.write_text("step,time_fs,pressure\n0,0,1000\n1,1,1000\n")
            partial = await submit()
            assert partial["status"] == "partial"
            assert partial["result"]["complete_frame_watermark"] == dict(
                native_step=1, step=1, pending_native_step=2, waiting_on=str(pressure)
            )
            assert partial["result"]["source_bytes_hashed"] == pressure.stat().st_size
            paused = await submit()
            assert paused["status"] == "partial"
            assert (
                paused["result"]["recomputed_source_frames"]
                == paused["result"]["source_bytes_hashed"]
                == 0
            )
            prefix = pressure.read_text()
            pressure.write_text(prefix + "3,3,2000\n")
            missing = await submit()
            assert missing["status"] == "partial"
            assert missing["result"]["pending_tail"]["code"] == "companion_missing_step"
            assert (
                missing["result"]["complete_frame_watermark"]
                == partial["result"]["complete_frame_watermark"]
            )
            pressure.write_text(prefix + "2,2.2,1000\n3,3,2000\n")
            conflict = await submit()
            assert conflict["status"] == "partial"
            assert conflict["result"]["pending_tail"]["code"] == "companion_time_conflict"
            assert (
                conflict["result"]["complete_frame_watermark"]
                == partial["result"]["complete_frame_watermark"]
            )
            pressure.write_text(prefix)
            with pressure.open("a") as out:
                out.write("2,2,1000\n3,3,2000\n")
            advanced = _ok(await submit())
            assert advanced["frame_count"] == 4 and advanced["open_segment"]
            assert advanced["normalized_source_frames_read"] == 2
            assert advanced["source_bytes_hashed"] == pressure.stat().st_size
            no_velocity = _ok(await _call(client, project, "frame", store_path="async.db", step=2))
            assert "velocities_angstrom_per_fs" not in no_velocity
            with velocity.open("a") as out:
                out.write("\n")
            spec["allow_partial_tail"] = False
            sealed = _ok(await submit())
            assert not sealed["open_segment"] and sealed["frame_count"] == 4
            assert sealed["normalized_source_frames_read"] == 0
            assert sealed["late_velocity_frames_updated"] == 1
            assert sealed["source_bytes_hashed"] == velocity.stat().st_size
            frame = _ok(await _call(client, project, "frame", store_path="async.db", step=2))
            assert frame["velocities_angstrom_per_fs"] == [[0.2, 0, 0]]
            inspected = _ok(await _call(client, project, "inspect", store_path="async.db"))
            evidence = inspected["segments"]["items"][0]["companions"]["stream_watermarks"]
            assert evidence["velocity"] == dict(
                last_parsed_native_step=2, matched_rows=2, sparse=True
            )
            full = _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="async-reference.db",
                    execute=True,
                    segments=[spec],
                )
            )
            assert full["normalized_source_frames_read"] == 4
            reference = _ok(
                await _call(client, project, "frame", store_path="async-reference.db", step=2)
            )
            assert reference | {"store_path": frame["store_path"]} == frame

    asyncio.run(run())


@pytest.mark.parametrize("engine", ["cp2k", "vasp"])
def test_aimd_sparse_velocity_backfill_is_atomic_and_matches_replay(tmp_path, engine):
    project = tmp_path.resolve()
    velocity = project / "vel.xyz"
    origin = "1\ni=0, time=0\nH 200 0 0\n"
    velocity.write_text(origin)
    common = dict(
        velocity_path=velocity.name,
        velocity_unit="m/s",
        sparse_companions=["velocity"],
        allow_partial_tail=True,
        pause_on_companion_conflict=True,
        timestep_fs=1,
        expected_last_step=3,
    )
    if engine == "cp2k":
        _cp2k(project / "pos.xyz", range(4))
        spec = common | dict(format="cp2k_xyz", path="pos.xyz", fixed_cell_angstrom=CELL)
    else:
        _xdatcar(project / "XDATCAR", [(step, 6) for step in range(4)])
        spec = common | dict(format="vasp_xdatcar", path="XDATCAR")

    async def ingest(client, segment, store="backfill.db"):
        return await _call(
            client,
            project,
            "ingest",
            store_path=store,
            execute=True,
            segments=[segment],
        )

    async def run():
        async with _router(project) as client, _router(project) as peer:
            assert _ok(await ingest(client, spec))["frame_count"] == 4
            valid = origin + "1\ni=1, time=1\nH 300 0 0\n1\ni=2, time=2\nH 400 0 0\n"
            velocity.write_text(valid.replace("i=2, time=2", "i=2, time=2.5"))
            blocked = await ingest(client, spec)
            assert blocked["result"]["error"]["code"] == "tail_prefix_changed"
            assert blocked["result"]["late_velocity_frames_updated"] == 0
            with sqlite3.connect(project / "backfill.db") as database:
                row = database.execute("SELECT structure FROM frames WHERE step=1").fetchone()
                assert "velocities_angstrom_per_fs" not in json.loads(row[0])
            velocity.write_text(valid)
            replies = [
                _ok(reply)
                for reply in await asyncio.gather(ingest(client, spec), ingest(peer, spec))
            ]
            assert sorted(item["late_velocity_frames_updated"] for item in replies) == [0, 2]
            assert all(item["normalized_source_frames_read"] == 0 for item in replies)
            sealed = spec | {"allow_partial_tail": False}
            _ok(await ingest(client, sealed, store="reference.db"))
            for step in range(4):
                current = _ok(
                    await _call(client, project, "frame", store_path="backfill.db", step=step)
                )
                # The source spec contains the segment's explicit open/sealed choice.
                other = _ok(
                    await _call(peer, project, "frame", store_path="reference.db", step=step)
                )
                assert current.get("velocities_angstrom_per_fs") == other.get(
                    "velocities_angstrom_per_fs"
                )
                assert other["positions_angstrom"] == current["positions_angstrom"]
            assert _ok(await ingest(client, sealed))["normalized_source_frames_read"] == 0

    asyncio.run(run())


@pytest.mark.parametrize("engine", ["cp2k", "vasp"])
def test_aimd_corrected_uncommitted_sidecar_resumes_at_verified_watermark(tmp_path, engine):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="asynchronous-watermark")
    spec = example["request"]["segments"][0]
    spec.pop("velocity_path")
    spec.pop("velocity_unit")
    spec.pop("sparse_companions")
    spec["expected_last_step"] = 499
    if engine == "cp2k":
        _cp2k(project / spec["path"], range(500))
    else:
        spec.pop("fixed_cell_angstrom")
        spec.update(format="vasp_xdatcar", path="XDATCAR", timestep_fs=1)
        _xdatcar(project / spec["path"], [(i, 8) for i in range(500)])
    sidecar = project / spec["pressure_path"]
    data = "step,time_fs,pressure\n" + "".join(f"{i},{i},1000\n" for i in range(499))
    sidecar.write_text(data + "499,500,1000\n")

    async def run():
        async with _router(project) as client:

            async def submit():
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(
                            server="md-analysis",
                            tool=TOOL,
                            arguments=example | {"project_root": str(project)},
                        ),
                    )
                ).structuredContent

            paused = await submit()
            assert paused["status"] == "partial"
            assert paused["result"]["normalized_source_frames_read"] == 499
            assert paused["result"]["complete_frame_watermark"]["pending_native_step"] == 499
            spec["allow_partial_tail"] = False
            sidecar.write_text(data.replace("2,2,1000", "2,2,2000", 1) + "499,499,1000\n")
            denied = await submit()
            assert denied["result"]["error"]["code"] == "tail_prefix_changed"
            sidecar.write_text(data + "499,499,1000\n")
            sealed = _ok(await submit())
            assert (
                sealed["normalized_source_frames_read"] == sealed["recomputed_source_frames"] == 1
            )
            assert sealed["frame_count"] == 500
            full = _ok(
                await _call(
                    client, project, "ingest", store_path="full.db", segments=[spec], execute=True
                )
            )
            assert full["normalized_source_frames_read"] == 500
            left = _ok(await _call(client, project, "analyze", store_path="async.db"))
            right = _ok(await _call(client, project, "analyze", store_path="full.db"))
            assert left == dict(right, store_path=left["store_path"])

    asyncio.run(run())


@pytest.mark.parametrize("engine", ["cp2k", "vasp"])
def test_aimd_native_sidecar_watermark_resumes_once_across_processes(tmp_path, engine):
    from ase import units
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="multi-stream-watermark")
    args["project_root"] = str(project)
    spec = args["request"]["segments"][0]
    if engine == "cp2k":
        _cp2k(project / spec["path"], range(4))
        energy_header = "# Step Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons UsedTime[s]\n"
        energy_rows = [f"{i} {i} 0.1 300 -2 -1.9 0.1\n" for i in range(4)]
        (project / spec["cell_path"]).write_text(
            "# Step Time [fs] Ax [angstrom] Ay Az Bx By Bz Cx Cy Cz Volume\n"
            + "".join(f"{i} {i} {8 + i} 0 0 0 8 0 0 0 8 {(8 + i) * 64}\n" for i in range(4))
        )
    else:
        spec.pop("cell_path")
        spec.update(format="vasp_xdatcar", path="XDATCAR", vasp_force_unit="eV/angstrom")
        _xdatcar(project / spec["path"], [(i, 8 + i) for i in range(4)])
        energy_header = ""
        energy_rows = [f"{i} T= 300 E= -1.9 F= -2 E0= -2 EK= 0.1\n" for i in range(4)]
    energy = project / spec["thermo_path"]
    energy.write_text(energy_header + energy_rows[0] + "".join(energy_rows[2:]))
    force = project / spec["force_path"]
    force_rows = [f"1\ni={i}, time={i}\nH {i} 0 0\n" for i in range(4)]
    force.write_text("".join(force_rows[:2]) + force_rows[2].rstrip())
    velocity = project / spec["velocity_path"]
    velocity.write_text("".join(f"1\ni={i}, time={i}\nH 200 0 0\n" for i in range(4)))
    stress = project / spec["stress_path"]
    stress.write_text(
        "step,time_fs,xx,yy,zz,yz,xz,xy\n" + "".join(f"{i},{i},10,20,30,4,5,6\n" for i in range(3))
    )

    async def submit(client):
        return (
            await client.call_tool(
                "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=args)
            )
        ).structuredContent

    async def run():
        async with _router(project) as left, _router(project) as right:
            servers = await left.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            schema = await left.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert (
                "thermo_path"
                in schema.structuredContent["tools"][0]["inputSchema"]["$defs"]["Segment"][
                    "properties"
                ]
            )
            first = await submit(left)
            assert first["status"] == "partial"
            pending = first["result"]["complete_frame_watermark"]
            assert (
                pending["native_step"],
                pending["pending_native_step"],
                pending["waiting_on"],
            ) == (0, 1, str(energy))
            energy.write_text(energy_header + energy_rows[0] * 2 + "".join(energy_rows[1:]))
            duplicate = await submit(right)
            assert duplicate["status"] == "partial"
            assert duplicate["result"]["pending_tail"]["code"] == "companion_step_reset"
            assert duplicate["result"]["frame_count"] == 1
            if engine == "cp2k":
                energy.write_text(
                    energy_header
                    + energy_rows[0]
                    + energy_rows[1].replace(" -2 ", " -3 ")
                    + "".join(energy_rows[2:])
                )
                conflict = await submit(left)
                assert conflict["status"] == "partial"
                assert conflict["result"]["pending_tail"]["code"] == "companion_energy_conflict"
                assert conflict["result"]["complete_frame_watermark"] == pending
            energy.write_text(energy_header + "".join(energy_rows))
            partial = await submit(left)
            assert partial["status"] == "partial"
            assert partial["result"]["normalized_source_frames_read"] == 1
            assert partial["result"]["complete_frame_watermark"]["waiting_on"] == str(force)
            if engine == "cp2k":
                cell = project / spec["cell_path"]
                original_cell = cell.read_text()
                cell.write_text(original_cell.replace(" 640\n", " 641\n"))
                invalid_volume = await submit(right)
                assert invalid_volume["status"] == "partial"
                assert (
                    invalid_volume["result"]["pending_tail"]["code"]
                    == "companion_cell_volume_conflict"
                )
                assert invalid_volume["result"]["frame_count"] == 2
                assert invalid_volume["result"]["normalized_source_frames_read"] <= 2
                cell.write_text(original_cell)
                resumed = await submit(right)
                assert resumed["result"]["pending_tail"]["code"] == "incomplete_companion_tail"
                assert resumed["result"]["normalized_source_frames_read"] == 0
            force.write_text("".join(force_rows[:2]) + force_rows[2].replace("H ", "He "))
            wrong_atom = await submit(right)
            assert wrong_atom["status"] == "partial"
            assert wrong_atom["result"]["pending_tail"]["code"] == "companion_atom_order_conflict"
            assert wrong_atom["result"]["pending_tail"]["native_step"] == 2
            force.write_text(
                "".join(force_rows[:2]) + force_rows[2].replace("H 2", "H 2.5") + force_rows[3]
            )
            later = await submit(left)
            assert later["status"] == "partial"
            assert later["result"]["normalized_source_frames_read"] == 1
            assert later["result"]["complete_frame_watermark"]["waiting_on"] == str(stress)
            with stress.open("a") as stream:
                stream.write("3,3,10,20,30,4,5,6\n")
            spec["allow_partial_tail"] = False
            if engine == "cp2k":
                # Exit a task-created writer after its first INSERT, before the transaction commits.
                resolved = {
                    key: str(project / value) if key == "path" or key.endswith("_path") else value
                    for key, value in spec.items()
                }
                action = """
import json
import os
import sys
from chem_compute_md import aimd_trajectory

original = aimd_trajectory._insert
def crash(*args, **kwargs):
    original(*args, **kwargs)
    print("inserted", flush=True)
    sys.stdin.readline()
    os._exit(73)

aimd_trajectory._insert = crash
aimd_trajectory.ingest_aimd_trajectory(sys.argv[1], [json.loads(sys.argv[2])])
"""
                child = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-c",
                    action,
                    str(project / "multi.db"),
                    json.dumps(resolved),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                )
                try:
                    assert (
                        await asyncio.wait_for(child.stdout.readline(), timeout=10) == b"inserted\n"
                    )
                    during_write = await _call(
                        right,
                        project,
                        "inspect",
                        store_path="multi.db",
                        report_stale_segments=True,
                        check_integrity=True,
                    )
                    assert during_write["status"] == "partial"
                    snapshot = during_write["result"]
                    assert snapshot["integrity"] == "ok" and snapshot["last_step"] == 2
                    assert snapshot["stale_segment_indices"] == [0]
                    assert not snapshot["frames_available_for_analysis"]
                finally:
                    child.stdin.close()
                    await child.wait()
                assert child.returncode == 73
                with sqlite3.connect(project / "multi.db") as db:
                    assert db.execute("SELECT MAX(step) FROM frames").fetchone()[0] == 2
            sealed = [_ok(value) for value in await asyncio.gather(submit(left), submit(right))]
            assert sorted(item["normalized_source_frames_read"] for item in sealed) == [0, 1]
            assert sorted(item["source_bytes_hashed"] for item in sealed) == [
                0,
                stress.stat().st_size,
            ]
            assert all(item["frame_count"] == 4 and not item["open_segment"] for item in sealed)
            frame = _ok(await _call(left, project, "frame", store_path="multi.db", step=3))
            assert frame["cell_angstrom"][0][0] == 11
            assert frame["scf"] == "unknown"
            assert frame["velocities_angstrom_per_fs"] == [[0.2, 0, 0]]
            scale = units.Hartree / units.Bohr if engine == "cp2k" else 1
            assert frame["forces_ev_per_angstrom"][0] == pytest.approx([3 * scale, 0, 0])
            reread = _ok(await _call(left, project, "frame", store_path="multi.db", step=2))
            assert reread["forces_ev_per_angstrom"][0] == pytest.approx([2.5 * scale, 0, 0])
            assert frame["stress_ev_per_angstrom3"] == pytest.approx(
                [-value * 0.1 * units.GPa for value in [10, 20, 30, 4, 5, 6]]
            )
            _ok(
                await _call(
                    right, project, "ingest", execute=True, store_path="fresh.db", segments=[spec]
                )
            )
            fresh = _ok(await _call(right, project, "frame", store_path="fresh.db", step=3))
            fresh.pop("store_path")
            frame.pop("store_path")
            assert fresh == frame

    asyncio.run(run())


@pytest.mark.parametrize("engine", ["cp2k", "vasp"])
def test_aimd_sealed_asynchronous_force_and_event_spectral_equivalence(tmp_path, engine):
    from math import cos

    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="indexed-vasp-forces")
    args["project_root"] = str(project)
    request = args["request"]
    store = request["store_path"]
    segments = request["segments"]
    cell = [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
    header = "AIMD\n1\n10 0 0\n0 10 0\n0 0 10\nO H\n1 1\n"

    def write_positions(segment, *, correction=False):
        path = project / segment["path"]
        with path.open("w") as out:
            if engine == "vasp":
                out.write(header)
            for step in range(segment["expected_last_step"] + 1):
                global_step = step + segment.get("step_offset", 0)
                x = 0.35 if 10 <= global_step <= 12 else 2.4
                if correction and global_step == 11:
                    x = 0.42
                if engine == "vasp":
                    out.write(f"Direct configuration= {step}\n0 0 0\n{x / 10} 0 0\n")
                else:
                    out.write(f"2\ni={step}, time={step}, E=-2\nO 0 0 0\nH {x} 0 0\n")

    for segment in segments:
        if engine == "cp2k":
            segment.pop("timestep_fs")
            segment.pop("vasp_force_unit", None)
            segment.pop("thermo_path")
            segment.update(
                format="cp2k_xyz", fixed_cell_angstrom=cell, cp2k_force_unit="eV/angstrom"
            )
        write_positions(segment)
        velocity = project / segment["velocity_path"]
        with velocity.open("w") as out:
            for step in range(segment["expected_last_step"] + 1):
                global_step = step + segment.get("step_offset", 0)
                if global_step != 17:
                    phase = 2 * pi * global_step / 8
                    out.write(
                        f"2\ni={step}, time={step}\nO {0.1 * cos(phase)} 0 0\nH {0.2 * sin(phase)} 0 0\n"
                    )
    force = project / "force.b.xyz"
    force.write_text("2\ni=3, time=3\nO 0.1 0 0\nH -0.1 0 0\n")
    if engine == "vasp":
        (project / "OSZICAR.a").write_text(
            "".join(f"{i} T=300 F=-1 E=-1 EK=0\n" for i in range(10))
        )
        (project / "OSZICAR.b").write_text(
            "".join(f"{i} T=300 F=-1 E=-1 EK=0\n" for i in range(13))
        )

    async def run():
        async with _router(project) as client:
            found = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in found.structuredContent["servers"]
            full = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert (
                "vasp_force_unit"
                in full.structuredContent["tools"][0]["inputSchema"]["$defs"]["Segment"][
                    "properties"
                ]
            )
            initial = await client.call_tool(
                "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=args)
            )
            assert _ok(initial.structuredContent)["frame_count"] == 22
            spectra = dict(
                velocity_source="reported",
                grouping="element",
                block_frames=8,
                sampling_interval_fs=1,
            )
            before = _ok(
                await _call(client, project, "vibrations", store_path=store, options=spectra)
            )
            assert before["spectrum"]["complete_blocks"] == 2
            write_positions(segments[1], correction=True)
            repair = dict(
                store_path=store, replace_changed_suffix=True, execute=True, segments=segments
            )
            clean_force = force.read_text()
            force.write_text(clean_force + "2\ni=4, time=4.2\nO 0.2 0 0\nH -0.2 0 0\n")
            stale = await _call(client, project, "ingest", **repair)
            assert "companion time differs" in stale["result"]["error"]["message"]
            force.write_text(clean_force + "2\ni=4, time=4\nO 0.2 0 0\nH -0.2 0 0\n")
            ready = _ok(await _call(client, project, "ingest", **repair))
            assert ready["replayed_segments"] == [{"segment": 1, "source_frames": 13}]
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="rebuild.db",
                    segments=segments,
                    execute=True,
                )
            )
            measured = _ok(
                await _call(client, project, "vibrations", store_path=store, options=spectra)
            )
            reference = _ok(
                await _call(client, project, "vibrations", store_path="rebuild.db", options=spectra)
            )
            assert before["spectrum"] == measured["spectrum"] == reference["spectrum"]
            options = dict(
                first_step=8,
                last_step=12,
                minimum_spacing_fs=1,
                per_stratum=8,
                event_clip_max_frames=8,
                pair_event=dict(
                    atoms=[0, 1],
                    enter_angstrom=0.6,
                    leave_angstrom=1,
                    before_fs=2,
                    after_fs=2,
                ),
            )
            for cache, target in [(store, "corrected"), ("rebuild.db", "reference")]:
                result = _ok(
                    await _call(
                        client,
                        project,
                        "select",
                        store_path=cache,
                        options=options,
                        destination=target,
                        execute=True,
                    )
                )
                assert result["event_clips"] == [
                    dict(event_step=10, filename="event-10.extxyz", frame_count=5)
                ]
            altered = read(project / "corrected/event-10.extxyz", index=":")
            assert altered[3].positions[1].tolist() == pytest.approx([0.42, 0, 0])
            assert (project / "corrected/event-10.extxyz").read_bytes() == (
                project / "reference/event-10.extxyz"
            ).read_bytes()
            frame = _ok(await _call(client, project, "frame", store_path=store, step=13))
            assert frame["native_step"] == 4 and frame["forces_ev_per_angstrom"][0] == [0.2, 0, 0]

    asyncio.run(run())


def test_aimd_displacement_skill_tracks_molecular_motion_and_anchor_identity(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    coords = project / "moving.xyz"
    cell = [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
    with coords.open("w") as output:
        for step, time, x in [(0, 0, 9.2), (1, 1, 0.1), (2, 2, 1.3), (3, 4, 2.4), (4, 5, 3.4)]:
            output.write(
                f"3\ni={step}, time={time}\nPt 0 0 0\nO {x} 0 0\n"
                f"H {(x + 0.5 + 0.1 * step) % 10} 0 0\n"
            )

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            full = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            definitions = full.structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "DisplacementOptions" in definitions
            opts = _segment(coords, last=4)
            opts["fixed_cell_angstrom"] = cell
            _ok(
                await _call(
                    client, project, "ingest", store_path="moving.db", segments=[opts], execute=True
                )
            )
            example = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="interfacial-displacement"
            )

            async def analyze(options):
                args = example | dict(
                    project_root=str(project), request=example["request"] | dict(options=options)
                )
                reply = await client.call_tool(
                    "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=args)
                )
                return _ok(reply.structuredContent)

            options = example["request"]["options"]
            rejected = await analyze(options | {"max_displacement_angstrom": 5})
            assert rejected["status"] == "insufficient_contiguous_intervals"
            assert rejected["exclusions"]["displacement_bound_does_not_guarantee_unique_image"] == 3
            report = await analyze(options)
            assert report["block_count"] == 2 and report["contiguous_intervals"] == 3
            assert report["exclusions"] == {"time_interval_outside_bound": 1}
            assert report["molecule_identity"]["water-fragment"]["atom_indices"] == [1, 2]
            first = report["blocks"][0]
            assert first["elements"]["O"]["mean_squared_angstrom2"] == pytest.approx(2.1**2)
            molecule = first["molecules"]["water-fragment"]
            assert molecule["center_of_mass_vector_angstrom"] == pytest.approx(
                [(16 * 2.1 + 2.3) / 17, 0, 0]
            )
            assert molecule["observed_anchor_layers"] == {"interface": 2, "outside": 1}
            endpoint = _ok(await _call(client, project, "frame", store_path="moving.db", step=2))
            assert endpoint["positions_angstrom"][1] == [1.3, 0, 0]
            assert first["last"]["native_step"] == endpoint["native_step"]
            paged = _ok(
                await _call(
                    client,
                    project,
                    "displacement",
                    store_path="moving.db",
                    options=options | {"block_offset": 1, "block_limit": 1},
                    expected_evidence_sha256=report["evidence_sha256"],
                )
            )
            assert paged["blocks"] == report["blocks"][1:]
            assert paged["block_page"] == dict(offset=1, count=2, limit=1, next_offset=None)

    asyncio.run(run())


def test_variable_cell_lag_msd_excludes_failed_frame_and_subtracts_drift(tmp_path):
    from itertools import combinations

    import numpy as np
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    times = [0, 1.25, 3, 4, 6, 8.5]
    lengths = [10, 14, 8, 12, 16, 10]
    xyz, cells, log = [], ["# Step Time[fs] Ax [angstrom] Ay Az Bx By Bz Cx Cy Cz Volume\n"], []
    pt, oxygen = 0.96, 0.97
    for step, (time, length) in enumerate(zip(times, lengths, strict=True)):
        if step:
            midpoint = (length + lengths[step - 1]) / 2
            elapsed = time - times[step - 1]
            pt += 0.15 * elapsed / midpoint
            oxygen += 0.60 * elapsed / midpoint
        xyz.append(
            f"2\ni={step}, time={time}, E=-2\nPt {pt % 1 * length} 0 0\n"
            f"O {oxygen % 1 * length} 0 0\n"
        )
        cells.append(f"{step} {time} {length} 0 0 0 10 0 0 0 10 {100 * length}\n")
        status = "NOT converged" if step == 3 else "converged"
        log.append(
            f" *** SCF run {status} ***\n ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
            f" MD| Step number {step}\n MD| Time [fs] {time}\n MD| Potential energy [hartree] -2\n"
        )
    (project / "var.xyz").write_text("".join(xyz))
    (project / "run.cell").write_text("".join(cells))
    (project / "run.log").write_text("".join(log))
    (project / "pressure.csv").write_text(
        "step,time_fs,pressure\n"
        + "".join(f"{step},{time},1000\n" for step, time in enumerate(times))
    )
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="variable-cell-lag-msd")
    example["project_root"] = str(project)

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            definitions = (
                await client.call_tool(
                    "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
                )
            ).structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "msd_lag_edges_fs" in definitions["DisplacementOptions"]["properties"]
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="variable.db",
                    segments=[
                        dict(
                            format="cp2k_xyz",
                            path="var.xyz",
                            cell_path="run.cell",
                            log_path="run.log",
                            expected_last_step=5,
                            pressure_path="pressure.csv",
                            pressure_unit="bar",
                            pressure_kind="thermodynamic",
                        )
                    ],
                )
            )
            response = await client.call_tool(
                "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=example)
            )
            result = _ok(response.structuredContent)
            assert result["exclusions"] == {"scf_policy": 1}
            assert result["drift_reference"]["atom_indices"] == [0]
            assert result["blocks"][0]["reference_displacement_angstrom"] == pytest.approx(
                [0.45, 0, 0]
            )
            lags = [
                right - left
                for block in (times[:3], times[4:])
                for left, right in combinations(block, 2)
            ]
            for row in result["lag_msd"]["bins"]:
                lower, upper = row["lag_interval_fs"]
                expected = [lag for lag in lags if lower <= lag < upper]
                assert row["pairs"] == len(expected)
                assert row["mean_observed_lag_fs"] == pytest.approx(sum(expected) / len(expected))
                assert row["element_msd_angstrom2"]["O"] == pytest.approx(
                    sum((0.45 * lag) ** 2 for lag in expected) / len(expected)
                )
            direct = _ok(
                await _call(
                    client,
                    project,
                    "displacement",
                    store_path="variable.db",
                    options=example["request"]["options"] | {"coordinate_frame": "cartesian"},
                )
            )
            assert direct["status"] == "insufficient_contiguous_intervals"
            assert direct["exclusions"]["variable_cell_requires_affine_correction"] == 3
            areal = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="interfacial-areal-density"
            ) | {"project_root": str(project)}
            density = _ok(
                (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=areal),
                    )
                ).structuredContent
            )
            stats = density["observables"]["interface_oxygen_per_angstrom2"]
            assert stats["observations"] == 5
            assert stats["mean"] == pytest.approx(
                sum(1 / (10 * length) for step, length in enumerate(lengths) if step != 3) / 5
            )
            assert density["ensemble_health"]["pressure_mean_within_limit"] is None
            assert density["observables"]["reported_thermodynamic_pressure_gpa"][
                "mean"
            ] == pytest.approx(0.1)
            samples = [1 / (10 * length) for length in lengths]
            pairs = [
                (times[right] - times[left], samples[left], samples[right])
                for block in (range(3), range(4, 6))
                for left, right in combinations(block, 2)
            ]
            observed = density["sampling"]["physical_lag_correlation"]
            for row in observed["bins"]:
                lower, upper = row["lag_interval_fs"]
                expected = [(a, b) for lag, a, b in pairs if lower <= lag < upper]
                assert row["pairs"] == len(expected)
                if len(expected) > 1:
                    assert row["pearson"] == pytest.approx(
                        np.corrcoef(np.asarray(expected).T)[0, 1]
                    )
                else:
                    assert row["pearson"] is None
            assert density["sampling"]["effective_samples"] is None
            limited = _ok(
                await _call(
                    client,
                    project,
                    "analyze",
                    store_path="variable.db",
                    options=areal["request"]["options"] | {"max_correlation_interval_fs": 1.5},
                )
            )
            assert [
                row["pairs"] for row in limited["sampling"]["physical_lag_correlation"]["bins"]
            ] == [1, 0, 0]
            nve = _ok(
                await _call(
                    client,
                    project,
                    "analyze",
                    store_path="variable.db",
                    options={"ensemble": "NVE", "max_abs_drift_ev_per_atom_ps": 1},
                )
            )
            assert nve["ensemble_health"]["drift_applicability"] == (
                "fixed_cell_nve_energy_drift_requires_constant_cell"
            )
            assert nve["ensemble_health"]["drift_within_limit"] is None

    asyncio.run(run())


def test_public_vasp_replay_matches_ase_through_mcp(tmp_path):
    import ase
    import numpy as np

    project = tmp_path.resolve()
    source = Path(ase.__file__).parent / "test/testdata/vasp/vasprun_pstress.xml"
    if not source.is_file():
        pytest.skip("ASE installation excludes native VASP test data")
    local = project / "vasprun.xml"
    local.write_bytes(source.read_bytes())
    cells = read(source, index=":")

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            schema = await client.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", tool=TOOL, detail="full"),
            )
            assert "Segment" in schema.structuredContent["tools"][0]["inputSchema"]["$defs"]
            ingestion = _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="replay.db",
                    execute=True,
                    segments=[dict(format="vasprun_xml", path=local.name, source_kind="replay")],
                )
            )
            assert ingestion["frame_count"] == len(cells)
            for step, atoms in enumerate(cells, 1):
                frame = _ok(
                    await _call(client, project, "frame", store_path="replay.db", step=step)
                )
                assert frame["source"]["source_kind"] == "replay"
                assert frame["scientific_qualification"] == "not_evaluated"
                assert frame["symbols"] == atoms.get_chemical_symbols()
                np.testing.assert_allclose(frame["cell_angstrom"], atoms.cell.array, atol=2e-9)
                np.testing.assert_allclose(frame["positions_angstrom"], atoms.positions, atol=2e-9)
                np.testing.assert_allclose(
                    frame["forces_ev_per_angstrom"], atoms.get_forces(), atol=2e-9
                )
                assert frame["thermo"]["electronic_free_energy_ev"] == pytest.approx(
                    atoms.get_potential_energy(force_consistent=True), rel=0, abs=2e-6
                )

    asyncio.run(run())


def test_nve_split_xml_and_oszicar_energy_definitions(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    fixture = _vasp(project)
    xml = project / fixture["path"]
    template = xml.read_text().replace('name="IBRION">-1', 'name="IBRION">0')
    header, tail = template.split("<calculation>", 1)
    body = tail.split("</calculation>", 1)[0].replace(
        "</energy>", '<i name="kinetic">0.25</i></energy>', 1
    )
    xml.write_text(header + ("<calculation>" + body + "</calculation>") * 3 + "</modeling>")
    _xdatcar(project / "XDATCAR", [(step, 6) for step in range(1, 4)])
    (project / "OSZICAR").write_text(
        "".join(f"{step} T= 300 E= -19.75 F= -20 E0= -20.1 EK= 0.25\n" for step in range(1, 4))
    )
    segments = [
        dict(format="vasprun_xml", path=xml.name, expected_last_step=3, timestep_fs=1),
        dict(
            format="vasp_xdatcar",
            path="XDATCAR",
            thermo_path="OSZICAR",
            expected_last_step=3,
            step_offset=3,
            time_offset_fs=3,
            timestep_fs=1,
        ),
    ]
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="mixed-vasp-energy-health")
    example["project_root"] = str(project)

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            definitions = (
                await client.call_tool(
                    "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
                )
            ).structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "DynamicsContext" in definitions
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="mixed.db",
                    segments=segments,
                )
            )
            response = await client.call_tool(
                "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=example)
            )
            result = _ok(response.structuredContent)
            assert result["energy_basis_counts"]["potential"] == {
                "vasp_oszicar_f": 3,
                "vasp_xml_electronic_free_energy_without_pstress_volume_term": 3,
            }
            assert result["observables"]["nve_total_ev"]["mean"] is None
            assert result["sampling"]["reason"] == "mixed_energy_definitions"
            assert result["ensemble_health"]["fitted_drift_blocks"] == 2
            assert result["ensemble_health"]["drift_within_limit"] is None
            denied = await _call(
                client,
                project,
                "select",
                store_path="mixed.db",
                options={"minimum_spacing_fs": 1},
            )
            assert "selection mixes energy definitions" in denied["result"]["message"]
            for first, last, energy in ((1, 3, -1.75), (4, 6, -19.75)):
                window = _ok(
                    await _call(
                        client,
                        project,
                        "analyze",
                        store_path="mixed.db",
                        options=example["request"]["options"]
                        | {"first_step": first, "last_step": last},
                    )
                )
                assert window["observables"]["nve_total_ev"]["mean"] == energy
                assert window["ensemble_health"]["drift_within_limit"] is True
            static = project / "static.xml"
            static.write_text(xml.read_text().replace('name="IBRION">0', 'name="IBRION">-1'))
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="not-md.db",
                    segments=[segments[0] | {"path": static.name}],
                )
            )
            different = _ok(
                await _call(
                    client,
                    project,
                    "analyze",
                    store_path="not-md.db",
                    options=example["request"]["options"],
                )
            )["ensemble_health"]
            assert different["source_calculation_mode_counts"] == {"single_point": 3}
            assert (
                different["drift_applicability"]
                == "source_contains_non_md_or_mixed_calculation_modes"
            )
            assert different["worst_block_drift_ev_per_atom_ps"] == 0.0
            assert different["drift_within_limit"] is None

    asyncio.run(run())


def test_aimd_nve_tensor_and_frequency_window_match_analytic_signals(tmp_path):
    import numpy as np
    from ase import units
    from ase.data import atomic_masses
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    source = project / "thermo.xyz"
    velocity = project / "thermo.ves"
    stress = project / "thermo.csv"
    frames = 64
    phase = np.arange(frames) * (2 * pi / 32)
    signal = np.stack((np.cos(2 * phase), np.sin(2 * phase)), axis=1)
    with source.open("w") as pos, velocity.open("w") as vel, stress.open("w") as tensor:
        tensor.write("step,time_fs,xx,yy,zz,yz,xz,xy\n")
        for step in range(frames):
            pos.write(
                f"2\ni={step}, time={step}, E={(-2 - step * 0.0001) / units.Hartree:.16g}\n"
                "Pt 0 0 0\nH 1 0 0\n"
            )
            vel.write(
                f"2\ni={step}, time={step}\n"
                f"Pt {2 * np.cos(6 * phase[step]):.16g} {2 * np.sin(6 * phase[step]):.16g} 0\n"
                f"H {signal[step, 0]:.16g} {signal[step, 1]:.16g} 0\n"
            )
            tensor.write(f"{step},{step},10,20,30,4,5,6\n")
    spec = _segment(
        source,
        last=frames - 1,
        velocity_path=velocity.name,
        velocity_unit="angstrom/fs",
        stress_path=stress.name,
        stress_unit="kbar",
        stress_sign="pressure_positive",
    )

    async def run():
        async with _router(project) as client:
            assert (
                "md-analysis"
                in (
                    await client.call_tool("chem_compute_list_servers", {"compact": True})
                ).structuredContent["servers"]
            )
            catalog = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            defs = catalog.structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "pressure_tensor_statistics" in defs["SamplingOptions"]["properties"]
            assert "analysis_max_frequency_thz" in defs["VibrationOptions"]["properties"]
            _ok(
                await _call(
                    client, project, "ingest", store_path="thermo.db", execute=True, segments=[spec]
                )
            )

            async def example(case, overrides=None, **request_values):
                args = skill_example("chem-md-real-compute-runbook", TOOL, case=case)
                args["project_root"] = str(project)
                args["request"].update(request_values)
                args["request"]["options"].update(overrides or {})
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=args),
                    )
                ).structuredContent

            case = "nve-pressure-tensor"
            refused = await example(case, {"kinetic_degrees_of_freedom": 4})
            assert "exceed 3N" in refused["result"]["message"]
            health = _ok(await example(case))
            assert health["velocity_origins"] == {"indexed_xyz": frames}
            assert health["ensemble_health"]["worst_block_drift_ev_per_atom_ps"] == pytest.approx(
                -0.05
            )
            assert health["ensemble_health"]["drift_within_limit"] is True
            expected_temp = atomic_masses[1] / (3 * units.kB * units.fs**2)
            assert health["observables"]["velocity_temperature_k"]["mean"] == pytest.approx(
                expected_temp
            )
            tensor = health["pressure_tensor"]
            assert tensor["unit"] == "GPa"
            assert tensor["source_counts"] == {"stress_csv": frames}
            assert [item["observations"] for item in tensor["components"]] == [frames] * 6
            assert [item["mean"] for item in tensor["components"]] == pytest.approx(
                [1, 2, 3, 0.4, 0.5, 0.6]
            )
            tensor_only = _ok(
                await _call(
                    client,
                    project,
                    "analyze",
                    store_path="thermo.db",
                    options={"pressure_tensor_statistics": True},
                )
            )
            assert tensor_only["pressure_tensor"] == tensor

            case = "velocity-frequency-window"
            rejected = await example(case, {"analysis_max_frequency_thz": 500})
            assert rejected["result"]["blockers"] == ["invalid_aimd_request"]
            clipped = _ok(await example(case))
            spectrum = clipped["spectrum"]
            bins = spectrum["frequencies_thz"]["items"]
            psd = spectrum["density_per_thz"]["items"]
            peak = int(np.argmax(np.square(abs(np.fft.rfft(signal[:32], axis=0))).sum(axis=1)))
            assert bins[np.argmax(psd)] == peak * 1000 / 32
            assert bins[-1] <= 100
            assert spectrum["complete_blocks"] == 2
            assert spectrum["fraction_of_power_in_frequency_window"] == pytest.approx(0.2)
            assert sum(psd) * spectrum["frequency_bin_width_thz"] == pytest.approx(0.2)
            assert spectrum["aliasing_status"] == "not_evaluated_from_sampled_velocities"
            second_group = _ok(
                await example(
                    case, group_offset=1, expected_evidence_sha256=clipped["evidence_sha256"]
                )
            )
            groups = spectrum["groups"]["items"] + second_group["spectrum"]["groups"]["items"]
            assert [group["label"] for group in groups] == ["H", "Pt"]
            assert np.sum(
                [group["density_per_thz"]["items"] for group in groups], axis=0
            ) == pytest.approx(psd)
            full = _ok(await example(case, {"analysis_max_frequency_thz": None}, bin_limit=24))
            assert full["spectrum"]["density_per_thz"]["items"][: len(psd)] == psd
            assert full["spectrum"]["fraction_of_power_in_frequency_window"] == pytest.approx(1)

    asyncio.run(run())


def test_aimd_compound_event_and_background_keep_periodic_source_identity(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    source = project / "compound.xyz"
    tail = project / "compound-restart.xyz"

    def frame(native, step):
        acceptor = 2.8 if step < 1 else 1.2
        hydrogen = "5.3 0.3" if step < 3 else "0.05 0" if step < 5 else "1.05 0"
        return (
            f"4\ni={native}, time={native}, E=-2\nO 5.2 0 0\nH {hydrogen} 0\n"
            f"O {acceptor} 0 0\nPt 0.2 0 0\n"
        )

    source.write_text("".join(frame(step, step) for step in range(4)))
    tail.write_text("".join(frame(step, step + 3) for step in range(6)))
    first = _segment(source, last=3, trajectory_id="compound-example")
    second = _segment(
        tail, last=5, trajectory_id="compound-example", step_offset=3, time_offset_fs=3
    )

    async def run():
        async with _router(project) as client:
            assert (
                "md-analysis"
                in (
                    await client.call_tool("chem_compute_list_servers", {"compact": True})
                ).structuredContent["servers"]
            )
            catalog = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            defs = catalog.structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "InterfaceEventWitnesses" in defs
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="compound.db",
                    execute=True,
                    segments=[first, second],
                )
            )
            args = skill_example(
                "chem-md-real-compute-runbook", TOOL, case="compound-interface-event"
            )
            args["project_root"] = str(project)
            request = args["request"]

            async def page(**updates):
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(
                            server="md-analysis",
                            tool=TOOL,
                            arguments=args | dict(request=request | updates),
                        ),
                    )
                ).structuredContent

            result = _ok(await page())
            assert result["frames"] == []
            evidence = result["event_page"]
            assert evidence["count"] == 1
            event = evidence["items"][0]
            assert event["step"] == 4 and event["confirmation_source"]["native_step"] == 1
            assert event["entry_source"]["segment"] == 0
            assert event["confirmation_source"]["segment"] == 1
            assert event["images"][0] == [-1, 0, 0]
            assert event["witnesses"][0]["step"] == 2
            paged = _ok(
                await page(
                    event_page={"offset": 1, "limit": 1},
                    expected_evidence_sha256=result["evidence_sha256"],
                )
            )
            assert paged["event_page"]["items"] == []
            settings = request["options"]["interface_event_witnesses"] | {"lookback_fs": 1}
            changed = request["options"] | {"interface_event_witnesses": settings}
            assert _ok(await page(options=changed))["event_page"]["count"] == 0
            denied = await page(options=changed, expected_evidence_sha256=result["evidence_sha256"])
            assert "evidence changed" in denied["result"]["message"]
            selected = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="compound.db",
                    execute=True,
                    destination="compound-clips",
                    options=request["options"]
                    | dict(
                        include_event_background=True,
                        per_stratum=1,
                        minimum_spacing_fs=1,
                        max_frames=2,
                        event_clip_max_frames=8,
                    ),
                )
            )
            manifest = json.loads(Path(selected["manifest_path"]).read_text())
            assert {row["event_cohort"] for row in manifest["frames"]} == {"background", "event"}
            assert len(manifest["event_clips"]) == 1
            clip = manifest["event_clips"][0]
            frames = read(project / "compound-clips" / clip["filename"], index=":")
            assert [row.info["aimd_step"] for row in frames] == [3, 4, 5]
            assert all(row.get_chemical_symbols() == ["O", "H", "O", "Pt"] for row in frames)
            assert [row["source"]["segment"] for row in clip["frames"]] == [0, 1, 1]
            phased = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="compound.db",
                    options=request["options"]
                    | dict(
                        minimum_spacing_fs=1,
                        per_stratum=4,
                        stratify_event_phase=True,
                        interface_event=request["options"]["interface_event"] | {"before_fs": 2},
                    ),
                )
            )
            assert [(row["step"], row["event_cohort"]) for row in phased["frames"]] == [
                (2, "before"),
                (3, "observation"),
                (4, "observation"),
                (5, "after"),
            ]
            hydrogen_bond = request["options"]["interface_event"]
            coadsorption = settings["conditions"][0]
            transfer = dict(
                kind="proton_transfer", minimum_event_separation_fs=3, before_fs=1, after_fs=1
            )
            three_signals = request["options"] | dict(
                interface_event=transfer,
                interface=dict(
                    surface_atoms=[3],
                    oxygen_atoms=[0, 2],
                    hydrogen_atoms=[1],
                    coordination_cutoff_angstrom=2,
                ),
                interface_event_witnesses=dict(
                    lookback_fs=4, minimum_shared_atoms=2, conditions=[coadsorption, hydrogen_bond]
                ),
            )
            transferred = _ok(await page(options=three_signals))
            transfer_event = transferred["event_page"]["items"][0]
            assert transfer_event["step"] == 6 and transfer_event["atom_indices"] == [0, 1, 2]
            assert [witness["step"] for witness in transfer_event["witnesses"]] == [2, 4]
            # Lose the first acceptor sample. Recovery must not splice the event across the hole.
            tail.write_text("".join(frame(step, step + 3) for step in (0, 1, 3, 4, 5)))
            repaired = _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="compound.db",
                    execute=True,
                    replace_changed_suffix=True,
                    start_segment=1,
                    segments=[second],
                )
            )
            assert repaired["discontinuities"] == 1 and repaired["first_recomputed_segment"] == 1
            assert _ok(await page(options=three_signals))["event_page"]["count"] == 0
            stale = await page(
                options=three_signals, expected_evidence_sha256=transferred["evidence_sha256"]
            )
            assert "evidence changed" in stale["result"]["message"]

    asyncio.run(run())


def test_aimd_window_mcp_to_interface_with_charge_and_broken_grid(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    xyz = project / "window-pos.xyz"
    xyz.write_text(
        "".join(
            f"3\ni={step}, time={step * 2}, E=-2\nPt 0 0 0\nC 0 0 1\nN 0 0 2\n" for step in range(8)
        )
    )
    original = xyz.read_text()
    spec = _segment(xyz, last=7, trajectory_id="window-example")
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="interface-window")
    example["project_root"] = str(project)

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            both = await client.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", tools=[TOOL, "md_analysis_interface"], detail="full"),
            )
            schemas = {row["name"]: row["inputSchema"] for row in both.structuredContent["tools"]}
            assert "ExportWindow" in schemas[TOOL]["$defs"]
            assert "charge_profile" in schemas["md_analysis_interface"]["properties"]

            async def export():
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=example),
                    )
                ).structuredContent

            async def ingest(**updates):
                return _ok(
                    await _call(
                        client,
                        project,
                        "ingest",
                        store_path="native.db",
                        segments=[spec],
                        execute=True,
                        **updates,
                    )
                )

            xyz.write_text(original.replace("i=3, time=6", "i=3, time=7"))
            await ingest()
            irregular = await export()
            assert "uniform step and time intervals" in irregular["result"]["message"]
            xyz.write_text(
                original.replace("3\ni=3, time=6, E=-2\nPt 0 0 0\nC 0 0 1\nN 0 0 2\n", "")
            )
            await ingest(replace_changed_suffix=True)
            gap = await export()
            assert "missing or unresolved frame" in gap["result"]["message"]
            assert not (project / "interface-window").exists()
            xyz.write_text(original)
            await ingest(replace_changed_suffix=True)
            report = _ok(await export())
            assert report["frame_count"] == 8
            assert (
                hashlib.sha256(
                    (project / "interface-window" / "window.extxyz").read_bytes()
                ).hexdigest()
                == report["file_sha256"]["window.extxyz"]
            )
            args = report["interface_inputs"] | dict(
                discard_ps=0,
                stride=1,
                surface=[0],
                carbon=[1],
                nitrogen=[2],
                edges_nm=[0, 0.3],
                block_frames=2,
                extract=list(range(8)),
                charge_profile=dict(charges_e=[0, 0.1, -0.1], source_ref="synthetic-order"),
            )

            async def profile(arguments):
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(
                            server="md-analysis", tool="md_analysis_interface", arguments=arguments
                        ),
                    )
                ).structuredContent

            invalid = await profile(
                args | {"charge_profile": dict(charges_e=[0], source_ref="bad")}
            )
            assert invalid["status"] != "ok"
            measured = _ok(await profile(args))
            assert measured["time_ps"] == pytest.approx([0.002 * step for step in range(8)])
            assert measured["frames"] == 8
            assert measured["snapshots"][-1]["step"] == 7
            assert measured["charge_profile"]["net_cell_charge_e"] == pytest.approx(0)
            assert measured["charge_profile"]["source_ref"] == "synthetic-order"
            direct = await client.call_tool(
                "chem_compute_list_tools",
                dict(
                    server="chem-compute",
                    tool="chem_compute_campaign_plan_followups",
                    detail="full",
                ),
            )
            assert direct.structuredContent["tool_count"] == 1
            profile_input = dict(
                result=measured,
                paths=args["paths"],
                topology=args["topology"],
                sampling_ref=report["manifest_sha256"],
                input_sha256=report["input_sha256"],
                symbols=["Pt", "C", "N"],
                particle_ids=[0, 1, 2],
                surface=[0],
                carbon=[1],
                nitrogen=[2],
                temperature_k=300.0,
            )
            planned = await client.call_tool(
                "chem_compute_campaign_plan_followups",
                dict(
                    task=dict(
                        task_id="aimd-window-replay",
                        task_family="md_interface",
                        gate_status="PASS",
                        handoff=dict(
                            md_analysis=profile_input, center=0, cutoff_angstrom=2.1, target="dft"
                        ),
                    )
                ),
            )
            payload = planned.structuredContent
            assert payload["status"] == "ok", payload
            entry = payload["required_followups"][0]
            assert entry["particle_ids"] == [0, 1, 2]
            assert entry["md_source"]["sampling_ref"] == report["manifest_sha256"]
            assert entry["md_source"]["input_identity_checked"]
            assert report["sampling_weighting"] == "uniform_saved_frame_grid"

            equilibrium_args = {k: v for k, v in args.items() if k != "charge_profile"}
            equilibrium_args["edges_nm"] = [0, 0.25]
            equal_weight = _ok(await profile(equilibrium_args))
            context = dict(
                temperature_k=300.0,
                unit="eV",
                reference_state="solution-1M",
                method_profile="fixture",
            )
            species = {
                "*": dict(context, formula="", sites={"M": 1}, charge=0, g_ev=0, evidence="fixture")
            }
            steps = []
            for name, formula in (("CO", "CO"), ("NH3", "NH3")):
                base = dict(context, formula=formula, charge=0, g_ev=0, evidence="fixture")
                species[name] = dict(base, sites={})
                species[name + "*"] = dict(base, sites={"M": 1})
                species[name + "out"] = dict(base, sites={}, activity=0.0)
                for label, reactants, products in (
                    (name, {name: 1, "*": 1}, {name + "*": 1}),
                    (name + "out", {name + "*": 1}, {name + "out": 1, "*": 1}),
                ):
                    steps.append(
                        dict(
                            context,
                            reactants=reactants,
                            products=products,
                            ts=label,
                            forward_barrier_ev=0.76,
                            imaginary_modes=1,
                            connectivity_evidence=f"fixture-{label}",
                        )
                    )
            handoff = dict(
                model="open",
                time_s=20.0,
                pools={"M": 1.0},
                initial={"*": 1.0, "CO*": 0.0, "NH3*": 0.0},
                residual_tolerance_s_inv=1e-8,
                species=species,
                steps=steps,
                md_analysis=profile_input | {"result": equal_weight},
                local_activity=dict(
                    model="constant_activity_coefficient",
                    standard_mol_L=1.0,
                    max_mol_L=100.0,
                    applicability="synthetic bridge test",
                    reference_state="solution-1M",
                    bin_nm=[0.0, 0.25],
                    markers={"C": "CO", "N": "NH3"},
                    activity_coefficients={
                        marker: dict(gamma=1.0, evidence="fixture", range_mol_L=[0, 100])
                        for marker in ("C", "N")
                    },
                    identity_ref="fixture-topology",
                    products=["COout", "NH3out"],
                ),
            )

            async def kinetics(data):
                reply = await client.call_tool(
                    "chem_compute_campaign_plan_followups",
                    dict(
                        task=dict(
                            task_id="aimd-window-kinetics",
                            task_family="microkinetics",
                            gate_status="PASS",
                            handoff=data,
                        )
                    ),
                )
                return reply.structuredContent

            rates = await kinetics(handoff)
            assert rates["status"] == "ok", json.dumps(rates)
            predicted = rates["required_followups"][0]
            assert predicted["selectivity"]["COout"] == pytest.approx(0.5)
            area_nm2 = 0.6 * 0.5
            concentration = 1 / (area_nm2 * 0.25 * 0.602214076)
            assert predicted["reservoir_activities"] == pytest.approx(
                {"CO": concentration, "NH3": concentration, "COout": 0.0, "NH3out": 0.0}
            )
            bad_weights = dict(equal_weight, C=equal_weight["C"] | {"mol_L": [concentration / 2]})
            bad_topology = profile_input | {"result": equal_weight, "symbols": ["Pt", "N", "C"]}
            for tampered in (profile_input | {"result": bad_weights}, bad_topology):
                denied = await kinetics(handoff | {"md_analysis": tampered})
                assert denied["status"] == "BLOCK", denied
            geometry_file = Path(args["topology"])
            saved = geometry_file.read_bytes()
            geometry_file.write_bytes(saved + b"\n")
            assert (await kinetics(handoff))["status"] == "BLOCK"
            geometry_file.write_bytes(saved)
            assert (await kinetics(handoff))["status"] == "ok"

            replica = project / "replica-pos.xyz"
            replica.write_text(original.replace("C 0 0 1", "C 0 0 2.5"))
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="replica.db",
                    execute=True,
                    segments=[_segment(replica, last=7, trajectory_id="window-example-replica")],
                )
            )
            other = _ok(
                await _call(
                    client,
                    project,
                    "export_window",
                    store_path="replica.db",
                    execute=True,
                    destination="interface-replica",
                    first_step=0,
                    last_step=7,
                )
            )
            shared = args | dict(seed=5, edges_nm=[0, 0.2, 0.3], extract=[7])
            with_replica = _ok(
                await profile(
                    shared | {"replicas": [dict(seed=7, paths=other["interface_inputs"]["paths"])]}
                )
            )
            c, d = (item["C"]["mol_L"] for item in with_replica["replicas"])
            assert with_replica["ensemble"]["C"]["replica_sem_mol_L"] == pytest.approx(
                [abs(a - b) / 2 for a, b in zip(c, d, strict=True)]
            )
            aliased = await profile(shared | {"replicas": [dict(seed=7, paths=args["paths"])]})
            assert aliased["status"] != "ok"

    asyncio.run(run())


def test_block_pressure_uncertainty_matches_independent_block_means(tmp_path):
    from math import sqrt
    from statistics import stdev

    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    xyz = project / "pressure.xyz"
    pressure = project / "pressure.csv"
    _cp2k(xyz, range(26))
    pressure.write_text(
        "step,time_fs,pressure\n"
        + "".join(f"{step},{step},{step // 4 + 1}\n" for step in range(26))
    )
    spec = _segment(
        xyz,
        last=25,
        pressure_path=pressure.name,
        pressure_kind="thermodynamic",
        pressure_unit="GPa",
    )
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="pressure-block-uncertainty")
    example["project_root"] = str(project)

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert (
                "uncertainty_block_frames"
                in schema.structuredContent["tools"][0]["inputSchema"]["$defs"]["SamplingOptions"][
                    "properties"
                ]
            )
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="pressure-blocks.db",
                    execute=True,
                    segments=[spec],
                )
            )

            async def analyze(**options):
                args = example | {
                    "request": example["request"]
                    | {"options": example["request"]["options"] | options}
                }
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=args),
                    )
                ).structuredContent

            small = _ok(await analyze(last_step=7))["sampling"]["uncertainty"]
            assert small["status"] == "insufficient_complete_blocks"
            assert small["standard_error"] is None
            data = _ok(await analyze())["sampling"]["uncertainty"]
            assert data["complete_blocks"] == 6
            assert data["discarded_observations"] == 2
            assert data["mean"] == pytest.approx(3.5)
            assert data["equilibration"]["mean_difference"] == pytest.approx(3)
            expected = stdev(range(1, 7)) / sqrt(6)
            assert data["standard_error"] == pytest.approx(expected)
            assert data["interval_95"] == pytest.approx(
                [3.5 - 2.5705818366 * expected, 3.5 + 2.5705818366 * expected]
            )

    asyncio.run(run())


def test_dissociation_and_static_geometry_share_periodic_atom_mapping(tmp_path):
    import numpy as np
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    source, tail = project / "contact.xyz", project / "separate.xyz"

    def frame(native, x):
        return (
            f"4\ni={native}, time={native}, E=-2\nH {x} 0 0\nPt 0.4 0 0\nCu 5.5 0 0\n"
            f"O {(x - 0.2) % 6} 0 0\n"
        )

    source.write_text("".join(frame(step, x) for step, x in enumerate([5.95, 5.8, 5.7, 5.6])))
    tail.write_text("".join(frame(step, x) for step, x in enumerate([5.6, 3, 3.2, 3.1, 3.4])))
    first = _segment(source, last=3, trajectory_id="static-example")
    second = _segment(tail, last=4, trajectory_id="static-example", step_offset=3, time_offset_fs=3)
    example = skill_example(
        "chem-md-real-compute-runbook", TOOL, case="dissociation-static-geometry"
    )
    example["project_root"] = str(project)

    async def run():
        async with _router(project) as client:
            assert (
                "md-analysis"
                in (
                    await client.call_tool("chem_compute_list_servers", {"compact": True})
                ).structuredContent["servers"]
            )
            catalog = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert (
                "static_geometry_format"
                in catalog.structuredContent["tools"][0]["inputSchema"]["$defs"][
                    "SelectionOptions"
                ]["properties"]
            )
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="dissociation.db",
                    execute=True,
                    segments=[first, second],
                )
            )

            async def select(destination, options):
                args = example | {
                    "request": example["request"] | {"destination": destination, "options": options}
                }
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=args),
                    )
                ).structuredContent

            options = example["request"]["options"]
            bad = await select("bad", options | {"max_export_bytes": 100})
            assert "export_byte_budget_exceeded" in bad["result"]["message"]
            assert not (project / "bad").exists()
            selected = _ok(await select("dissociation-static", options))
            assert selected["interface_event_count"] == 1
            ready = json.loads(Path(selected["manifest_path"]).read_text())
            for item in ready["frames"]:
                paths = project / "dissociation-static"
                file = item["static_geometry"]["filename"]
                atoms = read(paths / file, format="vasp")
                reference = read(paths / item["filename"], format="extxyz")
                assert atoms.get_chemical_symbols() == reference.get_chemical_symbols()
                assert atoms.positions == pytest.approx(reference.positions)
                assert atoms.cell.array == pytest.approx(reference.cell.array)
            event = next(
                item["interface_event"] for item in ready["frames"] if "interface_event" in item
            )
            assert event["before_source"]["step"] == 3
            assert event["confirmation_source"]["segment"] == 1
            assert event["step"] == 5
            assert event["pair_atoms"] == [[0, 1], [0, 2]]
            third_path = project / "rejoin.xyz"
            third_path.write_text(
                "".join(frame(step, x) for step, x in enumerate([3.4, 5.95, 5.95, 5.95]))
            )
            third = _segment(
                third_path, last=3, trajectory_id="static-example", step_offset=7, time_offset_fs=7
            )
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="dissociation.db",
                    execute=True,
                    start_segment=2,
                    segments=[third],
                )
            )
            leaving = options["interface_event"]
            rebound = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="dissociation.db",
                    event_page={"offset": 0, "limit": 1},
                    options=dict(
                        interface_event=leaving
                        | dict(
                            kind="multicenter_binding",
                            atoms=None,
                            coordination_pairs=[[0, 1], [3, 2]],
                        ),
                        interface_event_witnesses=dict(lookback_fs=5, conditions=[leaving]),
                    ),
                )
            )
            assert rebound["event_page"]["count"] == 1
            joined = rebound["event_page"]["items"][0]
            assert joined["step"] == 9
            assert joined["witnesses"][0]["step"] == 5
            assert joined["images"] == [[1, 0, 0], [0, 0, 0]]
            assert joined["pair_atoms"] == [[0, 1], [3, 2]]
            tail.write_text(tail.read_text().replace("H 3.2", "H 5.5"))
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="dissociation.db",
                    execute=True,
                    replace_changed_suffix=True,
                    start_segment=1,
                    segments=[second, third],
                )
            )
            refused = await _call(
                client,
                project,
                "bind",
                store_path="dissociation.db",
                selection_manifest_path="dissociation-static/manifest.json",
                selection_manifest_sha256=selected["manifest_sha256"],
                method_ref="pbe",
                energy_kind="potential_ev",
                labels=[
                    dict(
                        frame_id=ready["frames"][0]["frame_id"],
                        label_step=0,
                        source_to_label_atom_index=[0, 1, 2, 3],
                        label_store_path="absent.db",
                    )
                ],
            )
            assert "selection event evidence changed" in refused["result"]["message"]
            new = _ok(await select("refreshed", options | {"static_geometry_format": "cp2k"}))
            assert all(
                item["static_geometry"]["required_run_type"] == "ENERGY_FORCE"
                for item in new["frames"]
            )
            rebuilt = json.loads(Path(new["manifest_path"]).read_text())
            for item in rebuilt["frames"]:
                prepared = item["static_geometry"]
                atoms = read(project / "refreshed" / prepared["filename"], format="xyz")
                assert atoms.get_chemical_symbols() == item["geometry"]["symbols"]
                assert atoms.positions == pytest.approx(
                    np.asarray(item["geometry"]["positions_angstrom"])
                )
                assert prepared["cell_angstrom"] == item["geometry"]["cell_angstrom"]

    asyncio.run(run())


def test_xml_and_outcar_resume_across_replaced_partial_records(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    fixture = _vasp(project)
    template = (project / fixture["path"]).read_text().replace("-1</i>", "0</i>", 1)
    header, child = template.split("<calculation>", 1)
    record = ("<calculation>" + child.split("</calculation>", 1)[0] + "</calculation >").replace(
        "</energy>", '<i name="kinetic">0.25</i></energy>', 1
    )
    xml, log = project / "vasprun.xml", project / "OUTCAR"
    xml.write_text(header + record * 2 + "<calculation><str")

    def ionic(step, energy=-2):
        return f"Iteration {step}(1)\naborting loop because EDIFF is reached\nfree energy TOTEN = {energy}\n"

    # Step two is complete in the log and its following iteration begins.
    log.write_text(ionic(1) + ionic(2) + "Iteration 3(1)\nfree energy TOT")
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="xml-log-watermark")
    example["project_root"] = str(project)
    spec = example["request"]["segments"][0]

    async def run():
        async with _router(project) as left, _router(project) as right:
            servers = await left.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            full = await left.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert (
                "log_path"
                in full.structuredContent["tools"][0]["inputSchema"]["$defs"]["Segment"][
                    "properties"
                ]
            )

            async def submit(client):
                return (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=example),
                    )
                ).structuredContent

            first = await submit(left)
            assert first["status"] == "partial"
            assert first["result"]["frame_count"] == 2
            assert first["result"]["pending_tail"]["native_step"] == 3
            xml.write_text(header + record * 4 + "</modeling>")
            second = await submit(right)
            assert second["status"] == "partial" and second["result"]["frame_count"] == 2
            assert second["result"]["pending_tail"]["path"] == str(log)
            assert second["result"]["source_bytes_hashed"] == xml.stat().st_size
            log.write_text(ionic(1) + ionic(2) + ionic(3, -12) + ionic(4))
            conflict = await submit(left)
            assert conflict["status"] == "partial" and conflict["result"]["frame_count"] == 2
            assert conflict["result"]["pending_tail"] | {"message": None} == {
                "path": str(log),
                "native_step": 3,
                "code": "companion_energy_conflict",
                "message": None,
            }
            log.write_text("".join(ionic(i) for i in range(1, 5)))
            spec["allow_partial_tail"] = False
            responses = [_ok(reply) for reply in await asyncio.gather(submit(left), submit(right))]
            assert sorted(item["normalized_source_frames_read"] for item in responses) == [0, 2]
            assert all(item["frame_count"] == 4 for item in responses)
            assert (
                _ok(
                    await _call(
                        right,
                        project,
                        "ingest",
                        store_path="reference.db",
                        execute=True,
                        segments=[spec],
                    )
                )["frame_count"]
                == 4
            )
            for step in (2, 3, 4):
                resumed = _ok(
                    await _call(left, project, "frame", store_path="xml-tail.db", step=step)
                )
                complete = _ok(
                    await _call(right, project, "frame", store_path="reference.db", step=step)
                )
                assert resumed == dict(complete, store_path=resumed["store_path"])
                assert resumed["scf"] == "converged"
                assert resumed["force_source"] == "vasprun_xml"
                assert resumed["thermo"]["kinetic_ev"] == 0.25

    asyncio.run(run())


def test_aimd_open_cp2k_tail_repair_and_concurrent_seal(tmp_path):
    project = tmp_path.resolve()
    source = project / "cp2k-pos.xyz"
    _cp2k(source, [0, 1])
    with source.open("a") as handle:
        handle.write("1\ni=2, time=2, E=-2\n")
    spec = _segment(source, last=2, allow_partial_tail=True)

    async def ingest(client, segment):
        return await _call(
            client, project, "ingest", execute=True, store_path="tail.db", segments=[segment]
        )

    async def seal():
        async with _router(project) as client:
            return _ok(await ingest(client, dict(spec, allow_partial_tail=False)))

    async def run():
        async with _router(project) as client:
            first = await ingest(client, spec)
            assert first["status"] == "partial"
            assert first["result"]["frame_count"] == 2
            assert first["result"]["pending_tail"]["code"] == "truncated_frame"
            assert (
                _ok(await _call(client, project, "frame", store_path="tail.db", step=1))["time_fs"]
                == 1
            )
            original = source.read_text()
            source.write_text(original.replace("H 3 0 0", "H 4 0 0", 1) + "H 3 0 0\n")
            rejected = await ingest(client, spec)
            assert rejected["result"]["error"]["code"] == "tail_prefix_changed"
            stale = await _call(client, project, "inspect", store_path="tail.db")
            assert stale["result"]["blockers"] == ["committed_source_changed"]
            source.write_text(original + "H 3 0 0\n")
            sealed = await asyncio.gather(seal(), seal())
            assert sorted(item["committed_segments_updated"] for item in sealed) == [0, 1]
            assert all(item["frame_count"] == 3 and not item["open_segment"] for item in sealed)
            inspected = _ok(await _call(client, project, "inspect", store_path="tail.db"))
            assert inspected["segments"]["items"][0]["expected_end_verified"]

    asyncio.run(run())


def test_aimd_mcp_fills_anchored_gap_and_budgeted_species_selection(tmp_path):
    project = tmp_path.resolve()
    main, repair = project / "main.xyz", project / "repair.xyz"

    def frames(path, steps):
        with path.open("w") as handle:
            for step in steps:
                hydrogen = "5.9 0 0" if step % 2 else "2.5 0 0"
                handle.write(f"3\ni={step}, time={step}, E=-2\nPt 0 0 0\nO 0.7 0 0\nH {hydrogen}\n")

    frames(main, [0, 2, 3])
    frames(repair, [0, 1])
    base, patch = _segment(main, last=3), _segment(repair, last=None, fill_missing_steps=True)
    interface = dict(
        surface_atoms=[0], oxygen_atoms=[1], hydrogen_atoms=[2], coordination_cutoff_angstrom=1
    )
    options = dict(
        first_step=0,
        minimum_spacing_fs=1,
        observable="interface_oxygen_count",
        interface=interface,
        local_environment=dict(centers=[1, 2], neighbors=[0, 1, 2], cutoff_angstrom=1),
        max_frames=2,
        max_export_bytes=32000,
    )

    async def run():
        async with _router(project) as client:
            cold = _ok(
                await _call(
                    client, project, "ingest", execute=True, store_path="gap.db", segments=[base]
                )
            )
            assert cold["discontinuities"] == 1
            invalid = await _call(
                client, project, "ingest", execute=True, store_path="gap.db", segments=[base, patch]
            )
            assert invalid["result"]["error"]["code"] == "gap_repair_anchor_missing"
            frames(repair, [0, 1, 2])
            fixed = _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="gap.db",
                    segments=[base, patch],
                )
            )
            assert (fixed["frame_count"], fixed["discontinuities"]) == (4, 0)
            inspect = _ok(await _call(client, project, "inspect", store_path="gap.db"))
            assert inspect["segments"]["items"][1]["recovered_frames"] == 1
            too_small = await _call(
                client,
                project,
                "select",
                execute=True,
                store_path="gap.db",
                destination="small",
                options=dict(options, max_export_bytes=1),
            )
            assert too_small["result"]["message"] == "export_byte_budget_exceeded"
            assert not (project / "small").exists()
            selected = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    execute=True,
                    store_path="gap.db",
                    destination="selection",
                    options=options,
                )
            )
            assert selected["selected_frame_count"] == 2
            classes = {
                (row["central_species"], tuple(sorted(row["neighbor_counts"].items())))
                for row in selected["strata"]
            }
            assert ("O", (("H", 1), ("Pt", 1))) in classes
            assert ("O", (("Pt", 1),)) in classes
            assert abs(selected["frames"][0]["time_fs"] - selected["frames"][1]["time_fs"]) >= 1
            frames(repair, [0, 1])
            stale = await _call(
                client,
                project,
                "inspect",
                store_path="gap.db",
                report_stale_segments=True,
            )
            assert stale["status"] == "partial"
            evidence = stale["result"]
            assert evidence["stale_segment_indices"] == [1]
            assert evidence["frames_available_for_analysis"] is False
            assert [
                row["source_verification"]["verified"] for row in evidence["segments"]["items"]
            ] == [True, False]

    asyncio.run(run())


def test_decimal_lag_bins_keep_restarted_cp2k_pairs_and_periodic_steps(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    project = tmp_path.resolve()
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="decimal-restart-lags")
    example["project_root"] = str(project)
    store = example["request"]["store_path"]
    segments = []
    for start in (0, 5):
        xyz = project / f"part-{start}.xyz"
        # The second file restarts its clock at zero and repeats step 5 in another image.
        with xyz.open("w") as stream:
            for local in range(6):
                step = start + local
                x = 5.96 + step / 100 - (6 if start else 0)
                stream.write(
                    f"1\ni={local}, time={local / 10}, E={-2 + (step % 2) / 100}\nH {x} 0 0\n"
                )
        segments.append(
            _segment(
                xyz,
                last=5,
                trajectory_id="decimal-restart",
                step_offset=start,
                time_offset_fs=12345 + start / 10,
                timestep_fs=0.1,
            )
        )

    async def run():
        async with _router(project) as client:
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "md-analysis" in servers.structuredContent["servers"]
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            defs = schema.structuredContent["tools"][0]["inputSchema"]["$defs"]
            assert "correlation_lag_edges_fs" in defs["SamplingOptions"]["properties"]
            assert "msd_lag_edges_fs" in defs["DisplacementOptions"]["properties"]
            for index, segment in enumerate(segments):
                result = _ok(
                    await _call(
                        client,
                        project,
                        "ingest",
                        store_path=store,
                        execute=True,
                        segments=[segment],
                        start_segment=index,
                    )
                )
                assert result["frame_count"] == 6 + index * 5
            inspected = _ok(await _call(client, project, "inspect", store_path=store))
            assert inspected["segments"]["items"][1]["overlap_frames"] == 1
            assert result["discontinuities"] == 0
            request = example["request"]["options"]
            motion = _ok(
                (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=TOOL, arguments=example),
                    )
                ).structuredContent
            )
            analysis = _ok(
                await _call(
                    client,
                    project,
                    "analyze",
                    store_path=store,
                    options=dict(
                        observable="potential_ev",
                        max_correlation_interval_fs=0.1,
                        correlation_lag_edges_fs=request["msd_lag_edges_fs"],
                    ),
                )
            )
            lag = motion["lag_msd"]["bins"]
            correlation = analysis["sampling"]["physical_lag_correlation"]["bins"]
            assert [b["pairs"] for b in lag] == [10, 9, 8]
            assert [b["pairs"] for b in correlation] == [10, 9, 8]
            assert [b["pearson"] for b in correlation] == pytest.approx([-1, 1, -1])
            assert [b["element_msd_angstrom2"]["H"] for b in lag] == pytest.approx(
                [0.0001, 0.0004, 0.0009]
            )
            assert motion["contiguous_intervals"] == 10
            assert motion["lag_msd"]["diffusion_coefficient_status"] == "not_evaluated"
            exported = _ok(
                await _call(
                    client,
                    project,
                    "export_window",
                    store_path=store,
                    execute=True,
                    first_step=0,
                    last_step=10,
                    destination="uniform",
                )
            )
            assert exported["frame_count"] == 11
            clock = exported["interface_inputs"]["aimd"]
            assert clock["frame_interval_fs"] == pytest.approx(0.1)
            assert clock["first_time_ps"] == pytest.approx(12.345)

    asyncio.run(run())


def test_restart_cannot_hide_failed_scf_behind_unknown_frame(tmp_path):
    def segment(start):
        xyz = tmp_path / f"part-{start}.xyz"
        log = xyz.with_suffix(".log")
        steps = range(start, start + 3)
        _cp2k(xyz, steps)
        log.write_text("".join(
            f" *** SCF run {'NOT ' if i == 2 else ''}converged ***\n"
            " ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
            f" MD| Step number {i}\n MD| Time [fs] {i}\n MD| Potential energy [hartree] -2\n"
            for i in steps
        ))
        return _segment(xyz, last=start + 2, trajectory_id="cp2k-md", log_path=log.name)

    first, second = segment(0), segment(2)
    unknown = {k: v for k, v in first.items() if k != "log_path"}

    async def run():
        async with _router(tmp_path) as client:
            async def query(operation, store="restart.db", **args):
                return await _call(client, tmp_path, operation, store_path=store, **args)

            rejected = await query("ingest", execute=True, segments=[unknown, second])
            assert rejected["status"] == "partial", rejected
            assert rejected["result"]["error"]["code"] == "restart_overlap_conflict"
            assert "SCF" in rejected["result"]["error"]["message"]
            assert _ok(await query("inspect"))["frame_count"] == 3
            assert _ok(await query("frame", step=2))["scf"] == "unknown"

            # Restore the first log too; the failed anchor breaks both adjacent intervals.
            store = "verified.db"
            merged = _ok(await query("ingest", store, execute=True, segments=[first, second]))
            assert merged["frame_count"] == 5
            assert _ok(await query("frame", store, step=2))["scf"] == "failed"
            assert _ok(await query("analyze", store))["excluded_scf_frames"] == 1
            motion = _ok(await query(
                "displacement", store, options=dict(max_interval_fs=1, max_displacement_angstrom=1)
            ))
            assert motion["contiguous_intervals"] == 2

            # An older sealed index needs an explicit suffix replay even if hashes match.
            with sqlite3.connect(tmp_path / store) as db:
                db.execute("UPDATE segments SET audit=json_remove(audit, '$.overlap_policy')")
            db.close()
            assert _ok(await query("inspect", store))["parser_refresh_from_segment"] == 1
            fresh = _ok(await query(
                "ingest", store, execute=True, segments=[second],
                start_segment=1, replace_changed_suffix=True,
            ))
            assert fresh["recomputed_source_frames"] == 3
            assert "parser_refresh_from_segment" not in fresh

    asyncio.run(run())


def test_aimd_unpaired_frame_cannot_make_a_plateau_look_independent(tmp_path):
    async def run():
        async with _router(tmp_path) as client:
            xyz = tmp_path / "plateau.xyz"
            # A lone pre-gap frame cannot contribute to any within-block pair.
            for name, delta in (("flat", 0.0), ("alternating", 1e-11)):
                with xyz.open("w") as out:
                    out.write("1\ni=0, time=0, E=-2.000001\nH 0 0 0\n")
                    for i in range(2, 48):
                        out.write(f"1\ni={i}, time={i}, E={-2 + (i % 2) * delta}\nH 0 0 0\n")
                store = f"{name}.db"
                ingested = _ok(await _call(
                    client, tmp_path, "ingest", execute=True, store_path=store,
                    segments=[_segment(xyz, last=47)],
                ))
                assert ingested["discontinuities"] == 1
                sampling = _ok(await _call(
                    client, tmp_path, "analyze", store_path=store,
                    options=dict(observable="potential_ev", correlation_lag_edges_fs=[1, 2, 3]),
                ))["sampling"]
                bins = sampling["physical_lag_correlation"]["bins"]
                assert [b["pairs"] for b in bins] == [45, 44]
                if delta:
                    assert [b["pearson"] for b in bins] == pytest.approx([-1, 1])
                else:
                    assert sampling["effective_samples"] is None, sampling
                    assert sampling["recommended_stride_frames"] is None
                    assert [b["pearson"] for b in bins] == [None, None]

    asyncio.run(run())


def test_interface_discard_preserves_decimal_aimd_window_endpoint(tmp_path):
    from math import nextafter

    async def run():
        async with _router(tmp_path) as client:
            xyz = tmp_path / "grid.xyz"
            xyz.write_text("".join(
                f"3\ni={i}, time={10 + i / 10:.1f}, E=-2\nPt 0 0 0\nC 0 0 1\nN 0 0 2\n"
                for i in range(8)
            ))
            _ok(await _call(
                client, tmp_path, "ingest", store_path="grid.db", execute=True,
                segments=[_segment(xyz, last=7)],
            ))
            exported = _ok(await _call(
                client, tmp_path, "export_window", store_path="grid.db", execute=True,
                first_step=0, last_step=7, destination="window",
            ))
            args = exported["interface_inputs"] | dict(
                stride=1, surface=[0], carbon=[1], nitrogen=[2],
                edges_nm=[0, 0.3], block_frames=1, extract=[0],
            )
            for cutoff, first in ((0.0103, 3), (nextafter(0.0103, 1), 4)):
                response = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_interface",
                         arguments=args | {"discard_ps": cutoff}),
                )
                result = _ok(response.structuredContent)
                assert result["frames"] == 8 - first
                assert result["snapshots"][0]["step"] == first
                assert result["time_ps"] == [(100 + i) / 10000 for i in range(first, 8)]

    asyncio.run(run())


def test_slab_motion_and_interface_ignore_tilt_of_nonperiodic_vector(tmp_path):
    xyz = tmp_path / "slab.xyz"
    xyz.write_text("".join(
        f"2\ni={i}, time={i * 100}\nPt 0 0 0\nO {x} 0 {2 * (i + 1)}\n"
        for i, x in enumerate((0.1, 6.0, 5.9))
    ))

    async def run():
        async with _router(tmp_path) as client:
            for tilt in (0, 30):
                # Shear the open direction by five in-plane repeats. Neither
                # the periodic translations nor the Cartesian coordinates change.
                store = f"slab-{tilt}.db"
                segment = _segment(xyz, last=2, pbc=[True, True, False])
                segment["fixed_cell_angstrom"] = [[6, 0, 0], [0, 6, 0], [tilt, 0, 8]]
                _ok(await _call(
                    client, tmp_path, "ingest", store_path=store, execute=True, segments=[segment],
                ))
                motion = _ok(await _call(
                    client, tmp_path, "displacement", store_path=store, options=dict(
                        atoms=[1], molecules={"oxygen": [1]}, surface_atoms=[0],
                        surface_cutoff_angstrom=2.1, max_displacement_angstrom=2.2,
                        max_interval_fs=100, msd_lag_edges_fs=[100, 200, 300],
                    ),
                ))
                assert motion["contiguous_intervals"] == 2, motion["exclusions"]
                assert motion["blocks"][0]["molecules"]["oxygen"]["observed_anchor_layers"] == {
                    "interface": 1, "outside": 2,
                }
                bins = motion["lag_msd"]["bins"]
                assert [b["element_msd_angstrom2"]["O"] for b in bins] == pytest.approx(
                    [4.01, 16.04]
                )
                velocities = _ok(await _call(
                    client, tmp_path, "vibrations", store_path=store, options=dict(
                        velocity_source="coordinate_difference", atoms=[1], sample_limit=1,
                        displacement_bound_angstrom=2.2,
                    ),
                ))
                assert velocities["samples"][0]["velocities_angstrom_per_fs"][0] == pytest.approx(
                    [-0.001, 0, 0.02]
                )

    asyncio.run(run())


def test_aimd_observed_lag_handoff_to_diffusion_diagnostics(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    xyz = tmp_path / "orthogonal.xyz"
    points = ((5.95, 0, 2), (0.05, 0, 2), (0.05, 0.1, 2), (0.05, 0.1, 2.1))
    xyz.write_text("".join(
        f"2\ni={i}, time={10 + i}\nPt 0 0 0\nO {x} {y} {z}\n"
        for i, (x, y, z) in enumerate(points)
    ))
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="msd-fit-handoff")
    example["project_root"] = str(tmp_path)
    request = example["request"]
    options = request["options"]
    downstream = "md_analysis_diffusion_from_msd"

    async def run():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            schema = await client.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", tools=[TOOL, downstream], detail="full"),
            )
            assert "msd_fit_handoff" in str(schema.structuredContent)
            _ok(await _call(
                client, tmp_path, "ingest", execute=True,
                store_path=request["store_path"], segments=[_segment(xyz, last=3)],
            ))

            async def measure(**updates):
                args = example | {"request": request | {"options": options | updates}}
                response = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=TOOL, arguments=args),
                )
                return response.structuredContent

            report = _ok(await measure())["lag_msd"]
            assert report["diffusion_coefficient_status"] == "not_evaluated"
            handoff = report["fit_handoff"]
            assert handoff["tool"] == downstream and handoff["status"] == "prepared"
            assert handoff["pairs_per_bin"] == [3, 2, 1]
            assert handoff["arguments"]["time"] == [1, 2, 3]
            assert handoff["arguments"]["msd"] == pytest.approx([0.01, 0.02, 0.03])
            result = _ok((await client.call_tool(
                "chem_compute_call_tool",
                dict(server="md-analysis", tool=handoff["tool"], arguments=handoff["arguments"]),
            )).structuredContent)
            fit = result["msd_fit_diagnostics"]
            assert fit["qualification"] == "not_evaluated"
            assert fit["slope"] == pytest.approx(0.01)
            assert fit["candidate_diffusion_cm2_s"] == pytest.approx(0.01 * 0.1 / 6)

            missing = await measure(msd_fit_handoff=dict(element="O", first_bin=0, last_bin=4))
            assert _ok(missing)["lag_msd"]["fit_handoff"] == {
                "status": "unavailable", "reason": "empty_lag_bins", "empty_bins": [0, 4],
            }
            for changes in (dict(element="Pt"), dict(last_bin=5), dict(first_bin=2)):
                rejected = await measure(msd_fit_handoff=options["msd_fit_handoff"] | changes)
                assert rejected["status"] != "ok", rejected

    asyncio.run(run())


def test_reopened_training_keeps_each_cp2k_conversion_and_atom_map(tmp_path):
    project = tmp_path.resolve()
    mother = project / "mother.xyz"
    mother.write_text("2\ni=0, time=0, E=-2\nO 0 0 0\nH 1 0 0\n"
                      "2\ni=1, time=1, E=-2\nO 0 0 0\nH 1.1 0 0\n")

    async def run():
        async with _router(project) as client:
            _ok(await _call(
                client, project, "ingest", execute=True, store_path="mother.db",
                segments=[_segment(mother, last=1, trajectory_id="cp-trace")],
            ))
            selected = _ok(await _call(
                client, project, "select", execute=True, store_path="mother.db",
                destination="selected", options=dict(static_steps=[0, 1], static_geometry_format="cp2k"),
            ))
            labels = []
            for frame in selected["frames"]:
                assert frame["source_scf"] == "unknown"
                i = frame["step"]
                atoms = ["O 0 0 0", f"H {1 + i / 10} 0 0"]
                forces = ["O 0.01 0 0", "H -0.01 0 0"]
                order = [1, 0] if i == 0 else [0, 1]
                pos = project / f"label{i}.xyz"
                pos.write_text("2\ni=0, time=0, E=-2\n" + "".join(atoms[j]+"\n" for j in order))
                force = project / f"force{i}.xyz"
                force.write_text("2\ni=0, time=0\n" + "".join(forces[j]+"\n" for j in order))
                log = project / f"cp{i}.out"
                log.write_text(" GLOBAL| Run type ENERGY_FORCE\n *** SCF run converged in 8 steps ***\n"
                               " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n")
                spec = _segment(pos, last=0, force_path=force.name, log_path=log.name,
                                cp2k_force_unit="eV/angstrom" if not i else "hartree/bohr")
                spec["task_ref"] = f"cp-{i}"
                store = f"label{i}.db"
                _ok(await _call(client, project, "ingest", execute=True, store_path=store, segments=[spec]))
                labels.append(dict(frame_id=frame["frame_id"], label_store_path=store,
                                   label_step=0, source_to_label_atom_index=order))
            common = dict(store_path="mother.db", selection_manifest_path="selected/manifest.json",
                          selection_manifest_sha256=selected["manifest_sha256"],
                          method_ref="cp2k-pbe-v1", energy_kind="potential_ev")
            model = dict(split="train", energy_reference="cp2k-pbe")
            built = _ok(await _call(client, project, "bind", **common, labels=labels[::-1],
                                    execute=True, destination="first", mlp_backfill=model))
            assert built["accepted_count"] == 2, built
            assert all(item["source_scf"] == "unknown" and item["label_scf"] == "converged"
                       for item in built["accepted"])

        async with _router(project) as client:
            async def carry(file, digest, **kwargs):
                return await _call(
                    client, project, "bind", **common, labels=[], **kwargs,
                    mlp_backfill=dict(**model, previous_manifest_path=file,
                                      previous_manifest_sha256=digest,
                                      reuse_frame_ids=[item["frame_id"] for item in labels]),
                )

            first = "first/manifest.json"
            carried = _ok(await carry(first, built["manifest_sha256"], execute=True, destination="second"))
            reopened = _ok(await carry("second/manifest.json", carried["manifest_sha256"]))
            assert reopened["label_stores_read"] == 0
            assert reopened["reused_labels"] == carried["reused_labels"]
            for row in reopened["reused_labels"]:
                evidence = row["label_provenance"]
                i = int(evidence["task_ref"][-1])
                ref = next(item for item in labels if item["label_store_path"] == f"label{i}.db")
                assert row["frame_id"] == evidence["frame_id"] == ref["frame_id"]
                assert evidence["source_to_label_atom_index"] == ref["source_to_label_atom_index"]
                factor = evidence["unit_conversion"]["force_to_ev_per_angstrom"]
                assert factor > 50 if i else factor == 1
                assert read(row["path"]).get_forces()[0, 0] == pytest.approx(0.01 * factor)

            data = json.loads((project / first).read_text())
            label = data["accepted"][0]["label"]
            del label["unit_conversion"]
            copy = project / "first" / "copy.json"
            copy.write_text(json.dumps(data))
            denied = await carry("first/copy.json", built["manifest_sha256"])
            assert "MLP_manifest_hash_or_size_mismatch" in denied["result"]["message"]
            legacy = _ok(await carry("first/copy.json", hashlib.sha256(copy.read_bytes()).hexdigest()))
            entry = next(row for row in legacy["reused_labels"] if row["frame_id"] == label["frame_id"])
            assert "unit_conversion" not in entry["label_provenance"]
            label["frame_id"] = data["accepted"][1]["frame_id"]
            copy.write_text(json.dumps(data))
            denied = await carry("first/copy.json", hashlib.sha256(copy.read_bytes()).hexdigest())
            assert "provenance disagrees" in denied["result"]["message"]

    asyncio.run(run())


def test_cp2k_geo_opt_stop_is_not_frame_scf_or_a_single_point(tmp_path):
    deck = tmp_path / "aimd.in"
    deck.write_text("&GLOBAL\n  RUN_TYPE GEO_OPT\n&END GLOBAL\n")
    xyz = tmp_path / "pos.xyz"
    _cp2k(xyz, [0])
    failed = " *** GEOMETRY OPTIMIZATION NOT COMPLETED ***\n"
    limit = " *** MAXIMUM NUMBER OF OPTIMIZATION STEPS REACHED ***\n"
    success = " *** GEOMETRY OPTIMIZATION COMPLETED ***\n"

    async def run():
        async with _router(tmp_path) as client:
            for index, (ending, expected) in enumerate([
                (failed, "not_completed"), (failed + limit, "step_limit"),
                (limit + failed, "step_limit"), (success, "converged"),
                (failed + success, "conflicting_markers"),
            ]):
                log = tmp_path / f"opt-{index}.out"
                log.write_text(
                    " CP2K| version string: CP2K version 2025.1\n GLOBAL| Run type GEO_OPT\n"
                    " OPTIMIZATION STEP: 0\n *** SCF run converged ***\n"
                    " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n"
                    " ATOMIC FORCES in [a.u.]\n 1 1 H 0.01 0 0\n SUM OF ATOMIC FORCES\n"
                    + ending + " PROGRAM ENDED AT 00:00\n"
                )
                inspected = _ok(await _call(
                    client, tmp_path, "inspect_engine_run", engine="cp2k",
                    input_path=deck.name, output_path=log.name, log_mode="full",
                ))["log"]
                assert inspected["state"] == "termination_seen" and inspected["exit_code"] is None
                assert inspected["optimization_termination"] == expected
                store = log.with_suffix(".db").name
                source = _segment(xyz, last=0, log_path=log.name, input_path=deck.name)
                _ok(await _call(client, tmp_path, "ingest", execute=True, store_path=store, segments=[source]))
                frame = _ok(await _call(client, tmp_path, "frame", store_path=store, step=0))
                assert frame["source_optimization_termination"] == expected
                assert frame["source_calculation_mode"] == "ionic_steps"
                assert frame["scf"] == "converged" and frame["forces_ev_per_angstrom"]
                assert frame["artifacts"]["log_path"]["sha256"] == inspected["whole_file_sha256"]
                label = await _call(client, tmp_path, "label", store_path=store,
                                    frame_id="a"*64, label_step=0, energy_kind="potential_ev",
                                    source_to_label_atom_index=[0])
                assert "single-point" in label["result"]["message"]

    asyncio.run(run())
