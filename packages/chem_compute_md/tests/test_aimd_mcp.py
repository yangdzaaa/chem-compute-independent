"""Source stdio MCP workflow and handoff to the unmodified MLP reader."""

import asyncio
import hashlib
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.client.stdio import stdio_client

from mcp import ClientSession, StdioServerParameters

ROOT = Path(__file__).resolve().parents[3]
CELL = [[6, 0, 0], [1.5, 5, 0], [0, 0, 6]]
TOOL = "md_analysis_aimd"


@asynccontextmanager
async def _router(project):
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / "tools/mcp/chem_mcp_server.py")],
        env={
            "PYTHONPATH": os.pathsep.join(str(path) for path in (ROOT / "packages").glob("*/src")),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(project),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
    )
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


def _vasp(project):
    xml = project / "label.xml"
    outcar = project / "label.OUTCAR"
    basis = "".join(f"<v>{' '.join(map(str, row))}</v>" for row in CELL)
    xml.write_text(f"""<modeling>
<atominfo><array name="atoms"><set><rc><c>H</c></rc></set></array></atominfo>
<incar><i name="IBRION">-1</i></incar>
<calculation>
<energy><i name="e_fr_energy">-2</i></energy>
<scstep><energy><i name="e_fr_energy">-2</i></energy></scstep>
<structure><crystal><varray name="basis">{basis}</varray></crystal>
<varray name="positions"><v>0.5 0 0</v></varray></structure>
<varray name="forces"><v>0.1 -0.2 0.3</v></varray>
</calculation>
</modeling>""")
    outcar.write_text(
        "Iteration 1(1)\naborting loop because EDIFF is reached\nfree energy TOTEN = -2\n"
    )
    return dict(
        format="vasprun_xml",
        path=xml.name,
        log_path=outcar.name,
        task_ref="dft-task-1",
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


def test_aimd_tool_selection_to_mlp_and_project_scope(tmp_path):
    from chem_compute_ml.mlp_fitting_data import labeled_frames_from_extxyz

    project = (tmp_path / "project").resolve()
    project.mkdir()
    outside = tmp_path / "outside.xyz"
    first, restart = project / "first.xyz", project / "restart.xyz"
    _cp2k(first, [0, 1, 2])
    _cp2k(restart, [0, 2])
    _cp2k(outside, [0])
    (project / "link.xyz").symlink_to(outside)
    label_segment = _vasp(project)
    segments = [_segment(first, last=2), _segment(restart, last=2, step_offset=2, time_offset_fs=2)]

    async def run():
        async with _router(project) as client:
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", detail="full", tool=TOOL)
            )
            description = schema.structuredContent["tools"][0]["inputSchema"]
            assert set(description["properties"]["request"]["discriminator"]["mapping"]) == {
                "ingest",
                "inspect",
                "frame",
                "analyze",
                "select",
                "label",
                "bind",
            }
            assert description["$defs"]["Segment"]["additionalProperties"] is False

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
            loc = dict(frame_id=frame_id, label_step=1, label_store_path="label.db")
            bad = await _call(
                client,
                project,
                "bind",
                **spec,
                labels=[dict(loc, source_to_label_atom_index=[1])],
            )
            assert bad["result"]["rejected"][0]["reason"].endswith("permutation")
            trained = _ok(
                await _call(
                    client,
                    project,
                    "bind",
                    **spec,
                    labels=[dict(loc, source_to_label_atom_index=[0])],
                    destination="training",
                    execute=True,
                )
            )
            accepted = trained["accepted"][0]
            filename = accepted["filename"]
            assert trained["accepted_count"] == 1
            source = dict(
                evidence_kind="synthetic",
                source_ref=accepted["task_ref"],
                source_sha256=trained["file_sha256"][filename],
                source_frame_index=0,
                source_version="chem.compute.md.aimd-relabel.v1",
                method_ref=trained["method_ref"],
                energy_reference="vasp-electronic-free-energy",
                energy_kind="free_energy",
                electronic_converged=True,
            )
            loaded = labeled_frames_from_extxyz(
                (project / "training" / filename).read_text(),
                source["source_sha256"],
                [
                    dict(
                        frame_id=frame_id,
                        parent_id="native-parent-1",
                        trajectory_id="aimd-task",
                        split="train",
                        source=source,
                    )
                ],
            )
            assert loaded[0]["energy"] == -2
            assert loaded[0]["forces"] == [[0.1, -0.2, 0.3]]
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
    project = tmp_path.resolve()
    source = project / "long.xyz"
    count = 20_000
    _cp2k(source, range(count))

    async def run():
        async with _router(project) as client:
            args = dict(
                store_path="long.db", segments=[_segment(source, last=count - 1)], execute=True
            )
            cold = _ok(await _call(client, project, "ingest", **args))
            warm = _ok(await _call(client, project, "ingest", **args))
            result = _ok(await _call(client, project, "analyze", store_path="long.db"))
            assert cold["frame_count"] == warm["frame_count"] == result["frames"] == count
            assert warm["cached_segments"] == 1 and warm["files_written"] is False
            assert len(json.dumps(result).encode()) < 5000
            old = source.stat()
            with source.open("r+b") as handle:
                offset = source.stat().st_size - len(b"H 3 0 0\n")
                handle.seek(offset)
                handle.write(b"H 2 0 0\n")
            os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns))
            stale = await _call(client, project, "analyze", store_path="long.db")
            assert stale["result"]["blockers"] == ["committed_source_changed"]

    asyncio.run(run())
