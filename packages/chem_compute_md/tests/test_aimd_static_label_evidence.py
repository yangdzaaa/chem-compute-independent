"""Static-label checks across the AIMD selection, preview and binding calls."""

import asyncio
import hashlib
import json
import sqlite3

import pytest
from packages.chem_compute_md.tests.test_aimd_mcp import (
    TOOL,
    _call,
    _cp2k,
    _ok,
    _router,
    _segment,
    _vasp,
)


async def _load(client, project):
    await client.call_tool("chem_compute_list_servers", {})
    schema = await client.call_tool(
        "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="input")
    )
    assert schema.structuredContent["tool_count"] == 1
    coords = project / "mother.xyz"
    _cp2k(coords, [0, 1])
    for db, segment in [
        ("mother.db", _segment(coords, last=1, trajectory_id="parent")),
        ("single.db", _vasp(project)),
    ]:
        _ok(await _call(client, project, "ingest", store_path=db, execute=True, segments=[segment]))
    return _ok(
        await _call(
            client,
            project,
            "select",
            store_path="mother.db",
            execute=True,
            destination="pinned",
            options=dict(static_steps=[1], static_geometry_format="cp2k"),
        )
    )


def test_static_label_preview_requires_a_complete_permutation(tmp_path):
    async def run():
        async with _router(tmp_path) as client:
            selected = await _load(client, tmp_path)
            options = dict(
                store_path="single.db",
                frame_id=selected["frames"][0]["frame_id"],
                label_step=1,
                energy_kind="electronic_free_energy_ev",
            )
            for indices in ([1], [0, 0]):
                response = await _call(
                    client, tmp_path, "label", **options, source_to_label_atom_index=indices
                )
                assert response["result"]["status"] == "blocked"
                assert "complete zero-based permutation" in response["result"]["message"]
            _ok(await _call(client, tmp_path, "label", **options, source_to_label_atom_index=[0]))
            multi = await _call(
                client,
                tmp_path,
                "label",
                **(options | dict(store_path="mother.db")),
                source_to_label_atom_index=[0],
            )
            assert "exactly one observed frame" in multi["result"]["message"]

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["clock", "stale"])
def test_static_binding_rechecks_the_mother_evidence_before_publication(tmp_path, failure):
    async def run():
        async with _router(tmp_path) as client:
            selected = await _load(client, tmp_path)
            path = tmp_path / "pinned" / "manifest.json"
            data = json.loads(path.read_text())
            row = data["frames"][0]
            assert row["time_fs"] == 1
            if failure == "clock":
                row["time_fs"] = 1000
                path = tmp_path / "mixed-units.json"
                path.write_text(json.dumps(data))
                reason = "selection_manifest_frame_does_not_match_store"
            else:
                connection = sqlite3.connect(tmp_path / "mother.db")
                with connection:
                    connection.execute(
                        "UPDATE segments SET audit=json_set(audit, '$.parser_version', 'old')"
                    )
                connection.close()
                reason = "replace_changed_suffix"
            params = dict(
                execute=True,
                destination="training",
                store_path="mother.db",
                selection_manifest_path=str(path),
                selection_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                energy_kind="electronic_free_energy_ev",
                method_ref="vasp-pbe-v1",
                labels=[
                    dict(
                        frame_id=selected["frames"][0]["frame_id"],
                        label_step=1,
                        label_store_path="single.db",
                        source_to_label_atom_index=[0],
                    )
                ],
            )
            response = await _call(client, tmp_path, "bind", **params)
            assert response["result"]["status"] == "blocked"
            assert reason in response["result"]["message"]
            assert not (tmp_path / "training").exists()
            if failure == "stale":
                source = _segment(tmp_path / "mother.xyz", last=1, trajectory_id="parent")
                refreshed = _ok(
                    await _call(
                        client,
                        tmp_path,
                        "ingest",
                        store_path="mother.db",
                        segments=[source],
                        replace_changed_suffix=True,
                        execute=True,
                    )
                )
                assert refreshed["replayed_segments"] == [{"segment": 0, "source_frames": 2}]
            params.update(
                selection_manifest_path=selected["manifest_path"],
                selection_manifest_sha256=selected["manifest_sha256"],
            )
            fixed = _ok(await _call(client, tmp_path, "bind", **params))
            assert fixed["accepted_count"] == 1 and fixed["files_written"]

    asyncio.run(run())
