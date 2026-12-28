from pathlib import Path

import pytest

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


@pytest.mark.parametrize("external_geometry", [False, True])
def test_orca_project_recovers_a_collected_final_geometry(
    application, monkeypatch, external_geometry
):
    from packages.chem_compute_ops.tests.test_project_application import collect_fixture_outputs

    from chem_compute_orca import project_engine

    app, runtime, root, _ = application
    original = b"! HF STO-3G Opt\n%maxcore 256\n* xyz 0 1\nH 0 0 0\nH 0 0 .8\n*\n"
    geometry_name = "hydrogen.inp"
    input_bytes = {"hydrogen.inp": original}
    keywords = ["HF", "STO-3G", "Opt"]
    if external_geometry:
        geometry_name = "reference.coords"
        keywords.append("MOREAD")
        original = (
            b'! HF STO-3G Opt MOREAD\n%moinp "prior.gbw"\n%maxcore 256\n'
            b'* xyzfile 0 1 "reference.coords"\n'
        )
        input_bytes = {
            "hydrogen.inp": original,
            geometry_name: b"2\nparent\nH 0 0 0\nH 0 0 .8\n",
            "prior.gbw": b"orbitals",
        }
        for name, content in input_bytes.items():
            (root / "inputs" / name).write_bytes(content)
    (root / "inputs/hydrogen.inp").write_bytes(original)
    prepared = app.call(
        "prepare",
        {
            "task_id": "parent",
            "engine": "orca",
            "input_path": "inputs/hydrogen.inp",
            "execute": True,
        },
    )
    assert prepared["status"] == "prepared", prepared
    parent = Path(prepared["preparation_plan"]["local_bundle_dir"])
    (parent / "hydrogen.out").write_text("Synthetic collected ORCA output")
    collected = app.call(
        "collect",
        {
            "task_id": "parent",
            "backend": "local",
            "artifact_names": ["hydrogen.out"],
            "execute": True,
        },
    )
    assert collected["status"] == "collected", collected
    parsed = {
        "source_unchanged": True,
        "cclib": {
            "status": "ok",
            "metadata": {"keywords": keywords},
            "data": {
                "charge": 0,
                "mult": 1,
                "atomnos": [1, 1],
                "atomcoords": [[[0, 0, 0], [0, 0, 0.8]], [[0, 0, 0], [0, 0, 0.75]]],
            },
        },
    }
    monkeypatch.setattr(project_engine, "parse_output", lambda _: parsed)
    request = {
        "task_id": "parent",
        "new_task_id": "child",
        "recovery_mode": "final_geometry",
    }
    blocked = app.call("recover", {**request, "execute": False})
    assert "collected_final_geometry_identity_required:hydrogen.out" in blocked["blockers"]
    (parent / "hydrogen.out").unlink()
    result = collect_fixture_outputs(
        app, runtime, {"hydrogen.out": b"Synthetic ORCA output"}, "parent"
    )
    assert result["output_origin"] == "collected"
    artifact = parent / "hydrogen.out"
    output = artifact.read_bytes()
    artifact.write_bytes(output[:5])
    damaged = app.call("recover", {**request, "execute": True})
    assert damaged["blockers"] == ["recovery_output_identity_changed"]
    assert app.task("child") is None
    artifact.write_bytes(output)
    preview = app.call("recover", {**request, "execute": False})
    assert app.task("child") is None
    assert preview["status"] == "planned", preview
    assert not Path(preview["new_workdir"]).exists()
    recovered = app.call("recover", {**request, "execute": True})
    assert recovered["status"] == "prepared", recovered
    child = Path(recovered["preparation_plan"]["local_bundle_dir"])
    assert recovered["lineage"]["parent_task_id"] == "parent"
    assert b"0.750000" in (child / geometry_name).read_bytes()
    assert (
        recovered["lineage"]["source_artifact"]["sha256"]
        == result["output_identity"]["hydrogen.out"]["sha256"]
    )
    for name, content in input_bytes.items():
        assert (parent / name).read_bytes() == content
        parent_identity = recovered["lineage"]["parent_input_identity"][name]
        child_identity = recovered["input_identity"][name]
        assert (parent_identity != child_identity) == (name == geometry_name)
    assert app.call("recover", {**request, "execute": True})["recovery_reused"] is True

    # Another request publishes the same child between the two lock scopes.
    # Simulate the first read preceding publication, then read the actual event.
    from chem_compute_ops import project_recovery

    saved = app.task("child")
    latest = project_recovery.latest_task
    reads = []

    def delayed_read(arguments):
        reads.append(arguments["task_id"])
        return None if len(reads) == 1 else latest(arguments)

    monkeypatch.setattr(project_recovery, "latest_task", delayed_read)
    replay = app.call("recover", {**request, "execute": True})
    assert reads == ["child", "parent", "parent", "child"]
    assert replay["recovery_reused"] and not replay["submission_performed"]
    assert replay["event_id"] == saved["event_id"] == app.task("child")["event_id"]
    assert replay["input_identity"] == recovered["input_identity"]
