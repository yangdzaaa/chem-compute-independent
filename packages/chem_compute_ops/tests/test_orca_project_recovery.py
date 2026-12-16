from pathlib import Path

import pytest

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_orca_project_recovers_a_collected_final_geometry(application, monkeypatch):
    from chem_compute_orca import project_engine

    app, _, root, _ = application
    original = b"! HF STO-3G Opt\n%maxcore 256\n* xyz 0 1\nH 0 0 0\nH 0 0 .8\n*\n"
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
            "metadata": {"keywords": ["HF", "STO-3G", "Opt"]},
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
    preview = app.call("recover", {**request, "execute": False})
    if preview.get("blockers") == ["native_final_geometry_recovery_not_supported_for_engine"]:
        assert app.task("child") is None
        pytest.xfail("project_recovery.recover_final_geometry must admit the ORCA engine port")
    assert preview["status"] == "planned", preview
    assert not Path(preview["new_workdir"]).exists()
    recovered = app.call("recover", {**request, "execute": True})
    assert recovered["status"] == "prepared", recovered
    child = Path(recovered["preparation_plan"]["local_bundle_dir"])
    assert recovered["lineage"]["parent_task_id"] == "parent"
    assert b"0.750000" in (child / "hydrogen.inp").read_bytes()
    assert (parent / "hydrogen.inp").read_bytes() == original
