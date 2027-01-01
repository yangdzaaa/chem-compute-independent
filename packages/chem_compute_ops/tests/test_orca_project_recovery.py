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


@pytest.mark.parametrize("outcome", ["scf", "failed_exit_zero", "only_failure", "limit", "normal", "cut", "mid_row", "cut_crlf", "mid_row_crlf",
                                     "wrong_element", "overflow", "damaged_inside", "wrong_charge"])
def test_interrupted_orca_recovery_reports_only_evaluated_trial(application, outcome):
    from packages.chem_compute_ops.tests.test_project_application import collect_fixture_outputs

    app, runtime, root, _ = application
    crlf = outcome.endswith("_crlf")
    outcome = outcome.removesuffix("_crlf")
    inp = (
        "! HF STO-3G Opt\n%maxcore 256\n%geom Constraints { B 0 1 0.74 C } end end\n"
        "* xyz 0 1\nH 0 0 0\nH 0 0 .8\n*\n"
    )
    if outcome == "mid_row":
        inp = inp.replace(" Opt", " TightSCF Opt").replace("xyz 0 1", "xyz 1 2")
    (root / "inputs/hydrogen.inp").write_text(inp)
    prepared = app.call(
        "prepare",
        dict(task_id="parent", engine="orca", input_path="inputs/hydrogen.inp", execute=True),
    )
    assert prepared["status"] == "prepared", prepared
    prefix = (
        "INPUT FILE\n=================\nNAME = hydrogen.inp\n"
        + "".join(
            f"| {i:2d}> {line}\n"
            for i, line in enumerate([*inp.splitlines(), "****END OF INPUT****"], 1)
        )
        + "===================\n Total Charge Charge .... 0\n Multiplicity Mult .... 1\n"
    )

    def frame(r):
        return f"CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n H 0 0 0\n H 0 0 {r}\n\n"

    def evaluated(r, energy):
        return (
            frame(r)
            + f" *** SCF CONVERGED AFTER 5 CYCLES ***\nTotal Energy       : {energy} Eh\nLast Energy change : 0.0 Tolerance : 0.001\n\nFINAL SINGLE POINT ENERGY {energy}\n"
        )

    failed = "SCF DID NOT CONVERGE\nORCA finished by error termination in SCF\n"
    normal = "****ORCA TERMINATED NORMALLY****\n"
    text = prefix + evaluated(".8", "-1.07") + evaluated(".74", "-1.08")
    if outcome == "only_failure":
        text = prefix + frame(".8") + failed
    elif outcome == "scf":
        text += frame("1.5") + failed
    elif outcome == "failed_exit_zero":
        text += frame("1.5") + "SCF DID NOT CONVERGE\nFINAL SINGLE POINT ENERGY -1.12\n" + normal
    elif outcome == "limit":
        text += "*** MAXIMUM NUMBER OF OPTIMIZATION CYCLES REACHED ***\n" + normal
    elif outcome == "normal":
        text += "THE OPTIMIZATION HAS CONVERGED\n" + normal
    else:
        text += frame("1.5").split(" H 0 0 1.5")[0]
        if outcome == "mid_row":
            text = text.replace("Charge .... 0", "Charge .... 1").replace("Mult .... 1", "Mult .... 2")
            text += " H 0 0 "
        elif outcome == "wrong_charge":
            text = text.replace("Charge .... 0", "Charge .... 1") + " H 0 0"
        elif outcome == "wrong_element":
            text += " He 0 0 "
        elif outcome == "overflow":
            text += " H 0 0 *****"
        elif outcome == "damaged_inside":
            text += " H 0 0\n" + frame("1.6") + failed
    if crlf:
        text = text.replace("\n", "\r\n")
    fixture = collect_fixture_outputs(app, runtime, {"hydrogen.out": text.encode()}, "parent")
    args = dict(task_id="parent", new_task_id="child", recovery_mode="final_geometry")
    if outcome == "scf":
        explicit = app.call("recover", dict(args, execute=False, frame_index=2))
        assert explicit["status"] == "blocked", explicit
    preview = app.call("recover", dict(args, execute=False))
    assert app.task("child") is None
    if outcome in ("wrong_element", "overflow", "damaged_inside", "wrong_charge"):
        assert preview["status"] == "blocked", preview
        assert "recovery_report" not in preview
        if outcome == "wrong_charge":
            assert "orca_printed_charge_input_mismatch" in str(preview["blockers"])
        return
    if outcome == "only_failure":
        assert preview["blockers"] == ["orca_recovery_no_scf_evaluated_geometry"], preview
        assert app.call("recover", dict(args, execute=True))["blockers"] == preview["blockers"]
        assert app.task("child") is None
        return
    assert preview["status"] == "planned", preview
    assert not Path(preview["new_workdir"]).exists()
    if outcome == "normal":
        assert "recovery_report" not in preview
    else:
        report = preview["recovery_report"]
        assert report["frame_index"] == 1 and report["energy_hartree"] == -1.08
        assert not report["optimization_converged"] and report["constraints_requested"]
        assert report["normal_termination"] == (outcome in ("limit", "failed_exit_zero"))
        assert text.splitlines()[report["energy_line"] - 1] == "FINAL SINGLE POINT ENERGY -1.08"
        assert text.splitlines()[report["geometry_line"] - 1].startswith("CARTESIAN")
        assert report["source_sha256"] == fixture["output_identity"]["hydrogen.out"]["sha256"]
        if outcome in ("cut", "mid_row"):
            discarded = report["excluded_partial_orientation"]
            assert discarded["reason"] == "incomplete_cartesian_table_at_eof"
            assert discarded["complete_rows"] == 1 and discarded["expected_rows"] == 2
            assert text.splitlines()[discarded["geometry_line"] - 1].startswith("CARTESIAN COORDINATES")
            assert report["frame_count"] == 2 and report["discarded_frame_count"] == 0
            if outcome == "mid_row":
                assert (report["charge"], report["multiplicity"]) == (1, 2)
        if outcome in ("scf", "failed_exit_zero"):
            assert report["excluded_last_frame"] == dict(frame_index=2, reason="scf_not_converged")
        else:
            assert report["excluded_last_frame"] is None
    child = app.call("recover", dict(args, execute=True))
    assert child["status"] == "prepared" and not child["submission_performed"], child
    written = (Path(child["preparation_plan"]["local_bundle_dir"]) / "hydrogen.inp").read_text()
    assert written.splitlines()[:4] == inp.splitlines()[:4]
    assert "0.740000" in written and "1.5000" not in written
    if outcome != "normal":
        assert child["lineage"]["recovery_report"]["readback_verified"]
        assert app.call("recover", dict(args, execute=True))["recovery_reused"]
