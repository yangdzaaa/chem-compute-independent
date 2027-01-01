from __future__ import annotations

import ast
import hashlib
import json
import shlex
import subprocess
import sys

import pytest
from _mcp_router_helpers import load_mcp_module


def test_generated_recovery_program_has_complete_python36_helpers(tmp_path):
    load_mcp_module("mcp_results")
    from vaspkit_remote import recovery_script

    script = recovery_script(
        {"remote_root": "/owned/project"}, {}, {}, old="/owned/project/old", new="/owned/project/new",
    )
    program = script.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    ast.parse(program, feature_version=(3, 6))
    # Exercise bundled dependencies rather than only checking syntax or names.
    program = program.rsplit("print(json.dumps(recover_on_cluster", 1)[0]
    namespace = {}
    exec(compile(program, "<remote-recovery-helpers>", "exec"), namespace)
    poscar = tmp_path / "POSCAR"
    poscar.write_text("Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n1\nDirect\n0 0 0\n")
    assert namespace["parse_poscar"](poscar)["atom_symbols"] == ["Cu"]
    # Synthetic public metadata, with no licensed pseudopotential content.
    metadata = namespace["parse_potcar_metadata_bytes"](
        b"TITEL = PAW_PBE Cu 01Jan2000\nEnd of Dataset\n",
    )
    assert metadata["symbols"] == ["Cu"]
    # A legacy interpreter must use the same distance rules and never truncate pairs.
    namespace["zip"] = namespace["_recovery_zip"]
    with pytest.raises(ValueError, match="recovery_geometry_length_mismatch"):
        list(namespace["zip"]([0, 1], [0], strict=True))
    reference = "CuOH\n1\n8 0 0\n0 8 0\n0 0 8\nCu O H\n1 1 1\nCartesian\n0 0 0\n0 0 2\n0 0 3\n"
    final = reference.replace("0 0 3\n", "0 0 3.01\n")
    spec = {
        "bonds": [{"i_1based": 2, "j_1based": 3, "min_ang": 0.8, "max_ang": 1.2}],
        "hydrogen_owners": [{"h_1based": 3, "owner_1based": 2, "max_ang": 1.2}],
        "adsorbate_indices_1based": [2, 3], "surface_contact": {"max_distance_angstrom": 2.2},
    }
    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    check = namespace["compare_geometry_text"](reference, final, spec)
    assert check == compare_geometry_text(reference, final, spec)
    assert check["surface_contact"]["state"] == "retained" and not check["blockers"]
    assert shlex.split(script.splitlines()[1])[0] == "python3"


@pytest.mark.parametrize("updates", [
    {}, {"IBRION": True}, {"IBRION": 0}, {"NSW": -1}, {"NSW": 2.5},
    {"NSW": "10; ISTART=1"}, {"ENCUT": 450},
])
def test_reject_unsafe_recovery_updates(updates):
    from chem_compute_vasp.calculation_analysis import relaxation_overrides

    with pytest.raises(ValueError):
        relaxation_overrides({"incar_overrides": updates})


def test_incar_patch_only_changes_active_settings():
    from chem_compute_vasp.calculation_analysis import adjust_relaxation_incar

    raw = b"# NSW = 3\r\nibrion = 1 ; ENCUT = 500 ! NSW=4\r\n"
    patched, changes = adjust_relaxation_incar(raw, {"IBRION": 2, "NSW": 40})
    assert patched == raw.replace(b" = 1 ", b" = 2 ") + b"NSW = 40\r\n"
    assert changes["NSW"]["before"] is None
    assert adjust_relaxation_incar(raw, {}) == (raw, {})
    with pytest.raises(ValueError, match="ambiguous"):
        adjust_relaxation_incar(raw + b"IBRION=2", {"NSW": 3})


def test_recovery_source_rechecked_without_repeated_reads(tmp_path, monkeypatch):
    from chem_compute_ops import project_recovery as recovery

    path = tmp_path / "INCAR"
    path.write_bytes(b"NSW=10")
    identity = {"INCAR": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
    record = {"input_identity": identity, "output_identity": {"CONTCAR": {}}}
    monkeypatch.setattr(recovery, "latest_task", lambda _: record)
    stamps = {}
    recovery._verified(path, identity["INCAR"], stamps, code="input_changed")
    monkeypatch.setattr(recovery, "_read", lambda _: pytest.fail("unnecessary content read"))
    recovery._unchanged_parent({}, record, identity, "CONTCAR", {}, stamps)
    replacement = tmp_path / "changed"
    replacement.write_bytes(b"NSW=20")
    replacement.replace(path)
    with pytest.raises(ValueError, match="input_changed"):
        recovery._unchanged_parent({}, record, identity, "CONTCAR", {}, stamps)


@pytest.mark.skipif(sys.platform != "linux" and sys.platform != "darwin", reason="POSIX helper")
@pytest.mark.parametrize(("tail", "dynamics"), [
    (b"", False), (b"\n 0.0  0.0  0.0\n", False), (b"\n 0.1  0.2  0.3\n", True),
])
@pytest.mark.parametrize("collected", [False, True])
def test_generated_recovery_verifies_overrides_and_hashes(tmp_path, monkeypatch, tail, dynamics, collected):
    import shutil

    remote = load_mcp_module("vaspkit_remote")
    parent, child = tmp_path / "run", tmp_path / "next"
    parent.mkdir()
    poscar = b"Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n1\nDirect\n0 0 0\n"
    inputs = {
        "POSCAR": poscar,
        "INCAR": b"ENCUT=420; IBRION=1; NSW=10 ! original\n",
        "KPOINTS": b"mesh\n0\nGamma\n3 3 1\n0 0 0\n",
        "POTCAR": b"TITEL = PAW_PBE Cu 01Jan2000\nVRHFIN =Cu:\nEnd of Dataset\n",
    }
    if dynamics:
        inputs["INCAR"] = b"ENCUT=420; IBRION=0; NSW=10\n"
    for name, data in inputs.items():
        (parent / name).write_bytes(data)
    geometry = poscar.replace(b"Direct\n0 ", b"Direct\n0.1 ")
    (parent / "CONTCAR").write_bytes(geometry + tail)
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    record = {
        "input_identity": {n: {"sha256": digest(v)} for n, v in inputs.items()},
        "output_identity": {"CONTCAR": {"sha256": digest(geometry + tail)}},
    }
    source = {"remote_root": str(tmp_path)}
    if collected:
        project = tmp_path / "project"
        directory = project / "calculation"
        directory.mkdir(parents=True)
        (directory / "POSCAR").write_bytes(poscar)
        (directory / "CONTCAR").write_bytes(geometry + tail)
        source.update(project_root=str(project))
        record.update(context={"workdir": str(directory)}, output_origin="collected")
    options = {} if dynamics else {"incar_overrides": {"IBRION": 2, "NSW": 90}}
    options["collected_geometry"] = {"blockers": [], "verification_source": "untrusted"}
    options["execute"] = True
    if collected:
        preview = remote.recovery_script(
            source, {**options, "execute": False}, record, old=str(parent), new=str(child)
        )
        assert json.loads(shlex.split(preview.splitlines()[1])[2]).get("collected_geometry") is None
    script = remote.recovery_script(source, options, record, old=str(parent), new=str(child))
    assert "untrusted" not in script
    config = json.loads(shlex.split(script.splitlines()[1])[2])
    helpers = script.split("<<'PY'\n", 1)[1].rsplit("print(json.dumps(recover_on_cluster", 1)[0]
    namespace = {}
    exec(compile(helpers, "<recovery>", "exec"), namespace)
    # macOS mv lacks GNU -T. Emulate only the final no-clobber rename.
    def publish(argv, **kwargs):
        assert argv[:3] == ["mv", "-nT", "--"] and not child.exists()
        shutil.move(argv[3], argv[4])

    monkeypatch.setattr(subprocess, "run", publish)
    recover = namespace["recover_on_cluster"]
    if collected:
        def no_remote_ase(*args):
            raise ImportError("no remote ASE")

        namespace["compare_geometry_text"] = no_remote_ase
        assert str(directory) not in script
        (parent / "POSCAR").write_bytes(geometry)
        assert recover(config)["blockers"] == ["remote_recovery_parent_input_changed:POSCAR"]
        (parent / "POSCAR").write_bytes(poscar)
        (parent / "CONTCAR").write_bytes(poscar)
        assert recover(config)["blockers"] == ["remote_recovery_parent_output_changed:CONTCAR"]
        (parent / "CONTCAR").write_bytes(geometry + tail)
        if not tail:
            # Matching digests still require a real geometry check.
            other = geometry.replace(b"Cu", b"Ag")
            for folder in (parent, directory):
                (folder / "CONTCAR").write_bytes(other)
            changed = dict(record, output_identity={"CONTCAR": {"sha256": digest(other)}})
            unsafe = remote.recovery_script(source, options, changed, old=str(parent), new=str(child))
            assert recover(json.loads(shlex.split(unsafe.splitlines()[1])[2]))["blockers"] == [
                "structure_species_or_order_changed"
            ]
            for folder in (parent, directory):
                (folder / "CONTCAR").write_bytes(geometry)
            with pytest.raises(ValueError, match="recovery_local_geometry_outside_project"):
                remote.recovery_script(source, options, dict(record, context={"workdir": str(parent)}),
                                       old=str(parent), new=str(child))
        assert not child.exists()
    assert "parent_output_changed" in recover(dict(config, contcar_hash="0" * 64))["blockers"][0]
    assert not child.exists()
    # The generated remote program must agree with the original function even
    # when a dynamics continuation needs nonzero velocities.
    local = tmp_path / "local"
    reference = remote.recover_on_cluster(dict(config, new=str(local)))
    result = recover(config)
    assert result["status"] == "prepared", result
    assert reference["status"] == "prepared", reference
    if collected:
        assert result["geometry"]["verification_source"] == "hash_bound_local_pair"
        for name in ("POSCAR", "CONTCAR"):
            path = directory / name
            raw = path.read_bytes()
            path.write_bytes(raw + b" ")
            with pytest.raises(ValueError, match="recovery_local_geometry_changed:" + name):
                remote.recovery_script(source, options, record, old=str(parent), new=str(child))
            path.write_bytes(raw)
    assert reference["input_identity"] == result["input_identity"]
    if dynamics:
        assert (child / "INCAR").read_bytes() == inputs["INCAR"]
    else:
        assert result["incar_changes"]["IBRION"] == {"before": 1, "after": 2}
        assert (child / "INCAR").read_bytes() == b"ENCUT=420; IBRION=2; NSW=90 ! original\n"
    assert (child / "POSCAR").read_bytes() == (geometry + tail if dynamics else geometry)
    assert result["source_contcar_sha256"] == digest(geometry + tail)
    assert (parent / "CONTCAR").read_bytes() == geometry + tail
    assert child.stat().st_mode & 0o077 == 0
    for name, data in inputs.items():
        assert (parent / name).read_bytes() == data
        assert result["parent_sha256"][name] == digest(data)
        assert result["input_identity"][name]["sha256"] == digest((child / name).read_bytes())
    assert recover(config)["status"] == "blocked"


def test_remote_geometry_child_requests_own_inputs_even_with_local_output_directory(tmp_path):
    from chem_compute_ops.project_task_store import _task_next_call

    source = load_mcp_module("vasp_science_source")
    directory = tmp_path / "child"
    directory.mkdir()
    outputs = ["OUTCAR", "CONTCAR", "OSZICAR", "vasprun.xml"]
    inputs = ["INCAR", "POSCAR", "KPOINTS"]
    remote = "/isolated/calculations/child"
    hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in [*inputs, "POTCAR"]}
    record = dict(
        task_id="child", project_root=str(tmp_path), scheduler_terminal_confirmed=True,
        context=dict(engine="vasp", task_family="relax", backend="remote", workdir=str(directory),
                     remote_workdir=remote),
        lineage=dict(recovery_mode="final_geometry", recovery_report={"child_sha256": hashes}),
        operation_results=dict(recover_inputs=dict(
            status="prepared", task_id="child", remote_workdir=remote,
            execution_location="remote_target", readback_verified=True,
        )),
        input_identity={name: {"sha256": digest} for name, digest in hashes.items()},
    )
    def proposal():
        return _task_next_call(record, "collect", stop_after=None)

    assert proposal()["arguments"]["artifact_names"] == outputs[:2] + inputs
    record.update(output_origin="collected", calculation_id="child-calc",
                  retained_vasp_collection=dict(task_id="child", calculation_id="child-calc",
                                                directory_relative="child", expected=outputs,
                                                artifacts=[{"name": name} for name in outputs]))
    record["operation_results"]["recover_inputs"]["task_id"] = "different"
    assert proposal() is None
    record["operation_results"]["recover_inputs"]["task_id"] = "child"
    values = dict(project_root=str(tmp_path), task_id="child")
    call = source.recovery_collection_preview(values, record)
    assert call == {"tool": "chem_compute_project_collect", "arguments": {
        **values, "execute": False, "artifact_names": [*outputs, *inputs],
    }}
    assert source.recovery_collection_preview(dict(values, source_dir="elsewhere"), record) is None
    assert source.recovery_collection_preview(values, dict(record, scheduler_terminal_confirmed=False)) is None
    if sys.platform != "win32":
        (directory / "INCAR").symlink_to(directory / "absent")
        assert source.recovery_collection_preview(values, record) is None
        (directory / "INCAR").unlink()
    (directory / "POSCAR").write_text("changed")
    assert source.recovery_collection_preview(values, record) is None
    for name in inputs:
        (directory / name).write_text(name)
    assert source.recovery_collection_preview(values, record) is None
    record["lineage"] = {}
    assert proposal()["arguments"]["artifact_names"] == outputs[:2]
    assert source.recovery_collection_preview(values, record) is None


def test_generated_recovery_respects_tilted_vacuum_and_legacy_roundoff(monkeypatch):
    import math
    from types import SimpleNamespace

    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    remote = load_mcp_module("vaspkit_remote")
    spec = {
        "periodic_boundary_flags": [False, True, True],
        "surface_contact": {"max_distance_angstrom": 2.3},
        "adsorbate_indices_1based": [2, 3],
        "bonds": [{"i_1based": 2, "j_1based": 3, "min_ang": 0, "max_ang": 1.2}],
        "hydrogen_owners": [{"h_1based": 3, "owner_1based": 2, "max_ang": 1.2}],
    }
    script = remote.recovery_script(
        {"remote_root": "/owned/project", "scientific_spec": spec}, {}, {},
        old="/owned/project/old", new="/owned/project/new",
    )
    config = json.loads(shlex.split(script.splitlines()[1])[2])
    program = script.split("<<'PY'\n", 1)[1].rsplit("print(json.dumps(recover_on_cluster", 1)[0]
    namespace = {}
    exec(compile(program, "<remote-recovery>", "exec"), namespace)
    namespace["zip"] = namespace["_recovery_zip"]
    namespace["math"] = SimpleNamespace(**{k: v for k, v in vars(math).items() if k != "ulp"})
    for bound in (0.0, 1e-310, 1.2, 2.0, 2.3):
        assert namespace["distance_roundoff"](bound) == 8 * math.ulp(bound)
    # Older nodes with ASE and NumPy can lack scipy.cluster.hierarchy.DisjointSet.
    monkeypatch.setitem(sys.modules, "scipy.cluster.hierarchy", None)
    # Shift the adsorbate through 2b-c, then by the *non-periodic* a.
    base = "CuOH\n1\n18 0 15\n3 0 0\n.25 8 0\nCu O H\n1 1 1\nCartesian\n0 0 8\n"
    initial = base + "0 0 10.3\n0 0 11.5\n"
    for rows, distance, blockers in (
        ("5.75 -8 10.3\n5.75 -8 11.5\n", 2.3, []),
        ("23.75 -8 25.3\n23.75 -8 26.5\n", 17.3, ["surface_contact_desorbed"]),
    ):
        check = namespace["compare_geometry_text"](initial, base + rows, config["spec"])
        assert check == compare_geometry_text(initial, base + rows, spec)
        assert check["surface_contact"]["final_min_distance_angstrom"] == pytest.approx(distance)
        assert check["blockers"] == blockers


def test_generated_bottom_layer_policy_matches_wrapped_surface(tmp_path):
    from types import SimpleNamespace

    remote = load_mcp_module("vaspkit_remote")
    policy = {"groups": [{
        "name": "slab", "role": "support", "indices": [0, 1, 2],
        "constraint": "bottom_layers", "layer_count": 1,
    }]}
    script = remote.recovery_script(
        {"remote_root": "/owned/project"}, {"selective_dynamics_policy": policy}, {},
        old="/owned/project/old", new="/owned/project/new",
    )
    config = json.loads(shlex.split(script.splitlines()[1])[2])
    program = script.split("<<'PY'\n", 1)[1].rsplit("print(json.dumps(recover_on_cluster", 1)[0]
    namespace = {}
    exec(compile(program, "<remote-recovery>", "exec"), namespace)
    namespace["zip"] = namespace["_recovery_zip"]
    legacy_math = SimpleNamespace(**{k: v for k, v in vars(namespace["math"]).items() if k != "sumprod"})
    namespace["math"] = namespace["_recovery_math"](legacy_math)
    # The lower layer straddles the periodic cut and is not the lowest
    # Cartesian z row. An equally spaced cell has no identifiable bottom.
    poscar = tmp_path / "POSCAR"
    for heights, fixed in [([".99", ".01", ".15"], [0, 1]), (["0", ".33333333", ".66666667"], None)]:
        header = "Cu\n1\n3 0 3\n0 4 0\n-6 0 14\nCu\n3\n"
        rows = [f"{x} 0 {h}" for x, h in zip((0.0, 0.4, 0.8), heights, strict=True)]
        poscar.write_text(header + "Direct\n" + "\n".join(rows) + "\n")
        structure = namespace["parse_poscar"](poscar)
        check = namespace["resolve_selective_dynamics_policy"](structure, config["policy"])
        assert check == remote.resolve_selective_dynamics_policy(structure, policy)
        if fixed is not None:
            assert check["expected_fixed_indices"] == fixed
            generated = tmp_path / "fixed"
            readback = namespace["vaspkit_constraint_readback"]
            for selected, expected in [([0, 1], None), ([1, 2], "vaspkit_constraint_mask_mismatch")]:
                generated.write_text(header + "Selective dynamics\nDirect\n" + "".join(
                    row + (" F F F\n" if i in selected else " T T T\n") for i, row in enumerate(rows)
                ))
                assert readback(structure, namespace["parse_poscar"](generated), check["expected_flags"]) == expected
        else:
            assert check["blockers"] == ["selective_dynamics_layer_detection_failed"]
