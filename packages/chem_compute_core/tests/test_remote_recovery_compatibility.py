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
def test_generated_recovery_verifies_overrides_and_hashes(tmp_path, monkeypatch, tail, dynamics):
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
    script = remote.recovery_script(
        {"remote_root": str(tmp_path)}, {} if dynamics else {"incar_overrides": {"IBRION": 2, "NSW": 90}},
        record, old=str(parent), new=str(child),
    )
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
    assert "parent_output_changed" in recover(dict(config, contcar_hash="0" * 64))["blockers"][0]
    assert not child.exists()
    # The generated remote program must agree with the original function even
    # when a dynamics continuation needs nonzero velocities.
    local = tmp_path / "local"
    reference = remote.recover_on_cluster(dict(config, new=str(local)))
    result = recover(config)
    assert result["status"] == "prepared", result
    assert reference["status"] == "prepared", reference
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
