from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module


@pytest.mark.parametrize("damage", [None, "changed", "missing", "symlink", "remote_potcar_changed",
                                    "recompiled", "new_potential", "replanned", "remote_mismatch"])
def test_frozen_three_file_prepare_reuses_only_hash_verified_remote_plan(tmp_path, monkeypatch, damage):
    load_chem_mcp_server()
    names = ("INCAR", "POSCAR", "KPOINTS")
    hashes = {}
    for name in names:
        data = (name + " original bytes\r\n").encode()
        (tmp_path / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    hashes["POTCAR"] = "a" * 64
    previous = {
        "input_sha256": "b" * 64, "local_bundle_dir": str(tmp_path), "local_hashes": hashes,
        "script_sha256": "c" * 64, "resource_plan_sha256": "d" * 64,
        "lease_id": "lease.test", "lease_scope_sha256": "e" * 64,
    }
    resource = {**previous, "authorization": {"lease_id": "lease.test"}}
    if damage == "replanned":
        previous["selected_nodes"] = ["previous"]
        resource["selected_nodes"] = ["new"]
    if damage == "changed":
        (tmp_path / "INCAR").write_bytes(b"changed")
    elif damage == "missing":
        (tmp_path / "KPOINTS").unlink()
    elif damage == "symlink":
        (tmp_path / "KPOINTS").unlink()
        (tmp_path / "KPOINTS").symlink_to(tmp_path / "INCAR")
    calls = []

    def recheck(arguments, *, expected_plan):
        calls.append(arguments)
        assert expected_plan["local_hashes"]["POTCAR"] == "a" * 64
        assert expected_plan["input_sha256"] == previous["input_sha256"]
        assert expected_plan["script_sha256"] == resource["script_sha256"]
        assert expected_plan["resource_plan_sha256"] == resource["resource_plan_sha256"]
        if damage == "replanned":
            assert expected_plan["selected_nodes"] == ["new"]
            assert previous["selected_nodes"] == ["previous"]
        else:
            assert "selected_nodes" not in expected_plan
        return {"status": "blocked", "can_submit": False, "blockers": ["input_hash_mismatch"]} if damage == "remote_potcar_changed" else {"status": "planned", "can_submit": True}

    monkeypatch.setattr(load_mcp_module("servers.vasp_submission"), "submit_vasp_job", recheck)
    intent = SimpleNamespace(
        arguments={}, remote_input_sources={}, nested_preflight={}, input_bundle_arguments={},
        execute=True, remote_workdir="/scratch/task", remote_project_execution=True,
        previous_plan=previous, local_bundle_path=tmp_path,
    )
    reuse = load_mcp_module("mcp_vasp_prepare")._reuse_prepared_inputs
    if damage in {"replanned", "remote_mismatch"}:
        previous.update(target="compute", workdir="/scratch/task")
        resource.update(target="compute", workdir="/scratch/task", script_sha256="f" * 64,
                        resource_plan_sha256="1" * 64)
        if damage == "remote_mismatch":
            resource["target"] = "other"
    recompiled = damage in {"recompiled", "new_potential", "replanned", "remote_mismatch"}
    if recompiled:
        previous["remote_potential_selection"] = {"potential_family": "PBE"}
        intent.input_bundle_arguments.update(defer_potcar=True, potential_family="PBE")
        assert reuse(intent, resource) is None
        if damage == "new_potential":
            intent.input_bundle_arguments["potential_mapping"] = {"H": "H_h"}
    result = reuse(intent, resource, recompiled=recompiled)
    if damage in {"changed", "missing", "symlink", "new_potential", "remote_mismatch"}:
        assert result is None and not calls
    else:
        checked, stages, error = result
        assert error is None and len(calls) == 1
        assert stages["remote_staging"]["reused_existing_inputs"] is checked["can_submit"]
        assert stages["readback_verified"] is (damage in {None, "recompiled", "replanned"})
        assert checked["can_submit"] is (damage in {None, "recompiled", "replanned"})
        assert previous["script_sha256"] == "c" * 64
    assert not (tmp_path / "POTCAR").exists()
