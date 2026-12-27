"""Explicit VASP structure choices must survive deferred potential generation."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import write_minimal_vasp_input_set
from chem_compute_vasp.project_engine import VaspProjectEngine


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.delenv("CHEM_COMPUTE_PROJECT_ROOT", raising=False)


def _case(tmp_path, name, folder="03_计算/slab", remote_potential=True):
    load_chem_mcp_server()
    project = tmp_path / "project"
    bundle = project / folder
    write_minimal_vasp_input_set(bundle)
    for file, z in (("POSCAR", 0.0), ("CONTCAR", 0.3), ("other.vasp", 0.7)):
        (bundle / file).write_bytes(
            f"Si\r\n1\n3 0 0\n0 3 0\n0 0 12\nSi\n1\nDirect\n0 0 {z}\n".encode()
        )
    if remote_potential:
        (bundle / "POTCAR").unlink()
    target = tmp_path / "target"
    return {
        "project_root": str(project), "backend": "remote", "engine": "vasp",
        "remote_root": str(target), "remote_workdir": str(target / "calculations" / "slab_static_01"),
        "task_id": "slab", "target": "test-cluster", "input_path": f"{folder}/{name}",
    }, bundle


def _adapt(args):
    return load_mcp_module("mcp_project_adapters")._remote_vasp_bundle_using_legacy_potcar(args)


def _plan(args):
    return load_mcp_module("project_vasp").stage_remote_inputs(
        {**args, "local_bundle_dir": str(Path(args["project_root"]) / args["local_bundle_dir"]),
         "generate_remote_potcar": True, "execute": False}, None,
    )["remote_command"]


@pytest.mark.parametrize("folder", ["03_计算/slab", "03_计算/legacy/deep/relax"])
@pytest.mark.parametrize("remote_potential", [True, False])
@pytest.mark.parametrize("name", ["POSCAR", "CONTCAR", "other.vasp"])
def test_selected_structure_bytes(tmp_path, name, remote_potential, folder):
    args, bundle = _case(tmp_path, name, folder, remote_potential)
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}
    adapted = _adapt(args)
    if remote_potential:
        command = _plan(adapted)
        assert hashlib.sha256(before[name]).hexdigest() in command
        # macOS readlink lacks GNU -m. The temporary absolute paths have no symlinks.
        shim = 'readlink() { printf "%s\\n" "${!#}"; }\n'
        subprocess.run(["bash", "-c", shim + command], check=True, capture_output=True)
        staged = Path(args["remote_workdir"]) / "POSCAR"
    else:
        staged = VaspProjectEngine(None).sources(adapted)["POSCAR"]
    assert staged.read_bytes() == before[name]
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == before


def test_selected_structure_recheck_and_conflicts(tmp_path):
    args, bundle = _case(tmp_path, "CONTCAR")
    selected = bundle / "CONTCAR"
    adapted = _adapt(args)
    plan = {"selected_structure": adapted["_vasp_selected_structure"],
            "local_hashes": {"POSCAR": hashlib.sha256(selected.read_bytes()).hexdigest()}}
    with pytest.raises(ValueError, match="vasp_poscar_source_conflict"):
        _plan({**adapted, "remote_input_sources": {"POSCAR": "/scratch/source"}})
    selected.write_bytes((bundle / "POSCAR").read_bytes())
    with pytest.raises(ValueError, match="vasp_selected_structure_changed"):
        _plan(adapted)
    adapter = load_mcp_module("mcp_project_adapters")
    for source in (selected, bundle / "other.vasp"):
        changed = _adapt({**args, "input_path": str(source), "_project_preparation_plan": plan})
        result = adapter._shared_project_application_result("submit", changed)
        assert result["blockers"] == ["vasp_selected_structure_changed"]
    selected.unlink()
    selected.symlink_to(bundle / "POSCAR")
    with pytest.raises(ValueError, match="local_input_missing_or_unsafe"):
        _plan(adapted)
    assert _adapt(args) == args


def test_selected_contcar_preview_through_stdio_without_sibling_poscar(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args, bundle = _case(tmp_path, "CONTCAR")
    (bundle / "POSCAR").unlink()
    tool = "chem_compute_project_prepare"
    example = skill_example("chem-real-compute-orchestration", tool, case="selected_contcar")
    example["project_root"] = args["project_root"]
    env = {"CHEM_COMPUTE_PROJECT_ROOT": args["project_root"],
           "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        result = call_mcp_tool(process, tool, example, 2)
    assert result["status"] == "planned", result.get("blockers")
    stages = result["prepare_stages"]
    data = (bundle / "CONTCAR").read_bytes()
    assert stages["selected_structure"] == {
        "name": "CONTCAR", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
    }
    assert stages["remote_potcar_source"] == "vaspkit_default"
    assert not stages["readback_verified"] and not (bundle / "POSCAR").exists()
