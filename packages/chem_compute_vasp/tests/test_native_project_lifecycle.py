import hashlib
from pathlib import Path

POSCAR = "H\n1\n4 0 0\n0 4 0\n0 0 4\nH\n1\nDirect\n0 0 0\n"
POTCAR = "TITEL = PAW_PBE H\nVRHFIN =H:\nEnd of Dataset\n"
KPOINTS = "Gamma\n0\nGamma\n1 1 1\n0 0 0\n"
BAND_KPOINTS = "Path\n8\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n"


def test_native_static_artifacts_feed_band_preparation(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    project_root = tmp_path / "project"
    source = project_root / "01_原始"
    source.mkdir(parents=True)
    for name, content in {"POSCAR": POSCAR, "KPOINTS": KPOINTS, "POTCAR": POTCAR,
                          "INCAR": "NSW=0\nENCUT=400\nLCHARG=.TRUE.\n"}.items():
        (source / name).write_text(content)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    project = {"project_root": str(project_root), "engine": "vasp", "backend": "local"}
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project_root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    })
    try:
        initialize_mcp(process)
        discovery = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tools": [
                "chem_compute_project_prepare", "chem_compute_project_collect",
            ], "detail": "full",
        })
        assert discovery["status"] == "ok"
        assert all(tool["inputSchema"]["properties"] for tool in discovery["tools"])

        def prepare(task, folder, **kwargs):
            return call_mcp_tool(process, "chem_compute_project_prepare", {
                **project, "task_id": task, "source_directory": str(folder),
                "workdir": str(project_root / "03_计算" / (task + "_01")), "execute": True, **kwargs,
            })

        parent = prepare("parent", source, task_family="static")
        assert parent["status"] == "prepared", parent.get("blockers")
        parent_dir = project_root / "03_计算" / "parent_01"
        parent_density = parent_dir / "CHGCAR"
        parent_density.write_text(POSCAR + "\n1 1 1\n1.0\n")
        collected = call_mcp_tool(process, "chem_compute_project_collect", {
            **project, "task_id": "parent", "artifact_names": ["CHGCAR"], "execute": True,
        })
        assert collected["status"] == "collected", collected
        digest = collected["output_identity"]["CHGCAR"]["sha256"]
        assert digest == hashlib.sha256(parent_density.read_bytes()).hexdigest()

        band = source / "band"
        band.mkdir()
        for name in ("POSCAR", "POTCAR"):
            (band / name).write_bytes((source / name).read_bytes())
        (band / "KPOINTS").write_text(BAND_KPOINTS)
        (band / "INCAR").write_text("NSW=0\nICHARG=11\nLCHARG=.FALSE.\nENCUT=400\n")
        options = {"task_family": "band", "input_paths": [str(parent_density)],
                   "scientific_spec": {"vasp_parent_artifacts": {"CHGCAR": digest}}}
        child = prepare("bands", band, **options)
        assert child["status"] == "prepared", child
        check = child["preparation_plan"]["check"]
        assert check["parent_artifact_inputs"]["CHGCAR"]["sha256"] == digest
        assert child["input_identity"]["CHGCAR"] == collected["output_identity"]["CHGCAR"]

        recycled = call_mcp_tool(process, "chem_compute_project_collect", {
            **project, "task_id": "bands", "artifact_names": ["CHGCAR"], "execute": True,
        })
        assert recycled["status"] == "blocked", recycled
        parent_density.write_text(POSCAR.replace("0 0 0", "0.1 0 0") + "\n1 1 1\n1.0\n")
        changed = prepare("changed", band, **options)
        assert changed["status"] == "blocked" and "vasp_parent_artifact_hash_mismatch:CHGCAR" in changed["blockers"]
        options["scientific_spec"]["vasp_parent_artifacts"]["CHGCAR"] = hashlib.sha256(
            parent_density.read_bytes()
        ).hexdigest()
        wrong_geometry = prepare("wrong-geometry", band, **options)
        assert "vasp_chgcar_geometry_mismatch" in wrong_geometry["blockers"]
    finally:
        process.kill()
        process.wait()
