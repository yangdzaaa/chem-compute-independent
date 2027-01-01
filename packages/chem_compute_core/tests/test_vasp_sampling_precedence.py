"""A written KSPACING value cannot override a primary KPOINTS file."""

from _mcp_router_helpers import load_chem_mcp_server
from chem_compute_vasp.calculation_analysis import incar_values
from chem_compute_vasp.project_engine import VaspProjectEngine
from test_vasp_defect_handoff import call

_CODE = "incar_kspacing_ignored_by_kpoints"


def test_edited_spacing_preserves_inputs_and_surfaces_effective_mesh(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    (root / "POSCAR").write_text("Al\n1\n4 0 0\n0 4 0\n0 0 4\nAl\n1\nDirect\n0 0 0\n")
    # Public synthetic metadata only, not a potential.
    pot = root / "POTCAR"
    pot.write_text("TITEL = PAW_PBE Al 01Jan2000\nVRHFIN = Al: s2p1\nEnd of Dataset\n")
    plan = call(
        "vasp_recommend_task_settings", workdir=str(root), task_family="relax",
        periodic_boundary_flags=[True] * 3, maximum_reciprocal_spacing_inv_angstrom=.4,
    )["application_plan"]
    dest = root / "03_计算" / "preview"
    params = dict(plan["preview_parameters"], workdir=str(dest), defer_potcar=False, potcar_path=str(pot))
    tool = plan["preview_tool"]
    before = call(tool, **params)
    assert "sampling_review" not in before
    assert params["kpoints"] == [4, 4, 4]
    params["incar_overrides"].update(ENCUT=378, EDIFF="2E-5", EDIFFG="-0.04", KSPACING="0.18")
    preview = call(tool, **params)
    assert preview["status"] == "preview" and not dest.exists()
    review = preview["sampling_review"]
    assert _CODE in preview["warnings"]
    assert review["effective_source"] == "KPOINTS" and review["mode"] == "Gamma"
    assert review["mesh"] == [4, 4, 4] and review["ignored_incar"] == {"KSPACING": "0.18"}
    assert preview["files"]["KPOINTS"]["content"] == before["files"]["KPOINTS"]["content"]
    params.update(write=True, parameter_reasons={
        key: "仅用于本次输入优先级测试。未验证数值收敛。" for key in preview["missing_incar_parameter_reasons"]
    })
    preview = call(tool, **dict(params, write=False))
    assert preview["sampling_review"] == review and not dest.exists()
    built = call(tool, **params)
    assert built["status"] == "compiled", built.get("blockers")
    assert built["sampling_review"] == review
    for name in ("INCAR", "KPOINTS"):
        assert (dest / name).read_text() == preview["files"][name]["content"]
    tags = incar_values((dest / "INCAR").read_text())
    for key, value in params["incar_overrides"].items():
        assert tags[key] == str(value)
    result = call("vasp_validate_input_set", workdir=str(dest))
    assert result["status"] == "ok" and _CODE in result["warnings"]
    assert result["input_settings"]["sampling_review"] == review
    audit = call("vasp_task_readiness_audit", workdir=str(dest), task_family="relax", stage="preflight")
    [finding] = [f for f in audit["findings"] if f["check_id"] == "kpoints." + _CODE]
    assert finding["risk"] == "REVIEW" and finding["actual_value"] == review

    job = load_chem_mcp_server().chem_compute_project_prepare({
        "engine": "vasp", "task_family": "relax", "backend": "local", "task_id": "mesh-review",
        "project_root": str(root), "source_directory": str(dest), "execute": False,
    })
    assert job["status"] == "planned", job.get("blockers")
    assert job["task_family_check"]["details"]["sampling_review"] == review, job.keys()
    engine = VaspProjectEngine(None)
    files = {name: (dest / name).read_bytes() for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR")}
    updated, changes = engine.adjust_recovery_inputs(files, {"incar_overrides": {"NSW": 30}})
    assert changes.keys() == {"NSW"} and updated["KPOINTS"] == files["KPOINTS"]
    for inputs in (files, updated):
        report = engine.check(inputs, {"workdir": str(dest), "task_family": "relax"})
        assert not report["blockers"] and _CODE in report["warnings"]
        assert report["task_family_check"]["details"]["sampling_review"] == review
    (dest / "INCAR").write_text("ENCUT=378; EDIFF=2E-5 ! KSPACING=0.18\n")
    result = call("vasp_validate_input_set", workdir=str(dest))
    assert _CODE not in result["warnings"] and "sampling_review" not in result["input_settings"]


def test_band_path_never_reports_a_fictitious_mesh(tmp_path):
    result = call(
        "vasp_input_bundle_compile", workdir=str(tmp_path), task_family="band",
        kpoints_strategy="line", line_path=["G 0 0 0", "X 0.5 0 0"], defer_potcar=True,
        incar_overrides={"KSPACING": 0.2}, write=False,
    )
    assert result["sampling_review"]["mesh"] is None
    assert result["sampling_review"]["mode"] == "Line-mode"
    assert "0.5 0 0 ! X" in result["files"]["KPOINTS"]["content"]
