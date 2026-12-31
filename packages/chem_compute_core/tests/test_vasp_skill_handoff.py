"""Exercise VASP recommendations, postprocessing and task recovery through public stdio."""

import hashlib
import itertools
import sys

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
    write_minimal_vasp_input_set,
)
from jsonschema import validate


@pytest.fixture(scope="module")
def public(tmp_path_factory):
    root = tmp_path_factory.mktemp("vasp-handoff")
    evidence = tmp_path_factory.mktemp("vasp-evidence")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    })
    ids = itertools.count(10)

    def call(tool, arguments):
        return call_mcp_tool(process, tool, arguments, next(ids))

    def run(name, case, *, skill="chem-vasp-real-compute-runbook", **changes):
        example = skill_example(skill, name, case=case)
        schema = call("chem_compute_list_tools", {
            "server": example["server"], "tools": [name], "detail": "full",
        })["tools"][0]["inputSchema"]
        example["arguments"].update(changes)
        validate(example["arguments"], schema)
        result = call("chem_compute_call_tool", example)
        assert result["handler_executed"] and result["call_status"] == "ok"
        assert result["can_promote_to_success"] is False
        return result["result"]

    try:
        initialize_mcp(process)
        assert {"vasp", "vaspkit-vtst"} <= set(call("chem_compute_list_servers", {"compact": True})["servers"])
        yield root, run, call
    finally:
        process.stdin.close()
        process.wait(timeout=15)


def test_reviewed_structure_handoff_is_bound_before_velocity_removal(public):
    import hashlib

    root, run, call = public
    source = root / "relax"
    source.mkdir()
    selected = source / "CONTCAR"
    geometry = b"Si\n1\n3 0 0\n0 3 0\n0 0 12\nSi\n1\nDirect\n0 0 0.3\n"
    selected.write_bytes(geometry + b"\n0.0 0.0 0.0\n")
    original = geometry.replace(b"0.3", b"0.0")
    (source / "POSCAR").write_bytes(original)
    rec = run("vasp_recommend_task_settings", "selected_static", workdir=str(source))
    identity = rec["structure_sha256"]
    assert identity == hashlib.sha256(selected.read_bytes()).hexdigest()
    target = source / "static"
    args = dict(workdir=str(target), poscar_path=str(selected), task_family="static",
                write=False, expected_structure_sha256=identity, defer_potcar=True, prefer_vaspkit=False)
    action = {"server": "vasp", "tool": rec["application_plan"]["preview_tool"], "arguments": args}
    preview = call("chem_compute_call_tool", action)["result"]
    assert preview["status"] == "preview" and preview["submit_handoff"] is None
    assert preview["structure_identity"] == {
        "source_sha256": identity, "planned_sha256": hashlib.sha256(geometry).hexdigest(),
    }
    ready = run("vasp_recommend_task_settings", "selected_static", workdir=str(source),
                periodic_boundary_flags=[True, True, False])
    bound = ready["application_plan"]["preview_parameters"]
    assert bound["poscar_path"] == str(selected)
    assert bound["expected_structure_sha256"] == identity
    assert not bound["write"] and "workdir" not in bound
    delegated = dict(action, arguments=dict(bound, workdir=str(target)))
    reply = call("chem_compute_call_tool", delegated)["result"]
    assert reply["status"] == "preview" and reply["structure_identity"] == preview["structure_identity"]
    selected.write_bytes(original)
    args["write"] = True
    blocked = call("chem_compute_call_tool", action)["result"]
    assert blocked["blockers"] == ["structure_identity_changed"]
    assert call("chem_compute_call_tool", delegated)["result"]["blockers"] == ["structure_identity_changed"]
    selected.unlink()
    delegated["arguments"]["write"] = True
    missing = call("chem_compute_call_tool", delegated)
    assert missing["call_status"] == "ok" and missing["result_status"] == "blocked"
    assert missing["result"]["blockers"] == ["structure_source_missing"]
    assert not missing["result"]["files_written"]
    assert not target.exists()
    target.mkdir()
    check = call("chem_compute_call_tool", {
        "server": "vasp", "tool": "vasp_canonical_directory_check",
        "arguments": {"task_family": "static", "logical_task_id": "si-static", "workdir": str(target)},
    })["result"]
    assert check["is_canonical"] and check["canonical_layout"] == "derived_static_subdir"


def test_wyckoff_candidate_to_input_preview(public):
    root, run, _ = public
    poscar = root / "POSCAR"
    poscar.write_text("Fe\n1\n2.86 0 0\n0 2.86 0\n0 0 2.86\nFe\n2\nDirect\n0 0 0\n.5 .5 .5\n")
    params = dict(skill="vasp-calculation-brain", workdir=str(root))
    rec = run("vasp_recommend_task_settings", "fe_wyckoff", **params)
    assert rec["status"] == "REVIEW"
    afm = rec["recommendation"]["magnetic_order"]["candidates"][1]
    preview = dict(workdir=str(root / "preview"), poscar_path=str(poscar))
    plan = run("vasp_input_bundle_compile", "fe_seed_preview", **preview)
    assert plan["status"] == "preview" and plan["deferred_inputs"] == ["POTCAR"]
    assert "MAGMOM = " + afm["incar_overrides"]["MAGMOM"] in plan["files"]["INCAR"]["content"]
    soc = run("vasp_recommend_task_settings", "fe_wyckoff", task_family="soc", **params)
    order = soc["recommendation"]["magnetic_order"]
    assert order["status"] == "collinear_candidate_only"
    assert all("incar_overrides" not in seed for seed in order["candidates"])
    blocked = run("vasp_input_bundle_compile", "fe_seed_preview", task_family="soc", **preview)
    assert blocked["blockers"] == ["magmom_count_mismatch"]
    assert not (root / "preview").exists()


def test_mapped_bulk_site_moments_use_same_observed_run(public):
    root, run, _ = public
    bulk = root / "bulk"
    bulk.mkdir()
    (bulk / "POSCAR").write_text("Fe\n1\n2.86 0 0\n0 2.86 0\n0 0 2.86\nFe\n2\nDirect\n0 0 0\n.5 .5 .5\n")
    (bulk / "INCAR").write_text("ISPIN=2\n")
    path = bulk / "OUTCAR"
    path.write_text(
        "vasp.6.2\nISPIN = 2\nNIONS = 2\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
        "magnetization (x)\n# of ion   s   p   d   tot\n-----\n1 0 0 2 2\n2 0 0 -2 -2\n"
        "-----\ntot 0 0 0 0\nVoluntary context switches: 1\n"
    )
    skill = "vasp-calculation-brain"
    params = skill_example(skill, "vasp_recommend_task_settings", case="fe_bulk")["arguments"]
    params["magnetic_order"]["bulk_workdir"] = str(bulk)
    params["workdir"] = str(bulk)

    def read():
        sites = run("vasp_soc_magnetism_check", "collinear_sites", workdir=str(bulk))["site_magnetization"]
        settings = run("vasp_recommend_task_settings", "fe_bulk", skill=skill, **params)
        return sites, settings["recommendation"]["magnetic_order"]

    sites, mapping = read()
    assert sites["status"] == "ok" and sites["species"] == ["Fe", "Fe"]
    assert sites["outcar_sha256"] == mapping["source_outcar_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert sites["moments_mu_b"] == mapping["candidates"][0]["moments_mu_b"] == [2, -2]
    path.write_text(path.read_text() + "vasp.6.2\nIteration 1( 1)\n")
    sites, mapping = read()
    assert sites["status"] == mapping["status"] == "unavailable"
    assert "moments_mu_b" not in sites and "candidates" not in mapping


def test_next_call_reports_missing_tasks_without_submitting(public):
    root, run, call = public
    band = root / "03_计算" / "h3-band_01"
    write_minimal_vasp_input_set(band)
    (band / "INCAR").write_text("IMAGES = 3\nIBRION=3\n")
    review = run("vasp_task_family_check", "neb_project_tasks", workdir=str(band))
    saddle = review["details"]["saddle"]
    assert review["scientific_qualification_status"] == "not_evaluated"
    assert "path" in saddle["missing_task_roles"]
    request = saddle["next_call"]
    response = call(request["tool"], request["arguments"])
    assert response["status"] == "partial"
    assert response["missing_task_ids"] == request["arguments"]["task_ids"]


def test_total_dos_rejects_partial_source_before_launch(public):
    root, run, _ = public
    (root / "INCAR").write_text("ISPIN=1\n")
    (root / "DOSCAR").write_text("h\n" * 5 + "4 -1 2 2.5 1\n0 1 2\n")
    result = run("vaspkit_run_task", "local_total_dos", workdir=str(root))
    assert result["blockers"] == ["vaspkit_doscar_incomplete"]
    assert result["exit_code"] is None and not result["artifacts"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fixture executable")
def test_legacy_gap_reads_unprinted_fermi_level_from_same_snapshot(public):
    root, run, _ = public
    job = root / "band"
    job.mkdir()
    (job / "INCAR").write_text("ISPIN=1\n")
    (job / "DOSCAR").write_text("h\n" * 5 + "4 -1 2 2.5 1\n0 1 2\n1 2 3\n")
    (job / "EIGENVAL").write_text("1 1 1 1\n" + "h\n"*4 + "2 1 2\n\n0 0 0 1\n1 2 1\n2 3 0\n")
    (job / "OUTCAR").write_text("Voluntary context switches: 2\n")
    binary = root / "vaspkit-1.3.1"
    binary.write_text(
        "#!/bin/sh\ncat <<'END'\nVASPKIT Version: 1.3.1\nBand Gap (eV): 1.0\n"
        "Eigenvalue of VBM (eV): 2.0\nEigenvalue of CBM (eV): 3.0\nEND\n"
    )
    binary.chmod(0o700)
    result = run("vaspkit_run_command", "local_gap", executable=str(binary), workdir=str(job))
    assert result["status"] == "completed"
    assert result["analysis_summary"]["fermi_energy_source"] == "DOSCAR"
    assert result["analysis_summary"]["fermi_energy_ev"] == 2.5


def test_free_sheet_does_not_inherit_substrate_constraints_or_dipole(public):
    from chem_compute_vasp.calculation_analysis import incar_values

    root, run, call = public
    source = root / "sheet"
    source.mkdir()
    target = root / "sheet-preview"
    geometry = "buckled sheet\n1\n20 0 0\n0 3 0\n0 1 3\nSi\n2\nDirect\n.98 0 0\n.02 .333 .333\n"
    (source / "CONTCAR").write_text(geometry + "\n0 0 0\n0 0 0\n")
    (source / "POSCAR").write_text(geometry.replace(".98", ".18"))

    def recommend(**changes):
        return run("vasp_recommend_task_settings", "free_sheet", workdir=str(source), **changes)

    def compile_preview(plan):
        result = call("chem_compute_call_tool", {
            "server": "vasp", "tool": "vasp_input_bundle_compile",
            "arguments": dict(plan, workdir=str(target)),
        })["result"]
        assert result["status"] == "preview"
        assert result["structure_identity"]["planned_sha256"] == hashlib.sha256(geometry.encode()).hexdigest()
        assert result["kpoints_plan"]["verification"]["actual"]["mesh"] == [1, 7, 7]
        return result

    free = recommend()
    assert free["system_type"] == "2d"
    for report in (free, recommend(system_type="monolayer")):
        assert "layer_constraints_require_confirmed_slab" in report["warnings"]
        assert report["recommendation"]["selective_dynamics"]["fixed_atom_indices"] == []
        plan = report["application_plan"]["preview_parameters"]
        assert "selective_dynamics_policy" not in plan
        assert plan["incar_overrides"] == {}
    preview = compile_preview(free["application_plan"]["preview_parameters"])
    assert not {"LDIPOL", "IDIPOL"} & incar_values(preview["files"]["INCAR"]["content"]).keys()

    identified = recommend(slab_indices=[1, 2])["application_plan"]["preview_parameters"]
    assert identified["incar_overrides"] == {}
    tags = {"LDIPOL": ".TRUE.", "IDIPOL": "1"}
    supported = compile_preview(dict(identified, incar_overrides=tags))
    assert supported["selective_dynamics_policy"]["planned_menu"] == ["04", "402", "1", "1", "1", "all"]
    assert tags.items() <= incar_values(supported["files"]["INCAR"]["content"]).items()
    for args in ({"system_type": "slab"}, {"task_family": "slab"}):
        plan = recommend(**args)["application_plan"]["preview_parameters"]
        assert plan["incar_overrides"] == tags
        assert plan["selective_dynamics_policy"] == identified["selective_dynamics_policy"]
    assert not target.exists()
