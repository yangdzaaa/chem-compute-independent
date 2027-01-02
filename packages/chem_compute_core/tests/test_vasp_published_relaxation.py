"""Local synthetic Cu2H. No PAW data, calculation or submission."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from test_modeling_offline_handoffs import _router
from test_project_vasp_science_source import _public
from test_project_vasp_science_source import project as project


def _compiled_relaxation(tmp_path):
    source = tmp_path / "initial.vasp"
    source.write_text(
        "synthetic\n1.0\n6 0 0\n0 6 0\n0 0 16\nCu H\n2 1\nSelective dynamics\nCartesian\n"
        "0 0 5 T T T\n2.5 0 5 F F F\n0 0 6.5 T T T\n"
    )
    pot = tmp_path / "synthetic.meta"
    pot.write_text("".join(f"TITEL = PAW_PBE {v} 2005\nVRHFIN = {v}: s1\nEnd of Dataset\n" for v in ("Cu", "H")))
    original = tmp_path / "published"
    args = dict(poscar_path=str(source), potcar_path=str(pot), workdir=str(original),
                task_family="relax", kpoints=[3, 3, 1], periodic_boundary_flags=[True, True, False])
    tool = "vasp_input_bundle_compile"
    receipt = tmp_path / "handoff.json"
    with _router(tmp_path) as run:
        plan = run(tool, dict(args, write=False))
        reasons = {k: f"沿用合成基线 {k} 检查冻结层交接。" for k in plan["missing_incar_parameter_reasons"]}
        handoff = run(tool, dict(args, parameter_reasons=reasons, write=True))["submit_handoff"]
        assert handoff["input_bundle_gate_status"] == "PASS"
        receipt.write_text(json.dumps(handoff))
    result = tmp_path / "collected"
    shutil.copytree(original, result)
    (result / "CONTCAR").write_bytes(source.read_bytes())
    (result / "OSZICAR").write_text("DAV: 1 -10.0 -1e-8 1e-8 1 0.01\n 1 F= -10.000000 E0= -10.000000 d E =-.00001\n")
    output = result / "OUTCAR"
    output.write_text(
        "vasp.6.4.3\n VRHFIN =Cu: s1\n VRHFIN =H: s1\n ions per type = 2 1\n NIONS = 3\n"
        " direct lattice vectors reciprocal lattice vectors\n6 0 0\n0 6 0\n0 0 16\n"
        "position of ions in fractional coordinates (direct lattice)\n0 0 .3125\n.41666666667 0 .3125\n0 0 .40625\n\n"
        "Iteration 1( 1)\naborting loop because EDIFF is reached\nPOSITION TOTAL-FORCE (eV/Angst)\n---\n"
        "0 0 5 0 0 0.010000\n2.5 0 5 0 0 -0.020000\n0 0 6.5 0 0 0.010000\n---\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = -10.000000 eV\n"
        "energy without entropy= -10.000000 energy(sigma->0) = -10.000000\n"
        "reached required accuracy - stopping structural energy minimisation\nGeneral timing and accounting informations\n"
    )
    return source, result, output, json.loads(receipt.read_text())


def test_reopened_relaxation_uses_published_mask_even_when_both_files_changed(tmp_path):
    source, result, output, old = _compiled_relaxation(tmp_path)
    refs = dict(workdir=str(result), task_family="relax", input_bundle_ref=old["input_bundle_ref"],
                structure_package_ref="structure-package:synthetic", method_profile_ref="method-profile:synthetic",
                structure_package_summary={"structure_package_ref": "structure-package:synthetic"},
                reference_state_ref="reference-state:synthetic", convergence_gate_ref="convergence-gate:synthetic",
                convergence_gate_status="PASS", evidence_packet_ref="evidence-packet:synthetic")
    tool = "vasp_acceptance_by_family"
    bound = dict(refs, input_bundle_summary=old["input_bundle_summary"])
    with _router(tmp_path) as run:
        same = run(tool, bound)
        identity = same["result_qualification"]["published_input_check"]
        assert identity["status"] == "PASS"
        assert identity["expected_poscar_sha256"] == identity["actual_poscar_sha256"]
        assert same["status"] == "accepted"
        output.write_text(output.read_text().replace("0.010000", "0.300000", 1).replace("-0.020000", "-0.310000"))
        assert "active_force_not_converged" in run(tool, bound)["blockers"]
        for name in ("POSCAR", "CONTCAR"):
            (result / name).write_text(source.read_text().replace("5 T T T", "5 F F F", 1))
        swapped = run(tool, bound)
        assert swapped["status"] == "rejected" and swapped["result_qualification"]["status"] == "BLOCK"
        assert "poscar_hash_mismatch" in swapped["blockers"]
        changed = swapped["result_qualification"]["published_input_check"]
        assert changed["expected_poscar_sha256"] == identity["expected_poscar_sha256"]
        assert changed["actual_poscar_sha256"] != changed["expected_poscar_sha256"]
        assert swapped["parser_result"]["diagnosis"]["outcar_summary"]["active_max_force_ev_per_ang"] == 0.01
        legacy = run(tool, dict(refs, input_bundle_summary={"input_bundle_ref": old["input_bundle_ref"]}))
        assert legacy["result_qualification"]["published_input_check"]["status"] == "not_requested"
        (result / "POSCAR").rename(result / "removed")
        missing = run(tool, bound)
        assert "poscar_hash_unavailable" in missing["blockers"]
        assert not any("mismatch" in b for b in missing["result_qualification"]["blockers"])


def test_project_assesses_pinned_workdir_not_replaced_frozen_layer(project, tmp_path):
    server, base, _ = project
    case = SimpleNamespace(server=server, mode="assist")
    root = Path(base["project_root"])
    bundle = root / "03_计算" / "CuH_结构优化_01"
    source, results, _, receipt = _compiled_relaxation(tmp_path)
    shutil.copytree(tmp_path / "published", bundle)
    key = dict(project_root=str(root), task_id="frozen")
    prepared = _public(case, "prepare", dict(
        key, workdir=str(bundle), local_bundle_dir=str(bundle), engine="vasp", backend="local",
        task_family="relax", execute=True,
        scientific_spec={"method_profile": "test", "method_version": "1", "force_threshold_ev_per_ang": 0.05},
    ))
    expected = prepared["input_identity"]["POSCAR"]["sha256"]
    assert "sha256:" + expected == receipt["input_bundle_summary"]["input_identity_manifest"]["structure_identity_sha256"]
    for file in ("OUTCAR", "CONTCAR", "OSZICAR"):
        shutil.copyfile(results / file, bundle / file)
    same = _public(case, "vasp_assess", key)
    assert same["status"] == "accepted" and not same["scientific_qualification_passed"]
    assert same["prepared_poscar_check"]["status"] == "matched"
    output = bundle / "OUTCAR"
    output.write_text(output.read_text().replace("0.010000", "0.300000", 1).replace("-0.020000", "-0.310000"))
    assert "active_force_not_converged" in _public(case, "vasp_assess", key)["blockers"]
    for file in ("POSCAR", "CONTCAR"):
        (bundle / file).write_text(source.read_text().replace("5 T T T", "5 F F F", 1))
    changed = _public(case, "vasp_assess", key)
    assert changed["prepared_poscar_check"]["expected_sha256"] == expected
    assert changed["status"] == "blocked" and changed["result_readable"]
    assert changed["summary"]["active_max_force_ev_per_ang"] == 0.01
    assert "upstream_input_identity_changed:POSCAR" in changed["blockers"]
    advance = _public(case, "advance", dict(key, new_task_id="child"))
    assert advance["status"] == "blocked" and advance["blockers"] == changed["blockers"]
    independent = root / "alternate"
    shutil.copytree(bundle, independent)
    view = _public(case, "vasp_assess", dict(key, source_dir=str(independent)))
    assert view["status"] == "accepted" and not view["scientific_qualification_passed"]
    assert "prepared_poscar_check" not in view
    (bundle / "POSCAR").rename(bundle / "removed")
    missing = _public(case, "vasp_assess", key)
    assert missing["blockers"] == ["scientific_input_missing_or_symlink:POSCAR"]
