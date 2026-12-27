"""A collinear seed is not an SOC vector and cannot silently change size."""

import pytest
from _mcp_test_helpers import import_vasp_server

FE = "Fe\n1\n2.86 0 0\n0 2.86 0\n0 0 2.86\nFe\n2\nDirect\n0 0 0\n.5 .5 .5\n"


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "POSCAR").write_text(FE)
    return {
        "workdir": str(tmp_path / "job"), "poscar_path": str(tmp_path / "POSCAR"),
        "task_family": "static", "prefer_vaspkit": False, "defer_potcar": True,
        "kpoints": [3, 3, 3],
    }


@pytest.mark.parametrize("tags,reason", [
    ({"MAGMOM": "1"}, "magmom_count_mismatch"),
    ({"MAGMOM": "0*1 1 2"}, "magmom_invalid_value"),
    ({"MAGMOM": "NaN 1"}, "magmom_invalid_value"),
    ({"MAGMOM": "1 -1e999"}, "magmom_invalid_value"),
    ({"MAGMOM": "99999999*1"}, "magmom_count_mismatch"),
    ({"LSORBIT": ".TRUE.", "MAGMOM": "2*1"}, "magmom_count_mismatch"),
    ({"LNONCOLLINEAR": "T", "MAGMOM": "2*1"}, "magmom_count_mismatch"),
    ({"LNONCOLLINEAR": "T", "MAGMOM": "6*1"}, "vasp_6_5_0_noncollinear_ispin2_magmom"),
])
def test_bad_seed_blocks_before_write(inputs, tags, reason, tmp_path):
    vasp = import_vasp_server()
    args = dict(inputs, incar_overrides={"ISPIN": 2, **tags}, vasp_version="6.5.0")
    for write in (False, True):
        result = vasp.vasp_input_bundle_compile({**args, "write": write})
        assert result["status"] == "BLOCK"
        assert reason in result["blockers"]
        assert not result["files_written"] and not result.get("submit_handoff")
        assert not (tmp_path / "job").exists()


def test_magnetic_group_seeds_compile_only_for_collinear_runs(inputs, tmp_path):
    vasp = import_vasp_server()
    controls = {"workdir": str(tmp_path), "include_element_magmom": True,
                "magnetic_order": {"mode": "wyckoff", "group_moments": {"Fe_a": 2.0}}}
    candidate = vasp.vasp_recommend_task_settings({**controls, "task_family": "static"})
    recommendation = candidate["recommendation"]
    assert recommendation["incar"]["MAGMOM"]["requires_review"]
    fm, afm = recommendation["magnetic_order"]["candidates"]
    assert fm["moments_mu_b"] == [2.0, 2.0]
    assert afm["moments_mu_b"] == [2.0, -2.0]
    for seed in (afm["incar_overrides"], {"ISPIN": 2, "MAGMOM": "2*1.2D+0"}):
        preview = vasp.vasp_input_bundle_compile(dict(inputs, incar_overrides=seed))
        assert preview["status"] == "preview" and preview["submit_handoff"] is None
        assert "MAGMOM = " + seed["MAGMOM"] in preview["files"]["INCAR"]["content"]
    soc = vasp.vasp_recommend_task_settings({**controls, "task_family": "soc"})["recommendation"]
    assert soc["magnetic_order"]["status"] == "collinear_candidate_only"
    assert all("incar_overrides" not in item for item in soc["magnetic_order"]["candidates"])
    preview = vasp.vasp_input_bundle_compile(
        dict(inputs, task_family="soc", incar_overrides={"MAGMOM": "0 0 2 0 0 -2"})
    )
    assert preview["status"] == "preview"


def test_recheck_existing_magnetic_inputs(tmp_path, inputs):
    vasp = import_vasp_server()
    (tmp_path / "INCAR").write_text("ISPIN = 2; MAGMOM = 1\n")
    report = vasp.vasp_validate_input_set({"workdir": str(tmp_path)})
    assert "magmom_count_mismatch" in report["problems"]
    (tmp_path / "INCAR").write_text("ISPIN = 2; MAGMOM = 1 \\\n -1 ! initial trial\n")
    report = vasp.vasp_validate_input_set({"workdir": str(tmp_path)})
    assert "magmom_count_mismatch" not in report["problems"]
