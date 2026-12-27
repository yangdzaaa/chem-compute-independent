"""A collinear seed is not an SOC vector and cannot silently change size."""

import hashlib

import pytest
from _mcp_test_helpers import import_vasp_server

FE = "Fe\n1\n2.86 0 0\n0 2.86 0\n0 0 2.86\nFe\n2\nDirect\n0 0 0\n.5 .5 .5\n"
HEADER = "vasp.6.2\n ISPIN = 2\n number of ions NIONS = 2\n Iteration 1( 1)\n"
CONVERGED = "aborting loop because EDIFF is reached\n"
TABLE = (
    " magnetization (x)\n # of ion      s      p      d      tot\n -----\n"
    " 1 0 0 2 2\n 2 0 0 -2 -2\n -----\n tot 0 0 0 0\n"
)
FOOTER = " Voluntary context switches: 1\n"


def recommend_bulk(tmp_path, **order):
    vasp = import_vasp_server()
    report = vasp.vasp_recommend_task_settings({
        "workdir": str(tmp_path), "task_family": "static",
        "magnetic_order": {"bulk_workdir": str(tmp_path), **order},
    })
    return report["recommendation"]["magnetic_order"]


@pytest.mark.parametrize("last", [
    HEADER, HEADER + CONVERGED + FOOTER, HEADER + TABLE + FOOTER,
    HEADER + CONVERGED + TABLE, HEADER + CONVERGED + TABLE + TABLE + FOOTER,
    HEADER + CONVERGED + TABLE.replace(" 2 0 0", " 1 0 0") + FOOTER,
    HEADER + CONVERGED + TABLE.replace("tot 0 0 0 0", "tot 0 0 0 2") + FOOTER,
    HEADER + CONVERGED + TABLE + TABLE.replace("(x)", "(y)") + FOOTER,
    HEADER + CONVERGED + TABLE + "Iteration 2( 1)\n" + CONVERGED + FOOTER,
    HEADER.replace("ISPIN = 2", "ISPIN = 1") + CONVERGED + TABLE + FOOTER,
])
def test_bulk_seed_never_reuses_previous_or_invalid_table(tmp_path, last):
    (tmp_path / "POSCAR").write_text(FE)
    (tmp_path / "OUTCAR").write_text(HEADER + CONVERGED + TABLE + FOOTER + last)
    for order in (dict(mode="inherit_bulk", bulk_site_map=[0, 1]),
                  dict(mode="distance_afm", anchors={"Fe": 0})):
        report = recommend_bulk(tmp_path, **order)
        assert report["status"] == "unavailable" and not report.get("candidates")
        assert "magnetization" in report["reason"]


def test_mapped_and_distance_seeds_only_use_latest_scf(tmp_path):
    (tmp_path / "POSCAR").write_text(FE)
    first = HEADER + CONVERGED + TABLE.replace("2 2\n", "1.8 1.8\n").replace("-2 -2", "-1.8 -1.8") + FOOTER
    last = HEADER + CONVERGED + TABLE + FOOTER
    path = tmp_path / "OUTCAR-"
    path.write_text(first + last)
    mapped = recommend_bulk(tmp_path, mode="inherit_bulk", bulk_site_map=[1, 0], scale=1)
    distance = recommend_bulk(tmp_path, mode="distance_afm", anchors={"Fe": 0})
    for result in (mapped, distance):
        assert result["status"] == "candidate"
        assert result["source_outcar_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert mapped["candidates"][0]["moments_mu_b"] == [-2, 2]
    assert distance["candidates"][0]["moments_mu_b"] == [2.4, -2.4]
    (tmp_path / "OUTCAR").write_text(HEADER)
    assert recommend_bulk(tmp_path, mode="inherit_bulk", bulk_site_map=[0, 1])["status"] == "unavailable"


def test_one_ion_vasp_output_without_total(tmp_path):
    (tmp_path / "POSCAR").write_text(FE.replace("Fe\n2\n", "Fe\n1\n").split(".5 .5")[0])
    line = TABLE.split(" 2 0 0")[0]
    (tmp_path / "OUTCAR").write_text(HEADER.replace("NIONS = 2", "NIONS = 1") + CONVERGED + line + FOOTER)
    result = recommend_bulk(tmp_path, mode="inherit_bulk", bulk_site_map=[0], scale=1)
    assert result["candidates"][0]["moments_mu_b"] == [2]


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
