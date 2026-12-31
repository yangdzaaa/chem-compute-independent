"""Paired Cartesian strains from the source MCP router through a static series."""

import csv
import hashlib
from io import StringIO
from xml.etree.ElementTree import parse

import numpy as np
import pytest
from _mcp_router_helpers import load_chem_mcp_server
from _mcp_test_helpers import skill_example
from ase.io import read
from chem_compute_vasp.modeling.elastic import ElasticStrainRequest
from chem_compute_vasp.modeling.specialized import (
    SPECIALIZED_POLICY,
    build_specialized_series,
    specialized_analysis_calls,
)
from jsonschema import validate

GENERATOR = "vasp_modeling_elastic_strains"


def _args():
    return skill_example(
        "chem-vasp-real-compute-runbook", GENERATOR, case="paired_cartesian"
    )["arguments"]


def _call(tool, arguments):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(arguments, spec["inputSchema"])
    response = server.chem_compute_call_tool(
        {**request, "execution_mode": "assist", "arguments": arguments}
    )
    assert response["call_status"] == "ok", response.get("error")
    return response["result"]


def test_paired_strains_preserve_skew_poscars_and_recover_coupled_stiffness():
    request = _args()
    result = _call(GENERATOR, request)
    assert result["candidate_count"] == 24
    replay = _call(GENERATOR, result["expanded_modeling_request"])
    assert replay["candidates"] == result["candidates"]
    parameters = {"policy": SPECIALIZED_POLICY}
    series = build_specialized_series("elastic", request, parameters)
    assert series[0]["key"] == "host" and len(series) == 25
    # Synthetic coupled tensor, not physical data for the example material.
    stiffness = np.array([
        [130, 44, 31, 2, -3, 4], [44, 140, 34, -5, 6, 7],
        [31, 34, 150, 8, 9, 10], [2, -5, 8, 40, -2, 3],
        [-3, 6, 9, -2, 50, -4], [4, 7, 10, 3, -4, 60],
    ])
    host = np.array([[2, 1, 0], [1, 3, -1], [0, -1, 4]])
    observations = [{"metadata": series[0]["metadata"], "stress": host.tolist()}]
    base = np.asarray(request["source_structure"]["lattice_angstrom"])
    for n, (point, candidate, row) in enumerate(
        zip(series[1:], result["candidates"], result["strain_design"], strict=True)
    ):
        assert point["metadata"]["candidate"] == candidate
        assert row["candidate_id"] == candidate["candidate_id"]
        assert row["voigt_component"] == ["xx", "yy", "zz", "yz", "xz", "xy"][n // 2 % 6]
        signed = (0.005 if n < 12 else 0.01) * (-1 if n % 2 == 0 else 1)
        assert row["engineering_strain"] == pytest.approx(signed)
        # Infer F from independently read POSCARs; never drive stress with the design label.
        actual = read(StringIO(point["poscar"]), format="vasp")
        eps = np.linalg.solve(base, actual.cell.array).T - np.eye(3)
        np.testing.assert_allclose(eps, row["strain_tensor"], atol=1e-14)
        voigt = [*eps.diagonal(), 2 * eps[1, 2], 2 * eps[0, 2], 2 * eps[0, 1]]
        np.testing.assert_allclose(voigt, np.eye(6)[n // 2 % 6] * signed, atol=1e-14)
        x, y, z, yz, xz, xy = stiffness @ voigt
        stress = host + np.array([[x, xy, xz], [xy, y, yz], [xz, yz, z]])
        observations.append({"metadata": point["metadata"], "stress": stress.tolist()})
    [(tool, fit)] = specialized_analysis_calls("elastic", request, parameters, observations)
    assert fit["strain_matrices"] == [row["strain_tensor"] for row in result["strain_design"]]
    fitted = _call(tool, fit)
    np.testing.assert_allclose(fitted["voigt_stiffness_gpa"], stiffness, atol=1e-10)
    assert fitted["fit_rmse_gpa"] < 1e-12


@pytest.mark.parametrize("values", [[], [0], [True], [0.03], [-0.01], [0.01, 0.01], [1e-30]])
def test_invalid_paired_design(values):
    args = _args()
    args["strain_matrices"]["paired_cartesian_amplitudes"] = values
    with pytest.raises(ValueError):
        ElasticStrainRequest.model_validate(args)


def test_paired_design_never_changes_a_lattice_convention_implicitly():
    args = _args()
    del args["deformation_convention"]
    with pytest.raises(ValueError, match="require deformation_convention=cartesian"):
        ElasticStrainRequest.model_validate(args)
    args["strain_matrices"] = [np.eye(3).tolist()]
    assert ElasticStrainRequest.model_validate(args).deformation_convention == "lattice_left"


def _write_static(directory, poscar, host):
    """A small synthetic VASP XML fixture. Stress is compressive kbar."""
    directory.mkdir()
    for name in ("POSCAR", "CONTCAR"):
        (directory / name).write_text(poscar)
    (directory / "INCAR").write_text("NSW=0; IBRION=-1; ISIF=2; ENCUT=400\n")
    (directory / "KPOINTS").write_text("fixture\n0\nGamma\n1 1 1\n0 0 0\n")
    (directory / "POTCAR").write_text("fictional input fixture")
    (directory / "OUTCAR").write_text("vasp.6.test\nGeneral timing and accounting informations\n")
    cell = read(StringIO(poscar), format="vasp").cell.array
    strain = np.linalg.solve(host, cell).T - np.eye(3)
    # lambda=40, mu=30 and nonzero residual stress.
    stress = np.eye(3) * (0.3 + 40 * np.trace(strain)) + 60 * strain

    def rows(array):
        return "".join("<v>" + " ".join(map(str, row)) + "</v>" for row in array)

    def structure(name):
        return (
            f'<structure name="{name}"><crystal><varray name="basis">{rows(cell)}</varray>'
            '</crystal><varray name="positions"><v>0 0 0</v></varray></structure>'
        )

    energy = (
        '<energy><i name="e_0_energy">-3</i><i name="e_fr_energy">-3</i>'
        '<i name="e_wo_entrp">-3</i></energy>'
    )
    (directory / "vasprun.xml").write_text(
        '<modeling><generator><i name="version" type="string">6.test</i></generator>'
        '<incar/><kpoints><generation param="Gamma"><v name="divisions" type="int">1 1 1</v>'
        '<v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray>'
        '<varray name="weights"><v>1</v></varray></kpoints>'
        '<parameters><i name="NSW" type="int">0</i><i name="IBRION" type="int">-1</i>'
        '<i name="NELM" type="int">60</i><i name="ISIF" type="int">2</i>'
        '<i name="ENCUT">400</i></parameters>'
        '<atominfo><array name="atoms"><set><rc><c>Cu</c><c>1</c></rc></set></array>'
        '<array name="atomtypes"><set><rc><c>1</c><c>Cu</c><c>63</c><c>11</c>'
        '<c>PAW_PBE Cu</c></rc></set></array></atominfo>'
        f'{structure("initialpos")}<calculation><scstep>{energy}</scstep>{energy}{structure("")}'
        '<varray name="forces"><v>0 0 0</v></varray>'
        f'<varray name="stress">{rows(-10 * stress)}</varray></calculation>'
        f'{structure("finalpos")}</modeling>'
    )


def test_elastic_series_preflight_and_static_readback(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "cache"))
    tool = "vasp_task_family_check"
    request = _args()
    args = {
        "backend": "local", "workdir": str(tmp_path), "task_family": "elastic_eos",
        "elastic_stress_series": {"modeling_request": request}, "reuse_observations": True,
    }
    plan = _call(tool, dict(args, mode="preflight"))
    assert not (tmp_path / "host").exists()
    assert len(plan["points"]) == 25
    for point in plan["points"]:
        bundle = point["input_bundle_arguments"]
        assert bundle["incar_overrides"] == {"NSW": 0, "IBRION": -1, "ISIF": 2}
        _write_static(tmp_path / point["key"], bundle["poscar_content"],
                      request["source_structure"]["lattice_angstrom"])
    result = _call(tool, args)
    assert result["status"] == "ok", result["points"][0]
    assert not result["can_promote_to_success"]
    assert result["points"][0]["stress_gpa"][0][0] == pytest.approx(0.3)
    assert result["analysis"]["bulk_modulus_gpa"] == pytest.approx(60)
    assert len(result["fits_by_amplitude"]) == 2
    for group in result["fits_by_amplitude"]:
        assert group["analysis"]["shear_modulus_gpa"] == pytest.approx(30)
    stiffness = list(csv.DictReader(StringIO(result["stiffness_csv"])))
    assert [row["tensile_stress_component"] for row in stiffness] == result["stress_components"]
    assert float(stiffness[3]["C_gamma_yz_GPa"]) == pytest.approx(30)
    assert stiffness[0]["points_csv_sha256"] == hashlib.sha256(result["points_csv"].encode()).hexdigest()
    assert stiffness[0]["fit_input_sha256"] == result["analysis"]["input_sha256"]

    # Inject a +1 GPa error in xx on the smaller negative yz strain.
    damaged = tmp_path / "candidate-006" / "vasprun.xml"
    doc = parse(damaged)
    first = doc.find('.//varray[@name="stress"]/v')
    fields = first.text.split()
    fields[0] = str(float(fields[0]) - 10)
    first.text = " ".join(fields)
    doc.write(damaged)
    review = _call(tool, args)
    assert review["stress_review_order"][0] == "candidate-006"
    assert review["analysis"]["strain_count"] == 24
    table = list(csv.DictReader(StringIO(review["points_csv"])))
    assert table[7]["xml_sha256"] == hashlib.sha256(damaged.read_bytes()).hexdigest()
    assert float(table[7]["gamma_yz"]) == pytest.approx(-0.005)
    assert float(table[7]["residual_xx_GPa"]) == pytest.approx(0.9)
    subset = dict(args["elastic_stress_series"], point_keys=["candidate-006", "host"])
    retry = _call(tool, dict(args, mode="preflight", elastic_stress_series=subset))
    assert retry["points"] == [plan["points"][0], plan["points"][7]]
    (tmp_path / "candidate-004" / "POTCAR").write_text("different fixture")
    mixed = _call(tool, args)
    assert mixed["blockers"] == ["elastic_stress_series_method_mismatch"]
    assert "analysis" not in mixed and len(mixed["reused_points"]) == 24
    wrong = tmp_path / "candidate-004" / "CONTCAR"
    wrong.write_bytes((tmp_path / "candidate-005" / "CONTCAR").read_bytes())
    stale = _call(tool, args)
    assert stale["retry_points"] == ["candidate-004"]
    assert stale["points"][5]["blocker"] == "specialized_output_cell_mismatch"
    assert "analysis" not in stale


def test_saved_elastic_plan_uses_current_analysis_digest_without_live_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from chem_compute_campaign.specialized_vasp_workflow import _save
    from chem_compute_core.workflow_envelope import StageReceipt, _receipt_ref, output_refs_sha256
    from chem_compute_ops.research_plan_store import ResearchPlanStore
    from chem_compute_vasp.modeling.specialized import read_specialized_observation

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    plan_id = "research-plan.elastic_fixture"
    recipe = "vasp.elastic-lifecycle.v1"
    request = _args()
    request["strain_matrices"] = {"paired_cartesian_amplitudes": [0.01]}
    parameters = {"policy": SPECIALIZED_POLICY}
    entries = build_specialized_series("elastic", request, parameters)
    execution = {
        "incar_overrides": {"NSW": 0, "IBRION": -1, "ISIF": 2, "ENCUT": 400},
        "kpoints": [1, 1, 1], "submit_authorized": True, "remote_workdir": "/example",
    }
    store = ResearchPlanStore(tmp_path)
    store.write({
        "plan_id": plan_id, "recipe_id": recipe,
        "recipe_inputs": {"modeling_request": request, "analysis_parameters": parameters,
                          "execution": execution},
    })

    def save(stage, data):
        return _save(SimpleNamespace(
            project_root=str(tmp_path), workflow_id=plan_id, recipe_id=recipe,
            stage=SimpleNamespace(stage_id=stage), attempt_id="attempt.latest",
        ), data)

    rows, refs = [], []
    for entry in entries:
        folder = tmp_path / entry["key"]
        _write_static(folder, entry["poscar"], request["source_structure"]["lattice_angstrom"])
        observation = read_specialized_observation(str(folder), entry)
        observation["artifact_hashes"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.iterdir() if path.name != "POTCAR"
        }
        rows.append(observation)
        refs.append(save(entry["key"] + "-parse", observation))
        folder.rename(tmp_path / ("moved-" + entry["key"]))
    [(tool, arguments)] = specialized_analysis_calls("elastic", request, parameters, rows)
    analyzed = _call(tool, arguments)
    save("analyze", {"kind": "elastic", "results": [], "observations": []})
    ref = save("analyze", {"kind": "elastic", "results": [analyzed], "observations": rows,
                           "scientific_qualification_passed": False, "claim_release": False})
    receipt = StageReceipt(
        workflow_id=plan_id, recipe_id=recipe, stage_id="analyze", attempt_id=ref.attempt_id,
        state="completed", output_refs=[ref], input_refs=refs, input_hash=output_refs_sha256(refs),
        predecessor_refs=[_receipt_ref(item) for item in refs],
        output_collected=True, output_parsed=True, integrity_passed=True,
    )
    store.write_receipt(plan_id, {
        "plan_id": plan_id, "status": "completed", "stage_receipts": [receipt.model_dump(mode="json")],
    })
    args = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_task_family_check", case="elastic_plan_readback"
    )["arguments"]
    args["workdir"] = str(tmp_path)
    args["elastic_stress_series"]["plan_id"] = plan_id
    result = _call("vasp_task_family_check", args)
    assert result["status"] == "ok", result
    assert result["analysis_record_sha256"] == ref.sha256
    assert result["analysis"]["bulk_modulus_gpa"] == pytest.approx(60)
    assert not result["live_files_checked"] and not result["scheduler_submit_performed"]
    for row in csv.DictReader(StringIO(result["stiffness_csv"])):
        assert row["plan_id"] == plan_id and row["analysis_record_sha256"] == ref.sha256
    preview = _call("vasp_task_family_check", dict(
        args, mode="preflight", elastic_stress_series={"plan_id": plan_id, "point_keys": ["candidate-003"]},
    ))
    [point] = preview["points"]
    assert point["input_bundle_arguments"] == {
        "incar_overrides": execution["incar_overrides"], "kpoints": [1, 1, 1],
        "poscar_content": entries[4]["poscar"],
    }
    archived = tmp_path / ".chem-compute" / "specialized" / plan_id / f"analyze.{ref.sha256}.json"
    archived.write_bytes(archived.read_bytes() + b" ")
    stale = _call("vasp_task_family_check", args)
    assert "stiffness_csv" not in stale and "analysis" not in stale
    assert stale["blockers"] == ["specialized_record_hash_mismatch"]
