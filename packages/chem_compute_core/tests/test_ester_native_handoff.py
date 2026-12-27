"""Rehearse named Skill examples through the source-bound stdio router."""

import copy
import hashlib
import json
import os

import numpy as np
import pytest
from _mcp_test_helpers import skill_example
from chem_compute_core._ester.surface_analysis import read_scalar_cube, require_cube_pair
from test_ester_excitation_identity import GAUSSIAN, MOLDEN, ORCA
from test_ester_orca_companions import CIS, DOCUMENT, OUTPUT
from test_plot_analysis_protocol import ANALYSIS
from test_plot_analysis_protocol import router as router


def _example(case):
    skill = "visualization" if case in {"native_orbital", "native_esp", "native_nto_field"} else "analysis"
    sample = skill_example("chem-scientific-" + skill, ANALYSIS, case=case)
    assert (sample["server"], sample["tool"]) == ("visualization", ANALYSIS)
    arguments = sample["arguments"]
    assert arguments["operation"] == "multiwfn"
    return arguments


def test_native_sources_are_checked_before_generation(router):
    project, invoke = router
    (project / "h2.molden").write_text(MOLDEN)
    result = invoke(ANALYSIS, operation="wavefunction", source_path="h2.molden")
    assert result["status"] == "ok"
    assert result["result"]["coordinateUnit"] == "bohr"
    assert result["result"]["sourceName"] == "h2.molden"
    assert [mo["occupation"] for mo in result["result"]["orbitals"]] == [2.0, 0.0]
    for case in ("native_density", "native_charge", "native_orbital", "native_esp", "native_excitation", "native_nto_field"):
        args = _example(case)
        args["source_descriptor"] = {"sourceRevision": "0" * 64}
        rejected = invoke(ANALYSIS, **args)
        assert rejected["status"] == "blocked"
        assert "native_wavefunction_revision_mismatch" in str(rejected)
    assert not list(project.rglob("*.cub"))


@pytest.mark.skipif(not os.getenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE"), reason="needs configured local Multiwfn")
def test_geometry_only_input_cannot_request_a_wavefunction_density(router):
    _, invoke = router
    args = _example("native_density")
    args.pop("source_path")
    args["source_descriptor"] = dict(kind="structure", atoms=[dict(element="He", position=[0.0, 0.0, 0.0])])
    result = invoke(ANALYSIS, **args)
    assert result["status"] == "blocked" and "requires a wavefunction" in str(result["blockers"])
    args["parameters"]["function"]["function"] = 8
    result = invoke(ANALYSIS, **args)["result"]["result"]
    assert result["nativeExitCode"] == 0 and result["provenance"]["parameters"]["nativeFunction"] == 8


@pytest.mark.skipif(not os.getenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE"), reason="needs configured local Multiwfn")
def test_real_multiwfn_density_orbital_and_masked_esp(router):
    project, invoke = router
    (project / "h2.molden").write_text(MOLDEN)
    source_hash = hashlib.sha256((project / "h2.molden").read_bytes()).hexdigest()
    assert invoke(ANALYSIS, operation="capabilities")["multiwfn"]["configured"]

    def checked(case):
        response = invoke(ANALYSIS, **_example(case))
        assert response["status"] == "ok", response.get("blockers")
        outcome = response["result"]
        assert outcome["source_sha256"] == source_hash
        assert not outcome["scientific_qualification_passed"]
        for item in outcome["artifacts"]:
            assert hashlib.sha256((project / item["path"]).read_bytes()).hexdigest() == item["sha256"]
        return outcome

    grid_result = checked("native_density")
    grid = grid_result["result"]
    assert grid["nativeExitCode"] == 0 and not grid["missingOutputs"]
    reference = grid["artifacts"][0]["file"]
    path = reference["native_export_path"]
    assert not os.path.isabs(path)
    density = read_scalar_cube(project / path)
    assert density["revision"] == reference["sha256"]
    assert grid_result["artifacts"] == checked("native_density")["artifacts"]
    integral = invoke(ANALYSIS, operation="integrate", field_path=path, scalar_unit="e/bohr^3")["result"]
    assert integral["source_sha256"] == density["revision"]
    assert integral["unit"] == "(e/bohr^3)*angstrom^3"
    voxel_bohr3 = abs(np.linalg.det(density["grid"]["axes"]))
    assert integral["integral"] * voxel_bohr3 / integral["voxel_volume_angstrom3"] == pytest.approx(2, abs=1e-4)

    # Read the exact first grid back through Multiwfn's option 8. Both
    # the private material and recipe-named copy are inputs, never outputs.
    custom = _example("native_density")
    custom["parameters"].update(
        function=dict(route="custom", useGrid=False, beforeGrid=["5", "1", "8", "orig.cub"],
                      afterGrid=["2", "0"], outputs=["density.cub"]),
        attachments=[dict(name="orig.cub", project_path=path, sourceRevision=density["revision"])],
    )
    reread = invoke(ANALYSIS, **custom)["result"]
    assert reread["result"]["nativeExitCode"] == 0 and not reread["result"]["missingOutputs"]
    assert density["revision"] in reread["result"]["provenance"]["sourceIds"]
    assert all(not a["path"].endswith("orig.cub") and "material-" not in a["path"] for a in reread["artifacts"])
    repeated = reread["result"]["artifacts"][0]["file"]
    np.testing.assert_array_equal(read_scalar_cube(project / repeated["native_export_path"])["values"],
                                  density["values"])

    orbital_result = checked("native_orbital")
    entry, = [a for a in orbital_result["artifacts"] if a["path"].endswith(".cube")]
    orbital = read_scalar_cube(project / entry["path"])
    assert "restricted:1" in orbital["comments"][0] and source_hash in orbital["comments"][1]
    assert "h2.molden" in orbital["comments"][1]
    # Restricted, doubly occupied 1s combination: rho = 2 psi^2 at common nodes.
    coarse = density["values"].reshape(41, 41, 41)[4:37:2, 4:37:2, 4:37:2]
    np.testing.assert_allclose(2 * orbital["values"] ** 2, coarse.ravel(), atol=1e-6, rtol=2e-5)
    esp = checked("native_esp")
    pair = esp["result"]["pair"]
    shape, mapping = pair["shape"], pair["mapping"]
    assert shape["grid"] == mapping["grid"] and shape["grid"]["dimensions"] == [25] * 3
    assert shape["context"]["sourceRevision"] == mapping["context"]["sourceRevision"] == source_hash
    assert mapping["validDomain"]["kind"] == "node-mask"
    assert any(a["path"].endswith(".domain.json") for a in esp["artifacts"])
    files = {a["sha256"]: project / a["path"] for a in esp["artifacts"]}
    require_cube_pair(*(read_scalar_cube(files[field["source"]["revision"]]) for field in (shape, mapping)))
    descriptor = {"kind": "cube-pair"}
    for role, field in (("shape", shape), ("mapping", mapping)):
        path = files[field["source"]["revision"]].relative_to(project)
        descriptor[role] = dict(project_path=path.as_posix(), fieldMetadata={
            key: field[key] for key in ("source", "id", "grid", "function", "valueUnit", "validDomain")
        })
    args = _example("native_esp")
    args.pop("source_path")
    args["native_operation"] = "analyze"
    args["parameters"] = args.pop("analysis_parameters")
    args["parameters"]["quantitativeGrid"] = {"mode": "native-default"}
    replay = invoke(ANALYSIS, **args, source_descriptor=descriptor)
    assert replay["result"]["result"]["route"] == "cube-interpolation"
    restricted = descriptor["mapping"]["project_path"]
    rejected = invoke(ANALYSIS, operation="integrate", field_path=restricted, scalar_unit="a.u.")
    assert rejected["status"] == "blocked" and "restricted_cube" in str(rejected)
    for wrong in ("mask", "shape", "origin"):
        changed = copy.deepcopy(descriptor)
        meta = changed["mapping"]["fieldMetadata"]
        if wrong == "shape":
            meta["validDomain"]["restrictedTo"]["shapeFieldId"] = "different"
        elif wrong == "mask":
            # A spurious outer node would not affect crossing-cell coverage.
            meta["validDomain"]["maskBinary"][0] = 1
        else:
            meta["grid"]["origin"][0] += 1
        rejected = invoke(ANALYSIS, **args, source_descriptor=changed)
        assert rejected["status"] == "blocked"
        assert rejected["error_code"] == ("surface-cube-project-geometry" if wrong == "origin" else "surface-domain")
    assert invoke(ANALYSIS, **args, source_descriptor=descriptor)["result"]["analysis_reused"]
    args["parameters"]["isovalue"] = 0.002
    blocked = invoke(ANALYSIS, **args, source_descriptor=descriptor)
    assert blocked["status"] == "blocked" and blocked["error_code"] == "surface-domain"

    # A pair integral does its own minimal predecessor. Mixing a second,
    # unrelated display method would bind other artifacts to the same request.
    fragments = [dict(id=f"H{i}", label=f"H{i}", atomIndices=[i]) for i in (1, 2)]
    interaction = dict(operation="multiwfn", family="interaction", source_path="h2.molden",
                       resources=args["resources"], native_operation="contributions",
                       parameters=dict(method="igmh", fragments=fragments,
                                       pair=["H2", "H1"], integrationQuality=2))
    rejected = invoke(ANALYSIS, **interaction, analysis_parameters=dict(
        method="migm", fragments=fragments, quality={"mode": "low"}
    ))
    assert rejected["status"] == "blocked"
    assert "interaction_grid_contribution_source_mismatch" in str(rejected)
    contributions = invoke(ANALYSIS, **interaction)["result"]
    assert contributions["result"]["pair"] == ["H2", "H1"]
    assert contributions["result"]["atoms"][0]["sourceIndex"] == 2
    assert not any(a["path"].endswith(".cub") for a in contributions["artifacts"])


@pytest.mark.skipif(not os.getenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE"), reason="needs configured local Multiwfn")
def test_native_nto_skill_retains_signed_amplitudes_and_restores_changed_file(router):
    from test_plot_analysis_protocol import PLOT

    project, invoke = router
    (project / "h2.molden").write_text(MOLDEN)
    (project / "synthetic.out").write_text(ORCA)
    args = _example("native_nto_field")
    for wrong in ("state", "generation", "side", "companion", "revision"):
        changed = copy.deepcopy(args)
        if wrong == "state":
            changed["analysis_parameters"]["state"]["index"] = 2
        elif wrong == "generation":
            changed["parameters"]["generationId"] = "another-session"
        elif wrong == "side":
            changed["parameters"]["side"] = "both"
        elif wrong == "companion":
            changed["companions"]["sessionId"] = {"project_path": "synthetic.out"}
        else:
            changed["companions"]["output"]["revision"] = "a" * 64
        response = invoke(ANALYSIS, **changed)
        assert response["status"] == "blocked"
        reason = {"side": "pair_and_side", "companion": "unsupported_native_companion",
                  "revision": "native_material_revision_mismatch"}.get(wrong, "same_state")
        assert reason in str(response)
    result = invoke(ANALYSIS, **args)["result"]
    assert not result["analysis_reused"] and result["scientific_qualification_passed"] is False
    field = result["result"]["field"]
    assert field["state"] == args["parameters"]["state"] and field["side"] == "electron"
    assert field["valueUnit"] == "bohr^-3/2" and field["function"] == "nto-amplitude"
    digest = field["source"]["revision"]
    item, = (a for a in result["artifacts"] if a["sha256"] == digest)
    path = project / item["path"]
    cube = read_scalar_cube(path)
    array = cube["values"]
    np.testing.assert_array_equal(field["valuesBinary"], array)
    assert cube["revision"] == digest and array.min() < 0 < array.max()
    voxel = abs(np.linalg.det(cube["grid"]["axes"]))
    assert np.dot(array, array) * voxel == pytest.approx(1, abs=1e-3)
    assert invoke(ANALYSIS, **args)["result"]["analysis_reused"]
    profile = invoke(ANALYSIS, operation="profile", field_path=item["path"], scalar_unit="bohr^(-3/2)",
                     parameters=dict(start=[0, 0, -3.8], end=[0, 0, 3.8], samples=101),
                     plot_path="nto.plot.json")["result"]
    assert profile["points"][0]["y"] is None and profile["points"][-1]["y"] is None
    loaded = invoke(PLOT, operation="load", path="nto.plot.json")["document"]["datasets"][0]
    assert loaded["source"]["engine"] is None and loaded["source"]["source_sha256"] == digest
    assert loaded["y_unit"] == "bohr^(-3/2)" and loaded["points"][0]["y"] is None
    path.write_bytes(b"unrelated artifact")
    repaired = invoke(ANALYSIS, **args)["result"]
    assert not repaired["analysis_reused"] and repaired["analysis_id"] == result["analysis_id"]
    assert path.read_bytes() == b"unrelated artifact"
    new, = (a for a in repaired["artifacts"] if a["sha256"] == digest)
    assert new["path"] != item["path"] and read_scalar_cube(project / new["path"])["revision"] == digest
    assert invoke(ANALYSIS, **args)["result"]["analysis_reused"]


@pytest.mark.skipif(not os.getenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE"), reason="needs configured local Multiwfn")
def test_native_charge_skill_and_bader_reference_guard(router):
    from test_ester_fchk_reference import FCHK

    project, invoke = router
    (project / "h2.molden").write_text(MOLDEN)
    charge = invoke(ANALYSIS, **_example("native_charge"))["result"]
    assert charge["result"]["unit"] == "e" and charge["result"]["sum"] == pytest.approx(0)
    request = _example("native_charge")
    rejected = invoke(ANALYSIS, **request, companions={"output": {"project_path": "h2.molden"}})
    assert rejected["status"] == "blocked" and "unsupported_native_companion" in str(rejected)
    request["parameters"]["resources"] = {"threads": 2}
    rejected = invoke(ANALYSIS, **request)
    assert rejected["status"] == "blocked" and "top_level_grant" in str(rejected)
    assert [a["sourceIndex"] for a in charge["result"]["atoms"]] == [1, 2]
    args = _example("native_bader")
    path = project / args["source_path"]
    path.write_text(FCHK + "Nuclear charges                    R N= 2\n 1.0 1.0\n")
    rejected = invoke(ANALYSIS, **args)
    assert rejected["status"] == "blocked" and rejected["error_code"] == "bader-periodic"
    path.write_text(path.read_text() + "Number of translation vectors              I 0\n")
    args["resources"]["memoryBudgetBytes"] = 536870912
    blocked = invoke(ANALYSIS, **args)
    assert blocked["status"] == "blocked" and blocked["error_code"] == "bader-memory"


@pytest.mark.skipif(not os.getenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE"), reason="needs configured local Multiwfn")
def test_real_multiwfn_selected_state_and_nto_round_trip(router):
    project, invoke = router
    (project / "h2.molden").write_text(MOLDEN)
    (project / "synthetic.out").write_text(ORCA)
    (project / "synthetic.log").write_text(GAUSSIAN)
    assert invoke(ANALYSIS, operation="capabilities")["multiwfn"]["configured"]
    densities = []
    for engine in ("orca", "gaussian"):
        args = _example("native_excitation")
        if engine == "gaussian":
            args["companions"]["output"]["project_path"] = "synthetic.log"
            args["parameters"]["state"]["sourceLine"] = 15
        result = invoke(ANALYSIS, **args)
        assert result["status"] == "ok", result.get("blockers")
        fields = result["result"]["result"]
        assert fields["coefficients"]["nativeNetSquared"] == pytest.approx(0.5)
        assert fields["hole"]["grid"] == fields["electron"]["grid"]
        assert fields["hole"]["grid"]["dimensions"] == [23] * 3
        metrics = {row["key"]: row["value"] for row in fields["metrics"]}
        for role in ("hole", "electron"):
            assert metrics[f"{role}-integral"] == pytest.approx(1, abs=1e-4)
            assert fields[role]["valueUnit"] == "bohr^-3"
        densities.append([np.asarray(fields[role]["valuesBinary"]) for role in ("hole", "electron")])
        nto = copy.deepcopy(args)
        nto["parameters"]["operation"] = "nto"
        analysis = invoke(ANALYSIS, **nto)["result"]
        assert analysis["result"]["eigenvalueSum"] == pytest.approx(1)
        fchk, = [a for a in analysis["artifacts"] if a["path"].endswith("_nto.fchk")]
        inspected = invoke(ANALYSIS, operation="wavefunction", source_path=fchk["path"])["result"]
        assert inspected["sourceSha256"] == fchk["sha256"]
        assert inspected["orbitalEnergySemantics"] == "unverified-multiwfn-export"
        reactivity = invoke(ANALYSIS, operation="multiwfn", source_path=fchk["path"],
                            resources=args["resources"], family="reactivity", native_operation="run",
                            parameters={})["result"]["result"]
        assert reactivity["capabilities"]["orbitalDisplay"] and not reactivity["capabilities"]["global"]
        assert reactivity["globalMetrics"]["ip"]["value"] is None
    np.testing.assert_allclose(densities[0], densities[1], rtol=1e-5, atol=1e-7)

    # An independently constrained X-Y record can recover the specific
    # duplicate X+Y exporter signature, without rewriting the source JSON.
    (project / "rpa.out").write_text(OUTPUT)
    (project / "rpa.cis").write_bytes(CIS)
    duplicated = copy.deepcopy(DOCUMENT)
    duplicated["Molecule"]["TD-DFT"][0]["X-Y"] = [[1.25]]
    raw = json.dumps(duplicated).encode()
    (project / "rpa.json").write_bytes(raw)
    args = _example("native_excitation")
    args["companions"] = dict(output=dict(project_path="rpa.out"), orcaJson=dict(project_path="rpa.json"))
    assert invoke(ANALYSIS, **args)["status"] == "blocked"
    args["companions"]["orcaCis"] = dict(project_path="rpa.cis")
    recovered = invoke(ANALYSIS, **args)
    assert recovered["status"] == "ok", recovered.get("blockers")
    result = recovered["result"]["result"]
    proof = result["provenance"]["orcaAmplitudes"]
    assert proof["route"] == "cis-verified-json-recovery"
    assert proof["ySquared"] == pytest.approx(0.225**2)
    assert result["coefficients"]["nativeNetSquared"] == pytest.approx(0.5, abs=2e-6)
    assert (project / "rpa.json").read_bytes() == raw and (project / "rpa.cis").read_bytes() == CIS
