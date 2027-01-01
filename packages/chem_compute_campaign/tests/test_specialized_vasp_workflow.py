"""Exercise real generators, pymatgen XML reading, analyzers and finite adapters."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from xml.etree.ElementTree import ParseError

import numpy as np
import pytest
from chem_compute_campaign.autonomous_orchestration import (
    AutonomousResearchRequest,
    continue_autonomous_research,
    orchestrate_autonomous_research,
)
from chem_compute_campaign.workflow_recipe_registry import default_workflow_recipe_registry
from chem_compute_vasp.modeling import LocalStructureSnapshot
from chem_compute_vasp.modeling.specialized import (
    build_specialized_series,
    read_specialized_observation,
)


def inputs_for(tmp_path, kind):
    source = LocalStructureSnapshot.from_payload(
        structure_id="si-series", species=["Si", "Si"],
        lattice_angstrom=(np.eye(3) * 5.43).tolist(),
        fractional_coordinates=[[0, 0, 0], [0.25, 0.25, 0.25]],
    ).model_dump(mode="json")
    modeling = {"request_id": "series-test", "source_structure": source}
    parameters = {"policy": "static-specialized-series.v1"}
    if kind == "convergence":
        modeling.update(axis="encut", values=[400, 500, 600])
        parameters.update(tolerance_ev_per_atom=0.001)
    elif kind == "phonon":
        modeling.update(supercell_matrix=np.eye(3, dtype=int).tolist(), displacement_distance_angstrom=0.01)
        parameters.update(mesh=[1, 1, 1], temperatures_k=[0, 300], cutoff_frequency_cm1=1e-4)
    elif kind == "elastic":
        deformations = []
        for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
            array = np.eye(3)
            array[i, j] += 0.005
            if i != j:
                array[j, i] += 0.005
            deformations.append(array.tolist())
        modeling["strain_matrices"] = deformations
    else:
        modeling.update(defect_kind="vacancy", target_species="Si", charge_states=[0], max_candidates=1)
        parameters.update(chemical_potentials_ev={"Si": -5.0}, chemical_potential_set_ref="user:Si-mu-v1",
                          reference_structures={"Si": source})
    return {"modeling_request": modeling, "analysis_parameters": parameters, "execution": {
        "task_id": "specialized-test", "backend": "remote", "target": "fixture-target",
        "remote_root": "/isolated/series", "remote_workdir": "/isolated/series/run",
        "workdir": str(tmp_path / "work"), "local_bundle_dir": str(tmp_path / "inputs"),
        "local_dir": str(tmp_path / "outputs"), "submit_authorized": True,
        "resources": {"nodes": 1, "ntasks": 1, "walltime": "00:02:00"},
        "potential_family": "PBE", "potential_mapping": {"Si": "Si"},
        "kpoints_strategy": "gamma", "kpoints": [1, 1, 1],
        "incar_overrides": {"NSW": 0, "IBRION": -1, "ISIF": 2},
    }}


def xml_for(entry, *, final_damage=None):
    snapshot = entry["structure"]

    def structure(name=""):
        basis = "".join("<v>" + " ".join(map(str, row)) + "</v>" for row in snapshot["lattice_angstrom"])
        positions = "".join("<v>" + " ".join(map(str, row)) + "</v>" for row in snapshot["fractional_coordinates"])
        return f'<structure name="{name}"><crystal><varray name="basis">{basis}</varray></crystal><varray name="positions">{positions}</varray></structure>'

    atoms = "".join(f"<rc><c>{s}</c><c>1</c></rc>" for s in snapshot["species"])
    force = '<varray name="forces">' + "<v>0.1 0.2 0.3</v>" * len(snapshot["species"]) + "</varray>"
    stress = '<varray name="stress"><v>10 4 5</v><v>4 20 6</v><v>5 6 30</v></varray>'
    energy = '<energy><i name="e_0_energy">-10</i><i name="e_fr_energy">-10</i><i name="e_wo_entrp">-10</i></energy>'
    step = "<calculation><scstep>" + energy + "</scstep>" + energy + structure() + force + stress + "</calculation>"
    last = step.replace("0.1 0.2 0.3", "0.4 0.5 0.6").replace(">-10<", ">-12<")
    if final_damage == "forces":
        last = last.replace(force.replace("0.1 0.2 0.3", "0.4 0.5 0.6"), "")
    elif final_damage == "stress":
        last = last.replace(stress, "")
    elif final_damage == "unit":
        last = last.replace('name="stress"', 'name="stress" unit="GPa"')
    elif final_damage == "partial":
        last = last[:-10]
    return ('<modeling><generator><i name="version" type="string">6.test</i></generator>'
            '<incar/><kpoints><generation param="Gamma"><v name="divisions" type="int">1 1 1</v>'
            '<v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray>'
            '<varray name="weights"><v>1</v></varray></kpoints>'
            '<parameters><i name="NSW" type="int">0</i><i name="IBRION" type="int">-1</i>'
            '<i name="NELM" type="int">60</i></parameters>'
            f'<atominfo><array name="atoms"><set>{atoms}</set></array></atominfo>'
            + structure("initialpos") + step + last + structure("finalpos") + '</modeling>')


@pytest.mark.parametrize(("axis", "values", "size"), [
    ("layers", [1, 2, 3], 6), ("vacuum", [12, 15, 18], 2),
    ("supercell", [[1, 1, 1], [2, 2, 1], [3, 3, 1]], 18),
    ("kpoints", [[1, 1, 1], [3, 3, 1], [5, 5, 1]], 2),
])
def test_scan_geometry_and_oscillating_energy(tmp_path, axis, values, size):
    from chem_compute_vasp.modeling.specialized import convergence_report

    inputs = inputs_for(tmp_path, "convergence")
    request = inputs["modeling_request"]
    request.update(axis=axis, values=values)
    if axis == "layers":
        request.update(vacuum_angstrom=15)
    series = build_specialized_series("convergence", request, inputs["analysis_parameters"])
    assert len(series[-1]["structure"]["species"]) == size
    if axis in ("vacuum", "layers"):
        for item in series:
            cell = item["structure"]
            gap = (1 - np.ptp(np.array(cell["fractional_coordinates"])[:, 2])) * cell["lattice_angstrom"][2][2]
            assert gap == pytest.approx(15 if axis == "layers" else item["metadata"]["value"])
    rows = [dict(item, forces=[[0, 0, 0]], energy_ev=e)
            for item, e in zip(series, [-1, -1.0001, -1.1], strict=True)]
    budget = dict(inputs["analysis_parameters"], max_additional_values=1)
    assert len(build_specialized_series("convergence", request, budget)) == len(series)
    nonmonotone = convergence_report(rows, budget, series)
    assert nonmonotone["status"] == "extend_series"
    assert nonmonotone["refinement"] == {"stable_suffix_points": 1, "minimum_additional_values": 2,
                                        "max_additional_values": 1, "fits_budget": False}
    rows[1]["fixed_settings"] = {"ISPIN": 2}
    assert convergence_report(rows, 0.001)["status"] == "incomparable_settings"
    with pytest.raises(ValueError, match="increase"):
        build_specialized_series("convergence", dict(request, values=values[::-1]), inputs["analysis_parameters"])


@pytest.mark.parametrize("observable", ["surface_energy", "adsorption_energy"])
def test_surface_observables(tmp_path, observable):
    from chem_compute_vasp.modeling.specialized import convergence_report

    inputs = inputs_for(tmp_path, "convergence")
    request = inputs["modeling_request"]
    reference = LocalStructureSnapshot.from_payload(
        structure_id="si-ref", species=["Si"], lattice_angstrom=(np.eye(3) * 6).tolist(),
        fractional_coordinates=[[0, 0, 0]],
    ).model_dump(mode="json")
    parameters = dict(policy="static-specialized-series.v1", observable=observable,
                      reference_structure=reference, reference_kpoints=[1, 1, 1])
    if observable == "surface_energy":
        parameters.update(surface_faces="asymmetric_average", tolerance_ev_per_angstrom2=0.001)
    else:
        parameters.update(adsorbate_indices_1based=[2], tolerance_ev_per_adsorbate=0.02)
    entries = build_specialized_series("convergence", request, parameters)
    rows = []
    for entry in entries:
        meta = entry["metadata"]
        energy = {"scan": -10, "clean": -6, "reference": -5.5}[meta["role"]]
        rows.append(dict(entry, energy_ev=energy, fixed_settings={"ENCUT": meta["value"]}))
    report = convergence_report(rows, parameters, entries)
    expected = 1 / (2 * 5.43**2) if observable == "surface_energy" else 1.5
    assert report["observable_values"] == pytest.approx([expected] * 3)
    assert report["recommended_value"] == 400
    rows[-1]["energy_ev"] += 1
    assert convergence_report(rows, parameters, entries)["status"] == "extend_series"
    rows[-1]["fixed_settings"]["ENCUT"] = 610
    assert convergence_report(rows, parameters, entries)["status"] == "incomparable_settings"
    if observable == "surface_energy":
        with pytest.raises(ValueError, match="faces"):
            build_specialized_series("convergence", request, dict(parameters, surface_faces="single"))


def write_outputs(directory, entry, damage=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "POSCAR").write_text(entry["poscar"])
    (directory / "CONTCAR").write_text(entry["poscar"])
    (directory / "OUTCAR").write_text("vasp.6.test\nGeneral timing and accounting informations\n")
    (directory / "vasprun.xml").write_text(xml_for(entry, final_damage=damage))
    if entry["metadata"].get("axis") == "encut":
        tag = f'<i name="ENCUT">{entry["metadata"]["value"]}</i>'
        (directory / "vasprun.xml").write_text(xml_for(entry).replace("</parameters>", tag + "</parameters>"))


@pytest.mark.parametrize("kind", ["phonon", "elastic", "defect"])
def test_final_step_observation_uses_real_pymatgen_and_explicit_units(tmp_path, kind):
    inputs = inputs_for(tmp_path, kind)
    entry = build_specialized_series(kind, inputs["modeling_request"], inputs["analysis_parameters"])[0]
    write_outputs(tmp_path, entry)
    observed = read_specialized_observation(str(tmp_path), entry)
    assert observed["final_step_index"] == 1
    assert observed["forces"][0] == [0.4, 0.5, 0.6]
    assert observed["stress"][0] == [-1, -0.4, -0.5]
    assert observed["energy_ev"] == -12
    assert observed["structure_sha256"] == entry["structure"]["content_sha256"]


def test_final_sigma0_uses_pymatgen_correction_and_cross_checks_outcar(tmp_path):
    inputs = inputs_for(tmp_path, "elastic")
    entry = build_specialized_series("elastic", inputs["modeling_request"], inputs["analysis_parameters"])[0]
    write_outputs(tmp_path, entry)
    xml = tmp_path / "vasprun.xml"
    complete = xml.read_text()
    # The last scstep reports E0 - F = +0.25 eV while the ionic e_0_energy is stale.
    old_pair = '<i name="e_0_energy">-12</i><i name="e_fr_energy">-12</i>'
    xml.write_text(complete.replace(old_pair, '<i name="e_0_energy">-11.75</i><i name="e_fr_energy">-12</i>', 1))
    outfile = tmp_path / "OUTCAR"
    footer = "General timing and accounting informations\n"
    outcar = ("vasp.6.test\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
              "free energy TOTEN = -12 eV\nenergy without entropy = -11.6 energy(sigma->0) = ")
    outfile.write_text(outcar + "-11.75\n" + footer)
    assert read_specialized_observation(str(tmp_path), entry)["energy_ev"] == pytest.approx(-11.75)
    outfile.write_text(outcar + "-11.5\n" + footer)
    with pytest.raises(ValueError, match="specialized_outcar_xml_sigma0_mismatch"):
        read_specialized_observation(str(tmp_path), entry)


def test_convergence_rejects_xml_changed_during_review(tmp_path, monkeypatch):
    from chem_compute_vasp.modeling import specialized

    inputs = inputs_for(tmp_path, "convergence")
    request, parameters = inputs["modeling_request"], inputs["analysis_parameters"]
    for entry in build_specialized_series("convergence", request, parameters):
        directory = tmp_path / entry["key"]
        write_outputs(directory, entry)
        (directory / "INCAR").write_text(f"ENCUT={entry['metadata']['value']}\n")
        (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    original = specialized.read_specialized_observation

    def mutate_after_read(directory, entry, **options):
        observation = original(directory, entry, **options)
        if entry["key"] == "point-001":
            with (Path(directory) / "vasprun.xml").open("a") as handle:
                handle.write("\n")
        return observation

    with monkeypatch.context() as patch:
        patch.setattr(specialized, "read_specialized_observation", mutate_after_read)
        stale = specialized.inspect_convergence(tmp_path, request, parameters, False, reuse=True, workers=2)
    assert stale["retry_points"] == ["point-001"]
    assert stale["points"][1]["blocker"] == "changed_during_point_review:vasprun.xml"
    recovered = specialized.inspect_convergence(tmp_path, request, parameters, False, reuse=True, workers=2)
    assert recovered["status"] == "ok"
    assert recovered["replay"]["hits"] == 2
    assert specialized.inspect_convergence(tmp_path, request, parameters, False)["details"] == recovered["details"]


@pytest.mark.parametrize("damage", ["forces", "stress", "partial", "unit", "geometry", "order",
                                    "incomplete", "asymmetric_stress", "constraint"])
def test_missing_or_mismatched_final_output_never_borrows_prior_step(tmp_path, damage):
    inputs = inputs_for(tmp_path, "phonon")
    entry = build_specialized_series("phonon", inputs["modeling_request"], inputs["analysis_parameters"])[0]
    write_outputs(tmp_path, entry, damage)
    if damage == "geometry":
        (tmp_path / "POSCAR").write_text(entry["poscar"].replace("5.4300000000000006", "5.9300000000000006"))
        # Ensure a real mismatch regardless of writer precision.
        from pymatgen.io.vasp import Poscar
        structure = Poscar.from_file(tmp_path / "POSCAR", check_for_potcar=False).structure
        structure.translate_sites([0], [0.1, 0, 0])
        (tmp_path / "POSCAR").write_text(str(Poscar(structure)))
    elif damage == "order":
        (tmp_path / "vasprun.xml").write_text(xml_for(entry).replace("<c>Si</c>", "<c>C</c>", 1))
    elif damage == "incomplete":
        (tmp_path / "OUTCAR").write_text("vasp.6.test\n")
    elif damage == "asymmetric_stress":
        (tmp_path / "vasprun.xml").write_text(xml_for(entry).replace("<v>10 4 5</v>", "<v>10 0 5</v>"))
    elif damage == "constraint":
        lines = (tmp_path / "CONTCAR").read_text().splitlines()
        index = next(i for i, line in enumerate(lines) if line.strip().lower() == "direct")
        lines[index + 1:] = [line.rstrip() + " F T T" for line in lines[index + 1:]]
        lines.insert(index, "Selective dynamics")
        (tmp_path / "CONTCAR").write_text("\n".join(lines) + "\n")
    with pytest.raises((ValueError, ParseError)):
        read_specialized_observation(str(tmp_path), entry)


@pytest.mark.parametrize(("kind", "terminal", "converged", "wire"), [
    (kind, terminal, True, False) for kind in ("phonon", "elastic", "defect", "convergence")
    for terminal in ("completed", "failed", "cancelled", "unknown")
] + [("convergence", "completed", False, False), ("convergence", "completed", True, True)])
def test_finite_series_real_generators_to_analysis_with_wait_and_resume(tmp_path, kind, terminal, converged, wire):
    from chem_compute_vasp.modeling import (
        DefectFormationEnergyRequest,
        ElasticAnalysisRequest,
        PhononAnalysisRequest,
        analyze_elastic_stress_strain,
        analyze_phonon_force_set,
        calculate_defect_formation_energy,
    )

    inputs = inputs_for(tmp_path, kind)
    if wire:
        model = inputs["modeling_request"]
        source = LocalStructureSnapshot.model_validate(model["source_structure"])
        model["source_structure"] = source.model_copy(update={"pbc": (False, True, False)}).model_dump(mode="json")
        inputs["analysis_parameters"]["expected_settings"] = {"mesh": [1]*3, "shift": [0]*3, "scheme": "Gamma"}
    series = build_specialized_series(kind, inputs["modeling_request"], inputs["analysis_parameters"])
    by_key = {item["key"]: item for item in series}
    calls = []
    running = [True]

    def input_text(key, name):
        if kind != "convergence":
            return name
        return {
            "INCAR": f"NSW=0; IBRION=-1; ENCUT={by_key[key]['metadata']['value']}\n",
            "KPOINTS": "Gamma\n0\nGamma\n1 1 1\n0 0 0\n",
        }.get(name, name)

    def invoke(tool, args):
        calls.append((tool, args))
        if tool == "chem_compute_call_tool":
            name = args["tool"]
            if name.endswith(("displacements", "strains", "candidates")):
                return {"call_status": "ok", "result": {"status": "ok", "candidates": [
                    item["metadata"]["candidate"] for item in series if item["metadata"]["role"] == "candidate"]}}
            model, analyze = {
                "vasp_modeling_phonon_analyze": (PhononAnalysisRequest, analyze_phonon_force_set),
                "vasp_modeling_elastic_analyze": (ElasticAnalysisRequest, analyze_elastic_stress_strain),
                "vasp_modeling_defect_formation_energy": (DefectFormationEnergyRequest, calculate_defect_formation_energy),
            }[name]
            return {"status": "ok", **analyze(model.model_validate(args["arguments"])).model_dump(mode="json")}
        key = Path(args.get("remote_workdir", "")).name
        if tool == "chem_compute_project_prepare":
            if kind == "convergence":
                bundle = args["input_bundle_arguments"]
                assert bundle["incar_overrides"]["ENCUT"] == by_key[key]["metadata"]["value"]
                if wire:
                    assert bundle["periodic_boundary_flags"] == [False, True, False]
                    assert bundle["shift"] == [0]*3 and bundle["kpoints_strategy"] == "gamma"
            return {"status": "planned", "execution_performed": True, "blockers": [],
                    "prepare_stages": {"readback_verified": True, "input_identity": {
                        "POSCAR": {"sha256": hashlib.sha256(by_key[key]["poscar"].encode()).hexdigest()},
                        **{name: {"sha256": hashlib.sha256(input_text(key, name).encode()).hexdigest()}
                           for name in ("INCAR", "KPOINTS", "POTCAR")}}}}
        if tool == "chem_compute_project_submit":
            return {"status": "submitted", "submit_executed": True, "job_id": "123"}
        if tool == "chem_compute_project_status":
            return {"status": "running" if running[0] else terminal, "job_id": "123",
                    "status_evidence_complete": True, "scheduler_terminal_confirmed": not running[0]}
        if tool == "chem_compute_project_collect":
            directory = Path(args["local_dir"])
            write_outputs(directory, by_key[key])
            if not converged and key == "point-001":
                xml = directory / "vasprun.xml"
                xml.write_text(xml.read_text().replace(">-12<", ">-11<"))
            if kind == "elastic":
                strain = np.asarray(by_key[key]["structure"]["lattice_angstrom"]) / 5.43 - np.eye(3)
                stress = -10 * (100 * strain + 50 * np.trace(strain) * np.eye(3))
                stress_xml = '<varray name="stress">' + ''.join(
                    '<v>' + ' '.join(map(str, row)) + '</v>' for row in stress) + '</varray>'
                text = (directory / "vasprun.xml").read_text()
                text = text.replace('<varray name="stress"><v>10 4 5</v><v>4 20 6</v><v>5 6 30</v></varray>', stress_xml)
                (directory / "vasprun.xml").write_text(text)
            for name in ("INCAR", "KPOINTS"):
                (directory / name).write_text(input_text(key, name))
            # Transport may return artifacts in arbitrary order.
            return {"status": "completed", "collect_executed": True, "vasp_collection": {
                "collection_status": "completed", "artifacts": [
                    {"name": name, "local_path": str(directory / name),
                     "local_sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()}
                    for name in reversed(args["artifact_names"])]}}
        if tool == "chem_compute_project_analyze":
            directory = Path(args["local_dir"])
            return {"status": "ok", "output_origin": "collected", "analysis_result": {"fixture": True},
                    "output_identity": {name: {"sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()}
                                        for name in args["artifact_names"]}}
        raise AssertionError(tool)

    request = AutonomousResearchRequest(
        research_question="Exercise finite specialized VASP fixture chain",
        available_resources={"project_root": str(tmp_path)}, execute_requested=True,
        recipe_id=f"vasp.{kind}-lifecycle.v1", recipe_inputs=inputs,
    )
    result = orchestrate_autonomous_research(request, invoke)
    assert result.status == "waiting", result.model_dump(mode="json")
    before = sum(tool == "chem_compute_project_submit" for tool, _ in calls)
    running[0] = False
    result = continue_autonomous_research(request, result, invoke,
                                         recipe_registry=default_workflow_recipe_registry())
    if terminal != "completed":
        assert result.status in {"failed", "blocked", "cancelled"}
        assert sum(tool == "chem_compute_project_submit" for tool, _ in calls) == 1
        assert not any(tool == "chem_compute_project_collect" for tool, _ in calls)
        return
    if not converged:
        statuses = {r.stage_id: r for r in result.stage_receipts}
        assert result.status == "blocked"
        assert statuses["analyze"].state == "completed"
        assert statuses["qualification"].blockers == ("specialized_convergence:extend_series",)
        return
    assert result.status == "completed", (result.blockers, [(r.stage_id, r.blockers) for r in result.stage_receipts if r.blockers])
    assert sum(tool == "chem_compute_project_submit" for tool, _ in calls) == len(series)
    assert before == 1
    assert not any(receipt.scientific_qualification_passed for receipt in result.stage_receipts)
    record = tmp_path / ".chem-compute" / "specialized" / result.plan_id / "analyze.json"
    assert json.loads(record.read_text())["claim_release"] is False
    if kind == "convergence":
        assert json.loads(record.read_text())["results"][0]["recommended_value"] == 400
        from chem_compute_vasp.modeling.specialized import inspect_convergence

        root = Path(inputs["execution"]["local_dir"])
        args = (root, inputs["modeling_request"], inputs["analysis_parameters"])
        plan = inspect_convergence(*args, preflight=True)
        assert len(plan["points"]) == 3
        replay = inspect_convergence(*args, preflight=False)
        assert replay["status"] == "ok", replay
        assert replay["details"]["recommended_input"]["incar_overrides"] == {"ENCUT": 400}
        (root / "point-001" / "OUTCAR").write_text("truncated")
        blocked = inspect_convergence(*args, preflight=False)
        assert blocked["status"] == "needs_attention"
        assert "recommended_input" not in blocked["details"]


@pytest.mark.parametrize("kind", ["phonon", "elastic", "defect"])
@pytest.mark.parametrize("damage", ["request_hash", "prepare_hash", "submit_permission"])
def test_invalid_candidate_binding_blocks_before_submit(tmp_path, kind, damage):
    inputs = inputs_for(tmp_path, kind)
    calls = []
    if damage == "request_hash":
        inputs["modeling_request"]["source_structure"]["content_sha256"] = "0" * 64
    if damage == "submit_permission":
        inputs["execution"]["submit_authorized"] = False

    def invoke(tool, arguments):
        calls.append(tool)
        if tool == "chem_compute_call_tool":
            series = build_specialized_series(kind, inputs["modeling_request"], inputs["analysis_parameters"])
            return {"status": "ok", "candidates": [item["metadata"]["candidate"] for item in series
                                                    if item["metadata"]["role"] == "candidate"]}
        assert tool == "chem_compute_project_prepare"
        return {"status": "planned", "execution_performed": True, "blockers": [], "prepare_stages": {
            "readback_verified": True, "input_identity": {name: {"sha256": "0" * 64}
                                                          for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")}}}

    request = AutonomousResearchRequest(
        research_question="Block invalid series before scheduler dispatch",
        available_resources={"project_root": str(tmp_path)}, execute_requested=True,
        recipe_id=f"vasp.{kind}-lifecycle.v1", recipe_inputs=inputs,
    )
    result = orchestrate_autonomous_research(request, invoke)
    assert result.status == "blocked"
    assert "chem_compute_project_submit" not in calls


def test_defect_scientific_inputs_and_charge_scope_are_explicit(tmp_path):
    inputs = inputs_for(tmp_path, "defect")
    for name in ("chemical_potentials_ev", "chemical_potential_set_ref", "reference_structures"):
        parameters = {key: value for key, value in inputs["analysis_parameters"].items() if key != name}
        with pytest.raises(ValueError, match=name):
            build_specialized_series("defect", inputs["modeling_request"], parameters)
    inputs["modeling_request"]["charge_states"] = [1]
    with pytest.raises(ValueError, match="neutral"):
        build_specialized_series("defect", inputs["modeling_request"], inputs["analysis_parameters"])


def test_failed_prepare_retains_execution_and_upstream_diagnostic(tmp_path):
    inputs = inputs_for(tmp_path, "phonon")

    def invoke(tool, arguments):
        if tool == "chem_compute_call_tool":
            series = build_specialized_series("phonon", inputs["modeling_request"], inputs["analysis_parameters"])
            return {"status": "ok", "candidates": [item["metadata"]["candidate"] for item in series]}
        assert tool == "chem_compute_project_prepare"
        return {"status": "blocked", "execution_performed": True, "files_written": True,
                "blockers": ["remote_input_staging_not_verified"], "prepare_stages": {
                    "remote_staging": {"execution": {"status": "failed", "exit_code": 1,
                                                       "stderr": "mkdir: parent missing"}}}}

    result = orchestrate_autonomous_research(AutonomousResearchRequest(
        research_question="Keep real prepare failure evidence", available_resources={"project_root": str(tmp_path)},
        execute_requested=True, recipe_id="vasp.phonon-lifecycle.v1", recipe_inputs=inputs), invoke)
    receipt = next(r for r in result.stage_receipts if r.stage_id.endswith("-prepare"))
    assert receipt.state == "blocked"
    assert receipt.execution_performed and receipt.files_written and receipt.exit_code == 1
    assert "remote_input_staging_not_verified" in receipt.blockers
    diagnostic = tmp_path / ".chem-compute/specialized" / result.plan_id / (receipt.stage_id + ".json")
    assert hashlib.sha256(diagnostic.read_bytes()).hexdigest() == receipt.output_refs[0].sha256
    assert json.loads(diagnostic.read_text())["remote_staging"]["stderr"] == "mkdir: parent missing"


def test_specialized_records_survive_overlapping_retries_and_reject_tampering(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from chem_compute_campaign.specialized_vasp_workflow import _load, _save

    def invocation(attempt):
        return SimpleNamespace(project_root=str(tmp_path), workflow_id="wf.test",
                               recipe_id="vasp.convergence-lifecycle.v1", attempt_id=f"attempt.{attempt}",
                               stage=SimpleNamespace(stage_id="analyze"))

    payloads = [{"measurement": value} for value in (0.2, 0.3, 0.2, 0.4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        refs = list(pool.map(lambda item: _save(invocation(item[0]), item[1]), enumerate(payloads)))
    assert [ref.attempt_id for ref in refs] == [f"attempt.{i}" for i in range(4)]
    assert [_load(invocation(4), ref) for ref in refs] == payloads
    directory = tmp_path / ".chem-compute" / "specialized" / "wf.test"
    assert len(list(directory.iterdir())) == 3
    bad = refs[0].model_copy(update={"workflow_id": "wf.other"})
    with pytest.raises(ValueError, match="specialized_record_reference_mismatch"):
        _load(invocation(4), bad)
    for file in directory.glob("*.json"):
        if hashlib.sha256(file.read_bytes()).hexdigest() == refs[0].sha256:
            file.write_text('{"measurement":0.9}')
    with pytest.raises(ValueError, match="specialized_record_hash_mismatch"):
        _load(invocation(4), refs[0])


def test_eos_volume_series_via_router_with_cache_and_mixed_settings(tmp_path, monkeypatch, record_property):
    import gzip
    import shutil
    from time import perf_counter

    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        skill_example,
        start_mcp_server,
    )

    inputs = inputs_for(tmp_path, "convergence")
    volumes = [140, 145, 150, 160, 170, 175, 180]
    request = dict(inputs["modeling_request"], axis="volume", values=volumes)
    params = {"policy": "static-specialized-series.v1", "eos_model": "birchmurnaghan",
              "max_fit_residual_ev": 1e-5}
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="convergence")
    args = example["arguments"]
    args.update(workdir=str(tmp_path / "outputs"), modeling_request=dict(
        args["modeling_request"], source_structure=request["source_structure"]))
    assert args["modeling_request"]["values"] == volumes and args["analysis_parameters"] == params
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {})
        assert "vasp" in servers["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": "vasp_task_family_check", "detail": "full",
        })
        assert "volume" in schema["tools"][0]["inputSchema"]["properties"]["modeling_request"]["description"]

        def review(mode, *, fields=None, template=example, **options):
            call = call_mcp_tool(process, "chem_compute_call_tool", {
                **template,
                "arguments": {**(args if template is example else template["arguments"]), "mode": mode, **options},
                **({"fields": fields} if fields else {}),
            })
            assert call["call_status"] == "ok", call.get("error")
            return call["result"]

        preview = review("preflight")
        assert preview["status"] == "ok", preview["blockers"]
        assert [row["value"] for row in preview["points"]] == volumes
        research_schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tool": "chem_compute_research_orchestrate", "detail": "full",
        })
        assert "vasp.convergence-lifecycle.v1" in research_schema["tools"][0]["inputSchema"]["properties"]["recipe_id"]["enum"]
        research = call_mcp_tool(process, "chem_compute_research_orchestrate", {
            "research_question": "Preview the static silicon volume series",
            "project_root": str(tmp_path), "available_resources": {"project_root": str(tmp_path)},
            "recipe_id": "vasp.convergence-lifecycle.v1", "execute": False,
            "recipe_inputs": {**inputs, "modeling_request": request, "analysis_parameters": params},
        })
        assert research["status"] == "planned" and not research["side_effects_executed"], research
        assert [row["stage_id"] for row in research["stage_receipts"] if row["stage_id"].endswith("-parse")] == [
            row["key"] + "-parse" for row in preview["points"]
        ]
        entries = build_specialized_series("convergence", request, params)
        for entry, volume, point in zip(entries, volumes, preview["points"], strict=True):
            assert entry["poscar"] == point["input_bundle_arguments"]["poscar_content"]
            assert np.linalg.det(entry["structure"]["lattice_angstrom"]) == pytest.approx(volume)
            directory = Path(args["workdir"]) / entry["key"]
            write_outputs(directory, entry)
            (directory / "INCAR").write_text("ENCUT=400\nNSW=0; IBRION=-1\nLDAU=T; LDAUTYPE=2\n")
            (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
            # Third-order Birch-Murnaghan with V0=160 Å³, B0=0.5 eV/Å³ and B'=4.
            energy = -12 + 9 * 160 * 0.5 / 8 * ((160 / volume) ** (2 / 3) - 1) ** 2
            raw = (directory / "vasprun.xml").read_text().replace(">-12<", f">{energy:.12f}<")
            raw = raw.replace("</parameters>", '<i name="ENCUT">400</i><i name="LDAU" type="logical">T</i>'
                              '<i name="LDAUTYPE" type="int">2</i></parameters>')
            raw = raw.replace("</atominfo>", '<array name="atomtypes"><set><rc>'
                              '<c>2</c><c>Si</c><c>28</c><c>4</c><c>PAW_PBE Si</c>'
                              '</rc></set></array></atominfo>')
            if volume == 160:
                raw = raw.replace("</modeling>", "<!--" + "x"*1_000_000 + "--></modeling>")
                outcar = directory / "OUTCAR"
                outcar.write_text(outcar.read_text().replace(
                    "General timing", ("test padding " + "x" * 4000 + "\n") * 1000 + "General timing"
                ))
            (directory / "vasprun.xml").write_text(raw)

        started = perf_counter()
        cold = review("acceptance", reuse_observations=True, workers=4)
        record_property("convergence_cold_seconds", perf_counter() - started)
        record_property("convergence_cold_hash_bytes", cold["replay"]["artifact_hash_bytes_read"])
        assert cold["status"] == "ok", cold.get("blockers")
        assert cold["details"]["fit"]["volume_angstrom3"] == pytest.approx(160)
        assert cold["details"]["fit"]["bulk_modulus_gpa"] == pytest.approx(80.1088)
        assert cold["details"]["fit"]["max_abs_residual_ev"] < 1e-7
        assert cold["replay"]["artifact_hash_bytes_read"] >= sum(
            (Path(args["workdir"]) / entry["key"] / "vasprun.xml").stat().st_size for entry in entries)
        started = perf_counter()
        hot = review("acceptance", reuse_observations=True, workers=1)
        record_property("convergence_hot_seconds", perf_counter() - started)
        assert hot["details"] == cold["details"]
        assert hot["replay"]["hits"] == len(volumes)
        assert hot["replay"]["artifact_hash_bytes_read"] == 0
        assert hot["points"] == cold["points"]
        point = Path(args["workdir"]) / "point-004"
        incar, xml_out = point / "INCAR", point / "vasprun.xml"
        original_incar, original_xml = incar.read_text(), xml_out.read_text()
        incar.write_text(original_incar.replace("LDAUTYPE=2", "LDAUTYPE=1"))
        xml_out.write_text(original_xml.replace('name="LDAUTYPE" type="int">2', 'name="LDAUTYPE" type="int">1'))
        mixed_u = review("acceptance", reuse_observations=True, workers=2)
        assert mixed_u["status"] == "needs_attention"
        assert "LDAUTYPE" in mixed_u["details"]["differing_settings"]
        assert ["point-004"] in mixed_u["details"]["comparable_point_groups"]
        assert mixed_u["replay"]["hits"] == len(volumes) - 1
        incar.write_text(original_incar)
        xml_out.write_text(original_xml)
        assert review("acceptance", reuse_observations=True)["details"] == hot["details"]
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        compact = review("acceptance", reuse_observations=True,
                         fields=["details.fit", "ready_points", "retry_points", "replay"])
        assert compact["details"]["fit"] == cold["details"]["fit"]
        assert compact["replay"]["artifact_hash_bytes_read"] == 0
        assert len(json.dumps(compact)) < len(json.dumps(hot)) / 2
        record_property("convergence_full_json_bytes", len(json.dumps(hot).encode()))
        record_property("convergence_compact_json_bytes", len(json.dumps(compact).encode()))
        tightened = review("acceptance", reuse_observations=True,
                           analysis_parameters=dict(params, max_fit_residual_ev=1e-6,
                                                    expected_settings={"ENCUT": 400, "mesh": [1, 1, 1]}))
        assert tightened["status"] == "ok" and tightened["replay"]["hits"] == len(volumes)
        assert tightened["replay"]["artifact_hash_bytes_read"] == 0
        spacing = review("acceptance", reuse_observations=True,
                         analysis_parameters=dict(params, maximum_reciprocal_spacing_inv_angstrom=[1.19, None, None]))
        assert spacing["details"]["reciprocal_spacing_mismatches"] == {"point-000": [1], "point-001": [1]}
        assert spacing["replay"]["hits"] == len(volumes)
        spacing_ok = review("acceptance", reuse_observations=True,
                            analysis_parameters=dict(params, maximum_reciprocal_spacing_inv_angstrom=[1.3, None, None]))
        assert spacing_ok["details"] == hot["details"]
        wrong_settings = review("acceptance", reuse_observations=True,
                                analysis_parameters=dict(params, expected_settings={"ENCUT": 500}))
        assert wrong_settings["status"] == "needs_attention"
        assert wrong_settings["details"]["settings_mismatches"]["point-000"] == ["ENCUT"]
        assert wrong_settings["replay"]["hits"] == len(volumes)
        outcar = Path(args["workdir"]) / "point-003/OUTCAR"
        original_outcar = outcar.read_text()
        outcar.write_text(original_outcar + "energy without entropy = -11 energy(sigma->0) = -11\n")
        bad_energy = review("acceptance", reuse_observations=True)
        assert bad_energy["retry_points"] == ["point-003"]
        assert bad_energy["points"][3]["blocker"] == "specialized_outcar_xml_sigma0_mismatch"
        outcar.write_text(original_outcar)
        assert review("acceptance", reuse_observations=True)["status"] == "ok"
        bad_kpoints = Path(args["workdir"]) / "point-004/KPOINTS"
        correct_mesh = bad_kpoints.read_text()
        bad_kpoints.write_text(correct_mesh.replace("1 1 1", "2 2 2"))
        wrong_mesh = review("acceptance", reuse_observations=True)
        assert wrong_mesh["retry_points"] == ["point-004"]
        assert wrong_mesh["points"][4]["blocker"] == "convergence_collected_kpoints_mismatch"
        assert wrong_mesh["replay"]["hits"] == len(volumes) - 1
        bad_kpoints.write_text(correct_mesh)
        assert review("acceptance", reuse_observations=True)["status"] == "ok"
        changed = Path(args["workdir"]) / entries[3]["key"] / "vasprun.xml"
        before = changed.stat()
        changed.write_text(changed.read_text().replace('ENCUT">400', 'ENCUT">450'))
        os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns))
        mixed = review("acceptance", reuse_observations=True, workers=4)
        assert mixed["points"][3]["blocker"] == "convergence_collected_incar_mismatch:ENCUT"
        assert mixed["retry_points"] == ["point-003"]
        assert mixed["replay"]["hits"] == len(volumes) - 1
        assert mixed["replay"]["artifact_hash_bytes_read"] == sum(
            path.stat().st_size for path in changed.parent.iterdir())
        valid_output = changed.read_text().replace('ENCUT">450', 'ENCUT">400')
        changed.write_text(valid_output.removesuffix("</modeling>") + "<calculation>")
        missing = review("acceptance", reuse_observations=True)
        assert missing["status"] == "needs_attention"
        assert missing["blockers"][0].startswith("point-003:")
        assert missing["retry_points"] == ["point-003"]
        assert missing["ready_points"] == [entry["key"] for index, entry in enumerate(entries) if index != 3]
        assert missing["points"][3]["input_bundle_arguments"] == preview["points"][3]["input_bundle_arguments"]
        assert missing["points"][3]["review_artifacts"] == ["vasprun.xml"]
        changed.write_text(valid_output)
        started = perf_counter()
        restored = review("acceptance", reuse_observations=True)
        record_property("convergence_single_change_seconds", perf_counter() - started)
        record_property("convergence_single_change_hash_bytes", restored["replay"]["artifact_hash_bytes_read"])
        assert restored["status"] == "ok" and restored["retry_points"] == []
        assert restored["details"] == cold["details"] and restored["replay"]["hits"] == len(volumes) - 1
        compressed = changed.with_suffix(".xml.gz")
        packed = gzip.compress(changed.read_bytes())
        compressed.write_bytes(packed)
        assert review("acceptance")["retry_points"] == ["point-003"]
        changed.unlink()
        archived = review("acceptance", reuse_observations=True)
        assert archived["details"] == restored["details"]
        assert archived["replay"]["hits"] == len(volumes) - 1
        assert archived["points"][3]["artifact_sha256"]["vasprun.xml.gz"] == hashlib.sha256(packed).hexdigest()
        compressed.write_bytes(packed[:-8])
        broken = review("acceptance", reuse_observations=True)
        assert broken["points"][3]["review_artifacts"] == ["vasprun.xml.gz"]
        compressed.write_bytes(packed)
        migrated_root = tmp_path / "migrated"
        shutil.copytree(args["workdir"], migrated_root)
        migrated = review("acceptance", workdir=str(migrated_root), reuse_observations=True)
        assert migrated["details"] == restored["details"] and migrated["replay"]["hits"] == 0

        coupling = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="cutoff_mesh")
        coupled_model = dict(coupling["arguments"]["modeling_request"], source_structure=request["source_structure"])
        coupled_params = coupling["arguments"]["analysis_parameters"]
        coupled_root = tmp_path / "cutoff-mesh"
        coupled_args = dict(template=coupling, modeling_request=coupled_model, workdir=str(coupled_root))
        planned = review("preflight", **coupled_args)
        corners = build_specialized_series("convergence", coupled_model, coupled_params)
        assert len(planned["points"]) == 4
        for i, (entry, point) in enumerate(zip(corners, planned["points"], strict=True)):
            folder = coupled_root / point["key"]
            bundle = point["input_bundle_arguments"]
            cutoff = bundle["incar_overrides"]["ENCUT"]
            mesh = " ".join(map(str, bundle["kpoints"]))
            write_outputs(folder, entry)
            (folder / "INCAR").write_text(f"ENCUT={cutoff}\n")
            (folder / "KPOINTS").write_text(f"Gamma\n0\nGamma\n{mesh}\n0 0 0\n")
            e = [-12, -12.0005, -12.001, -12.0015][i]
            fixture = xml_for(entry).replace(">-12<", f">{e}<").replace(
                "</parameters>", f'<i name="ENCUT">{cutoff}</i></parameters>'
            ).replace('type="int">1 1 1</v>', f'type="int">{mesh}</v>').replace(
                "</atominfo>", '<array name="atomtypes"><set><rc>'
                '<c>2</c><c>Si</c><c>28</c><c>4</c><c>PAW_PBE Si</c></rc></set></array></atominfo>')
            (folder / "vasprun.xml").write_text(fixture)
        corner = coupled_root / "point-003/vasprun.xml"
        corner_fixture = corner.read_text()
        corner.unlink()
        incomplete = review("acceptance", **coupled_args)
        assert incomplete["retry_points"] == ["point-003"]
        assert incomplete["details"]["completion"] == {
            "minimum_missing_observations": 1, "max_additional_values": 1, "fits_budget": True,
        }
        corner.write_text(corner_fixture)
        complete = review("acceptance", **coupled_args)
        assert complete["details"]["interaction_ev_per_atom"] == pytest.approx(0, abs=1e-12)
        assert complete["points"][3]["executed_scan_settings"] == {"ENCUT": 500.0, "mesh": [4, 4, 1]}
        assert complete["details"]["mesh_shifts_ev_per_atom"] == pytest.approx([-.00025] * 2)
        assert complete["points"][1]["reciprocal_mesh_spacing_inv_angstrom"] == pytest.approx(
            2*np.pi / (5.43 * np.asarray([4, 4, 1])))
        corner.write_text(corner_fixture.replace(">-12.0015<", ">-12.004<"))
        interaction = review("acceptance", **coupled_args)
        assert interaction["details"]["status"] == "extend_series"
        assert interaction["details"]["interaction_ev_per_atom"] == pytest.approx(-.00125)
        assert interaction["details"]["completion"]["minimum_missing_observations"] is None
        corner.write_text(corner_fixture.replace("</parameters>", '<i name="SIGMA">0.2</i></parameters>'))
        mixed_method = review("acceptance", **coupled_args)
        assert mixed_method["details"]["differing_settings"] == ["SIGMA"]
        assert mixed_method["details"]["comparable_point_groups"] == [
            ["point-000", "point-001", "point-002"], ["point-003"],
        ]
        corner.write_text(corner_fixture)
        with (corner.parent / "INCAR").open("a") as stream:
            stream.write("LSOL = .TRUE.\n")
        wrong_input = review("acceptance", **coupled_args)
        assert wrong_input["retry_points"] == ["point-003"]
        assert wrong_input["points"][3]["blocker"] == "convergence_collected_incar_mismatch:LSOL"
        assert wrong_input["points"][3]["review_artifacts"] == ["INCAR", "vasprun.xml"]

        axes = {
            "encut": [400, 500, 600], "kpoints": [[1, 1, 1], [3, 3, 1], [5, 5, 1]],
            "vacuum": [12, 15, 18], "layers": [1, 2, 3], "supercell": [[1, 1, 1], [2, 1, 1], [3, 1, 1]],
        }
        for axis, values in axes.items():
            axis_request = dict(request, axis=axis, values=values)
            if axis == "layers":
                axis_request["vacuum_angstrom"] = 15
            expected_settings = {"scheme": "Gamma"}
            if axis != "encut":
                expected_settings["ENCUT"] = 400
            if axis != "kpoints":
                expected_settings["mesh"] = [1, 1, 1]
            axis_params = dict(policy=params["policy"], tolerance_ev_per_atom=.001,
                               expected_settings=expected_settings, max_additional_values=1)
            settings = dict(workdir=str(tmp_path / axis), modeling_request=axis_request,
                            analysis_parameters=axis_params)
            plan = review("preflight", **settings)
            for entry, point in zip(build_specialized_series("convergence", axis_request, axis_params),
                                    plan["points"], strict=True):
                directory = tmp_path / axis / entry["key"]
                assert point["input_bundle_arguments"]["poscar_content"] == entry["poscar"]
                write_outputs(directory, entry)
                cutoff = int(point["value"]) if axis == "encut" else 400
                mesh = point["value"] if axis == "kpoints" else [1, 1, 1]
                energy = -6 * len(entry["structure"]["species"])
                fixture = xml_for(entry).replace(">-12<", f">{energy}<").replace(
                    "</parameters>", f'<i name="ENCUT">{cutoff}</i></parameters>'
                ).replace('type="int">1 1 1</v>', 'type="int">' + " ".join(map(str, mesh)) + "</v>")
                (directory / "vasprun.xml").write_text(fixture)
                (directory / "INCAR").write_text(f"ENCUT={cutoff}; NSW=0; IBRION=-1\n")
                (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n" + " ".join(map(str, mesh)) + "\n0 0 0\n")
            accepted = review("acceptance", **settings)
            assert accepted["status"] == "ok", (axis, accepted["blockers"])
            assert accepted["details"]["recommended_value"] == values[0]
            assert accepted["details"]["refinement"]["minimum_additional_values"] == 0
            axis_request["values"] = values[::-1]
            assert review("preflight", **settings)["blockers"] == ["convergence_values_must_increase"]

        coupled_check = {**coupled_args, "axis_checks": {
            axis: {"values": values, "tolerance": .001} for axis, values in axes.items()
        }}
        coupled_check["axis_checks"]["layers"]["vacuum_angstrom"] = 15
        coupled_check["axis_checks"]["vacuum"]["max_additional_values"] = 0
        assert review("preflight", **coupled_check)["missing_steps"] == []
        corner.write_text(corner_fixture)
        (corner.parent / "INCAR").write_text("ENCUT=500\n")
        for axis in axes:
            shutil.copytree(tmp_path / axis, coupled_root / axis)
        whole = review("acceptance", **coupled_check, reuse_observations=True)
        assert whole["status"] == "ok", whole["blockers"]
        assert whole["axis_checks"]["vacuum"]["details"]["recommended_value"] == 12
        assert whole["axis_checks"]["vacuum"]["details"]["refinement"]["max_additional_values"] == 0
        missing = coupled_root / "vacuum/point-001/vasprun.xml"
        lost = missing.read_bytes()
        missing.unlink()
        partial = review("acceptance", **coupled_check, reuse_observations=True)
        assert partial["missing_steps"] == ["vacuum"]
        assert all(partial["axis_checks"][axis]["replay"]["hits"] == 3 for axis in axes if axis != "vacuum")
        assert partial["axis_checks"]["vacuum"]["details"]["recovery"] == {
            "planned_values": [15], "required_artifact_sets": 1,
        }
        missing.write_bytes(lost)
        assert review("acceptance", **coupled_check, reuse_observations=True)["status"] == "ok"
        vacuum_tail = coupled_root / "vacuum/point-002/vasprun.xml"
        original_vacuum_tail = vacuum_tail.read_text()
        vacuum_tail.write_text(original_vacuum_tail.replace(">-12<", ">-12.2<"))
        extended = review("acceptance", **coupled_check, reuse_observations=True)
        assert extended["missing_steps"] == ["vacuum"]
        assert extended["axis_checks"]["vacuum"]["details"]["status"] == "extend_series"
        assert not extended["axis_checks"]["vacuum"]["details"]["refinement"]["fits_budget"]
        vacuum_tail.write_text(original_vacuum_tail)
        digest_files = ("POSCAR", "INCAR", "KPOINTS", "POTCAR")

        def bind_inputs(directory, points):
            hashes = {}
            for item in points:
                point_dir = directory / item["key"]
                (point_dir / "POTCAR").write_text("fixture potential\n")
                hashes[item["key"]] = {
                    name: hashlib.sha256((point_dir / name).read_bytes()).hexdigest() for name in digest_files
                }
            return hashes

        coupled_check["input_sha256_by_point"] = bind_inputs(coupled_root, whole["points"])
        vacuum = coupled_root / "vacuum"
        coupled_check["axis_checks"]["vacuum"]["input_sha256_by_point"] = bind_inputs(
            vacuum, whole["axis_checks"]["vacuum"]["points"])
        assert review("acceptance", **coupled_check, reuse_observations=True)["status"] == "ok"
        bad_potcar = vacuum / "point-001/POTCAR"
        saved_potcar = bad_potcar.read_bytes()
        bad_potcar.write_bytes(b"another fixture potential")
        bound = review("acceptance", **coupled_check, reuse_observations=True)
        assert bound["replay"]["hits"] == 4 and bound["missing_steps"] == ["vacuum"]
        axial = bound["axis_checks"]["vacuum"]
        assert axial["replay"]["hits"] == 2 and axial["retry_points"] == ["point-001"]
        assert axial["points"][1]["blocker"] == "convergence_input_sha256_mismatch:POTCAR"
        assert axial["points"][1]["review_artifacts"] == ["POTCAR"]
        bad_potcar.write_bytes(saved_potcar)
        assert review("acceptance", **coupled_check, reuse_observations=True)["status"] == "ok"

        # Three static states and a separately relaxed clean state per cutoff.
        reference = LocalStructureSnapshot.from_payload(
            structure_id="molecule", species=["Si"], lattice_angstrom=(np.eye(3)*10).tolist(),
            fractional_coordinates=[[0.5, 0.5, 0.5]],
        ).model_dump(mode="json")
        base = dict(request, axis="encut", values=[400, 500, 600])
        paired = dict(policy=params["policy"], observable="adsorption_energy", reference_structure=reference,
                      reference_kpoints=[1, 1, 1], adsorbate_indices_1based=[2], adsorbed_faces=1,
                      tolerance_ev_per_adsorbate=.01)
        clean = build_specialized_series("convergence", base, paired)[1]["structure"]
        relaxed = LocalStructureSnapshot.from_payload(
            structure_id="relaxed", species=clean["species"], lattice_angstrom=clean["lattice_angstrom"],
            fractional_coordinates=[[.02, 0, 0]],
        ).model_dump(mode="json")
        paired.update(clean_reference="relaxed", relaxed_force_threshold_ev_per_ang=1,
                      relaxed_clean_references=[{"relaxation_ref": "synthetic:clean", "structure": relaxed,
                                                 "indices_in_clean_order_1based": [1]}] * 3)
        adsorption = dict(workdir=str(tmp_path / "adsorption"), modeling_request=base, analysis_parameters=paired)
        entries = build_specialized_series("convergence", base, paired)
        thermal = dict(temperature_k=300, reference_ref="fixture:standard", reference_adjustment_ev_per_molecule=0.1,
                       che={"convention": {"potential_scale": "RHE", "potential_reference_scale": "RHE"},
                            "potential_v": .25, "potential_reference_v": 0, "ph": 7, "ph_reference": 0,
                            "electrons_consumed": 1, "protons_consumed": 1},
                       solution={"temperature_k": 300, "reference_ref": "fixture:standard",
                                 "activity": 2, "reference_activity": 1},
                       states={})
        for entry in entries:
            role = entry["metadata"]["role"]
            cutoff = entry["metadata"]["value"]
            directory = Path(adsorption["workdir"]) / entry["key"]
            energy = {"scan": -12, "clean": -6, "relaxed_clean": -6.2, "reference": -5}[role]
            write_outputs(directory, entry)
            raw = (directory / "vasprun.xml").read_text().replace(">-12<", f">{energy}<")
            raw = raw.replace("</parameters>", '<i name="ISPIN" type="int">2</i><i name="LSOL" type="logical">T</i></parameters>')
            (directory / "vasprun.xml").write_text(raw)
            (directory / "INCAR").write_text(f"ENCUT={cutoff}; NSW=0; IBRION=-1\n")
            (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
            if cutoff == 400:
                vib = directory / "vib"
                vib.mkdir()
                (vib / "POSCAR").write_text(entry["poscar"])
                (vib / "OUTCAR").write_text(
                    "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
                    "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"
                )
                thermal["states"][role] = {"structure_sha256": entry["structure"]["content_sha256"],
                                           "expected_mode_count": 1}
        report = review("acceptance", **adsorption, free_energy=thermal)
        assert report["status"] == "ok", report["blockers"]
        point = report["details"]["components"][0]
        assert point["deformation_ev"] == pytest.approx(.2)
        assert point["frozen_value"] == pytest.approx(-1)
        assert point["relaxed_value"] == pytest.approx(-.8)
        assert point["adsorbates_per_angstrom2"] == pytest.approx(1 / 5.43**2)
        free = report["free_energy"]
        expected_harmonic = .0124/2 + 8.617333262145e-5*300*np.log(-np.expm1(-.0124/(8.617333262145e-5*300)))
        assert free["selected_ev_per_molecule"] == pytest.approx(
            -.8 - expected_harmonic - .1 + .25 - 8.617333262145e-5*300*np.log(2))
        assert free["closure_error_ev"] == pytest.approx(0)
        assert free["path_endpoint"]["neb_reference"]["energy_ev"] == -12
        assert free["reaction_per_cell"]["constant_potential_verified"] is False
        suspect = Path(adsorption["workdir"]) / "point-000-reference/vib/OUTCAR"
        frequency = suspect.read_bytes()
        suspect.unlink()
        os.link(Path(adsorption["workdir"]) / "point-000/vib/OUTCAR", suspect)
        assert "free_energy:repeated_frequency_reference:reference" in review(
            "acceptance", **adsorption, free_energy=thermal)["blockers"]
        suspect.unlink()
        suspect.write_bytes(frequency)
        wrong_temp = dict(thermal, solution=dict(thermal["solution"], temperature_k=310))
        assert "free_energy:invalid_solution_activity_or_standard_state" in review(
            "acceptance", **adsorption, free_energy=wrong_temp)["blockers"]
        gas_thermal = {key: value for key, value in thermal.items() if key != "solution"}
        gas_thermal["gas_reference"] = {"pressure_bar": 4, "reference_pressure_bar": 1,
                                        "temperature_k": 300, "reference_ref": thermal["reference_ref"]}
        gas = review("acceptance", **adsorption, free_energy=gas_thermal)["free_energy"]
        assert gas["selected_ev_per_molecule"] - free["selected_ev_per_molecule"] == pytest.approx(
            -8.617333262145e-5*300*np.log(2))
        both = dict(gas_thermal, solution=thermal["solution"])
        assert "free_energy:choose_one_molecular_standard_state_shift" in review(
            "acceptance", **adsorption, free_energy=both)["blockers"]
        duplicate = dict(gas_thermal, zero_point_energy_ev=.0124)
        assert "free_energy:unsupported_surface_thermal_fields:zero_point_energy_ev" in review(
            "acceptance", **adsorption, free_energy=duplicate)["blockers"]
        frozen = dict(gas_thermal, require_active_mode_count=True)
        assert "free_energy:frequency_expected_modes_do_not_match_active_dof:scan" in review(
            "acceptance", **adsorption, free_energy=frozen)["blockers"]
        molecular = Path(adsorption["workdir"]) / "point-000-reference/vasprun.xml"
        molecule_output = molecular.read_text()
        for tag, old, new in (("ISPIN", "2", "1"), ("LSOL", "T", "F")):
            molecular.write_text(molecule_output.replace(f'>{old}</i></parameters>', f'>{new}</i></parameters>')
                                 if tag == "LSOL" else molecule_output.replace('type="int">2</i>', 'type="int">1</i>'))
            assert review("acceptance", **adsorption)["details"]["status"] == "incomparable_settings"
        molecular.write_text(molecule_output)
        for entry in entries:
            xml_path = Path(adsorption["workdir"]) / entry["key"] / "vasprun.xml"
            xml_path.write_text(xml_path.read_text().replace(
                "</parameters>", '<i name="EFERMI_REF">-4.5</i></parameters>'))
        potential = review("acceptance", **adsorption)
        assert potential["details"]["reason"] == "surface_observable_requires_fixed_charge_energies"

        rebuilt = LocalStructureSnapshot.from_payload(
            structure_id="reconstructed", species=["Si", "Si", "O"],
            lattice_angstrom=request["source_structure"]["lattice_angstrom"],
            fractional_coordinates=[[0, 0, 0], [.25, .25, .25], [.4, .4, .4]],
        ).model_dump(mode="json")
        base = dict(base, source_structure=rebuilt)
        exchange = dict(molecules_in_source=1, reference_ref="fixture:Si-and-O",
                        chemical_potentials_ev={"O": -2}, bounds_ev={"O": [-3, -1]})
        parameters = {k: v for k, v in paired.items()
                      if k not in {"clean_reference", "relaxed_force_threshold_ev_per_ang", "relaxed_clean_references"}}
        parameters.update(adsorbate_indices_1based=[2, 3], adsorption_reservoirs=exchange)
        mixed = dict(workdir=str(tmp_path / "reconstructed"), modeling_request=base, analysis_parameters=parameters)
        assert review("preflight", **mixed)["status"] == "ok"
        for entry in build_specialized_series("convergence", base, parameters):
            folder = Path(mixed["workdir"]) / entry["key"]
            role = entry["metadata"]["role"]
            cutoff = entry["metadata"]["value"]
            write_outputs(folder, entry)
            raw = (folder / "vasprun.xml").read_text().replace(
                ">-12<", f'>{dict(scan=-14, clean=-6, reference=-5)[role]}<')
            (folder / "vasprun.xml").write_text(raw)
            (folder / "INCAR").write_text(f"ENCUT={cutoff}\n")
            (folder / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
        formation = review("acceptance", **mixed)["details"]["components"][0]
        assert formation["excess_atoms"] == {"O": 1}
        assert formation["frozen_value"] == pytest.approx(-1)
        assert formation["reservoir_range"] == pytest.approx([-2, 0])
        invalid = dict(parameters, adsorption_reservoirs=dict(exchange, chemical_potentials_ev={}))
        assert review("preflight", **dict(mixed, analysis_parameters=invalid))["blockers"] == [
            "adsorption_excess_species_and_finite_bounds_required"]

        slab = dict(policy=params["policy"], observable="surface_energy",
                    tolerance_ev_per_angstrom2=.001, surface_faces="asymmetric_average",
                    surface_terminations=["Si-rich", "O-rich"], reference_kpoints=[1, 1, 1],
                    reference_structure=request["source_structure"],
                    reservoirs={"anchor": "Si", "reference_ref": "fixture:Si-and-O",
                                "chemical_potentials_ev": {"O": -2}, "bounds_ev": {"O": [-3, -1]},
                                "in_plane_matrix": [[1, 0], [0, 1]]})
        assert review("preflight", **dict(mixed, analysis_parameters=slab))["status"] == "ok"
        invalid_slab = dict(slab, reservoirs=dict(slab["reservoirs"], in_plane_matrix=[[2, 0], [0, 1]]))
        assert review("preflight", **dict(mixed, analysis_parameters=invalid_slab))["blockers"] == [
            "surface_reference_strain_mismatch"]
        surface = dict(mixed, workdir=str(tmp_path / "surface"), analysis_parameters=slab)
        surface_example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check",
                                        case="surface_temperature")
        surface_thermal = surface_example["arguments"]["free_energy"]
        for entry in build_specialized_series("convergence", base, slab):
            folder = Path(surface["workdir"]) / entry["key"]
            cutoff = entry["metadata"]["value"]
            write_outputs(folder, entry)
            if entry["metadata"]["role"] == "reference":
                xml = folder / "vasprun.xml"
                xml.write_text(xml.read_text().replace(">-12<", ">-10<"))
            (folder / "INCAR").write_text(f"ENCUT={cutoff}\n")
            (folder / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
            if cutoff == 400:
                role = entry["metadata"]["role"]
                (folder / "vib").mkdir()
                (folder / "vib/POSCAR").write_text(entry["poscar"])
                (folder / "vib/OUTCAR").write_text(
                    "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
                    "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"
                )
                surface_thermal["states"][role] = {"structure_sha256": entry["structure"]["content_sha256"],
                                                   "expected_mode_count": 1}
        surface_result = review("acceptance", **surface)
        assert surface_result["status"] == "ok", surface_result
        assert surface_result["details"]["surface_terminations"] == ["Si-rich", "O-rich"]
        assert surface_result["details"]["observable_values"] == pytest.approx([0, 0, 0])
        assert surface_result["details"]["components"][0]["reservoir_range"] == pytest.approx(
            np.asarray([-1, 1]) / (2 * 5.43**2))
        grid = review("acceptance", template=surface_example, **surface)["free_energy"]
        assert grid["face_resolution"] == "mean_only"
        assert [row["selected_ev_per_angstrom2"] for row in grid["temperature_rows"]] == pytest.approx(
            np.asarray([-.5, 0, .5]) / (2 * 5.43**2))
        assert grid["temperature_rows"][1]["selected_ev_per_angstrom2"] == grid["selected_ev_per_angstrom2"]
        verified = review("acceptance", template=surface_example, **surface, reuse_observations=True)["free_energy"]
        assert all(not row["reused"] for row in verified.pop("frequency_replay").values())
        assert verified == grid
        thermal_grid = dict(surface_thermal, temperatures_k=[250, 300, 350])
        replayed = review("acceptance", **surface, free_energy=thermal_grid, reuse_observations=True)["free_energy"]
        assert all(row == {"reused": True, "outcar_bytes_read": 0} for row in replayed["frequency_replay"].values())
        assert replayed["temperature_rows"][1] == verified["temperature_rows"][1]
        path = Path(surface["workdir"]) / "point-000-reference/vib/OUTCAR"
        original = path.read_text()
        path.write_text(original + "\n")
        changed = review("acceptance", **surface, free_energy=thermal_grid, reuse_observations=True)["free_energy"]
        assert changed["frequency_replay"]["scan"]["outcar_bytes_read"] == 0
        assert changed["frequency_replay"]["reference"]["outcar_bytes_read"] == path.stat().st_size
        path.unlink()
        retry = review("acceptance", **surface, free_energy=thermal_grid, reuse_observations=True)
        assert "free_energy:missing_frequency:reference" in retry["blockers"]
        path.write_text(original)
        recovered = review("acceptance", **surface, free_energy=thermal_grid, reuse_observations=True)
        assert recovered["status"] == "ok" and recovered["free_energy"]["frequency_replay"]["scan"]["reused"]
        missing_reservoir = {key: value for key, value in surface_thermal.items()
                             if key != "reservoir_chemical_potentials_ev"}
        assert "free_energy:one_reservoir_composition_per_surface_temperature_required" in review(
            "acceptance", **surface, free_energy=missing_reservoir)["blockers"]
    finally:
        process.kill()
        process.wait()


def test_phonon_force_series_stdio(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        skill_example,
        start_mcp_server,
    )

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="phonon_force_series")
    args = example["arguments"]
    args["workdir"] = str(tmp_path)
    spec = args["phonon_force_series"]
    inputs = inputs_for(tmp_path, "phonon")
    spec["modeling_request"]["source_structure"] = inputs["modeling_request"]["source_structure"]
    entries = build_specialized_series("phonon", spec["modeling_request"], inputs["analysis_parameters"])
    large_matrix = [[2, 1, 0], [0, 1, 0], [0, 0, 1]]
    large_entries = build_specialized_series(
        "phonon", dict(spec["modeling_request"], supercell_matrix=large_matrix), inputs["analysis_parameters"],
    )

    def write_displacements(folder, series, kmesh):
        forces = []
        for entry in series:
            directory = folder / entry["key"]
            write_outputs(directory, entry)
            natoms = len(entry["structure"]["species"])
            (directory / "INCAR").write_text("NSW=0;IBRION=-1;ENCUT=400\n")
            (directory / "KPOINTS").write_text(f"Gamma\n0\nGamma\n{kmesh}\n0 0 0\n")
            (directory / "POTCAR").write_text("fixture potential")
            xml = directory / "vasprun.xml"
            candidate = entry["metadata"]["candidate"]["metadata"]
            direction = np.asarray(candidate["displacement_cartesian_angstrom"])
            rows = np.tile(direction / (natoms - 1), (natoms, 1))
            rows[candidate["displaced_atom_index"]] = -direction
            forces.append(rows.tolist())
            force_tags = "".join("<v>" + " ".join(map(str, row)) + "</v>" for row in rows)
            xml.write_text(xml.read_text()
                           .replace('divisions" type="int">1 1 1', f'divisions" type="int">{kmesh}')
                           .replace("</parameters>", '<i name="ENCUT">400</i></parameters>')
                           .replace("</atominfo>", f'<array name="atomtypes"><set><rc><c>{natoms}</c><c>Si</c>'
                                    '<c>28</c><c>4</c><c>PAW_PBE Si</c></rc></set></array></atominfo>')
                           .replace("<v>0.4 0.5 0.6</v>" * natoms, force_tags))
        return forces

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schemas = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tools": ["vasp_task_family_check", "vasp_modeling_phonon_analyze"], "detail": "full",
        })
        assert "phonon_force_series" in schemas["tools"][0]["inputSchema"]["properties"]

        def read():
            response = call_mcp_tool(process, "chem_compute_call_tool", example)
            assert response["call_status"] == "ok", response
            return response["result"]

        planned = read()
        assert [row["key"] for row in planned["points"]] == [row["key"] for row in entries]
        args["mode"] = "acceptance"
        forces = write_displacements(tmp_path, entries, "2 1 1")
        last = tmp_path / entries[-1]["key"] / "vasprun.xml"
        complete = last.read_bytes()
        last.unlink()
        missing = read()
        assert missing["retry_points"] == [entries[-1]["key"]]
        last.write_bytes(complete)
        recovered = read()
        assert recovered["status"] == "ok", recovered
        assert recovered["reused_points"] == [entry["key"] for entry in entries[:-1]]
        spec["mesh"] = [2, 2, 2]
        remeshed = read()
        assert remeshed["reused_points"] == [entry["key"] for entry in entries]
        assert sum(remeshed["analysis"]["weights"]) == 8
        reference = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "vasp", "tool": "vasp_modeling_phonon_analyze", "arguments": {
                **spec["modeling_request"], **{k: v for k, v in spec.items() if k != "modeling_request"},
                "forces": forces,
            },
        })
        assert reference["call_status"] == "ok", reference
        assert remeshed["analysis"]["frequencies_cm1"] == reference["result"]["frequencies_cm1"]
        last.write_bytes(complete.replace(b">400</i>", b">500</i>"))
        assert read()["retry_points"] == [entries[-1]["key"]]
        last.write_bytes(complete)
        assert read()["analysis"] == remeshed["analysis"]
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        after_restart = read()
        assert after_restart["analysis"] == remeshed["analysis"]
        assert after_restart["reused_points"] == [entry["key"] for entry in entries]
        spec["convergence"] = {
            "free_energy_tolerance_kj_per_mol": 1e3, "electronic_spacing_tolerance_inv_angstrom": 0.2,
            "points": [{"id": "denser-mesh", "mesh": [3, 3, 3]},
                       {"id": "larger-supercell", "supercell_matrix": large_matrix, "directory": "larger"},
                       {"id": "mixed", "supercell_matrix": large_matrix, "mesh": [3, 3, 3], "directory": "larger"}],
        }
        compared = read()["convergence"]["points"]
        assert compared["denser-mesh"]["within_pair_tolerance"]
        assert compared["larger-supercell"]["retry_points"] == [row["key"] for row in large_entries]
        assert compared["mixed"]["blockers"] == ["phonon_convergence_requires_one_changed_axis"]
        spec["convergence"]["points"].pop()
        write_displacements(tmp_path / "larger", large_entries, "1 1 1")
        reviewed = read()["convergence"]["points"]["larger-supercell"]
        assert reviewed["within_pair_tolerance"], reviewed
        assert np.isfinite(reviewed["electronic_spacing_difference_inv_angstrom"]).all()
        assert np.linalg.norm(reviewed["electronic_spacing_difference_inv_angstrom"]) > 0
        write_displacements(tmp_path / "larger", large_entries, "2 1 1")
        assert read()["convergence"]["points"]["larger-supercell"]["blockers"] == [
            "phonon_convergence_electronic_sampling_not_comparable",
        ]
    finally:
        process.kill()
        process.wait()
