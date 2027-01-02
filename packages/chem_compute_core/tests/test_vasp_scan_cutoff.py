"""VASP 6 can echo ENCUT under <incar> and report ENMAX under <parameters>."""

import pytest
from chem_compute_vasp.modeling.specialized import build_specialized_series, inspect_convergence
from packages.chem_compute_campaign.tests.test_specialized_vasp_workflow import (
    inputs_for,
    write_outputs,
)


def test_cutoff_scan_preserves_partial_direct_flags_and_checks_both_outputs(tmp_path):
    from chem_compute_vasp.modeling import LocalStructureSnapshot
    from pymatgen.io.vasp.inputs import Poscar

    inputs = inputs_for(tmp_path, "convergence")
    request, parameters = inputs["modeling_request"], inputs["analysis_parameters"]
    source = LocalStructureSnapshot.model_validate(request["source_structure"])
    flags = [[False, False, False], [True, False, False]]
    request.update(
        source_structure=source.model_copy(update={"constraints": ((0,),)}).model_dump(mode="json"),
        selective_dynamics_flags=flags,
    )
    series = build_specialized_series("convergence", request, parameters)
    for entry in series:
        assert [list(row) for row in Poscar.from_str(entry["poscar"]).selective_dynamics] == flags
        directory = tmp_path / entry["key"]
        write_outputs(directory, entry)
        (directory / "INCAR").write_text(f"ENCUT={entry['metadata']['value']}\n")
        (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    first = inspect_convergence(tmp_path, request, parameters, False)
    assert first["status"] == "ok", first["blockers"]
    assert first["points"][0]["selective_dynamics_flags"] == flags
    for index, (filename, replacement) in enumerate([("POSCAR", "F F F"), ("CONTCAR", "T X F")]):
        path = tmp_path / series[index]["key"] / filename
        path.write_text(path.read_text().replace("T   F   F", replacement))
    checked = inspect_convergence(tmp_path, request, parameters, False)
    assert checked["retry_points"] == ["point-000", "point-001"]
    assert checked["points"][0]["blocker"] == "specialized_output_constraint_mismatch"
    assert checked["points"][1]["blocker"] == "invalid_selective_dynamics_flags"
    for invalid in ([flags[0]], [flags[0], [1, False, False]], [flags[1], flags[1]], None):
        with pytest.raises(ValueError, match="selective_dynamics_flags"):
            build_specialized_series("convergence", dict(request, selective_dynamics_flags=invalid), parameters)


@pytest.mark.parametrize("axis", ["encut", "kpoints"])
def test_executed_cutoff_in_scan_and_replay(tmp_path, monkeypatch, axis):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    inputs = inputs_for(tmp_path, "convergence")
    request, parameters = inputs["modeling_request"], inputs["analysis_parameters"]
    if axis == "kpoints":
        request.update(axis=axis, values=[[i, i, i] for i in (1, 2, 3)])
    for entry in build_specialized_series("convergence", request, parameters):
        directory = tmp_path / entry["key"]
        write_outputs(directory, entry)
        value = entry["metadata"]["value"]
        cutoff = value if axis == "encut" else 400
        grid = "1 1 1" if axis == "encut" else " ".join(map(str, value))
        (directory / "INCAR").write_text(f"ENCUT={cutoff}\n")
        (directory / "KPOINTS").write_text(f"Gamma\n0\nGamma\n{grid}\n0 0 0\n")
        xml = directory / "vasprun.xml"
        text = xml.read_text().replace(f'<i name="ENCUT">{cutoff}</i>', "")
        text = text.replace("<incar/>", f'<incar><i name="ENCUT">{cutoff}</i></incar>')
        text = text.replace("</parameters>", f'<i name="ENMAX">{cutoff}</i></parameters>')
        xml.write_text(text.replace(">1 1 1</v>", f">{grid}</v>"))

    def inspect():
        return inspect_convergence(tmp_path, request, parameters, False, reuse=True, workers=1)

    first = inspect()
    assert first["status"] == "ok", first["blockers"]
    assert first["points"][0]["executed_scan_settings"]["ENCUT"] == 400
    if axis == "kpoints":
        assert first["points"][0]["fixed_settings"]["ENCUT"] == 400
    assert inspect()["replay"]["hits"] == 3
    xml = tmp_path / "point-000" / "vasprun.xml"
    original = xml.read_text()
    xml.write_text(original.replace("</parameters>", '<i name="ENCUT">401</i></parameters>'))
    bad = inspect()
    assert bad["retry_points"] == ["point-000"]
    assert bad["points"][0]["blocker"] == "convergence_actual_encut_mismatch"
    assert bad["points"][0]["review_artifacts"] == ["INCAR", "vasprun.xml"]
    xml.write_text(original.replace('name="ENMAX">400', 'name="ENMAX">401'))
    assert inspect()["points"][0]["blocker"] == "convergence_actual_encut_mismatch"
    xml.write_text(original)
    recovered = inspect()
    assert recovered["replay"]["hits"] == 2
    assert recovered["details"] == first["details"]


def test_mesh_pair_readback_and_conflicts_do_not_promote_a_plateau(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    inputs = inputs_for(tmp_path, "convergence")
    request, parameters = inputs["modeling_request"], inputs["analysis_parameters"]
    request.update(axis="kpoints", values=[[n, 1, 1] for n in (3, 5, 7)])
    pair = dict(request, values=request["values"][:2])
    with pytest.raises(ValueError, match="convergence_requires_3_to_32_points"):
        build_specialized_series("convergence", pair, parameters)
    assert not inspect_convergence(tmp_path, pair, parameters, True)["points"]
    for i, entry in enumerate(build_specialized_series("convergence", request, parameters)):
        root = tmp_path / entry["key"]
        write_outputs(root, entry)
        n = request["values"][i][0]
        xs = [j / n for j in range(n // 2 + 1)]  # inversion pairs plus Gamma
        (root / "INCAR").write_text("ENCUT=400\n")
        (root / "KPOINTS").write_text(f"Gamma\n0\nGamma\n{n} 1 1\n0 0 0\n")
        (root / "OUTCAR").write_text(
            f"vasp.6.test\n Grid dimensions read from file:\n generate k-points for: {n} 1 1\n"
            f" NKPTS = {len(xs)}\n k-points in reciprocal lattice and weights:\n"
            + "".join(f" {x:.8f} 0 0 {(2 if x else 1) / n:.8f}\n" for x in xs)
            + "\n ENCUT = 400.0 eV\nGeneral timing and accounting informations\n"
        )
        xml = root / "vasprun.xml"
        xml.write_text(xml.read_text().replace('>-12<', f'>{-12 - i * .0006}<').replace(
            "</parameters>", '<i name="ENCUT">400</i></parameters>'
        ).replace(">1 1 1</v>", f">{n} 1 1</v>").replace(
            '<varray name="kpointlist"><v>0 0 0</v>',
            '<varray name="kpointlist">' + "".join(f"<v>{x} 0 0</v>" for x in xs),
        ).replace('<varray name="weights"><v>1</v>',
                  '<varray name="weights">' + "".join(f"<v>{(2 if x else 1) / n}</v>" for x in xs)))

    def review(model=request):
        return inspect_convergence(tmp_path, model, parameters, False, reuse=True)

    two = review(pair)
    assert two["blockers"] == ["extend_series"] and two["details"]["recommended_value"] is None
    assert two["details"]["finer_minus_coarser_ev_per_atom"] == pytest.approx(-.0003)
    assert two["details"]["refinement"]["minimum_additional_values"] == 1
    full = review()
    assert full["status"] == "ok" and full["replay"]["hits"] == 2
    grid = full["points"][1]["scan_review"]["kpoints"]
    assert grid["input_mesh"] == grid["observed_mesh"] == [5, 1, 1]
    assert grid["status"] == "consistent" and grid["xml_kpoint_count"] == grid["outcar_nkpts"] == 3
    path = tmp_path / "point-001" / "OUTCAR"
    original = path.read_text()
    for old, new in (("5 1 1", "3 1 1"), ("0.20000000", "0.10000000"), ("NKPTS = 3", "NKPTS = 2"),
                     ("read from file", "derived from KSPACING"), ("400.0", "500.0")):
        path.write_text(original.replace(old, new))
        bad = review()
        assert bad["retry_points"] == ["point-001"] and bad["replay"]["hits"] == 2
        assert bad["ready_points"] == ["point-000", "point-002"]
        assert "recommended_value" not in bad["details"]
        assert bad["points"][1]["diagnostic_only"]["xml_e_0_energy_ev"] == pytest.approx(-12.0006)
        assert "energy_ev" not in bad["points"][1]
    assert review()["replay"]["hits"] == 2
    path.write_text(original.replace("400.0", "500.0"))
    for name in ("INCAR", "vasprun.xml"):
        file = path.with_name(name)
        file.write_text(file.read_text().replace("400", "500"))
    assert review(pair)["blockers"] == ["incomparable_settings"]
