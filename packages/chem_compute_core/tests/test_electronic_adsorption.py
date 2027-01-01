import hashlib

import pytest
from _mcp_router_helpers import load_mcp_module


def xml(symbols, energy, density):
    def field(k, v):
        kind = (
            "logical"
            if isinstance(v, bool)
            else "int"
            if isinstance(v, int)
            else "string"
            if isinstance(v, str)
            else "float"
        )
        return f'<i type="{kind}" name="{k}">{str(v)[0] if kind == "logical" else v}</i>'

    params = dict(
        ISPIN=1,
        LSORBIT=False,
        LNONCOLLINEAR=False,
        LORBIT=11,
        GGA="PE",
        LMETAGGA=False,
        LHFCALC=False,
        LDAU=False,
        LUSE_VDW=False,
        PREC="A",
        LASPH=False,
        NEDOS=3,
        ICHARG=2,
        EDIFF=1e-5,
        ISMEAR=0,
        SIGMA=0.05,
        ENMAX=450,
        IVDW=11,
        NSW=0,
        NELM=60,
        IBRION=-1,
        NELECT=sum(1 if s == "H" else 8 for s in symbols),
    )
    atoms = "".join(f"<rc><c>{s}</c></rc>" for s in symbols)
    types = "".join(
        f"<rc><c>1</c><c>{s}</c><c>1</c><c>1</c><c>PAW_PBE {s} 2005</c></rc>" for s in symbols
    )
    coords = "<v>0 0 0</v>" + "<v>.5 .5 .5</v>" * (len(symbols) - 1)
    structure = f'<crystal><varray name="basis"><v>4 0 0</v><v>0 4 0</v><v>0 0 4</v></varray></crystal><varray name="positions">{coords}</varray>'
    en = f'<energy><i name="e_0_energy">{energy}</i><i name="e_fr_energy">{energy}</i></energy>'
    return f"""<modeling><generator><i name="version" type="string">6.2.1</i></generator><incar/>
    <kpoints><generation param="Gamma"><v name="divisions">1 1 1</v><v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray><varray name="weights"><v>1</v></varray></kpoints>
    <parameters>{"".join(field(k, v) for k, v in params.items())}</parameters>
    <atominfo><array name="atoms"><set>{atoms}</set></array><array name="atomtypes"><set>{types}</set></array></atominfo>
    <structure name="initialpos">{structure}</structure>
    <calculation><scstep>{en}</scstep>{en}<structure>{structure}</structure>
    <dos><i name="efermi">0</i><total><array><set><set comment="spin 1"><r>-1 1 0</r><r>0 {density} 1</r><r>1 1 2</r></set></set></array></total></dos></calculation>
    <structure name="finalpos">{structure}</structure></modeling>"""


def inputs(root, element="H"):
    def source(key, symbols, energy, density=1):
        path = root / (key + ".xml")
        path.write_text(xml(symbols, energy, density))
        return dict(
            id=key, path=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )

    samples = []
    files = {}
    gas = source(element, [element], -2)
    for n, metal in enumerate(["Fe", "Co", "Ni", "Cu"], 1):
        key = str(n)
        pos = root / (key + ".pos")
        pos.write_text(
            f"test\n1\n4 0 0\n0 4 0\n0 0 4\n{metal} {element}\n1 1\nDirect\n0 0 0\n.5 .5 .5\n"
        )
        samples.append(
            dict(
                **source(key, [metal, element], -12 - n, n),
                task_id="task" + key,
                evidence={"structure": {"path": pos.name}},
            )
        )
        files[key] = dict(
            directory=".",
            adsorption=dict(
                parent_id=metal, substrate_id=metal, site_label="cell", atoms=[2], species=[element]
            ),
            energy=dict(
                clean=source(metal, [metal], -10),
                isolated=gas,
                material_id=metal,
                configuration_id="top" + key,
                rotation_group="rot" + key,
                coverage_ml=0.25,
            ),
        )
    return dict(
        workdir=str(root),
        parse_only=True,
        dos_batch=dict(
            samples=samples,
            selections=[dict(site="cell", orbital="total")],
            window_ev=[-1, 1],
            near_fermi_ev=0.25,
        ),
        dataset=dict(
            components=["occupied"],
            files=files,
            detail=True,
            study=dict(features=["dos.cell.total.unpolarized.states"]),
        ),
    )


@pytest.mark.parametrize("element", list("CHON"))
def test_references(tmp_path, element):
    args = inputs(tmp_path, element)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    data = render(args)
    assert data["dataset"]["csv"], (data.get("errors"), data["dataset_summary"])
    study = data["adsorption_study"]
    assert [r["delta_e_ev"] for r in study["observations"]] == [-1, -2, -3, -4]
    files = args["dataset"]["files"]
    files["1"]["energy"]["clean"] = files["2"]["energy"]["clean"]
    files["3"]["energy"]["isolated"] = {
        **files["3"]["energy"]["isolated"],
        "source_sha256": "0" * 64,
    }
    bad = render(args)["adsorption_study"]
    assert "clean_composition" in bad["observations"][0]["reason"]
    assert "source_hash_mismatch" in bad["observations"][2]["reason"]
    assert bad["observations"][1]["delta_e_ev"] == pytest.approx(-2)


def test_handoff(tmp_path):
    args = inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    result = render(args)["adsorption_study"]
    analysis = result["associations"][0]
    assert analysis["pearson"] == pytest.approx(-1)
    assert analysis["spearman"] == pytest.approx(-1)
    assert analysis["slope"] == pytest.approx(-1)
    assert len(analysis["leave_one_material_out"]) == 4
    assert len(result["ml_handoff"]["labels"]) == 4
    args["dataset"]["files"]["2"]["energy"]["coverage_ml"] = 0.5
    mixed = render(args)["adsorption_study"]
    assert not mixed["ml_handoff"]["labels"]
    assert len(mixed["associations"]) == 2
    assert mixed["associations"][1]["reason"] == "insufficient_materials"
    args["dataset"]["files"]["2"]["energy"]["rotation_group"] = "rot1"
    assert "rotation_group_conflict" in render(args)["adsorption_study"]["summary"]["blockers"]


def test_chon_mcp_grouped_training_reload_and_refusal(tmp_path):
    import json

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    request_id = 2

    def call(name, arguments):
        nonlocal request_id
        request_id += 1
        return call_mcp_tool(server, name, arguments, request_id)

    def invoke(route, tool, arguments):
        response = call(
            "chem_compute_call_tool", dict(server=route, tool=tool, arguments=arguments)
        )
        assert response["handler_executed"], repr(response.get("error"))
        return response["result"]

    def ml(request):
        return invoke(
            "ml-train",
            "ml_train_evaluate_predictions",
            dict(project_root=str(tmp_path), request=request),
        )

    try:
        initialize_mcp(server)
        catalog = call(
            "chem_compute_list_tools",
            {
                "selections": {
                    "electronic-post": ["sumo_band_dos_render"],
                    "ml-train": ["ml_train_evaluate_predictions"],
                },
                "detail": "full",
            },
        )
        assert catalog["tool_count"] == 2
        for element in "CHON":
            folder = tmp_path / element
            folder.mkdir()
            params = inputs(folder, element)
            dataset = invoke("electronic-post", "sumo_band_dos_render", params)
            paired = {
                field: dataset[field] for field in ("feature_matrix", "dataset", "adsorption_study")
            }
            request = dict(
                operation="matrix_regression_v1",
                **paired,
                trees=8,
                folds=2,
                seed=3,
                export_model=True,
                select_k=2,
            )
            training = ml(request)
            assert "receipt" in training, training
            receipt = training["receipt"]
            assert len(receipt["predictions"]) == 4
            assert all(
                fold["train_groups"] == fold["test_groups"] == 2 for fold in receipt["folds"]
            )
            assert len({row["group"] for row in receipt["predictions"]}) == 4
            restored = ml(
                dict(
                    operation="predict_grouped_v1",
                    feature_matrix=paired["feature_matrix"],
                    dataset=paired["dataset"],
                    artifact=json.loads(json.dumps(receipt["artifact"])),
                    expected_sha256=receipt["artifact_sha256"],
                )
            )
            assert restored["receipt"]["predictions"] == receipt["export_check"]
            explanation = dict(
                operation="feature_explanation_v1", scope="out_of_fold", regression=request,
                regression_receipt=receipt, source_kind="synthetic", permutation_repeats=2,
                bootstrap_repeats=0, ablate=False,
            )
            explained = ml(explanation)
            assert explained["evaluation_executed"] and explained["receipt"]["report_sha256"]
            assert not explained["independent_validation"]
            assert "receipt" not in ml(dict(explanation, feature_preparation="global_prefit"))
            if element == "H":
                sample = params["dos_batch"]["samples"][1]
                files = params["dataset"]["files"]
                references = [sample, files["2"]["energy"]["clean"]]
                position_path = folder / sample["evidence"]["structure"]["path"]
                original_pos = position_path.read_text()
                originals = []
                for ref in references:
                    path = folder / ref["path"]
                    original = path.read_text()
                    originals.append((path, original, ref["source_sha256"]))
                    path.write_text(original.replace("Co", "Fe").replace(
                        "<v>4 0 0</v><v>0 4 0</v>", "<v>0 4 0</v><v>-4 0 0</v>",
                    ))
                    ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                position_path.write_text(original_pos.replace("Co", "Fe").replace(
                    "4 0 0\n0 4 0\n", "0 4 0\n-4 0 0\n",
                ))
                leak = invoke("electronic-post", "sumo_band_dos_render", params)
                study = leak["adsorption_study"]
                assert study["observations"][1]["delta_e_ev"] == -2
                assert study["observations"][0]["structure_fingerprint"] == study["observations"][1]["structure_fingerprint"]
                assert "2:cross_group_same_adsorbed_geometry" in study["ml_handoff"]["blockers"]
                assert "receipt" not in ml(dict(request, adsorption_study=study))
                rotated_pos = position_path.read_text()
                shifted_pos = rotated_pos.replace("0 0 0\n.5 .5 .5", ".249985 .125 .375\n.750015 .625 .875")
                position_path.write_text(shifted_pos)
                path = originals[0][0]
                rotated = path.read_text()
                shifted = rotated.replace(
                    '<varray name="positions"><v>0 0 0</v><v>.5 .5 .5</v>',
                    '<varray name="positions"><v>.249985 .125 .375</v><v>.750015 .625 .875</v>',
                )
                path.write_text(shifted)
                sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                shifted_study = invoke("electronic-post", "sumo_band_dos_render", params)["adsorption_study"]
                blockers = shifted_study["ml_handoff"]["blockers"]
                assert "2:cross_group_same_adsorbed_geometry" in blockers, blockers
                path.write_text(shifted.replace(".750015 .625 .875", ".78 .625 .875"))
                position_path.write_text(shifted_pos.replace(".750015 .625 .875", ".78 .625 .875"))
                sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                distinct = invoke("electronic-post", "sumo_band_dos_render", params)["adsorption_study"]
                assert distinct["ml_handoff"]["labels"], distinct["ml_handoff"]["blockers"]
                for ref, (path, original, digest) in zip(references, originals, strict=True):
                    path.write_text(original)
                    ref["source_sha256"] = digest
                position_path.write_text(original_pos)
                assert invoke("electronic-post", "sumo_band_dos_render", params)["adsorption_study"] == paired["adsorption_study"]
            params["dataset"]["files"]["1"]["energy"]["clean"] = params["dataset"]["files"]["2"][
                "energy"
            ]["clean"]
            refusal = invoke("electronic-post", "sumo_band_dos_render", params)
            blocked = ml(dict(request, adsorption_study=refusal["adsorption_study"]))
            assert "receipt" not in blocked
    finally:
        server.kill()
        server.wait()


def test_periodic_geometry_identity():
    from chem_compute_vasp.electronic_adsorption import (
        cross_group_geometry_conflicts,
        same_periodic_geometry,
    )

    first = {
        "lattice_angstrom": [[3, 0, 0], [1, 4, 0], [0.1, 0.2, 8]],
        "symbols": ["Ag", "Ag", "C"],
        "fractional": [[0, 0, 0.1], [0.5, 0.5, 0.1], [0.1, 0.3, 0.4]],
    }
    shifted = {
        "lattice_angstrom": [[0, 3, 0], [-4, 1, 0], [-0.2, 0.1, 8]],
        "symbols": ["C", "Ag", "Ag"],
        "fractional": [[0.3, 0.4, 0.7], [-0.3, 0.6, 0.4], [0.2, 0.1, 0.4]],
    }
    assert same_periodic_geometry(first, shifted)
    sources = {
        "a": dict(first, method={"ENCUT": 450}, corrections={}, potential_titles={}),
        "b": dict(shifted, method={"ENCUT": 500}, corrections={}, potential_titles={}),
    }
    observations = [
        {"sample_id": key, "source_sha256": key * 64, "parent_id": key, "element": "Ag", "structure_fingerprint": key}
        for key in sources
    ]
    assert cross_group_geometry_conflicts(observations, ("parent_id", "element"), sources) == []
    observations[1]["source_sha256"] = observations[0]["source_sha256"]
    assert cross_group_geometry_conflicts(observations, ("parent_id", "element"), sources) == [
        "a:cross_group_same_adsorbed_source", "b:cross_group_same_adsorbed_source",
    ]
    shifted["fractional"][0][0] += 0.1
    assert not same_periodic_geometry(first, shifted)

    roundoff = {"lattice_angstrom": [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
                "symbols": ["Ag", "C"], "fractional": [[0, 0, 0], [.5, .5, .5]]}
    other = dict(roundoff, symbols=["C", "Ag"], fractional=[[.750015, .5, .5], [.249985, 0, 0]])
    assert same_periodic_geometry(roundoff, other)
    other["fractional"][0][0] += 0.00003
    assert not same_periodic_geometry(roundoff, other)


def test_replicates_and_leverage():
    from chem_compute_vasp.electronic_adsorption import association, estimate

    def point(name, x, y):
        return (
            dict(
                sample_id=name,
                material_id=name,
                parent_id=name,
                configuration_id=name,
                rotation_group=name,
                delta_e_ev=y,
            ),
            dict(x=x),
        )

    data = [point("a", 1, 1), point("b", 2, 2), point("c", 3, 3), point("d", 4, -10)]
    fit = association(data, "x", "eV")
    assert fit["sensitivity"] == "direction_unstable"
    assert fit["leave_one_material_out"][-1]["pearson"] == pytest.approx(1)
    assert fit["spearman"] == pytest.approx(-0.2)
    repeated = association([*data, *([data[0]] * 5)], "x", "eV")
    assert repeated["pearson"] == fit["pearson"]
    assert repeated["observations"] == 9 and repeated["materials"] == 4
    assert repeated["repeat_observations"] == 5
    assert estimate([(1, 2), (1, 3), (1, 4)])["reason"] == "constant_or_unresolved_feature"
    assert estimate([(1, 2), (2, 2), (3, 2)])["reason"] == "constant_or_unresolved_energy"
    assert estimate([(1, 2), (2, 3), (3, float("nan"))])["reason"] == "nonfinite_input"


def test_method_and_energy_mismatch(tmp_path):
    args = inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    sample = args["dos_batch"]["samples"][0]
    path = tmp_path / sample["path"]
    path.write_text(path.read_text().replace(">450<", ">550<"))
    sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = render(args)["adsorption_study"]
    assert not result["associations"]
    assert "method_incompatible" in result["summary"]["blockers"]
    assert "method_mismatch:ENCUT" in result["observations"][0]["reason"]


def test_study_separates_earlier_dos_from_final_adsorption_terms(tmp_path):
    from copy import deepcopy
    from xml.etree import ElementTree as ET

    args = inputs(tmp_path)
    for sample, case in zip(args["dos_batch"]["samples"], ("geometry", "energy", "same", "final"), strict=True):
        path = tmp_path / sample["path"]
        model = ET.parse(path)
        tail = deepcopy(model.find("calculation"))
        if case != "final":
            tail.remove(tail.find("dos"))
        if case == "geometry":
            # Keep the supplied POSCAR and finalpos frozen at the DOS geometry.
            tail.find("structure/varray")[1].text = ".6 .5 .5"
        if case == "energy":
            for field in tail.findall(".//energy/i"):
                field.text = "-11"
        model.getroot().insert(list(model.getroot()).index(model.find("calculation")) + 1, tail)
        model.write(path)
        sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    data = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    study = data["adsorption_study"]
    rows = study["observations"]
    assert all(check["structure"]["status"] == "matched" for check in data["source_checks"].values())
    assert [r["delta_e_ev"] for r in rows] == [None, None, None, -4]
    assert [r["reason"] for r in rows[:3]] == ["dos_not_final_calculation"] * 3
    assert rows[0]["dos_energy_alignment"]["geometry"]["max_displacement_angstrom"] == pytest.approx(.4)
    assert rows[1]["terms_ev"] == [-11, -10, -2]
    assert rows[1]["dos_energy_alignment"]["dos_total_ev"] == -14
    assert rows[1]["dos_energy_alignment"]["geometry"]["status"] == "matched"
    assert [o["dos_energy_alignment"]["dos_calculation_1based"] for o in rows] == [1, 1, 1, 2]
    assert all(o["dos_energy_alignment"]["energy_calculation_1based"] == 2 for o in rows)
    assert study["summary"]["valid_energies"] == 1
    assert not study["ml_handoff"]["labels"]
