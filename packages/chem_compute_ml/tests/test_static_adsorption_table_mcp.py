"""Static energy labels on a project-local geometry descriptor table, without spectral data."""

import csv
import io
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest
from chem_compute_core.runtime_support import JsonDict
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke


def _case(root: Path, monkeypatch: pytest.MonkeyPatch) -> JsonDict:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    fixture = import_module("test_electronic_adsorption")

    def run(key: str, symbols: list[str], value: float) -> JsonDict:
        text = fixture.xml(symbols, value, 1)
        text = text[:text.index("<dos>")] + text[text.index("</dos>")+6:]
        if key == "H":
            text = text.replace("4 0 0", "12 0 0").replace("0 4 0", "0 12 0").replace("0 0 4", "0 0 12")
        path = root / (key + ".xml")
        path.write_text(text)
        return dict(path=path.name, task_id=key, source_sha256=sha256(path.read_bytes()).hexdigest())

    samples = {}
    rows = ["sample_id,task_id,material_id,parent_id,radius,radius_unit"]
    for i, m in enumerate(("Fe", "Co", "Ni", "Cu")):
        key = f"00{i}"
        rows.append(f"{key},{m}-H,{m},base-{m},{1 + .01*i*i},angstrom")
        samples[key] = dict(
            adsorbed=run(m + "-H", [m, "H"], -12-i),
            clean=run(m, [m], -10), atoms_1based=[2], facet="111", site_label="top", coverage_ml=.25,
        )
    path = root / "features.csv"
    path.write_text("\n".join([rows[0], *rows[:0:-1]]) + "\n")
    request: JsonDict = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions",
        case="static-adsorption", reference="workflows.md",
    )["request"]
    request.update(
        csv_path=str(path), expected_file_sha256=sha256(path.read_bytes()).hexdigest(),
        samples=samples, isolated=run("H", ["H"], -2),
    )
    return request


def test_ordinary_descriptors_to_static_labels_to_group_cv(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, _, _ = workflow
    request = _case(root, monkeypatch)
    output = ml(request)
    assert "receipt" in output and not output["training_executed"], str(output)[:400]
    report = output["receipt"]
    assert [row["delta_e_ev"] for row in report["rows"]] == [-3, -2, -1, 0]
    assert report["independent_groups"] == 4
    assert report["conditions"]["isolated_cell_angstrom"][0][0] == 12
    export = report["export"]
    assert sha256(export["content"].encode()).hexdigest() == export["sha256"]
    first = next(csv.DictReader(io.StringIO(export["content"])))
    assert first["clean_task"] == "id:Cu" and first["sample_id"] == "id:003"
    assert first["clean_ev"] == "-10.0" and first["radius"] == "1.09"
    train = report["regression_request"]
    assert train["rows"][0]["element"] == "Cu" and train["rows"][0]["species"] == "H"
    assert report["substrate_audit"]["by_sample"]["003"]["covered_formula"] == "CuH"
    assert report["substrate_audit"]["unary_elements"] == ["Co", "Cu", "Fe", "Ni"]
    assert train["rows"][0]["label_evidence"]["artifact_sha256"] == export["sha256"]
    trained = ml(train)
    assert trained["status"] == "ok" and trained["training_executed"], str(trained)[:500]

    def reject(change: JsonDict, reason: str) -> None:
        result = ml(change)
        assert not result["training_executed"] and "receipt" not in result
        assert reason in result["message"], str(result)[:450]

    wrong = deepcopy(request)
    wrong["features"][0]["unit"] = "nm"
    reject(wrong, "unit_mismatch")
    for field, value, reason in (
        ("adsorbed", request["samples"]["002"]["adsorbed"], "descriptor_identity"),
        ("clean", request["samples"]["002"]["clean"], "clean_composition"),
        ("atoms_1based", [1], "adsorbate_atom"),
        ("site_label", "bridge", "mixed_adsorption"),
    ):
        wrong = deepcopy(request)
        wrong["samples"]["003"][field] = value
        reject(wrong, reason)
    wrong = deepcopy(request)
    pin = wrong["samples"]["003"]["clean"]
    clean = root / pin["path"]
    original = clean.read_text()
    for old, new, reason in (
        ("4 0 0", "5 0 0", "clean_lattice"),
        ('name="ENMAX">450', 'name="ENMAX">490', "method_mismatch"),
        ('name="NELECT">8', 'name="NELECT">7', "electron_imbalance"),
    ):
        assert old in original
        clean.write_text(original.replace(old, new))
        reject(request, "source_hash_mismatch")
        pin["source_sha256"] = sha256(clean.read_bytes()).hexdigest()
        reject(wrong, reason)
    clean.write_text(original)

    # A single frozen slab still gives a reviewable label, not a fit. With the same
    # cell and composition a *relative* substrate displacement is not frozen.
    table = Path(request["csv_path"])
    table.write_text("\n".join(table.read_text().splitlines()[:2]) + "\n")
    only = request["samples"]["003"]
    request.update(samples={"003": only}, expected_file_sha256=sha256(table.read_bytes()).hexdigest())
    fixture = import_module("test_electronic_adsorption")
    for role, symbols, energy in (("adsorbed", ["Cu", "O", "H"], -20), ("clean", ["Cu", "O"], -17)):
        path = root / only[role]["path"]
        text = fixture.xml(symbols, energy, 1).replace(
            "<v>.5 .5 .5</v><v>.5 .5 .5</v>", "<v>.5 .5 .5</v><v>.1 .2 .3</v>",
        )
        path.write_text(text)
        only[role]["source_sha256"] = sha256(path.read_bytes()).hexdigest()
    only["atoms_1based"] = [3]
    single = ml(request)["receipt"]
    assert single["regression_request"] is None and single["rows"][0]["delta_e_ev"] == -1
    audit = single["substrate_audit"]
    assert audit["by_sample"]["003"]["clean_formula"] == "CuO" and not audit["unary_elements"]
    assert audit["by_sample"]["003"]["element"] is None and audit["isolated_formula"] == "H"
    clean.write_text(clean.read_text().replace(".5 .5 .5", ".4 .5 .5"))
    only["clean"]["source_sha256"] = sha256(clean.read_bytes()).hexdigest()
    reject(request, "not_a_frozen_slab_pair")


def test_material_cell_pairs_and_energy_step(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ml, _, _ = workflow
    root = project / "lattices"
    root.mkdir()
    query = _case(root, monkeypatch)
    samples = query["samples"]
    gas = query["isolated"]
    gas["path"] = "lattices/" + gas["path"]
    lengths = [3.6, 3.9, 4.2, 5.]
    for pair, length in zip(samples.values(), lengths, strict=True):
        for role in ("adsorbed", "clean"):
            pin = pair[role]
            path = root / pin["path"]
            path.write_text(path.read_text().replace("4 0 0", f"{length} 0 0").replace("0 4 0", f"0 {length} 0"))
            pin.update(path="lattices/" + path.name, source_sha256=sha256(path.read_bytes()).hexdigest())
    assert "mixed_adsorption_cells" in ml(query)["message"]
    query.update(cell_comparison="per_material", in_plane_axes_1based=[1, 2])
    raw = ml(query)["receipt"]
    assert raw["unavailable_reason"] == "strain_unverified" and not raw["regression_request"]
    assert [r["projected_area_angstrom2"] for r in raw["rows"]] == pytest.approx([a*a for a in reversed(lengths)])
    assert raw["rows"][0]["references_per_projected_angstrom2"] == pytest.approx(.04)
    assert raw["conditions"]["cells"]["Fe"]["lattice_angstrom"][0][0] == 3.6

    # Here the supplied clean static cells are declared to be the respective zero-strain baselines.
    refs = query["unstrained_clean"] = {pair["clean"]["task_id"]: pair["clean"] for pair in samples.values()}
    matched = ml(query)["receipt"]
    assert matched["strain_comparison"] == "matched_equibiaxial"
    assert ml(matched["regression_request"])["training_executed"]
    other = root / "zero.xml"
    original = (project / refs["Cu"]["path"]).read_text()
    other.write_text(original.replace("5.0 0 0", "4 0 0").replace("0 5.0 0", "0 4 0"))
    refs["Cu"] = dict(task_id="other-Cu", path="lattices/zero.xml", source_sha256=sha256(other.read_bytes()).hexdigest())
    different = ml(query)["receipt"]
    assert different["rows"][0]["equibiaxial_strain"] == pytest.approx(.25)
    assert different["regression_request"] is None and different["unavailable_reason"] == "different_equibiaxial_strains"

    # A conflicting finalpos cannot move the energy away from the evaluated ionic frame.
    pin = samples["003"]["adsorbed"]
    path = project / pin["path"]
    head, final = path.read_text().split('name="finalpos"')
    path.write_text(head + 'name="finalpos"' + final.replace(".5 .5 .5", ".5 .5 .52"))
    pin["source_sha256"] = sha256(path.read_bytes()).hexdigest()
    assert "energy_step_geometry_mismatch" in ml(query)["message"]


def test_paired_relaxations_use_common_mapped_parent_not_equal_endpoints(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ml, _, _ = workflow
    root = project / "relaxed"
    root.mkdir()
    request = _case(root, monkeypatch)
    request["isolated"]["path"] = "relaxed/H.xml"
    table = Path(request["csv_path"])
    table.write_text("\n".join(table.read_text().splitlines()[:2]) + "\n")
    sample = request["samples"]["003"]
    request.update(samples={"003": sample}, expected_file_sha256=sha256(table.read_bytes()).hexdigest())
    sample["atoms_1based"] = [3]
    fixture = import_module("test_electronic_adsorption")

    def write(key: str, text: str) -> JsonDict:
        path = root / (key + ".xml")
        path.write_text(text)
        return dict(task_id=key, path="relaxed/" + path.name, source_sha256=sha256(path.read_bytes()).hexdigest())

    traces: JsonDict = {"clean_indices_in_slab_order_1based": [2, 1]}
    for role, symbols, energy, end in (
        ("adsorbed", ["Cu", "O", "H"], -20, ".42"), ("clean", ["O", "Cu"], -17, ".49"),
    ):
        text = fixture.xml(symbols, energy, 1)
        text = text[:text.index("<dos>")] + text[text.index("</dos>")+6:]
        positions = {"Cu": "0 0 0", "O": ".5 .5 .5", "H": ".1 .2 .3"}
        initial = "".join(f"<v>{positions[e]}</v>" for e in symbols)
        text = text.replace("<v>0 0 0</v>" + "<v>.5 .5 .5</v>" * (len(symbols)-1), initial)
        final = text.replace(".5 .5 .5", end + " .5 .5")
        key = sample[role]["task_id"]
        sample[role] = write(key, final)
        first, body = text.split("<calculation>")
        last = final.split("<calculation>")[1]
        constraints = "".join("<v>F F F</v>" if e == "Cu" else "<v>T T T</v>" for e in symbols)
        forces = "".join("<v>1 0 0</v>" if e == "Cu" else "<v>.01 0 0</v>" for e in symbols)
        first = first.replace('name="NSW">0', 'name="NSW">8').replace('name="IBRION">-1', 'name="IBRION">2')
        first = first.replace("</parameters>", '<i name="EDIFFG">-0.02</i><i name="ISIF" type="int">2</i></parameters>')
        first = first.replace("</structure>", f'<varray name="selective" type="logical">{constraints}</varray></structure>')
        step = "<calculation>" + body.split("</calculation>")[0] + "</calculation>"
        xml = (first + step + "<calculation>" + last).replace("</calculation>", f'<varray name="forces">{forces}</varray></calculation>')
        traces[role] = write(key + "-relax", xml)

    assert "not_a_frozen_slab_pair" in ml(request)["message"]
    request["reference_mode"] = "paired_relaxations"
    assert "relaxation_evidence_mode" in ml(request)["message"]
    sample["relaxations"] = traces
    result = ml(request)
    assert "receipt" in result, str(result)[:500]
    row = result["receipt"]["rows"][0]
    assert row["delta_e_ev"] == -1 and row["clean_max_mobile_force_ev_per_angstrom"] == .01
    assert row["clean_relaxation_sha256"] == traces["clean"]["source_sha256"]
    traces["clean_indices_in_slab_order_1based"] = [1, 2]
    assert "slab_mapping_mismatch" in ml(request)["message"]
    traces["clean_indices_in_slab_order_1based"] = [2, 1]
    clean = (project / traces["clean"]["path"]).read_text()
    for before, after, error in (
        (".5 .5 .5", ".39 .5 .5", "start_slab_mismatch"),
        (".49 .5 .5", ".46 .5 .5", "relaxation_static_mismatch"),
        (".01 0 0", ".08 0 0", "force_exceeds_ediffg"),
        ("F F F", "T T T", "force_exceeds_ediffg"),
    ):
        traces["clean"] = write("other", clean.replace(before, after))
        assert error in ml(request)["message"]

    # Two distinct endpoint pairs from the same initial slab are not independent parents.
    traces["clean"] = write("Cu-relax", clean)
    copy = deepcopy(sample)
    for role, old, new in (("clean", ".49", ".38"), ("adsorbed", ".42", ".36")):
        for data in (copy, copy["relaxations"]):
            pin = data[role]
            text = (project / pin["path"]).read_text()
            data[role] = write(pin["task_id"] + "-other", text.replace(old + " .5 .5", new + " .5 .5"))
    request["samples"]["004"] = copy
    table.write_text(table.read_text() + "004,Cu-H-other,Cu2,base-Cu2,1.2,angstrom\n")
    request["expected_file_sha256"] = sha256(table.read_bytes()).hexdigest()
    assert "cross_group_geometry:initial_slab" in ml(request)["message"]


def test_explicit_half_hydrogen_is_per_cell_not_per_molecule(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ml, _, _ = workflow
    root = project / "hydrogen"
    root.mkdir()
    query = _case(root, monkeypatch)
    for sample in query["samples"].values():
        for role in ("adsorbed", "clean"):
            sample[role]["path"] = "hydrogen/" + sample[role]["path"]
    fixture = import_module("test_electronic_adsorption")
    gas = root / "H2.xml"
    text = fixture.xml(["H", "H"], -8, 1).replace(".5 .5 .5", ".185 0 0")
    text = text[:text.index("<dos>")] + text[text.index("</dos>")+6:]

    h_type = "<rc><c>1</c><c>H</c><c>1</c><c>1</c><c>PAW_PBE H 2005</c></rc>"
    h_pair = h_type.replace("<c>1</c>", "<c>2</c>", 1)
    text = text.replace(h_type * 2, h_pair)

    def write(xml: str) -> None:
        gas.write_text(xml)
        query["isolated"] = dict(task_id="H2", path="hydrogen/H2.xml", source_sha256=sha256(gas.read_bytes()).hexdigest())

    write(text)
    assert "isolated_composition_mismatch" in ml(query)["message"]
    query["isolated_coefficient"] = dict(numerator=1, denominator=2)
    query.update(cell_comparison="per_material", in_plane_axes_1based=[1, 2])
    query["unstrained_clean"] = {s["clean"]["task_id"]: s["clean"] for s in query["samples"].values()}
    out = ml(query)
    assert "receipt" in out, str(out)[:400]
    receipt = out["receipt"]
    row = receipt["rows"][0]
    assert row["isolated_ev"] == -8 and row["scaled_isolated_ev"] == -4
    assert row["isolated_species"] == "H H" and row["species"] == "H"
    assert row["delta_e_ev"] == -15 - (-10) - .5 * (-8) == -1
    assert row["references_per_projected_angstrom2"] == pytest.approx(.5 / 16)
    assert receipt["regression_request"]["target"]["unit"] == "eV/cell"
    assert receipt["regression_request"]["rows"][0]["label"] == -1
    first = next(csv.DictReader(io.StringIO(receipt["export"]["content"])))
    assert first["isolated_numerator"] == "1" and first["isolated_denominator"] == "2"
    write(text.replace('name="NELECT">2', 'name="NELECT">3'))
    assert "electron_imbalance" in ml(query)["message"]
    query["isolated_coefficient"]["denominator"] = 3
    assert "isolated_composition_mismatch" in ml(query)["message"]
    query["isolated_coefficient"] = dict(numerator=2, denominator=4)
    assert "reduced_isolated_coefficient" in ml(query)["message"]

    # Two H on the surface: no implicit division by two, and use E0 rather than F.
    for sample in query["samples"].values():
        pin = sample["adsorbed"]
        path = project / pin["path"]
        original = path.read_text().replace(h_type, h_pair)
        changed = original.replace('<rc><c>H</c></rc>', '<rc><c>H</c></rc><rc><c>H</c></rc>')
        changed = changed.replace('name="NELECT">9', 'name="NELECT">10')
        path.write_text(changed.replace("<v>.5 .5 .5</v>", "<v>.5 .5 .5</v><v>.2 .1 .5</v>"))
        pin["source_sha256"] = sha256(path.read_bytes()).hexdigest()
        sample.update(atoms_1based=[2, 3], coverage_ml=.5)
    write(text.replace('name="e_fr_energy">-8', 'name="e_fr_energy">-8.2'))
    query.update(species=["H", "H"], isolated_coefficient=dict(numerator=1, denominator=1))
    pair = ml(query)["receipt"]["rows"][0]
    assert pair["isolated_ev"] == -8 and pair["delta_e_ev"] == 3
    assert pair["delta_e_ev_unit"] == "eV/cell"


def test_static_energy_roles_require_executed_cutoff_and_equivalent_slab_grid(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, _, _ = workflow
    request = _case(root, monkeypatch)
    pins = [request["isolated"], *(pair[role] for pair in request["samples"].values()
                                   for role in ("clean", "adsorbed"))]
    originals = {p["path"]: (root / p["path"]).read_text() for p in pins}

    def update(pin: JsonDict, n: int, center: str = "Gamma", *, echoed: bool = False) -> None:
        path = root / pin["path"]
        text = originals[pin["path"]].replace('param="Gamma"', f'param="{center}"')
        text = text.replace('name="divisions">1 1 1', f'name="divisions">{n} {n} 1')
        if echoed:
            text = text.replace('<i type="int" name="ENMAX">450</i>', "").replace(
                "<incar/>", '<incar><i type="int" name="ENCUT">450</i></incar>',
            )
        path.write_text(text)
        pin["source_sha256"] = sha256(path.read_bytes()).hexdigest()

    clean = request["samples"]["003"]["clean"]
    for n in (3, 4):
        for pin in pins[1:]:
            update(pin, n)
        update(clean, n, "Monkhorst-Pack")
        result = ml(request)
        if n == 3:
            assert result["receipt"]["equivalent_slab_grids"]["003"]["clean_offsets"] == [0, 0, 0]
            assert result["receipt"]["regression_request"] and not result["training_executed"]
        else:
            assert "clean_method_mismatch:kpoints" in result["message"]
    update(clean, 4, echoed=True)
    assert "missing_executed_ENCUT" in ml(request)["message"]


def test_pinned_review_only_prepares_static_request(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    root, ml, _, _ = workflow
    table = _case(root, monkeypatch)
    pair = table["samples"]["003"]
    path = Path(table["csv_path"])
    header, first = path.read_text().splitlines()[:2]
    path.write_text(header + ",rotation_group\n" + first + ",Cu-top\n")
    obs = {}
    for role, xml in (("slab_adsorbate", pair["adsorbed"]), ("clean_slab", pair["clean"]),
                      ("isolated_adsorbate", table["isolated"])):
        folder = root / role
        folder.mkdir()
        hashes = {}
        for file in ("POSCAR", "CONTCAR", "vasprun.xml", "OUTCAR"):
            blob = (root / xml["path"]).read_bytes() if file == "vasprun.xml" else file.encode()
            (folder / file).write_bytes(blob)
            hashes[file] = sha256(blob).hexdigest()
        obs[role] = dict(
            output_directory=str(folder), task_id=xml["task_id"], counts=[1, 1] if role == "slab_adsorbate" else [1],
            geometry_evidence="static", parser_blockers=["authorized_execution_evidence_required"],
            poscar_sha256=hashes.pop("POSCAR"), contcar_sha256=hashes.pop("CONTCAR"), output_sha256=hashes,
        )
    review = root / "review.json"
    review.write_text(json.dumps(dict(
        status="review", tool="vasp_real_adsorption_qualify", reference_review_only=True, observations=obs,
        method_review=dict(blockers=[]), clean_geometry_transfer=dict(status="not_declared"),
        missing_for_absolute=[], supplied_without_energy=[],
        declared_basis=dict(method_profile_ref="PE", reference_state_ref="H", structure_package_ref="Cu",
                            isolated_reference_units=1),
        covered_partition=dict(status="declared_rows_only", substrate_indices_1based=[1], remaining_atoms={"H": 1}),
    )))
    item = dict(receipt_path=str(review), expected_file_sha256=sha256(review.read_bytes()).hexdigest(),
                atoms_1based=[2], facet="111", site_label="top", coverage_ml=.25)
    query = dict(operation="adsorption_table_v1", reference_mode="frozen_slab", features=table["features"],
                 csv_path=str(path), expected_file_sha256=sha256(path.read_bytes()).hexdigest(),
                 species=["H"], reviewed_samples={"003": item})
    handoff = ml(query)["receipt"]
    assert "rows" not in handoff and "regression_request" not in handoff
    prepared = handoff["static_request"]
    assert prepared["samples"]["003"]["clean"]["source_sha256"] == pair["clean"]["source_sha256"]
    assert ml(prepared)["receipt"]["rows"][0]["delta_e_ev"] == -3
    item["atoms_1based"] = [1]
    assert "reviewed_atom_partition_mismatch" in ml(query)["message"]
    item["atoms_1based"] = [2]
    (root / "clean_slab" / "OUTCAR").write_text("changed")
    assert "source_hash_mismatch" in ml(query)["message"]


def test_same_clean_slab_on_equivalent_mesh_is_not_a_new_group(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, _, _ = workflow
    request = _case(root, monkeypatch)
    pair = deepcopy(request["samples"]["003"])
    for role, before, after in (
        ("clean", 'param="Gamma"', 'param="Monkhorst-Pack"'),
        ("adsorbed", ".5 .5 .5", ".3 .5 .5"),
    ):
        pin = pair[role]
        path = root / ("second-" + pin["path"])
        path.write_text((root / pin["path"]).read_text().replace(before, after))
        pin.update(task_id="second-" + pin["task_id"], path=path.name, source_sha256=sha256(path.read_bytes()).hexdigest())
    request["samples"]["004"] = pair
    table = Path(request["csv_path"])
    table.write_text(table.read_text() + "004,second-Cu-H,alias,second-parent,1.2,angstrom\n")
    request["expected_file_sha256"] = sha256(table.read_bytes()).hexdigest()
    assert "cross_group_geometry:clean" in ml(request)["message"]
    table.write_text(table.read_text().replace("alias,second-parent", "Cu,base-Cu"))
    request["expected_file_sha256"] = sha256(table.read_bytes()).hexdigest()
    report = ml(request)["receipt"]
    assert report["independent_groups"] == 4 and len(report["regression_request"]["rows"]) == 5
    support = report["substrate_audit"]["element_holdout"]
    assert support["status"] == "insufficient"
    assert support["sample_groups"]["Cu"] == [["003", "004"]]
    assert support["missing_groups_by_element"] == {"Cu": 1, "Fe": 1, "Co": 1, "Ni": 1}
    assert any("rotation_group" in reason for reason in support["issues"])
    assert report["descriptor_table"]["feature_collisions"] == []
    table.write_text(table.read_text().replace("1.2,angstrom", "1.09,angstrom"))
    request["expected_file_sha256"] = sha256(table.read_bytes()).hexdigest()
    collided = ml(request)["receipt"]
    assert collided["descriptor_table"]["feature_collisions"] == [
        dict(sample_ids=["003", "004"], structure_fingerprints=2, distinct_labels=1,
             label_range_ev_per_cell=[-3.0, -3.0])
    ]
    assert collided["independent_groups"] == 4
