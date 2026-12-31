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
