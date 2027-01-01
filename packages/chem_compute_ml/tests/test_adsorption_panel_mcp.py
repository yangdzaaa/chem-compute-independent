"""Cross-species labels keep substrate identity and separate gas references."""

import json
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke
from packages.chem_compute_ml.tests.test_feature_explanation_mcp import _replicated_metal_inputs


def test_adsorption_panel_by_surface(workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch) -> None:
    root, ml, _, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    fixture = import_module("test_electronic_adsorption")
    # The original one-atom fixture uses identical energies for every species.
    # Vary C so the descriptor is not an exact copy of the target.
    def xml(symbols, energy, density):
        return fixture.xml(symbols, energy + (0.1 * density**2 if "C" in symbols else 0), density)

    pins = {}
    for species in "CON":
        folder = root / species
        folder.mkdir()
        data = _replicated_metal_inputs(folder, species, fixture.inputs, xml)
        if species == "O":
            data["dos_batch"]["samples"] = [row for row in reversed(data["dos_batch"]["samples"]) if row["id"] != "2-b"]
            del data["dataset"]["files"]["2-b"]
        out = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=data))
        path = root / (species + ".json")
        path.write_text(json.dumps(out))
        pins[species] = dict(receipt_path=str(path), expected_file_sha256=sha256(path.read_bytes()).hexdigest())
    facets = {m + suffix: f for m in ("Fe", "Co", "Ni", "Cu") for suffix, f in (("", "111"), ("-b", "100"))}
    request = dict(operation="adsorption_panel_v1", studies=pins, descriptors=["C"], seed=7, facets=facets,
                   objectives=dict(O="minimize", N="minimize"), evidence_kind="synthetic")
    response = ml(request)
    assert not response["training_executed"] and "receipt" in response, str(response)[:500]
    result = response["receipt"]
    assert len({study["reference"] for study in result["studies"].values()}) == 3
    missing, = result["missing"]
    assert missing["sample_id"] == "Co-b" and missing["missing_layers"] == ["O"]
    assert missing["reaction_context"]["facet"] == "100"
    assert "O" in result["observations"]["Co"] and "O" not in result["observations"]["Co-b"]
    assert "species_or_source_mismatch" in ml(dict(request, studies=dict(pins, O=pins["N"])))["message"]
    single = ml(dict(request, studies={k: pins[k] for k in "CO"}, objectives={"O": "minimize"}))["receipt"]
    response = ml(single["sparse_request"])
    assert "receipt" in response, str(response)[:500]
    fit = response["receipt"]
    assert fit["fitted_layers"] == ["O"]
    assert fit["needs_labels"] == [dict(sample_id="Co-b", missing_layers=["O"])]
    assert len(set(fit["folds"].values())) == 4
    assert all(fit["folds"][m] == fit["folds"][m + "-b"] for m in ("Co", "Ni", "Cu", "Fe"))
    # Same elemental adsorbate, two different heights, no ML descriptors needed.
    assert "requires_same_stoichiometry" in ml(dict(
        request, covered_cell_contrast=dict(left="O", right="N"),
    ))["message"]
    folder = root / "higher"
    folder.mkdir()

    def higher_xml(symbols, energy, density):
        return xml(symbols, energy + 0.25, density) if "C" in symbols else xml(symbols, energy, density)

    higher = _replicated_metal_inputs(folder, "C", fixture.inputs, higher_xml)
    for sample in higher["dos_batch"]["samples"]:
        for name in (sample["path"], sample["evidence"]["structure"]["path"]):
            file = folder / name
            file.write_text(file.read_text().replace(" .5 .5", " .5 .6"))
        sample["source_sha256"] = sha256((folder / sample["path"]).read_bytes()).hexdigest()
        sample["task_id"] += "-higher"
    out = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=higher))
    path = root / "higher.json"
    path.write_text(json.dumps(out))
    pin = dict(receipt_path=str(path), expected_file_sha256=sha256(path.read_bytes()).hexdigest())
    pair = dict(request, studies={"C:a": pins["C"], "C:b": pin}, descriptors=[],
                objectives={"C:a": "minimize", "C:b": "minimize"},
                covered_cell_contrast=dict(left="C:a", right="C:b"))
    response = ml(pair)
    assert response.get("receipt"), str(response)[:500]
    assert response["receipt"]["sparse_request"] is None
    delta = response["receipt"]["covered_cell_contrast"]
    assert delta["shared_isolated_reference"] and len(delta["rows"]) == 8
    assert all(row["delta_ev"] == pytest.approx(-.25) and row["lower"] == "C:a" for row in delta["rows"].values())
    # Swap references between two facets of the same metal. Each study
    # separately still has a one-to-one clean reference and balanced atoms.
    files = data["dataset"]["files"]
    a, b = files["2"]["energy"], files["2-b"]["energy"]
    a["clean"], b["clean"] = b["clean"], a["clean"]
    changed = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=data))
    assert changed["status"] == "ok"
    path = root / "swapped.json"
    path.write_text(json.dumps(changed))
    pin = dict(receipt_path=str(path), expected_file_sha256=sha256(path.read_bytes()).hexdigest())
    assert "surface_mismatch" in ml(dict(request, studies=dict(pins, N=pin)))["message"]
    pins["O"]["expected_file_sha256"] = "0" * 64
    assert "file_digest_mismatch" in ml(request)["message"]


def test_adsorption_isomer_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    contact = import_module("servers.ml_adsorption_panel")._hydrogen_contact
    # H across a periodic boundary, identical atom order in both isomers.
    obs = dict(sample_id="test", atoms=[2, 3, 4])
    source = dict(symbols=["Fe", "N", "O", "H"],
                  lattice_angstrom=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
                  fractional=[[0, 0, 0], [.5, .9, .5], [.8, .9, .5], [.8, .15, .5]])
    assert contact("NOH", obs, source, obs, 1.2)["contact"] == "O"
    with pytest.raises(ValueError, match="contact_mismatch"):
        contact("NHO", obs, source, obs, 1.2)
    source["fractional"][-1][0] = .5
    assert contact("NHO", obs, source, obs, 1.2)["contact"] == "N"
    with pytest.raises(ValueError, match="contact_mismatch"):
        contact("NHO", obs, source, obs, 2.0)
