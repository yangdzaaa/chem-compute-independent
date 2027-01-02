"""Cross-species labels keep substrate identity and separate gas references."""

import json
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import fmean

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
            complete = deepcopy(data)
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
    # The full O export changes its CSV hash and order. Keep prior observations
    # byte-for-byte and pass only the open (substrate, layer) with its plan key.
    def pinned(name, payload):
        path = root / (name + ".json")
        path.write_text(json.dumps(payload))
        return dict(receipt_path=str(path), expected_file_sha256=sha256(path.read_bytes()).hexdigest())

    first = dict(request, studies={k: pins[k] for k in "CO"}, objectives={"O": "minimize"},
                 completion=dict(budget=dict(total=2, spent=0, reserved=0, cost_unit="tasks"),
                                 max_parents=1, layer_costs={"O": 2}))
    start = ml(ml(first)["receipt"]["sparse_request"])
    follow = dict(first, previous_panel=pinned("previous", start))
    pending = ml(follow)["receipt"]
    assert pending["completion_return"]["pending"] == [dict(sample_id="Co-b", layer="O")]
    assert pending["sparse_request"] is None

    def refresh(name):
        out = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=complete))
        return ml(dict(follow, studies=dict(first["studies"], O=pinned(name, out))))

    delta = refresh("complete")["receipt"]["sparse_request"]
    row, = delta["layers"][0]["observations"]
    assert row["sample_id"] == "Co-b" and row["completion_key"]
    restored = ml(delta)["receipt"]
    assert restored["completion"]["status"] == "budget_exhausted" and not restored["needs_labels"]
    assert all(r in restored["layers"]["O"]["observations"] for r in start["receipt"]["layers"]["O"]["observations"])
    complete["dos_batch"]["samples"][0]["task_id"] += "-changed"
    assert "prior_observation_changed" in refresh("changed")["message"]
    # Same elemental adsorbate, two different heights, no ML descriptors needed.
    assert "requires_same_stoichiometry" in ml(dict(
        request, covered_cell_contrast=dict(left="O", right="N"),
    ))["message"]
    folder = root / "higher"
    folder.mkdir()

    offsets = {"Fe": .25, "Ni": -.13, "Co": .004, "Cu": -.35}

    def higher_xml(symbols, energy, density):
        return xml(symbols, energy + (offsets[symbols[0]] if "C" in symbols else 0), density)

    higher = _replicated_metal_inputs(folder, "C", fixture.inputs, higher_xml)
    higher["dos_batch"]["samples"].reverse()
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
    assert delta["rows"]["Fe"]["lower"] == "C:a" and delta["rows"]["Ni"]["lower"] == "C:b"
    # O lacks Co-b. Only the seven complete triples are eligible. Co has
    # one unresolved sign, which is retained as a real (nonzero) numeric target.
    paired = ml(dict(pair, descriptors=["O"], studies=dict(pair["studies"], O=pins["O"]),
                     covered_cell_contrast=dict(pair["covered_cell_contrast"], degeneracy_ev=.01)))
    comparison = paired["receipt"]["covered_cell_contrast"]
    assert comparison["rows"]["Co"]["lower"] is None
    assert comparison["missing_descriptors"] == ["Co-b"]
    fitted = ml(comparison["regression_request"])["receipt"]
    assert fitted["label_context"]["reference"] == "synthetic:covered_cell:C:a-C:b"
    assert fitted["group_validation"]["groups"] == 4
    predictions = fitted["predictions"]
    assert len(predictions) == 7
    for row in predictions:
        assert row["label"] == pytest.approx(-offsets[row["element"]])
        train = [p for p in predictions if p["element"] != row["element"]]
        assert all(p["fold"] != row["fold"] for p in train)
        assert row["nearest_sample_id"] in {p["sample_id"] for p in train}
        assert row["training_mean_prediction"] == pytest.approx(fmean(p["label"] for p in train))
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


def test_covered_pair_source_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    pin = import_module("servers.ml_adsorption_panel")._covered_pair_pin
    terms = {"NOH": dict(source_sha256="a" * 64, label=-1.0), "NHO": dict(source_sha256="b" * 64, label=-2.0)}
    totals = {"NOH": -14.0, "NHO": -15.0}
    clean = "c" * 64
    original = pin(terms, totals, clean, "NOH", "NHO")
    terms["NHO"]["label"] = -1.0  # Changed isolated reference; covered calculations unchanged.
    assert pin(terms, totals, clean, "NOH", "NHO") == original
    assert pin(terms, totals, clean, "NHO", "NOH") != original
    assert pin(terms, totals, "e" * 64, "NOH", "NHO") != original
    terms["NOH"]["source_sha256"] = "d" * 64
    assert pin(terms, totals, clean, "NOH", "NHO") != original
