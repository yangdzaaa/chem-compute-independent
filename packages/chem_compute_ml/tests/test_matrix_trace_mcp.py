"""Synthetic XML + POSCAR → electronic descriptors → grouped ML via compute stdio."""

import csv
import hashlib
import io
import json
from importlib import import_module
from pathlib import Path

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_acquisition_continuation import (
    workflow as workflow,
)
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke


def _training(inputs: JsonDict) -> JsonDict:
    labels = [
        dict(sample_id=s["id"], source_sha256=s["source_sha256"], task_id=s["task_id"],
             material_id=s["id"], parent_id=inputs["dataset"]["sample_metadata"][s["id"]]["parent_id"],
             rotation_group=s["id"], label=3.0 * int(s["id"]))
        for s in inputs["feature_matrix"]["provenance"]
    ]
    return dict(operation="matrix_regression_v1", export_model=True, seed=9, trees=8, folds=3,
                 labels=labels, target=dict(name="gap", unit="eV", source="synthetic"), **inputs)


def _sparse(inputs: JsonDict) -> JsonDict:
    subjects = []
    layers = []
    for row in _training(inputs)["labels"]:
        row.pop("label")
        subjects.append(dict(row, split="test" if row["sample_id"] == "1" else "train"))
    for key in ("fast", "slow"):
        observations = [
            dict(sample_id=sid, label=float(sid) + (0.05 if key == "fast" else 0),
                 label_evidence=dict(kind="dft", method=key, artifact_sha256=digest([key, sid]),
                                     unit="eV", observation_id=key + sid))
            for sid in ("4", "3", "2", "1") if sid != "1" or key != "slow"
        ]
        layers.append(dict(key=key, target=dict(name="binding", source="fixture", unit="eV"),
                           settings_hash=key, reference="gas", fidelity=key, observations=observations))
    layers[1]["paired_baseline"] = "fast"
    return dict(operation="sparse_multiobjective_v1", subjects=subjects, layers=layers, trees=4,
                objectives=dict(fast="minimize", slow="minimize"), seed=3, export_model=True)


def test_structure_aliases_cannot_define_independent_groups(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, _, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    args = synthetic.inputs(root)
    del args["dataset"]["study"]
    for spec in args["dataset"]["files"].values():
        del spec["energy"]
    # Alternate electronic calculation of the first geometry under a new task.
    (root / "4.pos").write_bytes((root / "1.pos").read_bytes())
    source = root / "4.xml"
    source.write_text(synthetic.xml(["Fe", "H"], -16, 4))
    args["dos_batch"]["samples"][-1]["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    electronic = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))
    inputs = {k: electronic[k] for k in ("feature_matrix", "dataset")}
    train = _training(inputs)
    labels = train["labels"]
    response = ml(train)
    fit = response["receipt"]
    rows = fit["request"]["rows"]
    assert len(rows) == 4
    assert rows[0]["structure_sha256"] == rows[3]["structure_sha256"] == hashlib.sha256(
        (root / "1.pos").read_bytes()
    ).hexdigest()
    # An exported DOS column joined to a separate label CSV must keep
    # the same aliases together, even in reverse descriptor order.
    saved_electronic = root / "electronic.json"
    saved_electronic.write_text(json.dumps(electronic))
    sparse = _sparse(inputs)
    assert "leakage" in ml(dict(sparse, **inputs))["message"]
    pin = dict(receipt_path=str(saved_electronic), expected_file_sha256=hashlib.sha256(saved_electronic.read_bytes()).hexdigest())
    assert "leakage" in ml(dict(sparse, feature_matrix=pin))["message"]
    sparse["subjects"][0]["split"] = "train"
    sparse["completion"] = dict(
        budget=dict(cost_unit="credits", total=10, spent=0, reserved=0),
        layer_costs=dict(fast=1, slow=5), max_parents=2,
    )
    panel = ml(dict(sparse, feature_matrix=pin))["receipt"]
    assert panel["completion"]["same_structure_review"] == {"1": {"slow": ["4"]}}
    assert not panel["completion"]["selected"]
    assert panel["receipt_sha256"] == digest({k: v for k, v in panel.items() if k != "receipt_sha256"})
    assert panel["folds"]["1"] == panel["folds"]["4"]
    assert len(set(panel["structure_groups"].values())) == 3
    assert panel["layers"]["fast"]["count"] == 4
    assert panel["layers"]["slow"]["observed_pairs"]["train"]["count"] == 3
    assert panel["needs_labels"] == [dict(sample_id="1", missing_layers=["slow"])]
    feature = "dos.cell.total.unpolarized.states"
    view = ml(dict(operation="electronic_table_v1", receipt_path=str(saved_electronic),
                   expected_file_sha256=hashlib.sha256(saved_electronic.read_bytes()).hexdigest(),
                   samples=["4", "3", "2", "1"], features=[feature]))["receipt"]
    descriptor = root / "dos.csv"
    descriptor.write_bytes(view["export"]["content"].encode())
    primary = root / "labels.csv"
    primary.write_text("sample_id,material_id,parent_id,gap,gap_unit\n" + "".join(
        f"{r['sample_id']},{r['material_id']},{r['parent_id']},{r['label']},eV\n" for r in rows
    ))
    joined = ml(dict(
        operation="grouped_regression_v1", folds=3, trees=8, seed=9, target=train["target"],
        features=[dict(view["features"][0], name="vasp_states")],
        rows=dict(csv_path=str(primary), expected_file_sha256=hashlib.sha256(primary.read_bytes()).hexdigest(),
                  descriptor_tables=[dict(csv_path=str(descriptor), expected_file_sha256=view["export"]["sha256"],
                                          source="dos", columns={"vasp_states": feature})]),
    ))
    assert "receipt" in joined, str(joined)[:500]
    predictions = {r["sample_id"]: r for r in joined["receipt"]["predictions"]}
    assert predictions["1"]["group"] == predictions["4"]["group"]
    assert len({p["group"] for p in predictions.values()}) == 3
    points = {row["sample_id"]: row for row in fit["predictions"]}
    assert len({p["group"] for p in points.values()}) == 3
    assert points["1"]["fold"] == points["4"]["fold"]
    assert points["1"]["label"] != points["4"]["label"]
    path = root / "fit.json"
    path.write_text(json.dumps(fit))
    saved = dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    parity = ml(dict(operation="grouped_parity_v1", scope="out_of_fold", **saved, export_format="csv",
                     linear_feature=fit["request"]["features"][0]["name"]))["receipt"]
    table = list(csv.DictReader(io.StringIO(parity["export"]["content"])))
    assert len(table) == 4 and parity["overall"]["linear"]["groups"] == 3
    # Explicit parent names such as Fe are not element metadata.
    assert parity["transfer"]["element_rows"] == dict(seen=0, unseen=0, unknown=4)
    for record in table:
        origin = rows[int(record["request_index"])]
        for field in ("sample_id", "task_id", "source_sha256", "structure_sha256"):
            assert record[field] == origin[field]
    altered = inputs["dataset"]["sample_metadata"]["1"]
    altered["parent_id"] = labels[0]["parent_id"] = "edited"
    assert "1:parent_id" in ml(train)["message"]
    altered["parent_id"] = labels[0]["parent_id"] = "Fe"
    assert "structure_sha256" in ml(dict(train, leave_out_by="parent_id", folds=4))["message"]
    for row, split in zip(labels, ["train", "train", "calibration", "test"], strict=True):
        row.update(split=split, element="Fe", species="H")
    assert "leakage" in ml(dict(train, coverage=0.8))["message"]


def test_reopen_and_distinguish_observation_replay_from_geometry_overlap(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, render, _ = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    args = synthetic.inputs(root)
    files = args["dataset"]["files"]
    del args["dataset"]["study"]
    for spec in files.values():
        del spec["energy"]
    inputs = render(args)
    train = _training(inputs)
    labels = train["labels"]
    fit = ml(train)["receipt"]
    path = root / "ref.json"
    path.write_text(json.dumps(fit))
    saved = dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    query = dict(operation="predict_grouped_v1", artifact=saved, expected_sha256=fit["artifact_sha256"])
    assert ml(dict(query, **inputs))["receipt"]["predictions"] == fit["export_check"]
    samples = args["dos_batch"]["samples"]
    samples[0]["task_id"] = "different"
    changed = ml(dict(query, **render(args)))
    # Fe re-exports the same XML with a trailing newline; Ag has different
    # electronic records for the same structure. Do not merge their labels.
    candidates = []
    for sample, metal in zip(samples, ["Fe", "Ag", "Ag", "Au"], strict=True):
        old = sample["id"]
        spec = files.pop(old)
        key = "new" + old
        files[key] = spec
        pos = root / sample["evidence"]["structure"]["path"]
        pos.write_text(pos.read_text().replace(spec["adsorption"]["parent_id"], metal))
        spec["adsorption"].update(parent_id=key, substrate_id=key)
        source = root / (key + ".xml")
        if old == "1":
            source.write_bytes((root / "1.xml").read_bytes() + b"\n")
        else:
            source.write_text(synthetic.xml([metal, "H"], -20 - int(old), 5 + int(old)))
        sample.update(id=key, task_id="task-" + key, path=source.name,
                      source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        candidates.append(dict(sample_id=key, parent_id=key, material_id=key, rotation_group=key,
                               species="H", cost=1))
    pool = render(args)
    acquire = dict(rows=candidates, count=4, diversity_weight=0.5, budget=4, cost_unit="job", outside="explore")
    result = ml(dict(query, **pool, acquisition=acquire))["receipt"]
    selected = {r["sample_id"] for r in result["acquisition"]["selected"]}
    assert len(selected) == 4  # No reference or settings: overlap is not proof of a repeated job.
    review = result["acquisition"]["electronic_review"]
    assert review["known_structures"] == {"new1": "unknown_label_conditions"}
    assert "replay_input_drift" in changed["message"]
    links = {r["sample_id"]: r["structure_sha256"] for r in result["input_links"]}
    assert links["new2"] == links["new3"]
    assert [r["seen_structure"] for r in result["domain"]] == [True, False, False, False]
    assert all(r["structure_sha256"] == links[r["sample_id"]] for r in result["acquisition"]["selected"])
    assert not result["reopened_training"]["refitted"]
    # Reassigning a parent only in the convenience metadata cannot override
    # the original electronic observations, even without an acquisition.
    metadata = pool["dataset"]["sample_metadata"]["new1"]
    metadata["parent_id"] = "edited"
    assert "new1:parent_id" in ml(dict(query, **pool))["message"]
    metadata["parent_id"] = "new1"
    for label in labels:
        label.update(reference="gap-v1", settings_hash="synthetic-state-A")
    explicit = ml(train)["receipt"]
    query.update(artifact=explicit["artifact"], expected_sha256=explicit["artifact_sha256"])
    verified = ml(dict(query, **pool, acquisition=acquire))["receipt"]
    plan = verified["acquisition"]
    assert plan["electronic_review"]["known_structures"] == {"new1": "same_observation_and_purpose"}
    assert {row["sample_id"] for row in plan["selected"]} == {"new2", "new3", "new4"}
    assert len(verified["predictions"]) == 4 and plan["cost"] == 3
    source = root / "new1.xml"
    source.write_text(synthetic.xml(["Fe", "H"], -20, 5))
    samples[0]["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    altered = render(args)
    revised = ml(dict(query, **altered, acquisition=acquire))["receipt"]["acquisition"]
    assert revised["cost"] == 4
    assert revised["electronic_review"]["known_structures"] == {"new1": "different_observation"}

    # A held geometry must stay reserved in the sparse layer even if
    # it has no expensive label at all and no interval was requested.
    panel = ml(dict(_sparse(inputs), **inputs))["receipt"]
    layer = panel["layers"]["slow"]
    assert layer["training_groups"] == 3 and layer["test_count"] == 0
    replay = ml(dict(query, artifact=layer["artifact"], expected_sha256=layer["artifact_sha256"],
                     **altered, acquisition=acquire))["receipt"]["acquisition"]
    assert replay["electronic_review"]["known_structures"] == {"new1": "held_structure"}
    assert replay["excluded"]["held_structure"] == 1 and replay["cost"] == 3

    # Even a different electronic observation does not turn a reserved
    # geometry into independent training evidence.
    for label, split in zip(labels, ("test", "train", "train", "calibration"), strict=True):
        label.update(split=split, element=label["parent_id"], species="H")
    held = ml(dict(train, coverage=0.8, folds=2))["receipt"]
    query.update(artifact=held["artifact"], expected_sha256=held["artifact_sha256"])
    withheld = ml(dict(query, **altered, acquisition=acquire))["receipt"]["acquisition"]
    assert withheld["electronic_review"]["known_structures"] == {"new1": "held_structure"}
    assert withheld["excluded"]["held_structure"] == 1 and withheld["cost"] == 3


def test_two_descriptor_directories_with_identically_named_structures(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, render, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")

    def source(folder: Path) -> JsonDict:
        raw: JsonDict = synthetic.inputs(folder)
        del raw["dataset"]["study"]
        for spec in raw["dataset"]["files"].values():
            del spec["energy"]
        return raw

    fit = ml(_training(render(source(root))))["receipt"]
    candidates, batches, origins = [], [], []
    for index, prefix in enumerate(("A", "B"), start=1):
        folder = root / prefix
        folder.mkdir()
        args = source(folder)
        samples = args["dos_batch"]["samples"]
        files = args["dataset"]["files"]
        for sample in samples:
            slot = sample["id"]
            key = prefix + slot
            spec = files.pop(slot)
            xml = folder / sample["path"]
            metal = spec["adsorption"]["parent_id"]
            xml.write_text(synthetic.xml([metal, "H"], -30 - index, int(slot) + index * 4))
            sample.update(id=key, task_id="job-" + key, source_sha256=hashlib.sha256(xml.read_bytes()).hexdigest())
            spec["adsorption"].update(parent_id=key, substrate_id=key)
            files[key] = spec
            candidates.append(dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key, cost=1))
        batches.append(route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args)))
        origins.append(dict(workdir=str(folder), samples=samples))

    query = dict(operation="predict_grouped_v1", artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"],
                 feature_matrices=[b["feature_matrix"] for b in batches], datasets=[b["dataset"] for b in batches],
                 acquisition=dict(rows=candidates, count=2, manual_sample_ids=["B2", "A1"], budget=2,
                                  cost_unit="job", diversity_weight=0.2, outside="explore"))
    query["cache_policy"] = "use"
    original = ml(query)["receipt"]
    plan = original["acquisition"]
    pins = []
    for origin, result in zip(origins, batches, strict=True):
        path = Path(origin["workdir"]) / "electronic.json"
        path.write_text(json.dumps(result))
        pins.append(dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    query.pop("datasets")
    query["feature_matrices"] = pins
    reopened = ml(query)
    assert not reopened["training_executed"] and not reopened["prediction_executed"]
    assert reopened["receipt"]["predictions"] == original["predictions"]
    assert reopened["receipt"]["acquisition"] == plan
    assert [b["file_sha256"] for b in reopened["receipt"]["reopened_electronic"]["batch_sources"]] == [
        p["expected_file_sha256"] for p in pins
    ]

    def preview(**sources: object) -> JsonDict:
        options = dict(**sources, expected_plan_sha256=plan["plan_sha256"], task_family="static",
                       kpoints=[2, 2, 1], periodic_boundary_flags=[True, True, False])
        result = route(dict(server="ml-train", tool="ml_train_evaluate_predictions",
                            arguments=dict(project_root=str(root), request=query, selection_structures=options)))
        binding: JsonDict = result["receipt"]["selection_structures"]
        return binding

    assert (root / "A/2.pos").read_bytes() == (root / "B/2.pos").read_bytes()
    assert (root / "A/2.xml").read_bytes() != (root / "B/2.xml").read_bytes()
    wrong = preview(workdir=origins[0]["workdir"], samples=origins[0]["samples"] + origins[1]["samples"])
    assert wrong["blocked"] == {"B2": "descriptor_xml_digest_mismatch"}
    assert set(wrong["items"]) == {"A1"}
    passed = preview(**origins[1], additional_sources=[origins[0]])
    assert passed["source_xml_reread"] and not passed["blocked"] and not passed["submission_requested"]
    assert set(passed["items"]) == {"A1", "B2"}
    for key, item in passed["items"].items():
        base = root / key[0]
        binding = item["descriptor_origin"]
        assert binding["workdir"] == str(base)
        assert binding["structure_path"] == key[1] + ".pos" and binding["xml_path"] == key[1] + ".xml"
        assert binding["xml_sha256"] == item["selection"]["source_sha256"]
        assert item["preview_call"]["arguments"]["poscar_path"] == str(base / binding["structure_path"])
        assert not item["preview_call"]["arguments"]["write"]
    blocked = preview(**origins[0], additional_sources=[dict(origins[1], workdir=str(root.parent))])
    assert blocked["blocked"] == {"B2": "invalid_descriptor_workdir"}
    assert set(blocked["items"]) == {"A1"}
    # A cached plan for both batches cannot stand in for a changed second file.
    Path(pins[1]["receipt_path"]).write_text("{}")
    assert "saved_electronic_file_digest_mismatch" in ml(query)["message"]


def test_adsorption_study_cannot_be_spliced_from_another_dos_window(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, render, _ = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    folder = root / "study-windows"
    folder.mkdir()
    args = synthetic.inputs(folder)
    name = "dos.cell.total.unpolarized.near_fermi_states"
    args["dataset"]["study"]["features"] = [name]
    source = render(args)
    request = dict(operation="matrix_regression_v1", seed=7, folds=2, trees=4, **source)
    assert ml(request)["status"] == "ok"
    args["dos_batch"]["near_fermi_ev"] = 0.5
    wider = render(args)
    study = wider["adsorption_study"]
    assert study["ml_handoff"] == source["adsorption_study"]["ml_handoff"]
    assert study["sha256"] != source["adsorption_study"]["sha256"]
    mixed = ml(dict(request, adsorption_study=study))
    assert mixed["status"] == "BLOCK", str(mixed)[:300]
    assert "adsorption_feature_mismatch" in mixed["message"]
    assert not mixed["training_executed"]
    assert ml(dict(request, **wider))["status"] == "ok"
    study["feature_units"][name] = study["associations"][0]["unit"] = "eV"
    assert "adsorption_feature_unit_mismatch" in ml(dict(request, **wider))["message"]


def test_saved_electronic_result_preserves_study_and_model_without_manual_copying(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, _, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    folder = root / "saved-electronic"
    folder.mkdir()
    args = synthetic.inputs(folder)
    output = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))
    assert output["status"] == "ok", str(output)[:200]
    path = folder / "full.json"

    def save(payload: JsonDict) -> JsonDict:
        path.write_text(json.dumps(payload))
        return dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    settings = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="saved-electronic",
        reference="workflows.md",
    )["request"]
    settings.pop("feature_matrix")
    inline = dict(settings, **{k: output[k] for k in ("feature_matrix", "dataset", "adsorption_study")})
    source = save(output)
    request = dict(settings, feature_matrix=source)
    assert len(json.dumps(request)) * 10 < len(json.dumps(inline))
    response = ml(request)
    assert response["status"] == "ok", str(response)[:320]
    fit = response["receipt"]
    assert fit["reopened_electronic"]["labels_from_study"]
    assert fit["reopened_electronic"]["file_sha256"] == source["expected_file_sha256"]
    reference = ml(inline)["receipt"]
    for field in ("request", "request_sha256", "matrix", "predictions", "artifact_sha256"):
        assert fit[field] == reference[field]
    query = dict(operation="predict_grouped_v1", feature_matrix=source, artifact=fit["artifact"],
                 expected_sha256=fit["artifact_sha256"])
    replay = ml(query)["receipt"]
    assert replay["predictions"] == fit["export_check"]
    assert not replay["reopened_electronic"]["labels_from_study"]
    assert replay["input_links"] == ml(dict(query, feature_matrix=output["feature_matrix"],
                                             dataset=output["dataset"]))["receipt"]["input_links"]
    rows = [dict(sample_id=r["sample_id"], material_id=r["material_id"], parent_id=r["parent_id"],
                 rotation_group=r["rotation_group"], cost=1) for r in fit["request"]["rows"]]
    plan = dict(count=1, rows=rows, budget=1, cost_unit="job", diversity_weight=.2, outside="explore")
    assert "saved_adsorption_study_not_blind_pool" in ml(dict(query, acquisition=plan))["message"]
    path.write_text(path.read_text() + "\n")
    assert "saved_electronic_file_digest_mismatch" in ml(request)["message"]
    partial = save(dict(output, status="partial"))
    assert "requires_complete_electronic_result" in ml(dict(request, feature_matrix=partial))["message"]
    envelope = save(dict(result=output, result_status="ok"))
    assert ml(dict(query, feature_matrix=envelope))["receipt"]["predictions"] == replay["predictions"]
    assert "ml_dataset_source_path_invalid" in ml(dict(request, feature_matrix=dict(
        source, receipt_path=str(root.parent / "full.json"),
    )))["blockers"]
    output["adsorption_study"]["observations"][0]["terms_ev"][0] += 1
    altered = save(output)
    assert "adsorption_evidence_mismatch" in ml(dict(request, feature_matrix=altered))["message"]


def test_project_saved_partial_observations_with_zero_and_missing_values(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ml, _, route = workflow
    root = project / "partial-table"
    root.mkdir()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    args = import_module("test_electronic_survey").density_inputs(root)
    del args["dataset"]["study"]

    def render() -> JsonDict:
        return route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))

    path = root / "result.json"
    bader, center = "metal.bader_net", "dos.metal.s.unpolarized.center_ev"
    settings = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="electronic-table",
    )["request"]

    def save(result: JsonDict) -> JsonDict:
        path.write_text(json.dumps(result))
        return dict(settings, receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    full = render()
    assert full["status"] == "ok"
    response = ml(save(full))
    assert "receipt" in response, str(response)[:500]
    assert response["receipt"]["complete_dataset_checked"]
    assert not response["training_executed"] and not response["receipt"]["training_ready"]
    # Independent synthetic model, to verify the ordinary table prediction handoff.
    descriptors = response["receipt"]
    assert descriptors["window_ev"] == args["dos_batch"]["window_ev"]
    row = descriptors["rows"][0]
    assert row["declared_facet"] == "111"
    assert row["cells"][center]["spin"] == "unpolarized"
    assert row["cells"][center]["sites"] == ["metal"]
    # A repacked long-form table can have a valid digest yet a stale atom or spin assignment.
    data = full["dataset"]
    original = data["observations_csv"]
    records = list(csv.reader(io.StringIO(original)))
    for field, replacement in (("atom_indices_1based", "[2]"), ("spin", "down")):
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(records[0])
        for record in records[1:]:
            values = list(record)
            if record[records[0].index("feature")] == center:
                values[records[0].index(field)] = replacement
            writer.writerow(values)
        data.update(observations_csv=stream.getvalue(), observations_sha256=hashlib.sha256(stream.getvalue().encode()).hexdigest())
        assert "dos_site_observation_mismatch" in ml(save(full))["message"]
    fitted = ml(dict(
        operation="grouped_regression_v1", export_model=True, features=descriptors["features"],
        target=dict(name="score", unit="1", source="synthetic"), trees=8, folds=3, seed=1,
        rows=[dict(sample_id=f"t{i}", parent_id=f"p{i}", material_id=f"m{i}",
                   values=[i / 10, i / 5], label=float(i)) for i in range(9)],
    ))
    assert "receipt" in fitted, str(fitted)[:500]
    fit = fitted["receipt"]
    model = root / "model.json"
    model.write_text(json.dumps(fit))
    pool = root / "descriptors.csv"
    pool.write_bytes(descriptors["export"]["content"].encode())
    query = dict(
        operation="predict_grouped_v1", expected_sha256=fit["artifact_sha256"], features=descriptors["features"],
        artifact=dict(receipt_path=str(model), expected_file_sha256=hashlib.sha256(model.read_bytes()).hexdigest()),
        candidates=dict(csv_path=str(pool), target=fit["request"]["target"],
                        expected_file_sha256=descriptors["export"]["sha256"]),
    )
    predicted = ml(query)
    assert "receipt" in predicted, str(predicted)[:500]
    assert [row["sample_id"] for row in predicted["receipt"]["predictions"]] == settings["samples"]
    (root / "2/ACF.dat").unlink()
    (root / "3.xml").unlink()
    result = render()
    assert result["status"] == "partial" and result["dataset"]["csv"] is None
    request = save(dict(result_status="partial", result=result))
    (root / "1.xml").unlink()  # Inspection must not reopen the calculation.
    response = ml(request)
    assert "receipt" in response, str(response)[:500]
    table = response["receipt"]
    assert table["source_status"] == "partial" and not table["complete_dataset_checked"]
    assert not table["original_calculation_files_reread"] and not table["training_ready"]
    assert table["missing_count"] == 3
    output = table["export"]
    assert output["sha256"] == hashlib.sha256(output["content"].encode()).hexdigest()
    rows = list(csv.DictReader(io.StringIO(output["content"])))
    assert [r["sample_id"] for r in rows] == settings["samples"]
    assert list(rows[0])[5:7] == [bader, center]
    assert all(r["status"] == "partial" and r[bader+"_unit"] == "e" and r[center+"_unit"] == "eV" for r in rows)
    assert float(rows[0][bader]) == .5 and float(rows[1][center]) == 0
    assert rows[1][bader] == "" and rows[1][bader+"_missing_reason"] == "file_missing_or_oversized"
    assert rows[2][bader] == rows[2][center] == "" and rows[2][bader+"_missing_reason"] == "source_unavailable"
    origin = table["rows"][0]
    assert origin["task_id"] == "task4"
    assert origin["cells"][bader]["source_sha256"] == hashlib.sha256((root/"4/ACF.dat").read_bytes()).hexdigest()
    assert origin["cells"][bader]["atoms"] == [1]
    single = ml(dict(request, samples=["4"], features=[center]))["receipt"]
    assert not single["missing_count"] and single["source_status"] == "partial"
    assert not single["complete_dataset_checked"]
    intact = ml(dict(request, samples=["4"]))["receipt"]["export"]
    pool.write_bytes(intact["content"].encode())
    query["candidates"]["expected_file_sha256"] = intact["sha256"]
    blocked = ml(query)
    assert "grouped_csv_ineligible:unverified:line_2" in blocked["message"]
    assert "receipt" not in blocked
    # Relabelling a partial export "ok" cannot stand in for method evidence.
    assert ",partial," in intact["content"]
    pool.write_bytes(intact["content"].replace(",partial,", ",ok,").encode())
    query["candidates"]["expected_file_sha256"] = hashlib.sha256(pool.read_bytes()).hexdigest()
    assert f"grouped_csv_missing_column:{center}_recipe_sha256" in ml(query)["message"]
    for options in (dict(samples=["1", "1"]), dict(features=["invented"])):
        assert "unknown_or_duplicate" in ml(dict(request, **options))["message"]
    result["dataset"]["rows"][0][center] = 22
    assert "observation_mismatch" in ml(save(result))["message"]
    assert "file_digest_mismatch" in ml(request)["message"]


def test_saved_charge_and_spin_are_separate_inspection_channels(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xml.etree.ElementTree as ET

    project, ml, _, route = workflow
    root = project / "spin-table"
    root.mkdir()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    args = import_module("test_electronic_survey").density_inputs(root)
    cfg = args["dataset"]
    cfg.pop("study")
    cfg.pop("dos_windows")
    cfg.update(components=["chgdiff", "spin_chgdiff"], grid_profiles=True)
    charge, spin = "metal.chgdiff", "metal.spin_chgdiff"

    def project_saved() -> JsonDict:
        result = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))
        path = root / "saved.json"
        path.write_text(json.dumps(result))
        report = ml(dict(
            operation="electronic_table_v1", receipt_path=str(path),
            expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), samples=["1"], features=[charge, spin],
        ))
        assert "receipt" in report, str(report)[:500]
        assert not report["receipt"]["complete_dataset_checked"]
        table: JsonDict = report["receipt"]
        return table

    partial = project_saved()
    cells = partial["rows"][0]["cells"]
    assert cells[charge]["value"] == pytest.approx(1 / 64)
    assert cells[spin]["value"] is None and cells[spin]["missing_reason"] == "collinear_spin_required"

    # Give every synthetic XML a second collinear channel and all three
    # density files matching magnetization blocks, separate from the charge.
    for sample in args["dos_batch"]["samples"]:
        path = root / sample["path"]
        xml = ET.fromstring(path.read_bytes())
        flag = xml.find(".//parameters/i[@name='ISPIN']")
        assert flag is not None
        flag.text = "2"
        for section in xml.findall(".//dos/total/array/set") + xml.findall(".//dos/partial/array/set/set"):
            channel = ET.fromstring(ET.tostring(section[0]))
            channel.set("comment", "spin 2")
            section.append(channel)
        path.write_bytes(ET.tostring(xml))
        sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name, values in (("slab", "1 1 1 1 1 1 1 1"), ("hydrogen", "0 0 0 0 0 0 0 0"),
                             ("CHGCAR", "3 1 3 1 3 1 3 1")):
            file = root / sample["id"] / name
            total = file.read_text().replace("1 1 1\n8\n", "2 2 2\n8 8 8 8 8 8 8 8\n")
            file.write_text(total + "\n2 2 2\n" + values + "\n")
    conflict = project_saved()
    assert conflict["source_status"] == "partial"
    assert "1:magnetic_state_conflict" in conflict["source_blockers"]
    # Separate grid-only inspection, without claiming a particular magnetic order.
    for spec in cfg["files"].values():
        del spec["context"]
    observed = project_saved()
    assert observed["source_status"] == "ok", observed["source_blockers"]
    assert observed["missing_count"] == 0
    grid = observed["rows"][0]["density_sources"]["spin_chgdiff"]
    assert grid["grid"] == [2, 2, 2] and grid["spin_convention"] == "collinear_up_minus_down"
    assert grid["companion_hashes"] == {
        name: hashlib.sha256((root/"1"/name).read_bytes()).hexdigest() for name in ("CHGCAR", "slab", "hydrogen")
    }
    (record,) = list(csv.DictReader(io.StringIO(observed["export"]["content"])))
    assert float(record[charge]) == pytest.approx(1 / 64)
    assert float(record[spin]) == pytest.approx(2 / 64)
    assert record[spin+"_unit"] == "mu_B/angstrom^3" and record["status"] == "unverified"


def test_reopen_multiple_studies_and_trace_worst_parent_fold(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, _, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    batches, saved = [], []

    def save(path: Path, data: JsonDict) -> JsonDict:
        path.write_text(json.dumps(data))
        return dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    for run in ("A", "B"):
        folder = root / ("study-" + run)
        folder.mkdir()
        args = synthetic.inputs(folder)
        if run == "B":
            files = args["dataset"]["files"]
            for sample in args["dos_batch"]["samples"]:
                slot = sample["id"]
                spec = files.pop(slot)
                material = spec["energy"]["material_id"]
                xml = folder / sample["path"]
                # A different adsorbate height defeats exact full-structure matching.
                xml.write_text(synthetic.xml([material, "H"], -19 - int(slot), int(slot) + 4).replace(".5 .5 .5", ".5 .5 .61"))
                pos = folder / (slot + ".pos")
                pos.write_text(pos.read_text().replace(".5 .5 .5", ".5 .5 .61"))
                sample.update(id="B" + slot, task_id="second-" + slot, source_sha256=hashlib.sha256(xml.read_bytes()).hexdigest())
                spec["energy"].update(configuration_id="second-" + slot, rotation_group="other-" + slot)
                files[sample["id"]] = spec
        out = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))
        assert out["status"] == "ok", str(out)[:250]
        saved.append(save(folder / "study.json", out))
        batches.append({field: out[field] for field in ("feature_matrix", "dataset", "adsorption_study")})
    settings = dict(operation="matrix_regression_v1", seed=7, folds=2, trees=4, export_model=True)
    inline = dict(settings, **batches[0], additional_batches=[batches[1]])
    ref = ml(inline)
    assert "receipt" in ref, str(ref.get("message"))
    query = dict(settings, feature_matrix=saved[0], additional_batches=[dict(feature_matrix=saved[1])])
    stored = ml(query)
    assert "receipt" in stored, str(stored.get("message"))
    fit = stored["receipt"]
    assert len(json.dumps(query)) * 10 < len(json.dumps(inline))
    assert fit["artifact_sha256"] == ref["receipt"]["artifact_sha256"]
    assert fit["predictions"] == ref["receipt"]["predictions"]
    model = save(root / "study-model.json", stored)
    out = ml(dict(operation="grouped_parity_v1", scope="out_of_fold", export_format="csv", **model))
    assert not out["training_executed"]
    report = out["receipt"]
    rows = list(csv.DictReader(io.StringIO(report["export"]["content"])))
    assert len(rows) == 8 and report["transfer"]["overlapping_parent_rows"] == 0
    assert len({(r["parent_id"], r["fold"]) for r in rows}) == 4
    worst = report["parent_diagnostics"]["worst_sample"]
    assert worst["absolute_error"] == max(float(r["absolute_error"]) for r in rows)
    for row in rows:
        i = int(row["electronic_batch_1based"]) - 1
        assert row["electronic_receipt_sha256"] == saved[i]["expected_file_sha256"]
        assert row["sample_id"] in batches[i]["feature_matrix"]["samples"]
    assert worst["electronic_receipt_sha256"] == saved[worst["electronic_batch_1based"] - 1]["expected_file_sha256"]

    explain = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="grouped-explanation",
    )["request"]
    explain.update(
        regression=query, regression_receipt=fit, expected_regression_receipt_sha256=digest(fit),
        permutation_repeats=2, cache_policy="use", show_cache_status=True,
    )
    first = ml(explain)
    assert first["training_executed"], str(first.get("message"))
    matched = first["receipt"]["scope_evidence"]
    assert matched["reference_prediction_rows_checked"] == 8 and matched["reference_prediction_status"] == "matched"
    second = ml(dict(explain, regression=inline))
    assert not second["training_executed"] and second["receipt"]["cache_status"] == "hit"
    assert first["receipt"]["analysis_sha256"] == second["receipt"]["analysis_sha256"]
    # Cached analyses cannot excuse swapping a referenced batch.
    replacement = dict(query, additional_batches=[dict(feature_matrix=saved[0])])
    assert "explanation_regression_source_mismatch" in ml(dict(explain, regression=replacement))["message"]
    # Each independently exported study passes on its own. Renaming the
    # second cohort must not turn four shared slabs into eight independent ones.
    for spec in args["dataset"]["files"].values():
        alias = "B" + spec["energy"]["material_id"]
        spec["adsorption"].update(parent_id=alias, substrate_id=alias)
        spec["energy"].update(material_id=alias)
    renamed = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))
    assert renamed["status"] == "ok"
    pinned = save(root / "aliases.json", renamed)
    conflict = ml(dict(query, folds=8, additional_batches=[dict(feature_matrix=pinned)]))
    assert "clean_source_conflict: 1 and B1" in conflict["message"]
    second_path = Path(saved[1]["receipt_path"])
    second_path.write_bytes(second_path.read_bytes() + b" ")
    assert "digest_mismatch" in ml(explain)["message"]


def test_saved_dos_column_cannot_change_energy_window_at_prediction(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ml, _, route = workflow
    root = project / "dos-recipe-transfer"
    root.mkdir()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    args = import_module("test_electronic_adsorption").inputs(root)
    del args["dataset"]["study"]
    for spec in args["dataset"]["files"].values():
        del spec["energy"]
    feature = "dos.cell.total.unpolarized.states"

    def pin(path: Path) -> JsonDict:
        return dict(csv_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def save(path: Path, result: JsonDict) -> JsonDict:
        path.write_text(json.dumps(result))
        return dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def project_dos(samples: list[str], width: float, name: str) -> tuple[JsonDict, JsonDict]:
        args["dos_batch"]["window_ev"] = [-width, width]
        electronic = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))
        snapshot = save(root / "post.json", electronic)
        view = ml(dict(operation="electronic_table_v1", features=[feature], samples=samples, **snapshot))["receipt"]
        path = root / name
        path.write_bytes(view["export"]["content"].encode())
        return dict(**pin(path), columns={"states": feature}, source="dos"), dict(view["features"][0], name="states")

    src, column = project_dos(["3", "1", "2"], 1., "train.csv")
    labels = root / "labels.csv"
    labels.write_text("sample_id,material_id,parent_id,y,y_unit\n1,m1,Fe,1,eV\n2,m2,Co,3,eV\n3,m3,Ni,7,eV\n")
    target = dict(name="y", source="synthetic", unit="eV")
    fit = ml(dict(operation="grouped_regression_v1", features=[column], target=target,
                  rows=dict(**pin(labels), descriptor_tables=[src]), seed=3, folds=3, trees=5,
                  export_model=True))["receipt"]
    primary = root / "candidates.csv"
    primary.write_text("sample_id,parent_id\n4,Cu\n")
    other, fresh = project_dos(["4"], 1., "pool.csv")
    assert fresh == column and other["expected_file_sha256"] != src["expected_file_sha256"]
    pool = dict(**pin(primary), descriptor_tables=[other], target=target)
    query = dict(operation="predict_grouped_v1", artifact=save(root / "fit.json", fit),
                 expected_sha256=fit["artifact_sha256"], features=[column], candidates=pool, cache_policy="use")
    assert ml(query)["receipt"]["domain"][0]["outside_features"] == ["states"]
    assert ml(query)["receipt"]["cache_status"] == "hit"
    altered, changed = project_dos(["4"], .5, "pool.csv")
    assert changed["descriptor_recipe_sha256"] != column["descriptor_recipe_sha256"]
    pool["descriptor_tables"] = [altered]
    for policy in ("use", "bypass"):
        assert "descriptor_recipe_mismatch" in ml(dict(query, cache_policy=policy))["message"]


def test_joint_inputs_bind_observed_species_not_just_equal_dos_values(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, render, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    args = synthetic.inputs(root)
    del args["dataset"]["study"]
    for spec in args["dataset"]["files"].values():
        del spec["energy"]
    sample = args["dos_batch"]["samples"][0]
    pos = root / "1.pos"
    pos.write_text(pos.read_text().replace("Fe", "C"))
    xml = root / "1.xml"
    xml.write_text(synthetic.xml(["C", "H"], -13, 1))
    sample["source_sha256"] = hashlib.sha256(xml.read_bytes()).hexdigest()
    adsorbate = args["dataset"]["files"]["1"]["adsorption"]
    adsorbate.update(parent_id="C", substrate_id="C")
    source = dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args)
    saved_train = route(source)
    original = {key: saved_train[key] for key in ("feature_matrix", "dataset")}
    first = _training(original)
    second = dict(_training(original), target=dict(name="charge", unit="1", source="synthetic"))
    for target in (first, second):
        target.pop("folds")
        target.update(leave_out_by="parent_id")
        for row in target["labels"]:
            row.update(reference=target["target"]["name"], settings_hash=target["target"]["name"] + "-method")
    for row in second["labels"]:
        row["label"] /= 10
    fit: JsonDict = dict(operation="multiobjective_matrix_v1", targets=[first, second])
    adsorbate.update(atoms=[1], species=["C"])
    changed = render(args)
    assert changed["feature_matrix"]["values"] == original["feature_matrix"]["values"]
    wrong = dict(fit, targets=[first, dict(second, **changed)])
    assert "multiobjective_shared_input_mismatch:charge:1:species" in ml(wrong)["message"]
    joined = ml(fit)["receipt"]
    rows = [dict(sample_id=r["sample_id"], material_id=r["material_id"], parent_id=r["parent_id"],
                 rotation_group=r["rotation_group"], cost=1) for r in first["labels"]]
    selection = dict(rows=rows, count=1, budget=2, cost_unit="job", outside="explore", diversity_weight=0.5,
                     objectives=dict(gap=dict(direction="minimize"), charge=dict(direction="maximize")))
    query = dict(operation="predict_multiobjective_v1", selection=selection, bundle=joined["bundle"],
                 expected_bundle_sha256=joined["bundle_sha256"], **original)
    replay = ml(query)["receipt"]["plan"]
    assert replay["excluded"] == {"seen_identity": 4}
    assert replay["cost"] == 0 and replay["selected"] == []

    # Two fresh structures. Keep the first calculation open on charge only.
    files = args["dataset"]["files"]
    samples = args["dos_batch"]["samples"] = args["dos_batch"]["samples"][:2]
    del files["3"], files["4"]
    candidates = []
    for i, (sample, metal) in enumerate(zip(samples, ["Ti", "Mo"], strict=True)):
        key = "b" + str(i)
        spec = files[key] = files.pop(sample["id"])
        spec["adsorption"].update(parent_id=metal, substrate_id=metal, species=["H"], atoms=[2])
        path = root / (key + ".xml")
        path.write_text(synthetic.xml([metal, "H"], -20 - i, 1.2 + i))
        structure = root / (key + ".pos")
        structure.write_text(pos.read_text().replace("C H", metal + " H"))
        sample.update(id=key, task_id="job-" + key, path=path.name,
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      evidence={"structure": {"path": structure.name}})
        candidates.append(dict(sample_id=key, material_id=key, parent_id=metal, rotation_group=key, cost=i + 1))
    saved_pool = route(source)
    pool = {key: saved_pool[key] for key in ("feature_matrix", "dataset")}
    selection.update(rows=candidates, budget=3)
    plan = ml(dict(query, **pool))["receipt"]["plan"]
    choice, = plan["selected"]
    assert choice["sample_id"] == "b0" and plan["cost"] == 1
    identity = {k: choice[k] for k in ("sample_id", "task_id", "source_sha256", "material_id", "parent_id", "rotation_group")}
    first["additional_batches"] = [dict(**pool, labels=[dict(first["labels"][0], **identity, label=2.15)])]
    fit["feedback"] = dict(plan=plan, expected_plan_sha256=plan["plan_sha256"], next_round={},
                           new_batches={"gap": 1}, outcomes={"charge": [dict(sample_id="b0", status="running")]})
    updated = ml(fit)["receipt"]
    handoff = updated["next_round"]
    assert handoff["remaining_budget"] == 2
    assert handoff["open_by_plan"][plan["plan_sha256"]] == {"charge": {"running": ["b0"]}}
    assert updated["bundle"]["models"]["charge"] == joined["bundle"]["models"]["charge"]

    _check_joint_sources(root, ml, saved_train, saved_pool, fit, query, plan, identity)

    # Re-export under a different task, parent alias and XML byte digest.
    files["copy"] = files.pop("b0")
    files["copy"]["adsorption"].update(parent_id="titanium", substrate_id="titanium")
    alias = root / "copy.xml"
    alias.write_bytes((root / "b0.xml").read_bytes() + b"\n")
    samples[0].update(id="copy", task_id="new-task", path=alias.name,
                      source_sha256=hashlib.sha256(alias.read_bytes()).hexdigest())
    candidates[0].update(sample_id="copy", material_id="copy", parent_id="titanium", rotation_group="copy")
    query.update(bundle=updated["bundle"], expected_bundle_sha256=updated["bundle_sha256"])
    selection["budget"] = handoff["remaining_budget"]
    fresh = ml(dict(query, **render(args)))["receipt"]["plan"]
    assert fresh["excluded"] == {"partial_observation_and_purpose": 1}
    assert fresh["electronic_review"]["partial_targets"]["copy"] == dict(
        electronic_observation_sha256=choice["electronic_observation_sha256"], labelled=["gap"], unconfirmed=["charge"],
    )
    assert fresh["random_baseline"]["selected"] == ["b1"]
    assert [row["sample_id"] for row in fresh["selected"]] == ["b1"]


def _check_joint_sources(
    root: Path, ml: Invoke, original: JsonDict, pool: JsonDict, fit: JsonDict, query: JsonDict,
    plan: JsonDict, identity: JsonDict,
) -> None:
    def pin(name: str, payload: JsonDict) -> JsonDict:
        path = root / name
        path.write_text(json.dumps(payload))
        return dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    train = pin("joint-training.json", original)
    incoming = pin("joint-pool.json", pool)
    predicted = dict(query, feature_matrix=incoming)
    predicted.pop("dataset")
    assert ml(predicted)["receipt"]["plan"] == plan
    study = pin("joint-study.json", dict(pool, adsorption_study={"sha256": "a" * 64}))
    assert "not_blind_pool" in ml(dict(predicted, feature_matrix=study))["message"]
    first, second = fit["targets"]
    labels = [dict(second["labels"][0], **identity, label=0.12)]
    second = dict(second, additional_batches=[dict(feature_matrix=pool["feature_matrix"], dataset=pool["dataset"],
                                                   labels=labels)])
    both = dict(fit, targets=[first, second], feedback=dict(
        fit["feedback"], new_batches={"gap": 1, "charge": 1}, outcomes={},
    ))
    inline = ml(both)["receipt"]
    saved = []
    for target in both["targets"]:
        copy = dict(target, feature_matrix=train, additional_batches=[
            dict(feature_matrix=incoming, labels=target["additional_batches"][0]["labels"]),
        ])
        copy.pop("dataset")
        saved.append(copy)
    request = dict(both, targets=saved)
    trained = ml(request)
    replay = trained["receipt"].copy()
    audit = replay.pop("reopened_electronic")["targets"]
    assert set(audit) == {"gap", "charge"}
    assert replay == inline and replay["next_round"]["remaining_budget"] == 2
    for source in audit.values():
        assert source["file_sha256"] == train["expected_file_sha256"]
        assert source["batch_sources"][1]["file_sha256"] == incoming["expected_file_sha256"]

    # Pinned retraining result and original descriptor pool: no forest
    # retransmission or second fit. Even a warm call must reread the file.
    joint = pin("updated-joint.json", trained)
    next_query = dict(predicted, bundle=joint, expected_bundle_sha256=replay["bundle_sha256"],
                      selection=dict(replay["next_round"]["parameters"], rows=query["selection"]["rows"]))
    reference = ml(dict(next_query, bundle=replay["bundle"]))["receipt"]
    next_query.update(cache_policy="use", expected_plan_sha256=reference["plan"]["plan_sha256"])
    checked = ml(next_query)
    assert checked["prediction_executed"] and not checked["training_executed"]
    receipt = checked["receipt"]
    assert receipt["reopened_training"]["file_sha256"] == joint["expected_file_sha256"]
    assert receipt["plan"] == reference["plan"]
    warm = ml(next_query)
    assert not warm["prediction_executed"] and warm["receipt"]["cache_status"] == "hit"
    assert warm["receipt"]["plan"] == reference["plan"]
    assert "saved_joint_bundle_mismatch" in ml(dict(next_query, expected_bundle_sha256=plan["artifact_sha256"]))["message"]
    trained["receipt"]["targets"]["gap"]["unit"] = "Ha"
    drift = pin("updated-joint.json", trained)
    assert "file_digest_mismatch" in ml(next_query)["message"]
    assert "target_summary_mismatch:gap" in ml(dict(next_query, bundle=drift))["message"]

    # An equal file digest on a different path must not borrow the first target's validation.
    twin = pin("joint-twin.json", pool)
    saved[1]["additional_batches"][0]["feature_matrix"] = twin
    Path(twin["receipt_path"]).write_bytes(b"{}")
    assert "saved_electronic_file_digest_mismatch" in ml(request)["message"]


def test_saved_electronic_matrix_binds_task_and_parent_without_retyping(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, _, route = workflow
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    synthetic = import_module("test_electronic_adsorption")
    args = synthetic.inputs(root)
    del args["dataset"]["study"]
    for spec in args["dataset"]["files"].values():
        del spec["energy"]
    result = route(dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args))
    path = root / "electronic-matrix.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    training = _training(dict(feature_matrix=result["feature_matrix"], dataset=result["dataset"]))
    training.pop("dataset")
    training["feature_matrix"] = dict(
        receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    explicit = ml(training)["receipt"]
    labels = training["labels"]
    labels.reverse()
    for label in labels:
        del label["task_id"]
    response = ml(training)
    assert response["status"] != "BLOCK", response.get("message")
    assert response["receipt"]["request"]["rows"] == explicit["request"]["rows"]
    for label in labels:
        del label["parent_id"]
    joined = ml(training)["receipt"]
    assert joined["request"]["rows"] == explicit["request"]["rows"]
    assert joined["export_check"] == explicit["export_check"]
    assert joined["predictions"] == explicit["predictions"]
    dos_only = ml(dict(training, feature_matrix=result["feature_matrix"]))
    assert "matrix_label_requires_parent_id:1" in dos_only["message"]
    labels[0]["task_id"] = "task3"
    assert "parent_or_task_mismatch:4" in ml(training)["message"]
    del labels[0]["task_id"]
    labels[0]["parent_id"] = "other"
    assert "parent_or_task_mismatch:4" in ml(training)["message"]
    del labels[0]["parent_id"]
    labels[0]["source_sha256"] = labels[1]["source_sha256"]
    assert "label_source_mismatch:4" in ml(training)["message"]
