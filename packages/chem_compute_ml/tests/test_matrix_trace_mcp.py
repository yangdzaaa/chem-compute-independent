"""Synthetic XML + POSCAR → electronic descriptors → grouped ML via compute stdio."""

import csv
import hashlib
import io
import json
from importlib import import_module
from pathlib import Path

import pytest
from chem_compute_core.runtime_support import JsonDict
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


def test_structure_aliases_cannot_define_independent_groups(
    workflow: tuple[Path, Invoke, Invoke, Invoke], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ml, render, _ = workflow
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
    inputs = render(args)
    train = _training(inputs)
    labels = train["labels"]
    response = ml(train)
    fit = response["receipt"]
    rows = fit["request"]["rows"]
    assert len(rows) == 4
    assert rows[0]["structure_sha256"] == rows[3]["structure_sha256"] == hashlib.sha256(
        (root / "1.pos").read_bytes()
    ).hexdigest()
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
        batches.append(render(args))
        origins.append(dict(workdir=str(folder), samples=samples))

    query = dict(operation="predict_grouped_v1", artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"],
                 feature_matrices=[b["feature_matrix"] for b in batches], datasets=[b["dataset"] for b in batches],
                 acquisition=dict(rows=candidates, count=2, manual_sample_ids=["B2", "A1"], budget=2,
                                  cost_unit="job", diversity_weight=0.2, outside="explore"))
    plan = ml(query)["receipt"]["acquisition"]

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
