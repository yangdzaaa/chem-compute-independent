"""Regression checks for family isolation across screening and label feedback."""

import hashlib
import json
import subprocess
from copy import deepcopy
from io import StringIO
from pathlib import Path

import pytest
from ase.io import read
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.mlp_aimd import _disagreement_scores, _event_candidates, relabel_extxyz
from chem_compute_ml.mlp_fitting_data import MlpError
from chem_compute_ml.mlp_workflow import AimdEventRef
from packages.chem_compute_ml.tests.test_local_mlip_integrity import batch as batch
from packages.chem_compute_ml.tests.test_local_models import local_models as local_models
from packages.chem_compute_ml.tests.test_matrix_regression import electronic_case
from packages.chem_compute_ml.tests.test_mlp_workflow import STATE, _aimd_digest, _geom, _manifest
from packages.chem_compute_ml.tests.test_regression_chain import call as call
from packages.chem_compute_ml.tests.test_regression_chain import matrix, training

from chem_compute_ml import local_runtime, local_worker, mlp_fitting


def test_explanation_recovers_rotation_from_dataset_even_without_context(call):
    raw = electronic_case()
    data = json.loads((Path(__file__).parent / "fixtures/electronic_f25371c2.json").read_bytes())
    for label in raw["labels"]:
        label.update(task_id="task-" + label["sample_id"], reference="relative", settings_hash="pbe")
    raw.update(dataset=data, export_model=True)
    fit = call(raw)["receipt"]
    # Distinct source and task identifiers, with the original feature order and units.
    pool = deepcopy(raw["feature_matrix"])
    extra = deepcopy(data)
    for entry in pool["provenance"]:
        original, old_sha = entry["id"], entry["source_sha256"]
        new = "new" + original
        entry.update(id=new, task_id="job" + new, source_sha256=digest(new))
        for key in ("sources", "source_checks", "sample_metadata"):
            extra[key][new] = extra[key].pop(original)
        extra["sources"][new].update(task_id="job" + new, source_sha256=digest(new))
        extra["sample_metadata"][new].update(task_id="job" + new, rotation_group="rot-" + new)
        for source in (pool, extra):
            source["samples"][source["samples"].index(original)] = new
        for record, key, sha in [
            (extra, "csv", "sha256"), (extra, "observations_csv", "observations_sha256"),
            (pool["ml_export"], "csv", "sha256"),
        ]:
            record[key] = record[key].replace(
                f"{original},task-{original},", f"{new},job{new},"
            ).replace(old_sha, digest(new))
            record[sha] = hashlib.sha256(record[key].encode()).hexdigest()
    query = dict(
        operation="feature_explanation_v1", regression=raw, scope="training",
        regression_receipt=fit, expected_regression_receipt_sha256=digest(fit),
        expected_artifact_sha256=fit["artifact_sha256"], replay_model=True,
        candidate_explanation=dict(feature_matrices=[pool], datasets=[extra]),
        permutation_repeats=0, ablate=False, bootstrap_repeats=0,
    )
    assert call(query)["status"] == "ok"
    extra["sample_metadata"]["new1"]["rotation_group"] = "1"
    rejected = call(query)
    assert rejected["status"] == "BLOCK"
    assert "candidate_overlaps_regression_evidence: new1" in rejected["message"]
    extra["sample_metadata"]["new1"]["rotation_group"] = "  "
    assert "candidate_context_source_mismatch: new1:rotation_group" in call(query)["message"]
    extra["sample_metadata"]["new1"]["rotation_group"] = "rot-new1"
    query["candidate_explanation"]["contexts"] = {
        "new1": dict(
            material_id="new", parent_id="p1", rotation_group="different", composition="FeO",
            species="O", coverage_ml=0.25, reference="relative", settings_hash="pbe",
        )
    }
    conflict = call(query)
    assert "candidate_context_source_mismatch: new1:rotation_group" in conflict["message"]
    query["candidate_explanation"]["contexts"]["new1"]["rotation_group"] = "rot-new1"
    accepted = call(query)["receipt"]["portable_replay"]["candidates"]
    assert accepted["records"][0]["source"]["rotation_group"] == "rot-new1"


@pytest.mark.parametrize("failure", ["stale_pin", "timeout", "unconfirmed"])
def test_joint_frame_budget_only_releases_confirmed_unstarted_worker(
    local_models, monkeypatch, failure,
):
    from ase import Atoms
    from ase.io import write

    source = local_models / "Cu.extxyz"
    write(source, [Atoms("Cu", positions=[[0, 0, i]], cell=[6]*3, pbc=True) for i in range(4)])
    refs = ["chgnet-0.3.0", "chgnet-r2scan"]
    pins = {k: hashlib.sha256(("local checkpoint " + k).encode()).hexdigest() for k in refs}
    if failure == "stale_pin":
        pins[refs[0]] = "0" * 64
    calls = []

    def worker(command, **options):
        payload = json.loads(options["input_text"])
        calls.append((payload["weight_ref"], payload["max_new_frames"]))
        if payload["weight_ref"] == refs[0]:
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, options["timeout"])
            raise OSError("no receipt")
        result = dict(status="budget_exhausted", new_frames=payload["max_new_frames"])
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(local_runtime, "run_local_process", worker)
    scored = local_runtime.local_score_many(dict(
        structure=str(source), weight_refs=refs, expected_weight_sha256=pins,
        checkpoint=True, all_frames=True, dry_run=False, max_new_frames_total=4,
    ))
    first, second = scored["models"]
    assert first["status"] == "failed" and second["status"] == "partial"
    if failure == "stale_pin":
        assert first["blockers"] == ["selected_weight_fingerprint_mismatch"]
        assert first["process_started"] is False
        assert calls == [(refs[1], 4)]
        assert first["budget_charged_frames"] == 0
    else:
        assert calls == [(refs[0], 2), (refs[1], 2)]
        assert first["budget_charged_frames"] == 2
    assert scored["frame_budget"] == {"limit": 4, "charged": 4, "remaining": 0}


@pytest.mark.parametrize("value", [False, 10**400, "missing-offset", "missing-time", "wrong-type"])
def test_aimd_event_invalid_relative_time_is_not_a_zero_time_trigger(value):
    report = _manifest([2.3])
    report["status"] = "ok"
    frame = report["frames"][0]
    frame.update(step=1, time_fs=1.0, pair_event={"time_fs": 1.0, "relative_time_fs": value})
    if value == "missing-offset":
        del frame["pair_event"]["relative_time_fs"]
    elif value == "missing-time":
        del frame["time_fs"]
    elif value == "wrong-type":
        frame["pair_event"] = True
    binding = AimdEventRef(
        parent_id="one", trajectory_id="one", electronic_state=STATE,
        selection={"path": "pair.json", "sha256": "a" * 64},
    )
    with pytest.raises(MlpError, match="aimd_event_context_required"):
        _event_candidates([(binding, report)])
    frame.update(time_fs=1.0, pair_event={"time_fs": 1.0, "relative_time_fs": 0.0})
    event, = _event_candidates([(binding, report)])
    assert event["frame_id"] == frame["frame_id"]


def test_relabel_export_preserves_event_identity_without_inventing_candidate_refs():
    frames = _manifest([2.3, 2.4])["frames"]
    frames[0]["selection_reason"] = "aimd_event_window"
    frames[1]["source"]["candidate_ref"] = "mlp-md.run.22"
    frames[1]["frame_id"] = _aimd_digest({k: frames[1][k] for k in ("geometry", "source")})
    rows = read(StringIO(relabel_extxyz(frames)), ":", format="extxyz")
    assert [row.info["aimd_frame_id"] for row in rows] == [f["frame_id"] for f in frames]
    assert "candidate_ref" not in rows[0].info
    assert rows[1].info["candidate_ref"] == "mlp-md.run.22"
    for row, frame in zip(rows, frames, strict=True):
        assert row.info["label_status"] == "unlabeled" and row.calc is None
        assert row.positions.tolist() == frame["geometry"]["positions_angstrom"]


def test_additional_batch_binds_labels_to_sources_and_preserves_group_partitions(call):
    request = training()
    extra = matrix(12, 2, offset=12)
    labels = [
        dict(
            request["labels"][0], sample_id=src["id"], task_id=src["task_id"],
            source_sha256=src["source_sha256"], label=float(i), material_id=src["id"],
            parent_id="new-parent", rotation_group=src["id"],
        )
        for i, src in enumerate(extra["provenance"])
    ]
    request["additional_batches"] = [dict(feature_matrix=extra, labels=labels[::-1])]
    for field, changed, error in [
        ("sample_id", "other", "matrix_label_id_mismatch"),
        ("task_id", labels[1]["task_id"], "label_task_mismatch"),
        ("source_sha256", labels[1]["source_sha256"], "label_source_mismatch"),
        ("parent_id", "s8", "spans element categories"),
    ]:
        broken = deepcopy(request)
        broken["additional_batches"][0]["labels"][1][field] = changed
        result = call(broken)
        assert result["status"] == "BLOCK" and error in result["message"]
    receipt = call(request)["receipt"]
    rows = receipt["request"]["rows"][-2:]
    assert [row["sample_id"] for row in rows] == extra["samples"]
    assert [row["values"] for row in rows] == extra["values"]
    assert [row["label"] for row in rows] == [0.0, 1.0]


@pytest.mark.parametrize("risk", ["held_out_element", "seen_parent"])
def test_incomplete_candidate_still_protects_connected_family(call, risk):
    artifact = call(training())["receipt"]
    pool = matrix(12, 7, offset=12)
    rows = [
        dict(
            sample_id=key, parent_id=key, rotation_group=key, material_id=key,
            cost=1, element="Fe", species="O",
        )
        for key in pool["samples"]
    ]
    rows[0].update(material_id="unknown", rotation_group="first")
    if risk == "held_out_element":
        rows[0]["element"] = "Cu"
    else:
        rows[0]["parent_id"] = "s1"
    rows[1].update(rotation_group="first", parent_id="bridge")
    rows[2].update(parent_id="bridge")
    # A shared missing-value marker is not evidence of a common material.
    rows[3].update(material_id="unknown", parent_id="independent")
    rows[4].update(parent_id="independent")
    request = dict(
        operation="predict_grouped_v1",
        artifact=artifact["artifact"],
        expected_sha256=artifact["artifact_sha256"],
        feature_matrix=pool,
        acquisition=dict(
            rows=rows[::-1], count=7, budget=7, cost_unit="job",
            diversity_weight=0.5, outside="explore",
        ),
    )
    plan = call(request)["receipt"]["acquisition"]
    assert {row["sample_id"] for row in plan["selected"]} == {"s16", "s17", "s18"}
    assert set(plan["random_baseline"]["selected"]) == {"s16", "s17", "s18"}
    assert plan["excluded"] == {"missing_identity": 2, "linked_to_seen_or_holdout_family": 2}


@pytest.mark.parametrize("field", ["energy", "force"])
def test_one_out_of_range_cached_prediction_does_not_discard_other_scores(monkeypatch, field):
    good = dict(energy_ev=-2.1, forces_ev_per_angstrom=[[1, 0, 0], [-1, 0, 0]])
    bad = dict(good)
    if field == "energy":
        bad["energy_ev"] = 10**400
    else:
        bad["forces_ev_per_angstrom"] = [[10**400, 0, 0], [-1, 0, 0]]
    cached = {"a": {"first": bad, "second": good}, "b": {"first": good, "second": good}}
    calls = []

    def score(artifact, sha, geometries):
        calls.append((sha, len(geometries)))
        return dict(
            loads=1, torch_threads=1, load_seconds=0, score_seconds=0,
            records=[dict(status="ok", **good)],
        )

    monkeypatch.setattr(mlp_fitting, "score_mlp_frames", score)
    pool = [
        dict(geometry_sha256=key, geometry=_geom(distance))
        for key, distance in [("first", 2.3), ("second", 2.4)]
    ]
    diagnostics = dict(model_loads=0, predictions_attempted=0, predictions_evaluated=0)
    scores, raw = _disagreement_scores(pool, [({}, "a"), ({}, "b")], diagnostics, cached)
    assert calls == [("a", 1)]
    assert scores == {"first": 0, "second": 0}
    assert raw["a"] == raw["b"] == cached["b"]
    assert diagnostics["invalid_cached_predictions"] == 1
    assert diagnostics["reused_model_frame_predictions"] == 3


@pytest.mark.parametrize("field", ["species", "cell_angstrom", "pbc", "positions_angstrom"])
def test_mismatched_geometry_cannot_seed_false_relaxation_convergence(batch, tmp_path, field):
    score = local_worker._run_payload(batch)["records"][0]
    path, = tmp_path.glob("?" * 64)
    envelope = json.loads(path.read_bytes())
    record = json.loads(envelope["record"])
    changed = record["geometry"][field]
    if field == "species":
        changed[1] = "Ni"
    elif field == "pbc":
        changed[0] = False
    else:
        changed[0][0] += 0.25
    record["forces_ev_per_angstrom"] = [[0, 0, 0], [0, 0, 0]]
    envelope["record"] = json.dumps(record)
    envelope["sha256"] = hashlib.sha256((envelope["key"] + envelope["record"]).encode()).hexdigest()
    path.write_text(json.dumps(envelope))
    result = local_worker._run_payload(dict(batch, optimizer_id="FIRE", max_steps=0))
    first = result["records"][0]
    assert result["rejected_checkpoint_ids"] == ["frame-0"]
    assert not first["initial_score_reused"] and not first["optimizer_converged"]
    assert first["forces_ev_per_angstrom"] == score["forces_ev_per_angstrom"]
    assert first["geometry"] == score["geometry"]
    batch["candidates"][0]["geometry_sha256"] = local_worker._checkpoint_key(score["geometry"])
    bounded = local_worker._run_payload(dict(batch, max_new_frames=0))
    assert bounded["status"] == "budget_exhausted" and not bounded["model_loaded"]
    assert bounded["rejected_checkpoint_ids"] == ["frame-0"]
    assert local_worker._run_payload(batch)["records"][0]["geometry"] == score["geometry"]
