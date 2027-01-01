"""Verify training scope and small-sample decision evidence across grouped RF exports."""

import copy
from pathlib import Path

import pytest
from chem_compute_ml.grouped_regression import grouped_regression
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.portable_forest import predict
from packages.chem_compute_ml.tests.test_streaming_candidates import (
    by_class,
    candidate,
    screen,
    training,
    write_pool,
)


@pytest.fixture(scope="module")
def model():
    return grouped_regression(by_class())


def numeric(artifact, **options):
    return predict(
        dict(
            operation="predict_grouped_v1",
            artifact=artifact,
            expected_sha256=digest(artifact),
            features=artifact["features"],
            candidates=[dict(sample_id="fresh", values=[3])],
            **options,
        )
    )


def cohort():
    return [
        candidate("a") | dict(parent_id="pref1", material_class="ox"),
        candidate("b") | dict(material_class="carbide"),
        candidate("c") | dict(material_class="ox"),
    ]


def bind(tmp_path, artifact, rows=None):
    data = dict(artifact=artifact, artifact_sha256=digest(artifact))
    return write_pool(tmp_path, rows or cohort(), data)


@pytest.mark.parametrize(
    "field",
    [
        "parent_id",
        "rotation_group",
        "material_id",
        "task_id",
        "source_sha256",
        "sample_id",
        "short",
        "held",
        "axis",
        "partitions",
    ],
)
def test_rehashed_training_scope_is_not_a_new_valid_model(tmp_path, model, field):
    artifact = copy.deepcopy(model["artifact"])
    if field == "held":
        artifact["held_out_categories"] = ["metal", "other"]
    elif field == "axis":
        artifact["leave_out_by"] = "parent_id"
        artifact["held_out_categories"] = ["pref8", "pref12"]
    elif field == "short":
        artifact["seen"]["parent_id"] = ["unrelated"]
    elif field == "partitions":
        version = artifact["dataset_version"]
        version["partitions"]["test"]["sha256"] = "f" * 64
        version["sha256"] = digest(version["partitions"])
    else:
        keys = artifact["seen"][field]
        keys[0] = "0" * 64 if field == "source_sha256" else "0"
    raw = bind(tmp_path, artifact)
    with pytest.raises(ValueError, match="group_scope"):
        screen(raw)
    assert not list(Path(raw["checkpoint_dir"]).iterdir())
    with pytest.raises(ValueError, match="group_scope"):
        numeric(artifact, cache_policy="use")


def test_legacy_replay_is_not_eligibility_evidence(tmp_path, model):
    old = copy.deepcopy(model["artifact"])
    old["dataset_version"].pop("group_scope_sha256", None)
    old.pop("group_identity_complete", None)
    assert numeric(old)["predictions"] == numeric(model["artifact"])["predictions"]
    with pytest.raises(ValueError, match="group_scope_unverified"):
        screen(bind(tmp_path, old))


@pytest.mark.parametrize("marker", ["\u200b", "\u2060", "\ufeff", "\ufe0f", "\u00ad"])
def test_invisible_labels_cannot_restore_an_excluded_family(tmp_path, model, marker):
    rows = cohort()
    rows[1]["material_class"] += marker
    rows.extend(
        [
            candidate("linked") | dict(material_class="ox", parent_id="pb"),
            candidate("other") | dict(material_class="Carbide"),
        ]
    )
    result = screen(bind(tmp_path, model["artifact"], rows), batch_size=1)
    assert [p["sample_id"] for p in result["top"]] == ["c", "other"]
    assert result["excluded_component_ids"] == 3
    bad = by_class()
    bad["rows"][0]["material_class"] += marker
    with pytest.raises(ValueError, match="require material_class"):
        grouped_regression(bad)


def test_original_training_pin_checked_even_for_cached_rank(tmp_path, model):
    raw = bind(tmp_path, model["artifact"])
    ok = screen(raw)
    assert [r["sample_id"] for r in ok["top"]] == ["c"]
    raw["models"][0]["expected_group_scope_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="group_scope_pin_mismatch"):
        screen(raw)
    raw["models"][0]["expected_group_scope_sha256"] = model["dataset_version"]["group_scope_sha256"]
    assert screen(raw)["new_batches"] == 0


def test_missing_single_rotation_in_cv_export_is_not_hidden_by_remaining_rows(tmp_path):
    fit = training()
    fit.pop("coverage")
    for row in fit["rows"]:
        row.pop("split")
    fit["rows"][3].pop("rotation_group")
    result = grouped_regression(fit)
    assert numeric(result["artifact"])["predictions"]
    with pytest.raises(ValueError, match="incomplete_model_identities"):
        screen(bind(tmp_path, result["artifact"]))


def test_versions_rechecked_on_prediction_cache_hit(monkeypatch, model):
    import chem_compute_ml.portable_forest as forest
    from chem_compute_ml.regression_cache import RegressionCache

    monkeypatch.setattr(forest, "_CACHE", RegressionCache())
    assert numeric(model["artifact"], cache_policy="use")["cache_status"] == "miss"
    assert numeric(model["artifact"], cache_policy="use")["cache_status"] == "hit"
    monkeypatch.setattr(forest, "versions", lambda: {"sklearn": "different"})
    with pytest.raises(ValueError, match="dependency_version_mismatch"):
        numeric(model["artifact"], cache_policy="use")


def test_concurrent_resume_with_different_batches(tmp_path, model, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress
    from threading import Barrier, BrokenBarrierError

    import chem_compute_ml.streaming_candidates as stream

    rows = [candidate(f"c{i:04}") | {"material_class": "ox"} for i in range(1004)]
    rows[-1].update(material_class="hyd", rotation_group=rows[0]["rotation_group"])
    raw = bind(tmp_path, model["artifact"], rows)
    assert screen(raw, max_batches=1)["processed_rows"] == 2
    ready = Barrier(2)
    score = stream._score
    # Force overlap in the first uncommitted block when writers can enter together.
    overlap = Barrier(2, timeout=0.5)

    def slow(models, records):
        if records[0].sample_id == "c0002":
            with suppress(BrokenBarrierError):  # A serialized writer sees no rival.
                overlap.wait()
        return score(models, records)

    monkeypatch.setattr(stream, "_score", slow)

    def resume(size):
        ready.wait(timeout=5)
        return screen(raw, batch_size=size)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(resume, [63, 200])
    assert a["ranking_file_sha256"] == b["ranking_file_sha256"]
    assert a["eligible_count"] == b["eligible_count"] == 1002
    assert a["top"][0]["sample_id"] == "c0001"
    assert min(a["new_batches"], b["new_batches"]) == 0
    assert screen(raw)["new_batches"] == 0


def test_recomputed_internal_hash_must_still_match_original_training_pin(tmp_path, model):
    from chem_compute_ml.grouped_regression import group_scope_digest

    changed = copy.deepcopy(model["artifact"])
    changed["seen"]["parent_id"].remove("pref1")
    version = changed["dataset_version"]
    version["group_scope_sha256"] = group_scope_digest(version["partitions"], changed)
    raw = bind(tmp_path, changed)
    raw["models"][0]["expected_group_scope_sha256"] = model["dataset_version"]["group_scope_sha256"]
    with pytest.raises(ValueError, match="group_scope_pin_mismatch"):
        screen(raw)
    assert not list(Path(raw["checkpoint_dir"]).iterdir())


@pytest.mark.parametrize("field", ["material_id", "parent_id", "rotation_group"])
def test_invisible_group_cannot_bypass_default_split(field):
    data = training()
    data["rows"][12][field] = data["rows"][0][field] + "\u200b"
    with pytest.raises(ValueError, match="invalid_group_identity"):
        grouped_regression(data)


def test_single_component_cannot_validate_itself_and_single_test_is_descriptive():
    data = training()
    for row in data["rows"]:
        if row["split"] != "train":
            row["rotation_group"] = row["split"]
    fit = grouped_regression(data)
    assert fit["calibration"]["calibration_groups"] == 1
    assert fit["test_group_validation"]["status"] == "single_group_descriptive_only"
    assert not fit["generalization_verified"]
    data["coverage"] = 0.95
    fit = grouped_regression(data)
    assert fit["calibration"]["status"] == "insufficient_calibration_groups"
    assert "radius" not in fit["artifact"]["calibration"]
    for row in data["rows"][:8]:
        row["parent_id"] = "one"
    with pytest.raises(ValueError, match="insufficient_independent_material_parent_groups"):
        grouped_regression(data)


def test_group_verdict_survives_replay_and_paging(tmp_path):
    data = by_class()
    for i, row in enumerate(data["rows"]):
        row["label"] = float(i == 0)
    fit = grouped_regression(data)
    assert fit["group_validation"]["model_driven_expansion"] == "stop_baseline_not_improved"
    artifact = fit["artifact"]
    assert numeric(artifact)["model_driven_expansion"] == "stop_baseline_not_improved"
    raw = bind(tmp_path, artifact)
    result = screen(raw)
    assert result["group_scope_sha256"] == fit["dataset_version"]["group_scope_sha256"]
    assert result["model_driven_expansion"] == "stop_baseline_not_improved"
    assert result["qualification_ceiling"] == "screening_only"
    assert screen(raw)["ranking_file_sha256"] == result["ranking_file_sha256"]


def test_real_shared_parent_is_not_treated_as_truncated_training(tmp_path):
    data = by_class()
    for row in data["rows"][:3]:
        row["parent_id"] = "family"
    result = grouped_regression(data)
    assert len(result["artifact"]["seen"]["parent_id"]) == 14
    pool = cohort()
    pool[0]["parent_id"] = "family"
    kept = screen(bind(tmp_path, result["artifact"], pool))
    assert [r["sample_id"] for r in kept["top"]] == ["c"]


def test_busy_directory_preserves_checkpoint_and_releases_after_close(tmp_path, model, monkeypatch):
    import os
    from types import SimpleNamespace

    import chem_compute_ml.streaming_candidates as stream

    fcntl = pytest.importorskip("fcntl")
    raw = bind(tmp_path, model["artifact"])
    folder = Path(raw["checkpoint_dir"])
    assert screen(raw, max_batches=1)["processed_rows"] == 2
    before = {p: p.read_bytes() for p in folder.iterdir()}
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with monkeypatch.context() as patch:
            patch.setattr(stream, "time", SimpleNamespace(monotonic=iter([0, 6]).__next__))
            with pytest.raises(ValueError, match="stream_checkpoint_busy"):
                screen(raw)
        assert {p: p.read_bytes() for p in folder.iterdir()} == before
    finally:
        os.close(fd)
    assert screen(raw)["reused_rows"] == 2


def test_unequal_groups_fold_local_neighbors_and_baseline():
    fit = training()
    fit.pop("coverage")
    fit.update(
        folds=3, candidates=[dict(sample_id=k, values=[v]) for k, v in [("lo", 0), ("hi", 12)]]
    )
    for i, row in enumerate(fit["rows"]):
        row.pop("split")
        if i < 8:
            row.update(parent_id="one")
        row["label"] = 0 if i != 15 else -100
    result = grouped_regression(fit)
    validation = result["group_validation"]
    folds = {}
    errors = {}
    baseline = {}
    for row in result["predictions"]:
        group = row["group"]
        assert folds.setdefault(group, row["fold"]) == row["fold"]
        errors.setdefault(group, []).append(abs(row["label"] - row["prediction"]))
        baseline.setdefault(group, []).append(abs(row["label"] - row["baseline_prediction"]))
        train = [int(r["sample_id"][3:]) for r in result["predictions"] if r["fold"] != row["fold"]]
        i = int(row["sample_id"][3:])
        distance = min(abs(i - j) for j in train) / (max(train) - min(train))
        assert row["nearest_train_distance"] == pytest.approx(distance)
        assert row["nearest_train_similarity"] == pytest.approx(1 / (1 + distance))
    assert len(errors) == validation["groups"] == 9
    for key, values in [("group_mae", errors), ("baseline_group_mae", baseline)]:
        assert validation[key] == pytest.approx(sum(sum(v) / len(v) for v in values.values()) / 9)
    assert validation["group_mae"] != pytest.approx(result["metrics"]["mae"])
    assert validation["group_mae"] >= validation["baseline_group_mae"]
    assert validation["model_driven_expansion"] == "stop_baseline_not_improved"
    assert validation["candidate_stability"]["maximize"]["folds"] == 3
    assert validation["candidate_stability"]["maximize"]["status"] == "all_tied"
    assert validation["candidate_stability"]["maximize"]["modal_fraction"] is None
    assert result["generalization_verified"] is False


def test_candidate_stability_uses_unique_fold_winners_without_holdout_labels():
    data = training()
    data["candidates"] = [dict(sample_id="high", values=[7]), dict(sample_id="low", values=[0])]
    fit = grouped_regression(data)
    for row in data["rows"][8:]:
        row["label"] += 100
    data["candidates"].reverse()
    repeated = grouped_regression(data)
    assert repeated["group_validation"] == fit["group_validation"]
    winners = fit["group_validation"]["candidate_stability"]
    for direction, name in [("maximize", "high"), ("minimize", "low")]:
        assert winners[direction]["modal_sample_id"] == name
        assert winners[direction]["modal_fraction"] == 1.0
        assert winners[direction]["tied_folds"] == 0


@pytest.mark.parametrize("coverage", [0.5, 0.99])
def test_renamed_test_neighbor_uses_only_training_rows_and_selected_columns(coverage):
    request = training()
    request.update(coverage=coverage, select_k=1)
    request["features"].append(dict(name="unused", source="toy", unit="1"))
    for i, row in enumerate(request["rows"]):
        row["values"].append(i % 2)
    # Distinct IDs and families. A closer calibration point is not training support.
    request["rows"][8]["values"] = [6.99999, -200]
    request["rows"][12]["values"] = [6.99999, -200]
    result = grouped_regression(request)
    closest = result["test_neighbor_review"]
    assert result["selected_features"] == ["volume"]
    assert (closest["test_sample_id"], closest["train_sample_id"]) == ("ref12", "ref7")
    assert closest["distance"] == pytest.approx(1e-5 / 7)
    tests = result["calibration"].get("tests", result.get("test_predictions"))
    assert tests[0]["nearest_train_sample_id"] == "ref7"
    assert tests[0]["nearest_train_similarity"] == pytest.approx(1 / (1 + 1e-5 / 7))
    assert result["test_group_validation"]["groups"] == 4 and not result["generalization_verified"]
