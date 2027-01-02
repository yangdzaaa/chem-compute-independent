"""Explicit exact CSV keys, synthetic transferred scores, no training or inference."""

import csv
import io
import json
import runpy
from pathlib import Path

import pytest

import chem_compute_ml as ml

FIXTURE = runpy.run_path(str(Path(__file__).with_name("test_candidate_predictions.py")))
HELPERS = FIXTURE["HELPERS"]


def case(tmp_path):
    request, payload, submission_case = FIXTURE["candidate_case"](tmp_path)
    pool = Path(request["pool_artifact"]["uri"])
    pool.write_text(
        "candidate_ref,structure_ref,reaction_ref,feature\ncandidate.A,s1,r1,1\ncandidate.B,s-new,r-new,2\n"
    )
    request["pool_artifact"] = HELPERS["_artifact"](
        pool, "pool.fixture.csv", "input", "run.pool.fixture"
    )
    payload["pool_sha256"] = request["pool_artifact"]["sha256"]
    for prediction, row in zip(
        payload["predictions"], csv.DictReader(io.StringIO(pool.read_text())), strict=True
    ):
        prediction["candidate_row_sha256"] = HELPERS["_sha"](row)
    FIXTURE["rewrite_candidates"](request, payload, tmp_path)
    return request, payload, submission_case


def policy():
    return {
        "method_profile_ref": "method.ml.known-label-exclusion.v1",
        "strategy": "exact_csv_key",
        "column_pairs": {
            "structure_group": "structure_ref",
            "reaction_group": "reaction_ref",
            "feature": "feature",
        },
        "source_refs": ["source.synthetic.selection-policy"],
        "max_match_references": 100,
    }


def test_known_highest_score_is_excluded_before_original_ranking(tmp_path):
    request, _, submission_case = case(tmp_path)
    unfiltered, _ = FIXTURE["ranking_request"](request, submission_case)
    assert (
        ml.build_ml_active_learning_bridge(
            ml.MlActiveLearningBridgeRequest.model_validate_json(json.dumps(unfiltered))
        ).ranked_candidate_refs[0]
        == "candidate.A"
    )
    request["known_label_exclusion"] = policy()
    receipt = FIXTURE["import_candidates"](request)
    assert [row.candidate_ref for row in receipt.candidate_scores] == ["candidate.A", "candidate.B"]
    assert [row["candidate_ref"] for row in receipt.benchmark_payload["candidate_scores"]] == [
        "candidate.B"
    ]
    ranking, _ = FIXTURE["ranking_request"](request, submission_case)
    bridge = ml.build_ml_active_learning_bridge(
        ml.MlActiveLearningBridgeRequest.model_validate_json(json.dumps(ranking))
    )
    assert bridge.ranked_candidate_refs == ["candidate.B"]
    assert [p.candidate_ref for p in bridge.campaign_task_proposals] == ["candidate.B"]


def _pool(request, payload, project, rows):
    path = Path(request["pool_artifact"]["uri"])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    request["pool_artifact"] = HELPERS["_artifact"](
        path, "pool.fixture.csv", "input", "run.pool.fixture"
    )
    payload["pool_sha256"] = request["pool_artifact"]["sha256"]
    for prediction, row in zip(payload["predictions"], rows, strict=True):
        prediction["candidate_row_sha256"] = HELPERS["_sha"](row)
    FIXTURE["rewrite_candidates"](request, payload, project)


def _rows(request):
    return list(csv.DictReader(io.StringIO(Path(request["pool_artifact"]["uri"]).read_text())))


def _facts(project):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*") if p.is_file()}


def test_exclusion_records_original_row_proof_and_readonly_recovery(tmp_path):
    request, _, _ = case(tmp_path)
    request["known_label_exclusion"] = policy()
    before = _facts(tmp_path)
    receipt = FIXTURE["import_candidates"](request)
    assert receipt.contract_version == "chem_compute_ml.candidate_prediction_import.v2"
    assert [r.candidate_ref for r in receipt.eligible_candidate_scores] == ["candidate.B"]
    excluded = receipt.exclusions[0]
    frozen = Path(
        receipt.request.evaluation_receipt.request.dataset_snapshot.source_hashes[0].source_path
    )
    known = next(csv.DictReader(io.StringIO(frozen.read_text())))
    assert excluded.matched_dataset_row_sha256 == (HELPERS["_sha"](known),)
    assert excluded.key_values == {"feature": "1", "reaction_group": "r1", "structure_group": "s1"}
    assert excluded.candidate_row_sha256 == receipt.candidate_scores[0].candidate_row_sha256
    assert policy()["method_profile_ref"] in receipt.source_refs
    assert policy()["source_refs"][0] in receipt.source_refs
    restored = ml.MlCandidatePredictionReceipt.model_validate_json(receipt.model_dump_json())
    assert ml.validate_ml_candidate_prediction_receipt(restored) == receipt
    assert _facts(tmp_path) == before


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_matching_checks_every_frozen_partition(tmp_path, split):
    request, payload, _ = case(tmp_path)
    snapshot = request["evaluation_receipt"]["request"]["dataset_snapshot"]
    frozen = Path(snapshot["source_hashes"][0]["source_path"])
    known = next(
        row for row in csv.DictReader(io.StringIO(frozen.read_text())) if row["split"] == split
    )
    rows = _rows(request)
    rows[0].update(
        structure_ref=known["structure_group"],
        reaction_ref=known["reaction_group"],
        feature=known["feature"],
    )
    _pool(request, payload, tmp_path, rows)
    request["known_label_exclusion"] = policy()
    receipt = FIXTURE["import_candidates"](request)
    assert receipt.exclusions[0].matched_dataset_row_sha256 == (HELPERS["_sha"](known),)
    assert [r.candidate_ref for r in receipt.eligible_candidate_scores] == ["candidate.B"]


@pytest.mark.parametrize("value", ["2", "1.0"])
def test_declared_condition_and_exact_numeric_text_do_not_collapse(tmp_path, value):
    request, payload, _ = case(tmp_path)
    rows = _rows(request)
    rows[0]["feature"] = value
    _pool(request, payload, tmp_path, rows)
    request["known_label_exclusion"] = policy()
    receipt = FIXTURE["import_candidates"](request)
    assert receipt.exclusions == ()
    assert len(receipt.eligible_candidate_scores) == 2
    # Choosing a coarser identity is an explicit caller policy, never inferred.
    request["known_label_exclusion"]["column_pairs"].pop("feature")
    assert FIXTURE["import_candidates"](request).exclusions[0].candidate_ref == "candidate.A"


def test_all_excluded_blocks_original_proposals_without_fallback(tmp_path):
    request, payload, submission_case = case(tmp_path)
    rows = _rows(request)
    rows[1].update(structure_ref="s1", reaction_ref="r1", feature="1")
    _pool(request, payload, tmp_path, rows)
    request["known_label_exclusion"] = policy()
    receipt = FIXTURE["import_candidates"](request)
    assert len(receipt.exclusions) == 2 and receipt.eligible_candidate_scores == ()
    ranking, _ = FIXTURE["ranking_request"](request, submission_case)
    bridge = ml.build_ml_active_learning_bridge(
        ml.MlActiveLearningBridgeRequest.model_validate_json(json.dumps(ranking))
    )
    assert bridge.ranked_candidate_refs == [] and bridge.campaign_task_proposals == ()
    assert "ranked_candidate_refs_required" in bridge.blockers


@pytest.mark.parametrize(
    "change",
    [
        "method",
        "strategy",
        "empty",
        "whitespace",
        "alias",
        "sources",
        "budget_bool",
        "budget_zero",
        "missing_budget",
    ],
)
def test_invalid_or_implicit_policies_are_rejected(tmp_path, change):
    request, _, _ = case(tmp_path)
    selected = policy()
    if change == "method":
        selected["method_profile_ref"] = "unversioned"
    elif change == "strategy":
        selected["strategy"] = "automatic"
    elif change == "empty":
        selected["column_pairs"] = {}
    elif change == "whitespace":
        selected["column_pairs"] = {" structure_group": "structure_ref"}
    elif change == "alias":
        selected["column_pairs"]["other"] = "feature"
    elif change == "sources":
        selected["source_refs"] *= 2
    elif change == "budget_bool":
        selected["max_match_references"] = True
    elif change == "budget_zero":
        selected["max_match_references"] = 0
    else:
        selected.pop("max_match_references")
    request["known_label_exclusion"] = selected
    with pytest.raises(ValueError):
        FIXTURE["import_candidates"](request)


@pytest.mark.parametrize(
    "left,right",
    [
        ("missing", "feature"),
        ("target", "feature"),
        ("split", "feature"),
        ("feature", "missing"),
        ("feature", "candidate_ref"),
    ],
)
def test_keys_must_be_input_columns_not_target_or_partition(tmp_path, left, right):
    request, _, _ = case(tmp_path)
    request["known_label_exclusion"] = {**policy(), "column_pairs": {left: right}}
    with pytest.raises(ValueError, match="input columns"):
        FIXTURE["import_candidates"](request)


@pytest.mark.parametrize("value", [" s1", "s1 "])
def test_key_whitespace_is_rejected_instead_of_normalized(tmp_path, value):
    request, payload, _ = case(tmp_path)
    rows = _rows(request)
    rows[0]["structure_ref"] = value
    _pool(request, payload, tmp_path, rows)
    request["known_label_exclusion"] = policy()
    with pytest.raises(ValueError, match="trimmed exact CSV text"):
        FIXTURE["import_candidates"](request)


def test_match_reference_budget_prevents_receipt_amplification(tmp_path):
    request, payload, _ = case(tmp_path)
    rows = _rows(request)
    rows[1].update(structure_ref="s1", reaction_ref="r1", feature="1")
    _pool(request, payload, tmp_path, rows)
    request["known_label_exclusion"] = {**policy(), "max_match_references": 1}
    with pytest.raises(ValueError, match="match reference budget"):
        FIXTURE["import_candidates"](request)


@pytest.mark.parametrize("change", ["missing", "bad_score", "bad_row"])
def test_even_excluded_candidates_require_valid_complete_predictions(tmp_path, change):
    request, payload, _ = case(tmp_path)
    request["known_label_exclusion"] = policy()
    if change == "missing":
        payload["predictions"].pop(0)
    elif change == "bad_score":
        payload["predictions"][0]["score"] = float("nan")
    else:
        payload["predictions"][0]["candidate_row_sha256"] = "0" * 64
    FIXTURE["rewrite_candidates"](request, payload, tmp_path)
    with pytest.raises(ValueError):
        FIXTURE["import_candidates"](request)


@pytest.mark.parametrize(
    "change", ["drop", "candidate", "match", "key", "reason", "version", "policy"]
)
def test_recovery_rederives_exclusions_even_after_rehash(tmp_path, change):
    request, _, _ = case(tmp_path)
    request["known_label_exclusion"] = policy()
    saved = FIXTURE["import_candidates"](request).model_dump(mode="json")
    if change == "drop":
        saved["exclusions"] = []
    elif change == "candidate":
        saved["exclusions"][0]["candidate_ref"] = "candidate.B"
    elif change == "match":
        saved["exclusions"][0]["matched_dataset_row_sha256"] = ["0" * 64]
    elif change == "key":
        saved["exclusions"][0]["key_values"]["feature"] = "2"
    elif change == "reason":
        saved["exclusions"][0]["reason"] = "scientifically_known"
    elif change == "version":
        saved["contract_version"] = "chem_compute_ml.candidate_prediction_import.v1"
    else:
        saved["request"]["known_label_exclusion"]["column_pairs"].pop("feature")
    saved["receipt_sha256"] = HELPERS["_sha"](
        {k: v for k, v in saved.items() if k != "receipt_sha256"}
    )
    with pytest.raises(ValueError):
        ml.validate_ml_candidate_prediction_receipt(
            ml.MlCandidatePredictionReceipt.model_validate_json(json.dumps(saved))
        )


@pytest.mark.parametrize("source", ["dataset", "pool", "prediction", "model"])
def test_recovery_checks_original_sources(tmp_path, source):
    request, _, _ = case(tmp_path)
    request["known_label_exclusion"] = policy()
    receipt = FIXTURE["import_candidates"](request)
    if source == "dataset":
        path = receipt.request.evaluation_receipt.request.dataset_snapshot.source_hashes[
            0
        ].source_path
    elif source == "model":
        path = request["evaluation_receipt"]["request"]["model_artifact"]["uri"]
    else:
        path = request[source + "_artifact"]["uri"]
    Path(path).write_bytes(Path(path).read_bytes() + b"changed")
    with pytest.raises(ValueError):
        ml.validate_ml_candidate_prediction_receipt(receipt)


def test_prospective_guard_checks_original_import_even_outside_declared_score_columns(tmp_path):
    from chem_compute_ml.candidate_predictions import check_prospective_pool

    request, payload, _ = case(tmp_path)
    rows = _rows(request)
    for i, row in enumerate(rows):
        row.update(parent_ref=f"p{i}", material_id=f"m{i}", rotation_group=f"r{i}", element="Cu")
    _pool(request, payload, tmp_path, rows)
    receipt = FIXTURE["import_candidates"](request)
    assert receipt.request.candidate_pool_ref == "pool.fixture"
    assert "rotation_group" not in receipt.candidate_scores[0].identity_refs
    records = [
        dict(sample_id=r["candidate_ref"], parent_id=r["parent_ref"], material_id=r["material_id"],
             rotation_group=r["rotation_group"], element=r["element"]) for r in reversed(rows)
    ]
    check_prospective_pool(receipt.request, records)
    with pytest.raises(ValueError, match="exact_imported_candidate_pool"):
        check_prospective_pool(receipt.request, records[:1])
    with pytest.raises(ValueError, match=r"identity_mismatch:candidate\.B:rotation_group"):
        check_prospective_pool(receipt.request, [dict(records[0], rotation_group="blind"), records[1]])
    for row in rows:
        del row["rotation_group"]
    _pool(request, payload, tmp_path, rows)
    with pytest.raises(ValueError, match=r"missing_pool_identity:.*:rotation_group"):
        check_prospective_pool(FIXTURE["import_candidates"](request).request, records)


@pytest.fixture
def guarded_pair(tmp_path, monkeypatch):
    import hashlib

    from chem_compute_ml.active_learning import MlActiveLearningBridgeRequest
    from chem_compute_ml.ranking_archive import build_ml_ranking_snapshot

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers import ml_reopen
    from servers.ml_selection_handoff import RankingSelection

    request, payload, case_input = case(tmp_path)
    rows = _rows(request)
    records = []
    for i, row in enumerate(rows):
        path = tmp_path / f"{i}.poscar"
        path.write_text(f"Cu\n5\n1 0 0\n0 1 0\n0 0 1\nCu\n2\nDirect\n0 0 0\n.5 .5 .{i}\n")
        pin = hashlib.sha256(path.read_bytes()).hexdigest()
        row.update(parent_id=f"p{i}", material_id=f"m{i}", rotation_group=f"r{i}", element="Cu",
                   poscar_path=path.name, structure_sha256=pin)
        records.append(dict(row, sample_id=row["candidate_ref"], candidate_family=row["candidate_ref"],
                            linked_partitions=[], purpose="review_new_parent_same_element"))
    request["identity_columns"] += ["poscar_path", "structure_sha256"]
    payload["identity_columns"] = request["identity_columns"]
    _pool(request, payload, tmp_path, rows)
    ranking, _ = FIXTURE["ranking_request"](request, case_input)
    ranking["round_budget"] = dict(
        unit="slot", total=2, spent=0, reserved=0, max_new_parents=2,
        candidates={r["sample_id"]: dict(parent_ref=r["parent_id"], cost=1) for r in records},
    )
    options = RankingSelection.model_validate(dict(
        prospective_guard=dict(receipt_path="saved", expected_file_sha256="a"*64, scope="out_of_fold",
                               prospective_candidates=dict(csv_path="ids", expected_file_sha256="b"*64),
                               review_ref="c"*64), periodic_boundary_flags=[True]*3, kpoints=[2]*3,
    ))
    monkeypatch.setattr(ml_reopen, "parity_report", lambda *_: dict(
        prospective_review=dict(records=records[::-1], candidate_pool_ref="c"*64),
    ))
    parsed = MlActiveLearningBridgeRequest.model_validate_json(json.dumps(ranking))
    guarded, _ = ml_reopen.protect_prospective_round(tmp_path, options.prospective_guard.model_dump(), parsed)
    return build_ml_ranking_snapshot(guarded), options, rows


def test_imported_ranking_previews_pin_each_selected_poscar_without_replacement(tmp_path, guarded_pair):
    from servers.ml_selection_handoff import ranked_structures

    snapshot, options, rows = guarded_pair
    (tmp_path / "0.poscar").write_bytes((tmp_path / "1.poscar").read_bytes())
    result = ranked_structures(tmp_path, snapshot, "d"*64, options)
    assert result["blocked"] == {"candidate.A": "structure_digest_mismatch"}
    assert list(result["items"]) == ["candidate.B"] and result["ranking_context"]["decision"]["planned_cost"] == 2
    item = result["items"]["candidate.B"]
    assert item["selection"]["cost"] == 1
    assert item["preview_call"]["arguments"]["expected_structure_sha256"] == rows[1]["structure_sha256"]
    assert not item["preview_call"]["arguments"]["write"] and not result["submission_requested"]


def test_partial_static_ranking_retains_xml_but_never_subtracts_generic_target(tmp_path, guarded_pair, monkeypatch):
    import hashlib

    pytest.importorskip("pymatgen.io.vasp.inputs")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "packages/chem_compute_core/tests"))
    from servers.ml_selection_handoff import (
        RankedStaticResults,
        ranked_static_observations,
        ranked_structures,
    )
    from test_electronic_adsorption import xml

    snapshot, options, _ = guarded_pair
    options = options.model_copy(update={"kpoints": [1]*3})
    binding = ranked_structures(tmp_path, snapshot, "d"*64, options)
    path = tmp_path / "first.xml"
    text = xml(["Cu", "Cu"], -3, 1).replace(".5 .5 .5", ".5 .5 .0")
    for vector in ("4 0 0", "0 4 0", "0 0 4"):
        text = text.replace(vector, vector.replace("4", "5"))
    path.write_text(text)
    task = snapshot.bridge.campaign_task_proposals[0]
    sample = dict(task_id=task.campaign_task_ref, path=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    results = RankedStaticResults.model_validate(dict(
        expected_handoff_sha256=binding["handoff_sha256"], evidence_kind="synthetic", samples={task.candidate_ref: sample},
    ))
    request = options.model_copy(update={"static_results": results})
    answer = ranked_static_observations(tmp_path, snapshot, binding, request)
    assert answer["observations"]["candidate.A"]["total_ev"] == -3
    assert answer["blocked"] == {"candidate.B": "missing_static_result"}
    assert answer["comparison"]["blocked"]["candidate.A"] == "static_prediction_requires_total_energy_eV_per_cell"
    assert not answer["comparison"]["compared"] and not answer["comparison"]["independent_validation"]
    with pytest.raises(ValueError, match="matching_handoff"):
        ranked_static_observations(tmp_path, snapshot, dict(binding, handoff_sha256="e"*64), request)
