"""Check observed window outcomes against one pinned small-pool family review."""

from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.candidate_eligibility import ExactIdentifier
from chem_compute_ml.grouped_parity import budget_guidance
from chem_compute_ml.grouped_regression import Column, training_element_states
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.streaming_candidates import (
    StreamingRequest,
    nearest_window_review,
    screen_file,
)
from pydantic import BaseModel, ConfigDict, Field

from servers.ml_reopen import SavedRegression, _read, _validated_training

_SHA = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class WindowObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    sample_id: ExactIdentifier
    row_sha256: _SHA
    artifact_sha256: _SHA
    observation_id: ExactIdentifier
    label: float


class WindowAudit(BaseModel):
    """Declare same-method labels or use only the XML results reread in this call."""

    model_config = SavedRegression.model_config
    expected_plan_sha256: _SHA
    training: SavedRegression
    evidence_kind: Literal["synthetic", "replay"]
    target: Column
    label_context: dict[str, ExactIdentifier]
    compare_nearest: bool = Field(
        default=False, description="Compare a same-budget train-only 1NN alternative when training used compare_baselines.",
    )
    observations: Annotated[list[WindowObservation], Field(max_length=1000)] | Literal["static_results"]


def _static_labels(page: JsonDict, training: JsonDict, candidates: JsonDict, audit: WindowAudit):
    """Join only this call's parser output, never a caller-supplied observation report."""
    report = page.get("static_observations")
    if not report or report["evidence_kind"] != audit.evidence_kind:
        raise ValueError("window_audit_requires_matching_static_results")
    source = report["target"]["source"]
    lineage = training.get("label_provenance")
    if (
        report["target"] != page["target"] or audit.label_context.get("reference") != source
        or (lineage and lineage["kind"] not in {"dft", "electronic_structure"})
    ):
        raise ValueError("window_audit_static_target_or_reference_mismatch")
    # One final energy per static XML: renaming its observation cannot make a
    # training/calibration/test label into a new measurement.
    known = {
        pin.lower() for row in training["request"]["rows"]
        for pin in (row.get("source_sha256"), (row.get("label_evidence") or {}).get("artifact_sha256"))
        if pin
    }
    counts = Counter(row["xml_sha256"] for row in report["observations"].values())
    blocked = dict(report["blocked"])
    labels = []
    for sid, row in report["observations"].items():
        pin = row["xml_sha256"]
        if row["settings_hash"] != audit.label_context.get("settings_hash"):
            blocked[sid] = "static_label_settings_mismatch"
        elif pin in known or counts[pin] > 1:
            blocked[sid] = "static_label_duplicate_xml"
        else:
            labels.append(WindowObservation(
                sample_id=sid, row_sha256=candidates[sid]["row_sha256"],
                artifact_sha256=pin, observation_id=source, label=row["total_ev"],
            ))
    return labels, dict(static_report_sha256=report["report_sha256"], static_blocked=blocked)


def audit_window(project: Path, request: StreamingRequest, page: JsonDict, audit: WindowAudit) -> JsonDict:
    window = request.prediction_window
    plan = page.get("follow_up", {})
    if (
        not window or len(request.models) != 1 or not request.follow_up or request.rank_offset
        or page.get("next_rank_offset") is not None or audit.expected_plan_sha256 != plan.get("plan_sha256")
    ):
        raise ValueError("window_audit_requires_one_model_and_complete_pinned_review")
    if audit.target.model_dump() != page["target"] or audit.label_context != page["label_context"]:
        raise ValueError("window_audit_target_or_context_mismatch")
    training = _read(project, audit.training)
    _validated_training(training, request.models[0].expected_sha256)
    # Remove only the prediction threshold, never source isolation or domain policy.
    # Reuse the exact score blocks. The resulting page also supplies IDs and pins for controls.
    pool: JsonDict = screen_file(request.model_copy(update=dict(
        prediction_window=None, top_k=1000, follow_up=None,
    )))
    if (
        pool.get("complete") is not True or pool["next_rank_offset"] is not None
        or pool["binding_sha256"] != page["binding_sha256"] or pool["pool_sha256"] != page["pool_sha256"]
        or pool["eligible_count"] != page["eligible_count"] + page["prediction_window_excluded_ids"]
    ):
        raise ValueError("window_audit_requires_complete_eligible_pool_at_most_1000")
    candidates = {r["sample_id"]: r for r in pool["top"]}
    selected = set(plan["review_sample_ids"])
    predicted = {r["sample_id"] for r in page["top"]}
    elements = training_element_states(
        r.get("element") for r in training["request"]["rows"] if r.get("split") in ("train", None)
    )
    known = set(training["artifact"].get("label_observation_sha256", []))
    checked = {}
    observations = audit.observations
    provenance: JsonDict = {}
    scope = "Declared observations only; sources not reread."
    if observations == "static_results":
        observations, provenance = _static_labels(page, training, candidates, audit)
        scope = ("Selected static XML reread; geometry and settings checked against pinned selection "
                 "and declared training context. Task origin and training labels not authenticated.")
    for row in observations:
        sid = row.sample_id
        if sid not in candidates or candidates[sid]["row_sha256"] != row.row_sha256:
            raise ValueError("window_audit_candidate_mismatch:" + sid)
        token = digest([row.artifact_sha256, row.observation_id])
        if sid in checked or token in known:
            raise ValueError("window_audit_duplicate_observation:" + sid)
        known.add(token)
        checked[sid] = row
    hits = {sid for sid, row in checked.items() if window.minimum <= row.label <= window.maximum}
    complete = len(checked) == len(candidates)
    observed_selected = selected.intersection(checked)
    result = dict(
        evidence_kind=audit.evidence_kind, plan_sha256=plan["plan_sha256"], review_budget=plan["budget"],
        prediction_window=window.model_dump(), target=page["target"], label_context=page["label_context"],
        training_file_sha256=audit.training.expected_file_sha256, budget_guidance=budget_guidance(training),
        selected_support={
            r["sample_id"]: dict(domain=r["domain"], element=r.get("element"),
                                 training_element_status=elements.get(r.get("element"), "unknown"))
            for r in plan["selected"]
        },
        pool_ranking_file_sha256=pool["ranking_file_sha256"],
        eligible_candidates=len(candidates), labelled_candidates=len(checked), complete_eligible_pool=complete,
        selected_pending=sorted(selected - checked.keys()), selected_hits=sorted(selected & hits),
        selected_misses=sorted(observed_selected - hits),
        observed_selected_hit_rate=len(selected & hits) / len(observed_selected) if observed_selected else None,
        observed_hits_not_selected_in_window=sorted((predicted & hits) - selected),
        observed_hits_outside_window=sorted(hits - predicted),
        window_recall=len(predicted & hits) / len(hits) if complete and hits else None,
        selection_recall=len(selected & hits) / len(hits) if complete and hits else None,
        observations=[dict(**checked[k].model_dump(), prediction=candidates[k]["prediction"],
                           selected=k in selected, predicted_hit=k in predicted, observed_hit=k in hits)
                      for k in sorted(checked)],
        **provenance,
        scope=scope + " Recall requires labels for every eligible "
              "candidate and at least one hit. Not whole-library accuracy, independent evidence or spending authority.",
    )
    if audit.compare_nearest:
        result["nearest_review"] = nearest_window_review(request, candidates, training, plan)
    return dict(result, pool_ranking_path=pool["ranking_path"], report_sha256=digest(result))
