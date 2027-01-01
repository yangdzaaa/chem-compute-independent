from __future__ import annotations

from heapq import nsmallest
from typing import Any, Literal

from chem_compute_core.contracts import (
    ClaimEligibility,
    DomainRef,
    EvidenceLevel,
    EvidenceRecord,
    GateResult,
    GateStatus,
    Severity,
)
from chem_compute_core.durable_state import durable_state_payload_sha256
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_ml.candidate_eligibility import (
    benchmark_filter,
    candidate_parent,
    candidate_reference,
    finite_number,
    protect_siblings,
    validate_uncertainty,
    verified_identifier,
)
from chem_compute_ml.candidate_predictions import (
    MlCandidatePredictionBinding,
    MlCandidatePredictionReceipt,
    _candidate_binding,
    validate_ml_candidate_prediction_receipt,
)
from chem_compute_ml.round_budget import RoundBudget, RoundDecision, select_round
from chem_compute_ml.target_units import prediction_unit, target_unit, validate_prediction_pool
from chem_compute_ml.task_families import (
    MlForbiddenSideEffectError,
    MlQualificationBoundaryError,
    require_non_empty,
)
from chem_compute_ml.training_preview import MlTrainingEvaluationPreview


class ExternalEvaluationRequest(BaseModel):
    """Structured external evaluation request.

    Defines requirements for external evaluation including datasets,
    metrics, and evaluation protocol.
    """

    request_id: str
    model_registry_package_ref: str
    candidate_refs: tuple[str, ...] = Field(min_length=1)
    required_dataset_characteristics: dict[str, Any] = Field(default_factory=dict)
    required_metrics: tuple[str, ...] = Field(min_length=1)
    evaluation_protocol_ref: str
    request_performed: bool = False

    @model_validator(mode="after")
    def validate_request(self) -> ExternalEvaluationRequest:
        require_non_empty(self.request_id, "request_id")
        require_non_empty(self.model_registry_package_ref, "model_registry_package_ref")
        require_non_empty(self.evaluation_protocol_ref, "evaluation_protocol_ref")
        if self.request_performed:
            raise MlForbiddenSideEffectError(
                "External evaluation request cannot be performed at preview stage"
            )
        return self


class MlActiveLearningSelectionCriterion(BaseModel):
    criterion_id: str
    acquisition_function: str
    score_field: str = Field(description="Acquisition score column, distinct from uncertainty_field.")
    uncertainty_field: str = Field(
        description="Separate nonnegative uncertainty column. Do not use the prediction or score column."
    )
    direction: str
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    rationale: str

    @model_validator(mode="after")
    def validate_criterion(self) -> MlActiveLearningSelectionCriterion:
        for value in (
            self.criterion_id, self.acquisition_function, self.score_field, self.uncertainty_field,
            *self.evidence_refs,
        ):
            verified_identifier(value)
        if self.uncertainty_field in (self.score_field, "prediction"):
            raise ValueError("uncertainty_field must be distinct from score_field and prediction")
        require_non_empty(self.direction, "direction")
        require_non_empty(self.rationale, "rationale")
        if self.direction != "descending":
            raise MlQualificationBoundaryError(
                "ML active learning criteria currently require descending direction"
            )
        return self


class MlModelRegistryCandidate(BaseModel):
    candidate_id: str
    model_card_ref: str
    model_family: str
    training_preview_ref: str
    training_evidence_ref: str
    metric_evidence_refs: list[str]
    model_output_contract_ref: str
    registry_status: str = "registry_review_pending"
    registry_write_performed: bool = False
    promotion_permitted: bool = False
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_registry_boundary(self) -> MlModelRegistryCandidate:
        for ref in (
            self.candidate_id, self.model_card_ref, self.model_family, self.training_preview_ref,
            self.training_evidence_ref, self.model_output_contract_ref, *self.metric_evidence_refs,
        ):
            verified_identifier(ref)
        if self.registry_status != "registry_review_pending":
            raise MlQualificationBoundaryError(
                "ML model registry candidates must stay registry_review_pending"
            )
        if self.registry_write_performed:
            raise MlForbiddenSideEffectError(
                "ML model registry candidates cannot perform registry writes"
            )
        if self.promotion_permitted:
            raise MlForbiddenSideEffectError(
                "ML model registry candidates cannot permit model promotion"
            )
        return self


class MlPredictionProvenance(BaseModel):
    """Prediction context only; referenced model may still be an output preview."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    contract_version: Literal["chem_compute_ml.prediction_provenance.v1"] = (
        "chem_compute_ml.prediction_provenance.v1"
    )
    dataset_ref: str = Field(min_length=1)
    dataset_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_validation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluation_receipt_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    feature_recipe_ref: str = Field(min_length=1)
    feature_recipe_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None
    )
    split_strategy_ref: str = Field(min_length=1)
    group_columns: tuple[str, ...] = ()
    model_artifact_ref: str = Field(min_length=1)
    model_artifact_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None
    )
    model_family: str = Field(min_length=1)
    model_output_contract_ref: str = Field(min_length=1)
    training_profile_ref: str = Field(min_length=1)
    training_preview_ref: str = Field(min_length=1)
    training_determinism_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_evidence_ref: str = Field(min_length=1)
    benchmark_id: str = Field(min_length=1)
    benchmark_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    round_budget_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None
    )
    candidate_pool_ref: str = Field(min_length=1)
    source_refs: tuple[str, ...] = Field(min_length=1)
    candidate_prediction_binding_required: bool | None = Field(
        default=None, strict=True, exclude_if=lambda value: value is None
    )
    candidate_prediction_binding: MlCandidatePredictionBinding | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_reference_lists(self) -> MlPredictionProvenance:
        for ref in (
            self.dataset_ref, self.feature_recipe_ref, self.split_strategy_ref,
            self.model_artifact_ref, self.model_family, self.model_output_contract_ref,
            self.training_profile_ref, self.training_preview_ref, self.training_evidence_ref,
            self.benchmark_id, self.candidate_pool_ref, *self.source_refs,
        ):
            verified_identifier(ref)
        for name in ("source_refs", "group_columns"):
            refs = getattr(self, name)
            for ref in refs:
                require_non_empty(ref, name)
            if len(set(refs)) != len(refs):
                raise ValueError(f"prediction provenance {name} must be unique")
        binding = self.candidate_prediction_binding
        if self.candidate_prediction_binding_required is True and binding is None:
            raise ValueError("prediction provenance requires its candidate prediction binding")
        if self.candidate_prediction_binding_required is False and binding is not None:
            raise ValueError("prediction provenance candidate binding requirement mismatch")
        if binding is not None and self.evaluation_receipt_sha256 != (
            binding.evaluation_receipt_sha256
        ):
            raise ValueError("prediction provenance evaluation receipt binding mismatch")
        if self.candidate_prediction_binding_required is True:
            if self.feature_recipe_sha256 is None or self.model_artifact_sha256 is None:
                raise ValueError("prediction provenance requires model and feature digests")
            if (
                binding is None
                or self.feature_recipe_ref != binding.feature_recipe_ref
                or self.feature_recipe_sha256 != binding.feature_recipe_sha256
                or self.model_artifact_ref != binding.model_artifact_ref
                or self.model_artifact_sha256 != binding.model_artifact_sha256
            ):
                raise ValueError("prediction provenance model or feature binding mismatch")
        return self


class MlCampaignTaskProposal(BaseModel):
    proposal_id: str
    proposal_kind: str = "campaign_task_candidate"
    campaign_task_ref: str
    candidate_ref: str
    rank: int = Field(gt=0, strict=True)
    selection_score: float = Field(strict=True, allow_inf_nan=False)
    uncertainty: float = Field(strict=True, ge=0, allow_inf_nan=False)
    selection_criterion_ref: str
    selection_rationale: str
    evidence_refs: list[str] = Field(min_length=1)
    required_next_actions: list[str] = Field(default_factory=list)
    side_effect_performed: bool = False
    prediction_provenance: MlPredictionProvenance | None = None
    prediction_provenance_sha256: str | None = None

    @model_validator(mode="after")
    def enforce_proposal_boundary(self) -> MlCampaignTaskProposal:
        for ref in (
            self.proposal_id, self.campaign_task_ref, self.candidate_ref,
            self.selection_criterion_ref, *self.evidence_refs,
        ):
            verified_identifier(ref)
        require_non_empty(self.proposal_kind, "proposal_kind")
        require_non_empty(self.selection_rationale, "selection_rationale")
        if self.proposal_kind != "campaign_task_candidate":
            raise MlQualificationBoundaryError(
                "ML active learning can only emit campaign_task_candidate proposals"
            )
        if self.side_effect_performed:
            raise MlForbiddenSideEffectError(
                "ML campaign task proposals cannot perform side effects"
            )
        if self.prediction_provenance is not None:
            digest = durable_state_payload_sha256(
                self.prediction_provenance.model_dump(mode="json")
            )
            if self.prediction_provenance_sha256 != digest:
                raise ValueError("prediction provenance hash mismatch")
            binding = self.prediction_provenance.candidate_prediction_binding
            if binding is not None and (
                binding.candidate.candidate_ref != self.candidate_ref
                or binding.candidate.score != self.selection_score
                or binding.candidate.uncertainty != self.uncertainty
                or self.prediction_provenance.evaluation_receipt_sha256
                != binding.evaluation_receipt_sha256
            ):
                raise ValueError("candidate prediction proposal content mismatch")
        elif self.prediction_provenance_sha256 is not None:
            raise ValueError("prediction provenance content required")
        return self


class MlActiveLearningBridgeRequest(BaseModel):
    request_id: str
    training_preview: MlTrainingEvaluationPreview
    candidate_pool_ref: str
    benchmark_payload: dict[str, Any] = Field(min_length=1)
    acquisition_function: str
    selection_criteria: tuple[MlActiveLearningSelectionCriterion, ...] = Field(min_length=1)
    top_k: int = Field(
        gt=0, strict=True,
        description="Upper bound within the original candidate pool, before eligibility and budget filters.",
    )
    round_budget: RoundBudget | None = Field(default=None, exclude_if=lambda value: value is None)
    source_refs: list[str] = Field(default_factory=list)
    candidate_predictions: MlCandidatePredictionReceipt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_request(self) -> MlActiveLearningBridgeRequest:
        verified_identifier(self.request_id)
        verified_identifier(self.candidate_pool_ref)
        preview = self.training_preview
        for ref in (
            preview.model_family, preview.training_profile_ref,
            preview.model_output_contract.contract_id, preview.model_output_contract.model_artifact_ref,
            *preview.source_refs, *self.source_refs,
        ):
            verified_identifier(ref)
        require_non_empty(self.acquisition_function, "acquisition_function")
        for criterion in self.selection_criteria:
            if criterion.acquisition_function != self.acquisition_function:
                raise MlQualificationBoundaryError(
                    "selection criteria must match the requested acquisition function"
                )
        if self.training_preview.training_run_permitted:
            raise MlForbiddenSideEffectError(
                "ML active learning bridge requires non-executable training preview"
            )
        if self.training_preview.model_registry_write_permitted:
            raise MlForbiddenSideEffectError(
                "ML active learning bridge cannot follow registry-write preview"
            )
        if not self.training_preview.metric_evidence_ready:
            raise MlQualificationBoundaryError(
                "ML active learning bridge requires training metric evidence"
            )
        if self.candidate_predictions is not None:
            receipt = validate_ml_candidate_prediction_receipt(self.candidate_predictions)
            if (
                self.training_preview.prediction_evaluation != receipt.request.evaluation_receipt
                or self.candidate_pool_ref != receipt.request.candidate_pool_ref
                or durable_state_payload_sha256(self.benchmark_payload)
                != durable_state_payload_sha256(receipt.benchmark_payload)
                or self.acquisition_function != receipt.request.acquisition_function
                or len(self.selection_criteria) != 1
                or self.selection_criteria[0].score_field != "score"
                or self.selection_criteria[0].uncertainty_field != "uncertainty"
            ):
                raise ValueError(
                    "candidate prediction receipt differs from ranking context or scores"
                )
        elif "eligibility_exclusions" in self.benchmark_payload:
            raise ValueError("imported eligibility exclusions require their candidate prediction receipt")
        return self


class MlActiveLearningBridge(BaseModel):
    bridge_id: str
    request_id: str
    training_preview_ref: str
    candidate_pool_ref: str
    benchmark_id: str
    acquisition_function: str
    model_registry_candidate: MlModelRegistryCandidate
    selection_criteria: tuple[MlActiveLearningSelectionCriterion, ...]
    campaign_task_proposals: tuple[MlCampaignTaskProposal, ...] = Field(default_factory=tuple)
    ranked_candidate_refs: list[str]
    eligibility_exclusions: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    round_decision: RoundDecision | None = Field(default=None, exclude_if=lambda value: value is None)
    benchmark_metrics: dict[str, Any] = Field(default_factory=dict)
    external_evaluation_request_preview: dict[str, Any] = Field(default_factory=dict)
    external_evaluation_request: ExternalEvaluationRequest | None = None
    bridge_quality_gate: GateResult
    evidence_record: EvidenceRecord
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)
    active_learning_rank_ready: bool = False
    registry_candidate: bool = False
    registry_promotion_permitted: bool = False
    external_evaluation_request_preview_ready: bool = False
    external_evaluation_requested: bool = False
    external_evaluation_collected: bool = False
    claim_eligibility_ceiling: ClaimEligibility = ClaimEligibility.INTERNAL_REVIEW
    rejected_scientific_claims: list[str] = Field(
        default_factory=lambda: [
            "accepted_model_claim",
            "production_model_registration",
            "published_scientific_conclusion",
        ]
    )
    qualification_ceiling: str = "model_prediction_only"
    side_effect_level: str = "P0"
    source_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_bridge_boundary(self) -> MlActiveLearningBridge:
        require_non_empty(self.bridge_id, "bridge_id")
        require_non_empty(self.request_id, "request_id")
        if self.registry_promotion_permitted:
            raise MlForbiddenSideEffectError(
                "ML active learning bridge cannot permit registry promotion"
            )
        if self.external_evaluation_requested:
            raise MlForbiddenSideEffectError(
                "ML active learning bridge cannot request external evaluation"
            )
        if self.external_evaluation_collected:
            raise MlQualificationBoundaryError(
                "ML active learning bridge cannot collect external evaluation"
            )
        if self.claim_eligibility_ceiling != ClaimEligibility.INTERNAL_REVIEW:
            raise MlQualificationBoundaryError(
                "ML active learning bridge cannot exceed internal_review"
            )
        if self.qualification_ceiling != "model_prediction_only":
            raise MlQualificationBoundaryError(
                "ML active learning bridge must stay model_prediction_only"
            )
        if self.side_effect_level != "P0":
            raise MlForbiddenSideEffectError("ML active learning bridge must stay at P0")
        if self.bridge_quality_gate.status != GateStatus.PASS and self.campaign_task_proposals:
            raise MlQualificationBoundaryError(
                "blocked ML active learning bridges cannot emit campaign task proposals"
            )
        for proposal in self.campaign_task_proposals:
            if proposal.side_effect_performed:
                raise MlForbiddenSideEffectError(
                    "ML active learning bridge cannot perform campaign task side effects"
                )
        return self


def build_ml_active_learning_bridge(
    request: MlActiveLearningBridgeRequest,
) -> MlActiveLearningBridge:
    # Reconstruct copied/nested models before deriving persistent proposals.
    request = MlActiveLearningBridgeRequest.model_validate_json(request.model_dump_json())
    return _derive_bridge(request)


def _derive_bridge(request: MlActiveLearningBridgeRequest) -> MlActiveLearningBridge:
    """Derive from a freshly validated request, without reopening its sources."""
    if len(request.selection_criteria) != 1:
        raise ValueError("candidate ranking requires exactly one explicit selection criterion")
    criterion = request.selection_criteria[0]
    if "benchmark_id" in request.benchmark_payload:
        verified_identifier(request.benchmark_payload["benchmark_id"])
    withheld = _validate_candidates(request.benchmark_payload, criterion)
    scores = request.benchmark_payload.get("candidate_scores", [])
    pool_size = len(scores)
    if request.candidate_predictions:
        pool_size = len(request.candidate_predictions.candidate_scores)
        withheld.update(request.candidate_predictions.eligibility_exclusions)
        if request.round_budget:
            for entry in request.candidate_predictions.exclusions or ():
                withheld.setdefault(entry.candidate_ref, entry.reason)
    if request.top_k > pool_size:
        raise ValueError("top_k exceeds the original candidate pool")
    limit = len(scores) if request.round_budget else request.top_k
    ranked_records = _ranked_candidate_records(
        request.benchmark_payload, limit, criterion.score_field, withheld=withheld
    )
    decision = None
    preview = request.training_preview
    unit = preview.model_output_contract.target_unit
    if preview.prediction_evaluation and preview.prediction_evaluation.request.interval_spec:
        unit = target_unit(preview.prediction_evaluation.request.interval_spec.target_unit, unit)
    if request.candidate_predictions:
        unit = target_unit(request.candidate_predictions.request.target_unit, unit)
    objective = request.round_budget.objective if request.round_budget else None
    target = preview.model_output_contract.target_column
    schema = preview.model_output_contract.prediction_schema
    if objective or any("prediction" in row for row in scores):
        if request.benchmark_payload.get("target_column", target) != target:
            raise ValueError("benchmark target differs from model output target")
        unit = prediction_unit(request.benchmark_payload, unit)
    elif "target_unit" in request.benchmark_payload:
        unit = target_unit(request.benchmark_payload["target_unit"], unit)
    # select_round checks predictions used for an objective. Here check
    # declarations on the batch, excluded attempts and score-only rankings.
    validate_prediction_pool(
        (row for row in scores if row["candidate_ref"] in withheld) if objective else scores,
        target_column=target, model_unit=unit, metrics=preview.metric_results,
        objective_unit=objective.unit if objective else None,
        excluded_attempts=objective is not None,
        uncertainty_sources=(schema, request.benchmark_payload),
    )
    if request.round_budget:
        if stability := request.round_budget.stability:
            # Distinct references are necessary, not proof of independence.
            # General source_refs may list the independent check itself.
            ranking_evidence = (
                request.benchmark_payload.get("benchmark_id"), preview.model_output_contract.model_artifact_ref,
                _bridge_evidence_id(request), preview.benchmark_summary_ref, preview.metric_evidence_record.evidence_id,
                *(record.evidence_id for record in preview.metric_evidence),
                *criterion.evidence_refs,
            )
            if preview.prediction_evaluation:
                evaluation = preview.prediction_evaluation.request
                ranking_evidence += (
                    preview.prediction_evaluation.receipt_sha256,
                    evaluation.model_artifact.sha256,
                    evaluation.prediction_artifact.artifact_id,
                    evaluation.prediction_artifact.sha256,
                )
            if request.candidate_predictions:
                ranking_evidence += (
                    request.candidate_predictions.request.prediction_artifact.artifact_id,
                    request.candidate_predictions.request.prediction_artifact.sha256,
                    request.candidate_predictions.receipt_sha256,
                )
            if stability.evidence_ref in ranking_evidence:
                raise ValueError("independent ranking confirmation cannot reuse the model or ranking evidence")
        # Restored snapshots can bypass the fresh ranking endpoint. Do not
        # compare one score while advertising another on the recovered bridge.
        if baseline := request.round_budget.baseline:
            metrics = request.benchmark_payload.get("metrics")
            score = metrics.get(baseline.metric) if isinstance(metrics, dict) else None
            if not finite_number(score) or score != preview.metric_results.get(baseline.metric):
                raise ValueError("baseline metric must match the evaluation preview")
        # Reduced price lists can omit held-out rows. Keep the actual family
        # binding even when it appears only on a withheld prediction.
        held_parents = {}
        if "held_out" in withheld.values():
            records = (
                (row.model_dump(exclude_none=True) for row in request.candidate_predictions.candidate_scores)
                if request.candidate_predictions else scores
            )
            for row in records:
                ref = row["candidate_ref"]
                if withheld.get(ref) == "held_out" and (parent := candidate_parent(row)):
                    held_parents[ref] = parent
        ranked_records, decision = select_round(
            request.round_budget, ranked_records, request.top_k, preview.metric_results,
            target_column=target, metric_directions=preview.metric_directions,
            uncertainty_field=criterion.uncertainty_field,
            eligibility_exclusions=withheld, held_parents=held_parents, model_unit=unit,
        )
        if scope := preview.metric_evidence[0].validation_scope:
            decision = decision.model_copy(update={"validation_scope": scope})
    ranked = [str(item["candidate_ref"]) for item in ranked_records if item.get("candidate_ref")]
    stopped = decision.stop_reason if decision else None
    gate = _bridge_quality_gate(request, ranked, ranked_records, stopped)
    evidence = _bridge_evidence_record(request, gate, ranked)
    model_registry_candidate = _model_registry_candidate(request)
    campaign_task_proposals = (
        tuple(_campaign_task_proposals(request, ranked_records, evidence, decision))
        if gate.status == GateStatus.PASS
        else tuple()
    )
    blockers = [] if gate.status == GateStatus.PASS else list(gate.blockers)

    # Build structured external evaluation request if gate passes
    external_evaluation_request = None
    if gate.status == GateStatus.PASS:
        external_evaluation_request = ExternalEvaluationRequest(
            request_id=f"{request.request_id}.ext_eval_request",
            model_registry_package_ref=model_registry_candidate.candidate_id,
            candidate_refs=tuple(ranked),
            required_dataset_characteristics={
                "min_samples": 100,
                "distribution_shift_check_required": True,
                "contamination_check_required": True,
            },
            required_metrics=("accuracy", "calibration_error", "generalization_gap"),
            evaluation_protocol_ref="protocol.external_evaluation.v1",
            request_performed=False,
        )

    return MlActiveLearningBridge(
        bridge_id=f"{request.request_id}.bridge",
        request_id=request.request_id,
        training_preview_ref=request.training_preview.preview_id,
        candidate_pool_ref=request.candidate_pool_ref,
        benchmark_id=str(request.benchmark_payload.get("benchmark_id", "")),
        acquisition_function=request.acquisition_function,
        model_registry_candidate=model_registry_candidate,
        selection_criteria=tuple(request.selection_criteria),
        campaign_task_proposals=campaign_task_proposals,
        ranked_candidate_refs=ranked,
        eligibility_exclusions=withheld,
        round_decision=decision,
        benchmark_metrics=dict(request.benchmark_payload.get("metrics", {})),
        external_evaluation_request_preview={
            "proposal_kind": "external_evaluation_request",
            "subject_ref": request.candidate_pool_ref,
            "candidate_refs": ranked,
            "reason": stopped or "top-ranked candidates require external validation",
            "request_performed": False,
        },
        external_evaluation_request=external_evaluation_request,
        bridge_quality_gate=gate,
        evidence_record=evidence,
        blockers=blockers,
        warnings=list(request.benchmark_payload.get("limitations", [])),
        next_actions=["review_round_decision_before_any_new_work"] if stopped else [
            "bind_model_prediction_evidence_before_external_evaluation",
            "create_authorized_evaluation_request_before_resource_use",
            "keep_registry_promotion_blocked_until_review",
        ],
        active_learning_rank_ready=gate.status == GateStatus.PASS,
        registry_candidate=gate.status == GateStatus.PASS,
        external_evaluation_request_preview_ready=gate.status == GateStatus.PASS,
        source_refs=list(
            dict.fromkeys(
                [
                    *request.source_refs,
                    *(
                        request.candidate_predictions.source_refs
                        if request.candidate_predictions
                        else ()
                    ),
                ]
            )
        ),
    )


def _ranked_candidates(payload: dict[str, Any], top_k: int) -> list[str]:
    return [
        str(item["candidate_ref"])
        for item in _ranked_candidate_records(payload, top_k)
        if item.get("candidate_ref")
    ]


def _ranked_candidate_records(
    payload: dict[str, Any], top_k: int, score_field: str = "score",
    *, withheld: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    if withheld is None:
        withheld = _validate_candidates(payload, None, score_field=score_field)
    rows = payload.get("candidate_scores", [])
    candidates = [row for row in rows if row["candidate_ref"] not in withheld]
    # Taking a small prefix should not require a full sort of a large pool.
    # A budgeted round still needs all records for parent and cost filtering.
    ranked = nsmallest(top_k, candidates, key=lambda item: (-item[score_field], item["candidate_ref"]))
    return [dict(item) for item in ranked]


def _validate_candidates(
    payload: dict[str, Any], criterion: MlActiveLearningSelectionCriterion | None,
    *, score_field: str = "score",
) -> dict[str, str]:
    if criterion is not None:
        score_field = criterion.score_field
    uncertainty_field = criterion.uncertainty_field if criterion else "uncertainty"
    candidates = payload.get("candidate_scores", [])
    if not isinstance(candidates, list):
        raise ValueError("candidate_scores must be a list")
    seen: set[str] = set()
    rejection = benchmark_filter(payload)
    parents: dict[str, str] = {}
    withheld = {}
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("candidate score must be an object")
        candidate = candidate_reference(item)
        if candidate in seen:
            raise ValueError("candidate_ref must be unique")
        seen.add(candidate)
        parent = candidate_parent(item)
        if parent:
            parents[candidate] = parent
        reason = rejection(item) or ("unverified" if parent == "" else None)
        if reason:
            withheld[candidate] = reason
        value = item.get(score_field)
        if not (reason and value is None) and not finite_number(value):
            raise ValueError(f"candidate {score_field} must be finite numeric data")
        if "prediction" in item and not (reason and item["prediction"] is None) and not finite_number(
            item["prediction"]
        ):
            raise ValueError("candidate prediction must be finite numeric data")
        # An absent uncertainty can be reported and skipped. A present value
        # must not be coerced into a usable uncertainty, even when it is zero.
        if uncertainty_field in item and not (reason and item[uncertainty_field] is None):
            validate_uncertainty(item[uncertainty_field])
    protect_siblings(parents, withheld)
    return withheld


def _bridge_quality_gate(
    request: MlActiveLearningBridgeRequest,
    ranked_candidate_refs: list[str],
    ranked_candidate_records: list[dict[str, Any]],
    stopped: str | None = None,
) -> GateResult:
    blockers: list[str] = []
    if not request.benchmark_payload.get("benchmark_id"):
        blockers.append("benchmark_id_required")
    if not request.benchmark_payload.get("metrics"):
        blockers.append("benchmark_metrics_required")
    if stopped:
        blockers.append("active_learning_stopped:" + stopped)
    elif not ranked_candidate_refs:
        blockers.append("ranked_candidate_refs_required")
    if not request.selection_criteria:
        blockers.append("selection_criteria_required")
    for criterion in request.selection_criteria:
        if any(criterion.uncertainty_field not in item for item in ranked_candidate_records):
            blockers.append("candidate_uncertainty_required")
            break
    status = GateStatus.PASS if not blockers else GateStatus.BLOCKED
    return GateResult(
        gate_id=f"ml.active_learning_bridge.{request.request_id}",
        status=status,
        severity=Severity.INFO if status == GateStatus.PASS else Severity.HIGH,
        message=f"No new proposals: {stopped}." if stopped else (
            "ML active learning fixture produced a ranked candidate preview."
            if status == GateStatus.PASS
            else "ML active learning fixture is missing ranking prerequisites."
        ),
        evidence_refs=[request.training_preview.benchmark_summary_ref],
        blockers=blockers,
        recommendations=(
            []
            if status == GateStatus.PASS
            else ["return to benchmark preview before acquisition ranking"]
        ),
    )


def _bridge_evidence_id(request: MlActiveLearningBridgeRequest) -> str:
    return f"evidence.{request.request_id}.model-prediction"


def _bridge_evidence_record(
    request: MlActiveLearningBridgeRequest,
    gate: GateResult,
    ranked_candidate_refs: list[str],
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=_bridge_evidence_id(request),
        level=EvidenceLevel.MODEL_PREDICTION,
        claim_eligibility=ClaimEligibility.INTERNAL_REVIEW,
        artifact_refs=[
            DomainRef(
                ref_id=request.training_preview.benchmark_summary_ref,
                ref_type="artifact",
            ),
            *(
                [
                    DomainRef(
                        ref_id=request.candidate_predictions.request.pool_artifact.artifact_id,
                        ref_type="artifact",
                    ),
                    DomainRef(
                        ref_id=request.candidate_predictions.request.prediction_artifact.artifact_id,
                        ref_type="artifact",
                    ),
                ]
                if request.candidate_predictions
                else []
            ),
        ],
        gate_refs=[DomainRef(ref_id=gate.gate_id, ref_type="gate_result")],
        gate_statuses=[gate.status],
        extraction_method="chem_compute_ml.build_ml_active_learning_bridge",
        confidence=(
            "imported_candidate_bytes_only"
            if request.candidate_predictions
            else "fixture_model_prediction"
        ),
        summary=(
            "Imported candidate files support proposal review only; inference unverified."
            if request.candidate_predictions
            else "ML fixture ranking can support proposal review only."
        ),
        limitations=[
            "model prediction is not an accepted scientific claim",
            "external evaluation has not been requested or collected",
            "model registry candidate has not been written or promoted",
            f"ranked candidates: {', '.join(ranked_candidate_refs)}",
        ],
    )


def _model_registry_candidate(
    request: MlActiveLearningBridgeRequest,
) -> MlModelRegistryCandidate:
    metric_evidence_refs = [
        record.evidence_id for record in request.training_preview.metric_evidence
    ]
    return MlModelRegistryCandidate(
        candidate_id=f"registry-candidate.{request.request_id}",
        model_card_ref=f"model-card.{request.request_id}",
        model_family=request.training_preview.model_family,
        training_preview_ref=request.training_preview.preview_id,
        training_evidence_ref=request.training_preview.metric_evidence_record.evidence_id,
        metric_evidence_refs=metric_evidence_refs,
        model_output_contract_ref=request.training_preview.model_output_contract.contract_id,
        limitations=[
            "registry candidate only; no registry write performed",
            "training and benchmark execution remain blocked",
            "external evaluation has not been collected",
        ],
    )


def _campaign_task_proposals(
    request: MlActiveLearningBridgeRequest,
    ranked_candidate_records: list[dict[str, Any]],
    evidence: EvidenceRecord,
    decision: RoundDecision | None,
) -> list[MlCampaignTaskProposal]:
    criterion = request.selection_criteria[0]
    training = request.training_preview
    provenance = MlPredictionProvenance(
        dataset_ref=training.dataset_ref,
        dataset_content_hash=training.dataset_content_hash,
        dataset_validation_sha256=training.dataset_validation_sha256,
        evaluation_receipt_sha256=(
            training.prediction_evaluation.receipt_sha256
            if training.prediction_evaluation is not None
            else None
        ),
        feature_recipe_ref=training.feature_recipe_ref,
        split_strategy_ref=training.split_strategy_ref,
        group_columns=training.group_columns,
        model_artifact_ref=training.model_output_contract.model_artifact_ref,
        model_family=training.model_family,
        model_output_contract_ref=training.model_output_contract.contract_id,
        training_profile_ref=training.training_profile_ref,
        training_preview_ref=training.preview_id,
        training_determinism_key=training.determinism_key,
        training_evidence_ref=training.metric_evidence_record.evidence_id,
        benchmark_id=str(request.benchmark_payload["benchmark_id"]),
        benchmark_payload_sha256=durable_state_payload_sha256(request.benchmark_payload),
        round_budget_sha256=decision.budget_sha256 if decision else None,
        candidate_pool_ref=request.candidate_pool_ref,
        source_refs=tuple(sorted(set(request.source_refs + training.source_refs))),
    )
    proposals: list[MlCampaignTaskProposal] = []
    imported_records = (
        {item.candidate_ref: item for item in request.candidate_predictions.eligible_candidate_scores}
        if request.candidate_predictions
        else {}
    )
    for rank, item in enumerate(ranked_candidate_records, start=1):
        candidate_ref = str(item["candidate_ref"])
        uncertainty = float(item[criterion.uncertainty_field])
        selection_score = float(item[criterion.score_field])
        candidate_provenance = provenance
        if request.candidate_predictions is not None:
            evaluation_request = request.candidate_predictions.request.evaluation_receipt.request
            candidate_provenance = MlPredictionProvenance.model_validate(
                {
                    **provenance.model_dump(),
                    "feature_recipe_sha256": durable_state_payload_sha256(
                        evaluation_request.dataset_snapshot.feature_recipe.model_dump(mode="json")
                    ),
                    "model_artifact_sha256": evaluation_request.model_artifact.sha256,
                    "source_refs": tuple(
                        sorted(
                            set(
                                (
                                    *provenance.source_refs,
                                    *request.candidate_predictions.source_refs,
                                )
                            )
                        )
                    ),
                    "candidate_prediction_binding_required": True,
                    "candidate_prediction_binding": _candidate_binding(
                        request.candidate_predictions, imported_records[candidate_ref]
                    ),
                }
            )
        evidence_refs = [
            evidence.evidence_id,
            training.metric_evidence_record.evidence_id,
        ]
        if request.candidate_predictions:
            evidence_refs.extend((
                request.candidate_predictions.receipt_sha256,
                request.candidate_predictions.request.pool_artifact.artifact_id,
                request.candidate_predictions.request.prediction_artifact.artifact_id,
            ))
        # The standalone queue proposal must retain selection sources even
        # when they appear only on the criterion, not on the training preview.
        recorded = set(evidence_refs).union(candidate_provenance.source_refs)
        evidence_refs.extend(ref for ref in dict.fromkeys(criterion.evidence_refs) if ref not in recorded)
        proposals.append(
            MlCampaignTaskProposal(
                proposal_id=f"proposal.{request.request_id}.{rank}",
                campaign_task_ref=f"campaign-task.{request.request_id}.{rank}",
                candidate_ref=candidate_ref,
                rank=rank,
                selection_score=selection_score,
                uncertainty=uncertainty,
                selection_criterion_ref=criterion.criterion_id,
                selection_rationale=(
                    f"{criterion.criterion_id} selected {candidate_ref} "
                    f"with {criterion.score_field}={selection_score} and "
                    f"{criterion.uncertainty_field}={uncertainty}; "
                    f"evidence={evidence.evidence_id}"
                ),
                evidence_refs=evidence_refs,
                required_next_actions=[
                    "create_campaign_task_after_review",
                    "bind_external_evaluation_authorization_before_resource_use",
                    "keep_model_registry_promotion_blocked",
                ],
                prediction_provenance=candidate_provenance,
                prediction_provenance_sha256=durable_state_payload_sha256(
                    candidate_provenance.model_dump(mode="json")
                ),
            )
        )
    return proposals
