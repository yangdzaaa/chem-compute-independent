"""Durable claim qualification tiers and release authority.

Scheduler completion and parser success cannot fabricate claim release.
Only complete durable evidence with matching tier gates can advance state.
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
from typing import Self

from chem_compute_core.contracts import (
    ELIGIBILITY_RANK,
    EVIDENCE_LEVEL_CEILING,
    ClaimEligibility,
    ClaimReleasePolicy,
    ClaimReleaseState,
    DomainRef,
    EvidenceLevel,
    EvidenceRecord,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CLAIM_AUTHORITY_CONTRACT_VERSION = "chem_compute_knowledge.claim_authority.v3"
_SHA256_PATTERN = "^[0-9a-f]{64}$"
_REAL_COMPUTE_LEVELS = {EvidenceLevel.AUTHORIZED_REAL_COMPUTE, EvidenceLevel.REPRODUCED_REAL_COMPUTE}
_SCREENING_LEVELS = _REAL_COMPUTE_LEVELS | {EvidenceLevel.PARSER_REPLAY, EvidenceLevel.FIXTURE}


class ClaimQualificationTier(StrEnum):
    SCREENING = "screening"
    CI_NEB_CONVERGED = "ci_neb_converged"
    STATIC_PROFILE_READY = "static_profile_ready"
    CLAIM_READY = "claim_ready"


class ClaimReleaseDecisionKind(StrEnum):
    HOLD = "hold"
    INTERNAL_ONLY = "internal_only"
    RELEASE = "release"
    REJECT = "reject"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ClaimEvidenceBinding(_FrozenModel):
    evidence_package_ref: str = Field(min_length=1)
    evidence_package_sha256: str = Field(pattern=_SHA256_PATTERN)
    evidence_level: EvidenceLevel
    scientific_gates_passed: bool
    endpoint_inclusive: bool
    endpoint_energy_hash: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    image_energy_hash: str | None = Field(default=None, pattern=_SHA256_PATTERN)

    @field_validator("evidence_package_sha256", "endpoint_energy_hash", "image_energy_hash")
    @classmethod
    def normalize_sha(cls, value: str | None) -> str | None:
        return None if value is None else value.lower()


class ClaimQualificationRequest(_FrozenModel):
    campaign_id: str = Field(min_length=1)
    task_key: str = Field(min_length=1)
    requested_tier: ClaimQualificationTier
    evidence: ClaimEvidenceBinding
    method_profile_ref: str = Field(min_length=1)
    method_profile_sha256: str = Field(pattern=_SHA256_PATTERN)
    reviewer_state: str = Field(min_length=1)
    requested_at: datetime

    @field_validator("method_profile_sha256")
    @classmethod
    def normalize_profile_sha(cls, value: str) -> str:
        return value.lower()


class ClaimQualificationResult(_FrozenModel):
    contract_version: str = CLAIM_AUTHORITY_CONTRACT_VERSION
    campaign_id: str
    task_key: str
    achieved_tier: ClaimQualificationTier | None
    claim_eligibility: ClaimEligibility
    # Older decisions did not persist the source level. They remain readable
    # but cannot be turned into an authorized computation at release time.
    evidence_level: EvidenceLevel | None = None
    evidence_package_ref: str
    evidence_package_sha256: str = Field(pattern=_SHA256_PATTERN)
    blockers: tuple[str, ...] = ()
    decision_sha256: str = Field(pattern=_SHA256_PATTERN)
    can_release_claim: bool = False
    fabricated_by_mcp: bool = False

    @model_validator(mode="after")
    def validate_flags(self) -> Self:
        if self.fabricated_by_mcp:
            raise ValueError("claim qualification cannot be fabricated by MCP callers")
        ceiling = None
        if self.evidence_level is not None:
            ceiling = EVIDENCE_LEVEL_CEILING[self.evidence_level]
            if ELIGIBILITY_RANK[self.claim_eligibility] > ELIGIBILITY_RANK[ceiling]:
                raise ValueError("claim eligibility exceeds evidence level")
            # A general claim ceiling does not establish a computed reaction profile.
            if self.achieved_tier is not None:
                allowed = (
                    _SCREENING_LEVELS if self.achieved_tier is ClaimQualificationTier.SCREENING
                    else _REAL_COMPUTE_LEVELS
                )
                if self.evidence_level not in allowed:
                    raise ValueError("evidence level cannot support the achieved qualification tier")
        if self.blockers or self.achieved_tier is None:
            expected_eligibility = (
                ClaimEligibility.BACKGROUND_ONLY if ceiling is ClaimEligibility.BACKGROUND_ONLY
                else ClaimEligibility.ENGINEERING_VALIDATION
            )
            expected_release = False
        elif self.achieved_tier is ClaimQualificationTier.CLAIM_READY:
            expected_eligibility = ClaimEligibility.ACCEPTED_CLAIM
            expected_release = True
        elif self.achieved_tier in {
            ClaimQualificationTier.CI_NEB_CONVERGED,
            ClaimQualificationTier.STATIC_PROFILE_READY,
        }:
            expected_eligibility = ClaimEligibility.INTERNAL_REVIEW
            expected_release = False
        else:
            expected_eligibility = ClaimEligibility.ENGINEERING_VALIDATION
            expected_release = False
        if self.claim_eligibility is not expected_eligibility:
            raise ValueError("claim eligibility must match the achieved qualification tier")
        if self.can_release_claim is not expected_release:
            raise ValueError("claim release flag must match the achieved qualification tier")
        return self


class ClaimReleaseRequest(_FrozenModel):
    campaign_id: str = Field(min_length=1)
    task_key: str = Field(min_length=1)
    qualification: ClaimQualificationResult
    requested_decision: ClaimReleaseDecisionKind
    wording: str = Field(min_length=1)
    reviewer_state: str = Field(min_length=1)
    target_audience: str = Field(min_length=1)
    durable_evidence_package_ref: str = Field(min_length=1)
    durable_evidence_package_sha256: str = Field(pattern=_SHA256_PATTERN)
    requested_at: datetime

    @field_validator("durable_evidence_package_sha256")
    @classmethod
    def normalize_sha(cls, value: str) -> str:
        return value.lower()


class ClaimReleaseResult(_FrozenModel):
    contract_version: str = CLAIM_AUTHORITY_CONTRACT_VERSION
    campaign_id: str
    task_key: str
    decision: ClaimReleaseDecisionKind
    release_state: ClaimReleaseState
    claim_eligibility: ClaimEligibility
    blockers: tuple[str, ...] = ()
    decision_sha256: str = Field(pattern=_SHA256_PATTERN)
    claim_release_performed: bool = False
    scientific_success: bool = False

    @model_validator(mode="after")
    def validate_release_flags(self) -> Self:
        if self.scientific_success:
            raise ValueError("claim release authority cannot mark scientific success")
        if self.claim_release_performed and self.decision is not ClaimReleaseDecisionKind.RELEASE:
            raise ValueError("claim_release_performed requires RELEASE decision")
        return self


def evaluate_claim_qualification(request: ClaimQualificationRequest) -> ClaimQualificationResult:
    request = ClaimQualificationRequest.model_validate(request.model_dump(mode="json"))
    blockers: list[str] = []
    evidence = request.evidence
    ceiling = EVIDENCE_LEVEL_CEILING[evidence.evidence_level]

    if evidence.evidence_level not in _SCREENING_LEVELS:
        blockers.append("evidence_level_insufficient_for_tiering")

    achieved: ClaimQualificationTier | None = ClaimQualificationTier.SCREENING
    if not evidence.scientific_gates_passed:
        blockers.append("scientific_gates_not_passed")
        achieved = None
    else:
        if request.requested_tier in {
            ClaimQualificationTier.CI_NEB_CONVERGED,
            ClaimQualificationTier.STATIC_PROFILE_READY,
            ClaimQualificationTier.CLAIM_READY,
        }:
            if not evidence.endpoint_inclusive:
                blockers.append("endpoint_inclusive_profile_required")
            if not evidence.endpoint_energy_hash or not evidence.image_energy_hash:
                blockers.append("endpoint_and_image_energy_hashes_required")
            if ELIGIBILITY_RANK[ceiling] < ELIGIBILITY_RANK[ClaimEligibility.INTERNAL_REVIEW]:
                blockers.append("evidence_level_below_convergence_review")
            if not blockers:
                achieved = ClaimQualificationTier.CI_NEB_CONVERGED

        if request.requested_tier in {
            ClaimQualificationTier.STATIC_PROFILE_READY,
            ClaimQualificationTier.CLAIM_READY,
        }:
            if evidence.evidence_level not in _REAL_COMPUTE_LEVELS:
                blockers.append("static_profile_requires_authorized_real_compute")
            if not blockers:
                achieved = ClaimQualificationTier.STATIC_PROFILE_READY

        if request.requested_tier is ClaimQualificationTier.CLAIM_READY:
            if request.reviewer_state not in {"approved", "accepted"}:
                blockers.append("claim_ready_requires_reviewer_approval")
            if not blockers:
                achieved = ClaimQualificationTier.CLAIM_READY

    if blockers:
        achieved = None
        eligibility = min(ceiling, ClaimEligibility.ENGINEERING_VALIDATION, key=ELIGIBILITY_RANK.__getitem__)
        can_release = False
    elif achieved is ClaimQualificationTier.CLAIM_READY:
        eligibility = ClaimEligibility.ACCEPTED_CLAIM
        can_release = True
    elif (
        achieved is ClaimQualificationTier.STATIC_PROFILE_READY
        or achieved is ClaimQualificationTier.CI_NEB_CONVERGED
    ):
        eligibility = ClaimEligibility.INTERNAL_REVIEW
        can_release = False
    else:
        eligibility = ClaimEligibility.ENGINEERING_VALIDATION
        can_release = False

    payload = {
        "achieved_tier": None if achieved is None else achieved.value,
        "blockers": blockers,
        "campaign_id": request.campaign_id,
        "contract_version": CLAIM_AUTHORITY_CONTRACT_VERSION,
        "evidence": evidence.model_dump(mode="json"),
        "method_profile_ref": request.method_profile_ref,
        "method_profile_sha256": request.method_profile_sha256,
        "reviewer_state": request.reviewer_state,
        "requested_tier": request.requested_tier.value,
        "task_key": request.task_key,
    }
    decision_sha = sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()
    return ClaimQualificationResult(
        campaign_id=request.campaign_id,
        task_key=request.task_key,
        achieved_tier=achieved,
        evidence_level=evidence.evidence_level,
        claim_eligibility=eligibility,
        evidence_package_ref=evidence.evidence_package_ref,
        evidence_package_sha256=evidence.evidence_package_sha256,
        blockers=tuple(blockers),
        decision_sha256=decision_sha,
        can_release_claim=can_release,
        fabricated_by_mcp=False,
    )


def decide_claim_release(request: ClaimReleaseRequest) -> ClaimReleaseResult:
    request = ClaimReleaseRequest.model_validate(request.model_dump(mode="json"))
    blockers: list[str] = []
    qualification = request.qualification

    if (
        qualification.campaign_id != request.campaign_id
        or qualification.task_key != request.task_key
    ):
        blockers.append("qualification_key_mismatch")
    if request.durable_evidence_package_ref != qualification.evidence_package_ref:
        blockers.append("durable_evidence_package_ref_mismatch")
    if request.durable_evidence_package_sha256 != qualification.evidence_package_sha256:
        blockers.append("durable_evidence_package_hash_mismatch")
    if not qualification.can_release_claim:
        blockers.append("qualification_not_claim_ready")
    if qualification.achieved_tier is not ClaimQualificationTier.CLAIM_READY:
        blockers.append("achieved_tier_not_claim_ready")
    if request.reviewer_state not in {"approved", "accepted"}:
        blockers.append("reviewer_not_approved")
    target_state = {
        ClaimReleaseDecisionKind.HOLD: ClaimReleaseState.NEEDS_MORE_EVIDENCE,
        ClaimReleaseDecisionKind.INTERNAL_ONLY: ClaimReleaseState.INTERNAL_REVIEW,
        ClaimReleaseDecisionKind.RELEASE: ClaimReleaseState.EXTERNAL_RELEASE,
        ClaimReleaseDecisionKind.REJECT: ClaimReleaseState.REJECTED,
    }[request.requested_decision]
    records = []
    if qualification.evidence_level is None:
        blockers.append("qualification_evidence_level_missing")
    else:
        records.append(EvidenceRecord(
            evidence_id=f"qualification:{qualification.decision_sha256}",
            level=qualification.evidence_level,
            claim_eligibility=qualification.claim_eligibility,
            artifact_refs=[DomainRef(
                ref_id=request.durable_evidence_package_ref, ref_type="evidence_package",
            )],
            summary=request.wording,
            limitations=["qualification result is not a persisted release authority"],
        ))
    policy = ClaimReleasePolicy.default(
        policy_id="chem_compute_core.claim_release.default",
        version="1",
    )
    if not policy.allows_state(records, target_state):
        blockers.append("core_release_policy_blocked")
    if blockers and request.requested_decision in {
        ClaimReleaseDecisionKind.RELEASE, ClaimReleaseDecisionKind.INTERNAL_ONLY,
    }:
        decision = ClaimReleaseDecisionKind.HOLD
    else:
        decision = request.requested_decision

    if decision is ClaimReleaseDecisionKind.INTERNAL_ONLY and not blockers:
        release_state = ClaimReleaseState.INTERNAL_REVIEW
        eligibility = ClaimEligibility.INTERNAL_REVIEW
        performed = False
    elif decision is ClaimReleaseDecisionKind.REJECT:
        release_state = ClaimReleaseState.REJECTED
        eligibility = ClaimEligibility.BACKGROUND_ONLY
        performed = False
    else:
        release_state = ClaimReleaseState.NEEDS_MORE_EVIDENCE
        eligibility = (
            ClaimEligibility.BACKGROUND_ONLY
            if qualification.evidence_level is None
            or qualification.claim_eligibility is ClaimEligibility.BACKGROUND_ONLY
            else ClaimEligibility.ENGINEERING_VALIDATION
        )
        performed = False
        if request.requested_decision is ClaimReleaseDecisionKind.RELEASE:
            blockers = list(blockers) or ["release_blocked"]

    payload = {
        "blockers": list(blockers),
        "campaign_id": request.campaign_id,
        "contract_version": CLAIM_AUTHORITY_CONTRACT_VERSION,
        "decision": decision.value,
        "requested_decision": request.requested_decision.value,
        "reviewer_state": request.reviewer_state,
        "wording": request.wording,
        "target_audience": request.target_audience,
        "durable_evidence_package_ref": request.durable_evidence_package_ref,
        "durable_evidence_package_sha256": request.durable_evidence_package_sha256,
        "qualification_sha256": qualification.decision_sha256,
        "task_key": request.task_key,
    }
    decision_sha = sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()
    return ClaimReleaseResult(
        campaign_id=request.campaign_id,
        task_key=request.task_key,
        decision=decision,
        release_state=release_state,
        claim_eligibility=eligibility,
        blockers=tuple(blockers),
        decision_sha256=decision_sha,
        claim_release_performed=performed,
        scientific_success=False,
    )
