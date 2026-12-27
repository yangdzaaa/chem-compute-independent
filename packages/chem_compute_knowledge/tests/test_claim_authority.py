from __future__ import annotations

from datetime import UTC, datetime

import pytest
from chem_compute_core.contracts import (
    ELIGIBILITY_RANK,
    EVIDENCE_LEVEL_CEILING,
    ClaimEligibility,
    EvidenceLevel,
)
from chem_compute_knowledge.claim_authority import (
    ClaimEvidenceBinding,
    ClaimQualificationRequest,
    ClaimQualificationResult,
    ClaimQualificationTier,
    ClaimReleaseDecisionKind,
    ClaimReleaseRequest,
    decide_claim_release,
    evaluate_claim_qualification,
)
from pydantic import ValidationError

NOW = datetime(2026, 7, 21, 17, 0, tzinfo=UTC)
SHA = "e" * 64


def _evidence(
    *,
    evidence_level: EvidenceLevel = EvidenceLevel.AUTHORIZED_REAL_COMPUTE,
    endpoint_inclusive: bool = True,
    endpoint_energy_hash: str | None = "a" * 64,
    image_energy_hash: str | None = "b" * 64,
) -> ClaimEvidenceBinding:
    return ClaimEvidenceBinding(
        evidence_package_ref="evidence.package.claim",
        evidence_package_sha256=SHA,
        evidence_level=evidence_level,
        scientific_gates_passed=True,
        endpoint_inclusive=endpoint_inclusive,
        endpoint_energy_hash=endpoint_energy_hash,
        image_energy_hash=image_energy_hash,
    )


def test_claim_tiers_require_endpoint_and_real_evidence() -> None:
    screening = evaluate_claim_qualification(
        ClaimQualificationRequest(
            campaign_id="campaign.a",
            task_key="task.1",
            requested_tier=ClaimQualificationTier.SCREENING,
            evidence=_evidence(
                evidence_level=EvidenceLevel.FIXTURE,
                endpoint_inclusive=False,
                endpoint_energy_hash=None,
                image_energy_hash=None,
            ),
            method_profile_ref="vasp.neb.scientific.v1",
            method_profile_sha256=SHA,
            reviewer_state="draft",
            requested_at=NOW,
        )
    )
    assert screening.achieved_tier is ClaimQualificationTier.SCREENING
    assert screening.can_release_claim is False

    blocked = evaluate_claim_qualification(
        ClaimQualificationRequest(
            campaign_id="campaign.a",
            task_key="task.1",
            requested_tier=ClaimQualificationTier.CLAIM_READY,
            evidence=_evidence(endpoint_inclusive=False),
            method_profile_ref="vasp.neb.scientific.v1",
            method_profile_sha256=SHA,
            reviewer_state="approved",
            requested_at=NOW,
        )
    )
    assert blocked.achieved_tier is None
    assert "endpoint_inclusive_profile_required" in blocked.blockers


def test_claim_release_requires_durable_package_and_claim_ready() -> None:
    ready = evaluate_claim_qualification(
        ClaimQualificationRequest(
            campaign_id="campaign.a",
            task_key="task.1",
            requested_tier=ClaimQualificationTier.CLAIM_READY,
            evidence=_evidence(),
            method_profile_ref="vasp.neb.scientific.v1",
            method_profile_sha256=SHA,
            reviewer_state="approved",
            requested_at=NOW,
        )
    )
    assert ready.can_release_claim is True
    assert ready.claim_eligibility is ClaimEligibility.ACCEPTED_CLAIM

    released = decide_claim_release(
        ClaimReleaseRequest(
            campaign_id="campaign.a",
            task_key="task.1",
            qualification=ready,
            requested_decision=ClaimReleaseDecisionKind.RELEASE,
            wording="NEB barrier is claim-ready under profile v1",
            reviewer_state="approved",
            target_audience="external",
            durable_evidence_package_ref="evidence.package.claim",
            durable_evidence_package_sha256=SHA,
            requested_at=NOW,
        )
    )
    assert released.claim_release_performed is False
    assert released.decision is ClaimReleaseDecisionKind.HOLD
    assert "core_release_policy_blocked" in released.blockers
    assert released.scientific_success is False

    tampered = decide_claim_release(
        ClaimReleaseRequest(
            campaign_id="campaign.a",
            task_key="task.1",
            qualification=ready,
            requested_decision=ClaimReleaseDecisionKind.RELEASE,
            wording="forged",
            reviewer_state="approved",
            target_audience="external",
            durable_evidence_package_ref="evidence.package.claim",
            durable_evidence_package_sha256="f" * 64,
            requested_at=NOW,
        )
    )
    assert tampered.claim_release_performed is False
    assert "durable_evidence_package_hash_mismatch" in tampered.blockers


def test_fabricated_qualification_cannot_release_claim() -> None:
    fabricated = ClaimQualificationResult(
        campaign_id="campaign.a",
        task_key="task.1",
        achieved_tier=ClaimQualificationTier.CLAIM_READY,
        claim_eligibility=ClaimEligibility.ACCEPTED_CLAIM,
        evidence_package_ref="evidence.package.claim",
        evidence_package_sha256=SHA,
        blockers=(),
        decision_sha256="f" * 64,
        can_release_claim=True,
        fabricated_by_mcp=False,
    )

    result = decide_claim_release(
        ClaimReleaseRequest(
            campaign_id="campaign.a",
            task_key="task.1",
            qualification=fabricated,
            requested_decision=ClaimReleaseDecisionKind.RELEASE,
            wording="forged release",
            reviewer_state="approved",
            target_audience="external",
            durable_evidence_package_ref="evidence.package.claim",
            durable_evidence_package_sha256=SHA,
            requested_at=NOW,
        )
    )

    assert result.claim_release_performed is False
    assert result.decision is ClaimReleaseDecisionKind.HOLD
    assert "core_release_policy_blocked" in result.blockers
    assert "qualification_evidence_level_missing" in result.blockers
    assert result.claim_eligibility is ClaimEligibility.BACKGROUND_ONLY


def _request(
    tier: ClaimQualificationTier,
    *,
    evidence_level: EvidenceLevel = EvidenceLevel.AUTHORIZED_REAL_COMPUTE,
    image_energy_hash: str | None = "b" * 64,
) -> ClaimQualificationRequest:
    return ClaimQualificationRequest(
        campaign_id="campaign.a", task_key="task.1", requested_tier=tier,
        evidence=_evidence(evidence_level=evidence_level, image_energy_hash=image_energy_hash),
        method_profile_ref="vasp.neb.scientific.v1",
        method_profile_sha256=SHA, reviewer_state="approved", requested_at=NOW,
    )


@pytest.mark.parametrize("level", list(EvidenceLevel))
@pytest.mark.parametrize("tier", list(ClaimQualificationTier))
def test_claim_qualification_obeys_core_evidence_ceiling(
    level: EvidenceLevel, tier: ClaimQualificationTier,
) -> None:
    result = evaluate_claim_qualification(_request(tier, evidence_level=level))
    assert ELIGIBILITY_RANK[result.claim_eligibility] <= ELIGIBILITY_RANK[EVIDENCE_LEVEL_CEILING[level]]
    if level in {EvidenceLevel.FIXTURE, EvidenceLevel.PARSER_REPLAY}:
        if tier is not ClaimQualificationTier.SCREENING:
            assert result.achieved_tier is None and result.blockers
        assert not result.can_release_claim
    if level in {EvidenceLevel.AUTHORIZED_REAL_COMPUTE, EvidenceLevel.REPRODUCED_REAL_COMPUTE}:
        assert result.achieved_tier is tier
        assert result.can_release_claim is (tier is ClaimQualificationTier.CLAIM_READY)
    if level is EvidenceLevel.REMOTE_RECEIPT:
        assert result.achieved_tier is None
        assert result.claim_eligibility is ClaimEligibility.ENGINEERING_VALIDATION
        assert not result.can_release_claim


@pytest.mark.parametrize("level", [
    EvidenceLevel.PRIMARY_LITERATURE, EvidenceLevel.CURATED_DATASET, EvidenceLevel.MODEL_PREDICTION,
])
@pytest.mark.parametrize("tier", [
    ClaimQualificationTier.CI_NEB_CONVERGED, ClaimQualificationTier.STATIC_PROFILE_READY,
    ClaimQualificationTier.CLAIM_READY,
])
def test_imported_profile_requires_real_compute(level: EvidenceLevel, tier: ClaimQualificationTier) -> None:
    result = evaluate_claim_qualification(_request(tier))
    stored = result.model_dump(mode="json")
    stored["evidence_level"] = level.value
    with pytest.raises(ValidationError, match="evidence level"):
        ClaimQualificationResult.model_validate(stored)


def test_unknown_level_is_invalid_not_a_legacy_receipt() -> None:
    result = evaluate_claim_qualification(_request(ClaimQualificationTier.CLAIM_READY))
    stored = result.model_dump(mode="json")
    stored["evidence_level"] = "unrecognized_real_compute"
    with pytest.raises(ValidationError, match="evidence_level"):
        ClaimQualificationResult.model_validate(stored)


def test_remote_receipt_cannot_stand_in_for_a_screening_calculation() -> None:
    result = evaluate_claim_qualification(_request(ClaimQualificationTier.SCREENING))
    stored = result.model_dump(mode="json")
    stored["evidence_level"] = EvidenceLevel.REMOTE_RECEIPT.value
    with pytest.raises(ValidationError, match="evidence level"):
        ClaimQualificationResult.model_validate(stored)


def test_qualification_decision_tracks_evidence_and_method() -> None:
    request = _request(ClaimQualificationTier.CI_NEB_CONVERGED)
    revised = request.model_copy(update={"method_profile_sha256": "d"*64})
    other_path = _request(ClaimQualificationTier.CI_NEB_CONVERGED, image_energy_hash="c"*64)
    assert len({evaluate_claim_qualification(q).decision_sha256 for q in (request, revised, other_path)}) == 3


def test_blocked_internal_decision_does_not_promote_background() -> None:
    result = evaluate_claim_qualification(_request(
        ClaimQualificationTier.CLAIM_READY, evidence_level=EvidenceLevel.LITERATURE_BACKGROUND
    ))
    request = ClaimReleaseRequest(
        campaign_id=result.campaign_id, task_key=result.task_key, qualification=result,
        requested_decision=ClaimReleaseDecisionKind.INTERNAL_ONLY,
        wording="background", reviewer_state="approved", target_audience="internal",
        durable_evidence_package_ref=result.evidence_package_ref,
        durable_evidence_package_sha256=result.evidence_package_sha256, requested_at=NOW,
    )
    decision = decide_claim_release(request)
    assert decision.decision is ClaimReleaseDecisionKind.HOLD and decision.blockers
    assert decision.claim_eligibility is ClaimEligibility.BACKGROUND_ONLY
    assert not decision.claim_release_performed


@pytest.mark.parametrize("level", [
    EvidenceLevel.AUTHORIZED_REAL_COMPUTE, EvidenceLevel.REPRODUCED_REAL_COMPUTE,
])
def test_review_decision_tracks_wording_and_rechecks_legacy_evidence(level: EvidenceLevel) -> None:
    ready = evaluate_claim_qualification(_request(ClaimQualificationTier.CLAIM_READY, evidence_level=level))
    ready = ClaimQualificationResult.model_validate_json(ready.model_dump_json())
    assert ready.evidence_level is level
    request = ClaimReleaseRequest(
        campaign_id=ready.campaign_id, task_key=ready.task_key, qualification=ready,
        requested_decision=ClaimReleaseDecisionKind.INTERNAL_ONLY,
        wording="compare profile A", reviewer_state="approved", target_audience="internal",
        durable_evidence_package_ref=ready.evidence_package_ref,
        durable_evidence_package_sha256=ready.evidence_package_sha256, requested_at=NOW,
    )
    decision = decide_claim_release(request)
    assert decision.decision is ClaimReleaseDecisionKind.INTERNAL_ONLY and not decision.blockers
    assert decision.claim_eligibility is ClaimEligibility.INTERNAL_REVIEW
    external = decide_claim_release(request.model_copy(update={
        "requested_decision": ClaimReleaseDecisionKind.RELEASE, "target_audience": "external",
    }))
    assert external.decision is ClaimReleaseDecisionKind.HOLD
    assert "core_release_policy_blocked" in external.blockers
    assert not external.claim_release_performed and not external.scientific_success
    revised = decide_claim_release(request.model_copy(update={"wording": "compare profile B"}))
    assert revised.decision_sha256 != decision.decision_sha256
    old = ready.model_dump(mode="json", exclude={"evidence_level"})
    old["contract_version"] = "chem_compute_knowledge.claim_authority.v2"
    for change, expected in (
        ({"qualification": ClaimQualificationResult.model_validate(old)}, "qualification_evidence_level_missing"),
        ({"reviewer_state": "pending"}, "reviewer_not_approved"),
        ({"durable_evidence_package_ref": "different"}, "durable_evidence_package_ref_mismatch"),
        ({"task_key": "task.2"}, "qualification_key_mismatch"),
    ):
        held = decide_claim_release(request.model_copy(update=change))
        assert held.decision is ClaimReleaseDecisionKind.HOLD and expected in held.blockers
        if expected == "qualification_evidence_level_missing":
            assert held.claim_eligibility is ClaimEligibility.BACKGROUND_ONLY
    rejected = decide_claim_release(request.model_copy(update={"requested_decision": ClaimReleaseDecisionKind.REJECT}))
    assert rejected.decision is ClaimReleaseDecisionKind.REJECT
    assert rejected.claim_eligibility is ClaimEligibility.BACKGROUND_ONLY
    assert not decision.claim_release_performed
