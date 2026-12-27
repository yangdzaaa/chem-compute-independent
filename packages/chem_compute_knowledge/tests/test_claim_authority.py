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

NOW = datetime(2026, 7, 21, 17, 0, tzinfo=UTC)
SHA = "e" * 64


def _evidence(**overrides: object) -> ClaimEvidenceBinding:
    payload = {
        "evidence_package_ref": "evidence.package.claim",
        "evidence_package_sha256": SHA,
        "evidence_level": EvidenceLevel.AUTHORIZED_REAL_COMPUTE,
        "scientific_gates_passed": True,
        "endpoint_inclusive": True,
        "endpoint_energy_hash": "a" * 64,
        "image_energy_hash": "b" * 64,
    }
    payload.update(overrides)
    return ClaimEvidenceBinding(**payload)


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


def _request(tier, **evidence):
    return ClaimQualificationRequest(
        campaign_id="campaign.a", task_key="task.1", requested_tier=tier,
        evidence=_evidence(**evidence), method_profile_ref="vasp.neb.scientific.v1",
        method_profile_sha256=SHA, reviewer_state="approved", requested_at=NOW,
    )


@pytest.mark.parametrize("level", list(EvidenceLevel))
@pytest.mark.parametrize("tier", list(ClaimQualificationTier))
def test_claim_qualification_obeys_core_evidence_ceiling(level, tier):
    result = evaluate_claim_qualification(_request(tier, evidence_level=level))
    assert ELIGIBILITY_RANK[result.claim_eligibility] <= ELIGIBILITY_RANK[EVIDENCE_LEVEL_CEILING[level]]
    if level in {EvidenceLevel.FIXTURE, EvidenceLevel.PARSER_REPLAY}:
        if tier is not ClaimQualificationTier.SCREENING:
            assert result.achieved_tier is None and result.blockers
        assert not result.can_release_claim
    if level is EvidenceLevel.AUTHORIZED_REAL_COMPUTE:
        assert result.achieved_tier is tier


def test_qualification_decision_tracks_evidence_and_method():
    request = _request(ClaimQualificationTier.CI_NEB_CONVERGED)
    revised = request.model_copy(update={"method_profile_sha256": "d"*64})
    other_path = _request(ClaimQualificationTier.CI_NEB_CONVERGED, image_energy_hash="c"*64)
    assert len({evaluate_claim_qualification(q).decision_sha256 for q in (request, revised, other_path)}) == 3


def test_blocked_internal_decision_does_not_promote_background():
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


def test_review_decision_tracks_wording_and_rechecks_legacy_evidence():
    ready = evaluate_claim_qualification(_request(ClaimQualificationTier.CLAIM_READY))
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
    rejected = decide_claim_release(request.model_copy(update={"requested_decision": ClaimReleaseDecisionKind.REJECT}))
    assert rejected.decision is ClaimReleaseDecisionKind.REJECT
    assert rejected.claim_eligibility is ClaimEligibility.BACKGROUND_ONLY
    assert not decision.claim_release_performed
