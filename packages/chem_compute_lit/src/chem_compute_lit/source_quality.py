from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_lit.identifiers import normalize_doi
from chem_compute_lit.source_route import (
    BACKGROUND_ONLY_SOURCE_TYPES,
    EVIDENCE_CANDIDATE_SOURCE_TYPES,
    FORBIDDEN_SOURCE_ROUTE_OUTPUTS,
    SourceRoutePackage,
)


def _source_dois(candidate: Mapping[str, object]) -> set[str]:
    """Recognize DOI aliases in provider records without rewriting the original reference."""
    ref = str(candidate["source_ref"]).strip()
    dois = set()
    for value in (ref.removeprefix("crossref:"), candidate.get("doi"), candidate.get("url")):
        if not value:
            continue
        try:
            dois.add(normalize_doi(value))
        except ValueError:
            # A provider may identify a source by a non-DOI reference.
            continue
    return dois


class SourceQualityGate(BaseModel):
    model_config = ConfigDict(frozen=True)

    gate_id: str
    route_package_ref: str
    status: str
    accepted_source_refs: list[str] = Field(default_factory=list)
    rejected_source_refs: list[str] = Field(default_factory=list)
    background_only_source_refs: list[str] = Field(default_factory=list)
    method_evidence_source_refs: list[str] = Field(default_factory=list)
    parameter_evidence_source_refs: list[str] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)
    no_claim_boundary: bool = True
    forbidden_outputs: list[str] = Field(
        default_factory=lambda: list(FORBIDDEN_SOURCE_ROUTE_OUTPUTS)
    )

    @model_validator(mode="after")
    def _validate_gate(self) -> SourceQualityGate:
        if self.status not in {"pass", "blocked"}:
            raise ValueError("status must be pass or blocked")
        return self


class SourceQualityGateRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    route_package: SourceRoutePackage


def evaluate_source_quality_gate(
    request: SourceQualityGateRequest | Mapping[str, Any],
) -> SourceQualityGate:
    gate_request = (
        request
        if isinstance(request, SourceQualityGateRequest)
        else SourceQualityGateRequest.model_validate(request)
    )
    route_package = gate_request.route_package

    accepted_source_refs: list[str] = []
    rejected_source_refs: list[str] = []
    background_only_source_refs: list[str] = []
    method_evidence_source_refs: list[str] = []
    parameter_evidence_source_refs: list[str] = []
    rejected_roles: set[str] = set()
    flags: set[str] = set()
    dois_by_ref: dict[str, set[str]] = {}
    background_ids: set[str] = set()
    seen_by_role: dict[str, set[str]] = {"method": set(), "parameter": set()}
    # Resolve all records before admitting any one of them, regardless of input order.
    for candidate in route_package.source_candidates:
        ref = str(candidate["source_ref"]).strip()
        dois_by_ref.setdefault(ref, set()).update(_source_dois(candidate))
        if str(candidate["source_type"]).strip().lower() in BACKGROUND_ONLY_SOURCE_TYPES:
            background_ids.add(ref)
    for ref in tuple(background_ids):
        background_ids.update(dois_by_ref[ref])

    for candidate in route_package.source_candidates:
        source_ref = str(candidate["source_ref"])
        source_type = str(candidate["source_type"]).strip().lower()
        evidence_role = str(candidate.get("evidence_role", "background")).strip().lower()
        background_only = source_type in BACKGROUND_ONLY_SOURCE_TYPES
        if background_only:
            background_only_source_refs.append(source_ref)
            if evidence_role in {"method", "parameter", "claim"}:
                rejected_source_refs.append(source_ref)
                rejected_roles.add(evidence_role)
            continue
        dois = dois_by_ref[source_ref.strip()]
        identities = {source_ref.strip(), *dois}
        if len(dois) > 1 or not background_ids.isdisjoint(identities):
            rejected_source_refs.append(source_ref)
            flags.add("source_identity_conflict")
            continue
        if source_type not in EVIDENCE_CANDIDATE_SOURCE_TYPES and evidence_role in {
            "method", "parameter", "claim",
        }:
            rejected_source_refs.append(source_ref)
            flags.add("unclassified_source_rejected")
            continue
        accepted_source_refs.append(source_ref)
        # Preserve each accepted citation, but count the same article once per role.
        if evidence_role in seen_by_role:
            seen = seen_by_role[evidence_role]
            duplicate = not seen.isdisjoint(identities)
            seen.update(identities)
            if duplicate:
                flags.add("duplicate_source_merged")
                continue
        if evidence_role == "method":
            method_evidence_source_refs.append(source_ref)
        if evidence_role == "parameter":
            parameter_evidence_source_refs.append(source_ref)

    quality_flags = [f"background_only_{role}_source_rejected" for role in sorted(rejected_roles)]
    quality_flags.extend(sorted(flags))
    quality_flags.append(
        "parameter_evidence_available"
        if parameter_evidence_source_refs
        else "parameter_evidence_gap"
    )
    status = "blocked" if rejected_source_refs or not parameter_evidence_source_refs else "pass"
    return SourceQualityGate(
        gate_id=f"source-quality.{route_package.route_id}",
        route_package_ref=route_package.route_id,
        status=status,
        accepted_source_refs=accepted_source_refs,
        rejected_source_refs=rejected_source_refs,
        background_only_source_refs=background_only_source_refs,
        method_evidence_source_refs=method_evidence_source_refs,
        parameter_evidence_source_refs=parameter_evidence_source_refs,
        quality_flags=quality_flags,
    )
