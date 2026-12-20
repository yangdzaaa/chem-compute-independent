from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_lit.source_route import (
    BACKGROUND_ONLY_SOURCE_TYPES,
    DATA_SOURCE_TYPES,
    FORBIDDEN_SOURCE_ROUTE_OUTPUTS,
    OFFICIAL_REFERENCE_SOURCE_TYPES,
    PRIMARY_RESEARCH_SOURCE_TYPES,
    SourceRoutePackage,
)

_PARAMETER_EVIDENCE_SOURCE_TYPES = (
    PRIMARY_RESEARCH_SOURCE_TYPES | OFFICIAL_REFERENCE_SOURCE_TYPES | DATA_SOURCE_TYPES
)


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
        accepted_source_refs.append(source_ref)
        if evidence_role == "method":
            method_evidence_source_refs.append(source_ref)
        if evidence_role == "parameter" and source_type in _PARAMETER_EVIDENCE_SOURCE_TYPES:
            parameter_evidence_source_refs.append(source_ref)

    quality_flags = [f"background_only_{role}_source_rejected" for role in sorted(rejected_roles)]
    quality_flags.append(
        "parameter_evidence_available"
        if parameter_evidence_source_refs
        else "parameter_evidence_gap"
    )
    status = "blocked" if rejected_roles or not parameter_evidence_source_refs else "pass"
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
