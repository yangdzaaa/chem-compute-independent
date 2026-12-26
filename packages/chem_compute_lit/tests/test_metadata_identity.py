from __future__ import annotations

import json

import pytest

from chem_compute_lit import (
    CrossrefRecordedFixtureAdapter,
    SourceQualityGate,
    SourceRoutePackage,
    build_source_route_package,
    evaluate_source_quality_gate,
)

DOI = "10.1103/physrevlett.77.3865"


def _recorded(tmp_path, data):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return CrossrefRecordedFixtureAdapter().replay_works_fixture(fixture_path=path, query="public")


@pytest.mark.parametrize("data", [
    [],
    {"provider_id": "different", "items": []},
    {"provider_id": "provider.crossref", "items": {}},
    {"provider_id": "provider.crossref", "items": ["bad"]},
    {"provider_id": "provider.crossref", "items": [{"DOI": " "}]},
    {"provider_id": "provider.crossref", "items": [{"DOI": "not-a-doi"}]},
    {"provider_id": "provider.crossref", "items": [{"DOI": DOI, "URL": "https://doi.org/10.1234/other"}]},
])
def test_invalid_recorded_crossref_payloads_are_not_metadata(tmp_path, data):
    with pytest.raises(ValueError, match="Crossref"):
        _recorded(tmp_path, data)


@pytest.mark.parametrize("doi", [
    DOI, "DOI: 10.1103/PhysRevLett.77.3865",
    "https://dx.doi.org/10.1103%2FPhysRevLett.77.3865?ref=fixture",
])
def test_replay_matches_live_doi_normalization(tmp_path, doi):
    data = {
        "provider_id": "provider.crossref",
        "items": [{
            "DOI": doi, "type": "journal-article", "author": [None, {"name": "Group"}],
            "title": "Example   title", "published-print": {"date-parts": [[]]},
            "published-online": {"date-parts": [[1996]]},
        }],
    }
    row, = _recorded(tmp_path, data).records
    assert row["doi"] == DOI and row["record_id"] == "crossref:" + DOI
    assert row["authors"] == ["Group"] and row["published_year"] == 1996
    assert row["title"] == "Example title"


def test_incomplete_metadata_does_not_invent_authors_year_or_primary_evidence(tmp_path):
    record, = _recorded(tmp_path, {
        "provider_id": "provider.crossref",
        "items": [{
            "DOI": "10.1234/fixture", "published-print": {}, "published-online": {"date-parts": [[]]},
            "published": {"date-parts": [[True]]},
        }],
    }).records
    assert record["authors"] == [] and record["published_year"] is None
    assert not record["primary_evidence_candidate"]


def _route(*sources):
    return {
        "route_id": "public", "query_intent": "sources", "research_question_ref": "question",
        "provider_candidates": ["provider.crossref"], "source_candidates": list(sources),
    }


@pytest.mark.parametrize("reference", [
    {"source_ref": "https://doi.org/10.1234/FIXTURE"},
    {"source_ref": "crossref:10.1234/fixture"},
    {"source_ref": "article", "url": "https://doi.org/10.1234/fixture"},
    {"source_ref": "openalex:work", "doi": "10.1234/fixture"},
])
def test_conflicting_metadata_for_one_doi_cannot_supply_parameter_evidence(reference):
    request = _route(
        {"source_ref": "doi:10.1234/fixture", "source_type": "review", "evidence_role": "background"},
        {**reference, "source_type": "journal-article", "evidence_role": "parameter"},
    )
    gate = evaluate_source_quality_gate({"route_package": build_source_route_package(request)})
    assert gate.status == "blocked" and not gate.parameter_evidence_source_refs
    assert gate.rejected_source_refs == [request["source_candidates"][1]["source_ref"]]
    assert "source_identity_conflict" in gate.quality_flags


def test_conflicting_doi_fields_are_not_accepted_as_parameter_evidence():
    request = _route({
        "source_ref": "doi:10.1234/a", "source_type": "journal-article",
        "doi": "https://doi.org/10.1234/b", "evidence_role": "parameter",
    })
    gate = evaluate_source_quality_gate({"route_package": build_source_route_package(request)})
    assert gate.status == "blocked" and not gate.parameter_evidence_source_refs
    assert "source_identity_conflict" in gate.quality_flags


def test_repeated_source_reference_with_two_dois_is_not_a_duplicate():
    source = {"source_ref": "openalex:fixture", "source_type": "journal-article", "evidence_role": "parameter"}
    request = _route({**source, "doi": "10.1234/a"}, {**source, "doi": "10.1234/b"})
    gate = evaluate_source_quality_gate({"route_package": build_source_route_package(request)})
    assert gate.status == "blocked" and not gate.parameter_evidence_source_refs
    assert "source_identity_conflict" in gate.quality_flags
    assert "duplicate_source_merged" not in gate.quality_flags


def test_same_article_from_two_providers_is_counted_only_once_per_evidence_role():
    source = {"source_type": "journal-article", "evidence_role": "parameter"}
    request = _route(
        {**source, "source_ref": "crossref:10.1234/fixture"},
        {**source, "source_ref": "openalex:work", "doi": "https://doi.org/10.1234/FIXTURE"},
        {**source, "source_ref": "doi:10.1234/fixture", "evidence_role": "method"},
    )
    gate = evaluate_source_quality_gate({"route_package": build_source_route_package(request)})
    assert gate.status == "pass" and not gate.rejected_source_refs
    assert gate.parameter_evidence_source_refs == ["crossref:10.1234/fixture"]
    assert gate.method_evidence_source_refs == ["doi:10.1234/fixture"]


def test_unknown_types_do_not_become_primary_candidates():
    request = _route(
        {"source_ref": "dataset", "source_type": "dataset", "evidence_role": "parameter"},
        {"source_ref": "unknown", "source_type": "unknown", "evidence_role": "method"},
    )
    package = build_source_route_package(request)
    data, unknown = package.source_candidates
    assert data["source_class"] == "data_or_preprint"
    assert unknown["source_class"] == "unclassified"
    assert unknown["evidence_level"] != "primary_candidate"
    gate = evaluate_source_quality_gate({"route_package": package})
    assert gate.parameter_evidence_source_refs == ["dataset"]
    assert not gate.method_evidence_source_refs and gate.no_claim_boundary


@pytest.mark.parametrize("change", [
    {"provider_candidates": [" "]}, {"route_id": " "}, {"source_candidates": []},
    {"source_candidates": [{"source_type": "preprint", "source_ref": " "}]},
])
def test_invalid_source_candidates_are_rejected(change):
    source = {"source_type": "preprint", "source_ref": "article"}
    with pytest.raises(ValueError):
        build_source_route_package(_route(source) | change)


def test_invalid_source_gate_status_and_route_rejected():
    with pytest.raises(ValueError):
        SourceQualityGate(gate_id="gate", route_package_ref="public", status="unchecked")
    route = _route({"source_type": "preprint", "source_ref": "article"})
    with pytest.raises(ValueError):
        SourceRoutePackage.model_validate(dict(route, selected_provider_ref="provider.other"))
    with pytest.raises(ValueError):
        SourceRoutePackage.model_validate(dict(route, source_candidates=[]))
    with pytest.raises(ValueError):
        SourceRoutePackage.model_validate([])
