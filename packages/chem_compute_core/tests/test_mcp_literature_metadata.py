"""Public identifier matching and metadata-only stdio replay, with no provider network."""

from io import BytesIO
from threading import BoundedSemaphore, Event
from urllib.parse import parse_qs, urlsplit

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    instrumented_router,
    router_stdio_parameters,
    start_mcp_server,
    write_adsorption_vasp_input_set,
)
from jsonschema import Draft202012Validator

DOI = "10.1103/physrevlett.77.3865"
PMID = "10062328"
OPENALEX = "W1981368803"
DOMAIN = "literature-source"
CALL = "chem_compute_call_tool"


@pytest.fixture
def source():
    return load_mcp_module("servers.literature_source")


def test_large_provider_response_is_bounded_before_json_decode(source, monkeypatch):
    class Body(BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 16 * 1024 * 1024
            return b"a" * size

    monkeypatch.setattr(source.urllib.request, "urlopen", lambda *a, **kw: Body())
    with pytest.raises(ValueError, match="limit"):
        source.http_text("https://example.invalid/work", 5)


@pytest.mark.parametrize("term", ["0[PMID]", "0123[pmid]", "-1[PMID]"])
def test_malformed_numeric_pmid_selector_does_not_become_search(source, monkeypatch, term):
    monkeypatch.setattr(source, "http_json", lambda *_: pytest.fail("no free-text fallback"))
    with pytest.raises(ValueError, match="PMID"):
        source.literature_pubmed_summary({"term": term})


def test_duplicate_arxiv_rows_are_not_distinct_results(source, monkeypatch):
    row = "<entry><id>https://arxiv.org/abs/2601.12345</id><title>Record</title></entry>"
    body = '<feed xmlns="http://www.w3.org/2005/Atom">' + row * 2 + "</feed>"
    monkeypatch.setattr(source, "http_text", lambda *_: body)
    with pytest.raises(ValueError, match="arXiv"):
        source.literature_arxiv_query({"query": "fixture", "max_results": 2})


@pytest.mark.parametrize("payload", [
    {},
    {"error": "provider unavailable"},
    {"esearchresult": {"errorlist": {"fieldsnotfound": ["bad"]}, "idlist": []}},
    {"esearchresult": {"error": "unavailable", "idlist": []}},
    {"esearchresult": {"count": "2", "idlist": []}},
    {"esearchresult": {"idlist": [PMID, PMID]}},
    {"esearchresult": {"idlist": ["1234"]}},
    {"esearchresult": {"idlist": ["12,34"]}},
])
def test_pubmed_distinguishes_failed_search_from_no_hits(source, monkeypatch, payload):
    requests = []

    def fetch(url, timeout):
        requests.append(url)
        return payload

    monkeypatch.setattr(source, "http_json", fetch)
    with pytest.raises(ValueError, match="PubMed"):
        source.literature_pubmed_summary({"term": PMID + "[PMID]", "retmax": 2})
    assert len(requests) == 1


@pytest.mark.parametrize("summary", [
    {},
    {"result": {"uids": [PMID]}},
    {"result": {"uids": ["123"], PMID: {"uid": PMID, "title": "title"}}},
    {"result": {"uids": [PMID], PMID: {"uid": "123", "title": "title"}}},
    {"result": {"uids": [PMID], PMID: {"error": "cannot retrieve", "uid": PMID}}},
    {"result": {"uids": [PMID], PMID: {"uid": PMID, "title": " "}}},
    {"result": {"uids": [PMID], PMID: {
        "uid": PMID, "title": "title", "articleids": [{"idtype": "pubmed", "value": "123"}],
    }}},
    {"result": {"uids": [PMID], PMID: {"uid": PMID, "title": "title", "articleids": [None]}}},
    {"result": {"uids": [PMID], PMID: {"uid": PMID, "title": "title", "articleids": [
        {"idtype": "doi", "value": DOI}, {"idtype": "doi", "value": "10.1234/different"},
    ]}}},
])
def test_pubmed_rejects_missing_or_mismatched_summary(source, monkeypatch, summary):
    records = iter([{"esearchresult": {"idlist": [PMID]}}, summary])
    monkeypatch.setattr(source, "http_json", lambda url, timeout: next(records))
    with pytest.raises(ValueError, match="PubMed"):
        source.literature_pubmed_summary({"term": PMID + "[PMID]"})


def test_pubmed_respects_provider_and_request_order_and_total_budget(source, monkeypatch):
    def summary(pmid):
        return {"uid": pmid, "title": "  Public   fixture. ", "pubdate": "1996 Oct"}

    ids = [PMID, "123"]
    replies = iter([
        {"esearchresult": {"count": "0", "idlist": []}},
        {"esearchresult": {"count": "5", "idlist": ids}},
        {"result": {"uids": ids[::-1], **{key: summary(key) for key in ids}}},
    ])
    calls = []

    def fetch(url, timeout):
        calls.append((parse_qs(urlsplit(url).query), timeout))
        return next(replies)

    clock = iter([10, 30, 47])
    monkeypatch.setattr(source, "monotonic", lambda: next(clock))
    monkeypatch.setattr(source, "http_json", fetch)
    empty = source.literature_pubmed_summary({"term": "no matches"})
    assert not empty["ids"] and not empty["records"] and len(calls) == 1
    data = source.literature_pubmed_summary({"term": "density functional", "retmax": 2})
    assert [item["pmid"] for item in data["records"]] == ids
    assert all(item["title"] == "Public fixture." for item in data["records"])
    assert calls[2][0]["id"] == [",".join(ids)]
    assert [timeout for _, timeout in calls] == [20, 20, 3]


def test_pubmed_cannot_start_a_summary_after_search_timeout(source, monkeypatch):
    clock = iter([1, 3])
    requests = []

    def fetch(url, timeout):
        requests.append(url)
        return {"esearchresult": {"idlist": [PMID]}}

    monkeypatch.setattr(source, "monotonic", lambda: next(clock))
    monkeypatch.setattr(source, "http_json", fetch)
    with pytest.raises(TimeoutError):
        source.literature_pubmed_summary({"term": "PMID:" + PMID, "timeout_seconds": 2})
    assert len(requests) == 1 and "esearch.fcgi" in requests[0]


@pytest.mark.parametrize("term", ["PMID: 0", "PMID:bad", "pmid: "])
def test_invalid_exact_pmid_is_not_sent_as_free_text(source, monkeypatch, term):
    monkeypatch.setattr(source, "http_json", lambda *_: pytest.fail("Unexpected provider call"))
    with pytest.raises(ValueError, match="PMID"):
        source.literature_pubmed_summary({"term": term})


@pytest.mark.parametrize("provider, response", [
    ("crossref", {"status": "error", "message": {"DOI": DOI}}),
    ("crossref", {"message": {"DOI": DOI, "URL": "https://doi.org/10.1234/different"}}),
    ("openalex", {"doi": DOI, "id": "not-a-work"}),
    ("openalex", {"doi": DOI, "id": OPENALEX, "ids": {"doi": "10.1234/different"}}),
    ("openalex", {"doi": DOI, "id": OPENALEX, "ids": {"openalex": "W123"}}),
    ("openalex", {"doi": DOI, "id": OPENALEX, "ids": []}),
])
def test_inconsistent_work_metadata_is_rejected(source, monkeypatch, provider, response):
    monkeypatch.setattr(source, "http_json", lambda url, timeout: response)
    with pytest.raises(ValueError):
        getattr(source, f"literature_{provider}_work")({"doi": DOI})


def test_crossref_print_date_without_a_year_falls_back_to_online_publication(source, monkeypatch):
    message = {
        "DOI": DOI, "title": ["  Example    title "], "published-print": {"date-parts": [[]]},
        "published-online": {"date-parts": [[1996]]},
    }
    monkeypatch.setattr(source, "http_json", lambda *_: {"message": message})
    work = source.literature_crossref_work({"doi": DOI})
    assert work["title"] == "Example title" and work["published"] == message["published-online"]


def test_direct_openalex_lookup_requires_an_identifier_before_dispatch(source, monkeypatch):
    monkeypatch.setattr(source, "http_json", lambda *_: pytest.fail("Unexpected provider call"))
    with pytest.raises(ValueError, match="doi or openalex_id"):
        source.literature_openalex_work({})


@pytest.mark.parametrize("body", [
    "<html>upstream error</html>",
    '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors#bad</id>'
    "<title>Error</title></entry></feed>",
    '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/2601.12345</id>'
    "<title> </title></entry></feed>",
    '<feed xmlns="http://www.w3.org/2005/Atom">'
    + "<entry><id>https://arxiv.org/abs/2601.12345</id><title>Record</title></entry>" * 2
    + "</feed>",
])
def test_arxiv_rejects_error_documents_even_on_http_success(source, monkeypatch, body):
    monkeypatch.setattr(source, "http_text", lambda url, timeout: body)
    with pytest.raises(ValueError, match="arXiv"):
        source.literature_arxiv_query({"query": "fixture"})


@pytest.mark.parametrize("body", ['{"error": "failed"}', '{"ERROR": "failed"}', "[]"])
def test_non_record_provider_responses_are_failures(source, monkeypatch, body):
    monkeypatch.setattr(source, "http_text", lambda *_: body)
    with pytest.raises(ValueError):
        source.http_json("https://example.invalid", 1)


def test_stalled_reads_are_bounded_until_released_and_capacity_recovers(source, monkeypatch):
    started, release = Event(), Event()
    slots = BoundedSemaphore(1)
    monkeypatch.setattr(source, "_HTTP_SLOTS", slots)
    monkeypatch.setattr(source.ssl, "create_default_context", object)
    requests = []

    def fetch(*args, **kwargs):
        requests.append(args[0].full_url)
        if len(requests) == 1:
            started.set()
            release.wait(5)
        return BytesIO(b"{}")

    monkeypatch.setattr(source.urllib.request, "urlopen", fetch)
    url = "https://example.invalid/metadata"
    try:
        with pytest.raises(TimeoutError):
            source.http_text(url, 0.2)
        assert started.is_set()
        with pytest.raises(TimeoutError, match="capacity"):
            source.http_text(url, 0.01)
        assert requests == [url]
    finally:
        release.set()
    assert source.http_json(url, 3) == {}
    assert requests == [url, url]


def test_expired_request_during_tls_setup_never_opens_a_connection(source, monkeypatch):
    clock = [0]

    def prepare():
        clock[0] = 10
        return object()

    monkeypatch.setattr(source, "monotonic", lambda: clock[0])
    monkeypatch.setattr(source.ssl, "create_default_context", prepare)
    monkeypatch.setattr(source.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("Too late"))
    with pytest.raises(TimeoutError):
        source.http_text("https://example.invalid", 1)


def test_metadata_thread_launch_failure_returns_the_request_slot(source, monkeypatch):
    slots = BoundedSemaphore(1)
    monkeypatch.setattr(source, "_HTTP_SLOTS", slots)

    def unavailable(**kwargs):
        raise RuntimeError("thread unavailable")

    monkeypatch.setattr(source, "Thread", unavailable)
    with pytest.raises(RuntimeError, match="thread unavailable"):
        source.http_text("https://example.invalid", 1)
    assert slots.acquire(blocking=False)
    slots.release()


def test_metadata_router_replay_normalizes_matching_ids_and_releases_client_on_timeout(tmp_path):
    setup = """
import io, json, ssl, time, urllib.request
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
def replay(request, *, timeout, context):
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
    url = urlsplit(request.full_url)
    assert url.scheme == "https"
    params = parse_qs(url.query)
    doi, work, pmid = "10.1103/physrevlett.77.3865", "W1981368803", "10062328"
    title = "Generalized Gradient Approximation Made Simple"
    def respond(value):
        return io.BytesIO(json.dumps(value).encode())
    if url.hostname == "api.crossref.org":
        if unquote(url.path) == "/works/10.1234/mismatch":
            return respond({"status": "ok", "message": {"DOI": doi}})
        assert unquote(url.path).lower() == "/works/" + doi
        return respond({"status": "ok", "message": {"DOI": doi, "title": [title]}})
    if url.hostname == "api.openalex.org":
        assert unquote(url.path).lower() == "/works/https://doi.org/" + doi
        return respond({"id": "https://openalex.org/" + work, "doi": "https://doi.org/" + doi,
                        "title":title, "ids":{"openalex":work,"doi":doi}})
    assert url.hostname == "eutils.ncbi.nlm.nih.gov"
    if url.path.endswith("esearch.fcgi"):
        if params["term"] == ["123[PMID]"]:
            return respond({"esearchresult":{"count":"1", "idlist":[pmid]}})
        if params["term"] == ["slow"]:
            limit = time.monotonic() + 3
            while not Path("released").exists() and time.monotonic() < limit:
                time.sleep(0.02)
            return respond({"esearchresult":{"count":"0", "idlist":[]}})
        assert params["term"] == [pmid + "[PMID]"]
        return respond({"esearchresult":{"count":"1", "idlist":[pmid]}})
    assert url.path.endswith("esummary.fcgi") and params["id"] == [pmid]
    assert 0 < timeout <= 8
    return respond({"result":{"uids":[pmid],pmid:{"uid":pmid,"title":title+".",
        "articleids":[{"idtype":"doi","value":doi},{"idtype":"pubmed","value":pmid}]}}})
urllib.request.urlopen = replay
"""
    params = router_stdio_parameters(tmp_path, HOME=str(tmp_path), CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with instrumented_router(params, setup) as process:
        try:
            initialize_mcp(process)
            catalog = call_mcp_tool(process, "chem_compute_list_tools", {
                "server": DOMAIN, "detail": "input",
            }, 2)
            schemas = {row["name"]: row["inputSchema"] for row in catalog["tools"]}
            for name, arguments in (
                ("literature_pubmed_summary", {"term": " ", "retmax": -1}),
                ("literature_openalex_work", {}),
                ("literature_arxiv_query", {"query": "sample", "max_results": 0}),
                ("literature_crossref_work", {"doi": DOI, "timeout_seconds": 0}),
            ):
                assert not Draft202012Validator(schemas[name]).is_valid(arguments)
                failed = call_mcp_tool(process, CALL, dict(server=DOMAIN, tool=name, arguments=arguments))
                assert not failed["handler_executed"] and failed["error"]["code"] == "schema_validation_failed"

            def invoke(name, **arguments):
                tool = "literature_" + name
                Draft202012Validator(schemas[tool]).validate(arguments)
                return call_mcp_tool(process, CALL, dict(server=DOMAIN, tool=tool, arguments=arguments))

            assert invoke("source_profile")["result"]["api_keys_required"] is False
            for bad in (
                invoke("crossref_work", doi="10.1234/mismatch"),
                invoke("openalex_work", openalex_id="W123", doi=DOI),
                invoke("pubmed_summary", term="PMID:123"),
            ):
                assert bad["handler_executed"] and bad["result_status"] == "failed"
                assert bad["result"] is None and not bad["error"]["retryable"]
                assert bad["error"]["details"]["exception_type"] == "ValueError"

            timeout = invoke("pubmed_summary", term="slow", timeout_seconds=1)
            assert timeout["result_status"] == "failed" and timeout["result"] is None
            assert timeout["error"]["code"] == "literature_transport_error" and timeout["error"]["retryable"]
            replies = [
                invoke("crossref_work", doi="https://doi.org/10.1103%2FPhysRevLett.77.3865"),
                invoke("openalex_work", openalex_id="https://openalex.org/" + OPENALEX, doi="doi: " + DOI),
                invoke("pubmed_summary", term="PMID: " + PMID),
            ]
            assert all(item["result_status"] == "ok" for item in replies), replies
            crossref, openalex, pubmed = [item["result"] for item in replies]
            record, = pubmed["records"]
            assert pubmed["ids"] == [PMID] and record["pmid"] == PMID
            assert {crossref["normalized_doi"], openalex["normalized_doi"], record["doi"]} == {DOI}
            assert crossref["title"] == openalex["title"] == record["title"].rstrip(".")
            assert openalex["openalex_id"] == OPENALEX
            assert not any(item["can_promote_to_success"] for item in replies)
        finally:
            (tmp_path / "released").touch()
            process.stdin.close()
            process.wait(timeout=10)


def test_recommendations_discard_conflicting_doi_and_recover_with_distinct_source(tmp_path):
    write_adsorption_vasp_input_set(tmp_path)
    process = start_mcp_server("compute", env_overrides={
        "HOME": str(tmp_path), "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_AUTHORITY_DB": "",
    })
    try:
        initialize_mcp(process)
        tool = "chem_compute_recommend_engine_settings"
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "compute", "tool": tool, "detail": "input",
        }, 2)
        schema = Draft202012Validator(catalog["tools"][0]["inputSchema"])
        review = {"source_ref": "doi:10.1234/fixture", "source_type": "review", "evidence_role": "background"}

        def recommend(ref, kind):
            args = {
                "engine": "vasp", "workdir": str(tmp_path), "task_family": "adsorption_relax",
                "system_type": "slab_adsorbate", "adsorbate_indices": [3],
                "external_evidence_results": [
                    review, {"source_ref": ref, "source_type": kind, "evidence_role": "parameter"},
                ],
            }
            schema.validate(args)
            result = call_mcp_tool(process, tool, args)
            assert result["source_quality"]["gate_backend"] == "chem_compute_lit.source_quality"
            assert result["source_quality"]["no_claim_boundary"]
            return result["source_quality"], result["evidence_fusion"]

        gate, fusion = recommend("https://doi.org/10.1234/FIXTURE", "journal-article")
        assert gate["status"] == "BLOCK" and gate["parameter_evidence_source_refs"] == []
        assert "source_identity_conflict" in gate["quality_flags"]
        assert fusion["accepted_external_parameter_evidence_count"] == 0
        gate, fusion = recommend("docs:fixture", "official-documentation")
        assert gate["status"] == "PASS" and gate["parameter_evidence_source_refs"] == ["docs:fixture"]
        assert fusion["accepted_external_parameter_evidence_count"] == 1
    finally:
        process.stdin.close()
        process.wait(timeout=10)
