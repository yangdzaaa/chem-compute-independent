from __future__ import annotations

import json
import re
import ssl
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import Future
from threading import BoundedSemaphore, Thread
from time import monotonic

from chem_compute_lit.crossref import normalize_crossref_work
from chem_compute_lit.identifiers import normalize_doi as _doi
from chem_mcp_shared import JsonDict, ToolSpec, object_schema, optional_string

USER_AGENT = "ChemComputeMCP/0.1 (metadata smoke; mailto:example@example.com)"
_HTTP_SLOTS = BoundedSemaphore(4)
_MAX_METADATA_BYTES = 8 * 1024 * 1024
_TIMEOUT = {
    "type": "integer", "minimum": 1, "maximum": 120, "default": 20,
    "description": "Overall metadata time budget in seconds. Individual socket waits use up to 8 seconds.",
}
_RESULT_LIMIT = {"type": "integer", "minimum": 1, "maximum": 100, "default": 1}
_NONBLANK = {"type": "string", "pattern": r"\S"}


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="literature_source_profile",
            description="Return supported public literature metadata sources.",
            input_schema=object_schema({}),
            handler=literature_source_profile,
        ),
        ToolSpec(
            name="literature_crossref_work",
            description="Fetch Crossref work metadata by DOI. Check normalized_doi before reuse.",
            input_schema=object_schema(
                {"doi": dict(_NONBLANK), "timeout_seconds": dict(_TIMEOUT)},
                required=["doi"],
            ),
            handler=literature_crossref_work,
            examples=({"doi": "https://doi.org/10.1103/PhysRevLett.77.3865"},),
        ),
        ToolSpec(
            name="literature_openalex_work",
            description="Fetch a work by DOI, W-number or openalex.org work URL. Supplied IDs must agree.",
            input_schema=object_schema(
                {
                    "doi": dict(_NONBLANK),
                    "openalex_id": dict(_NONBLANK),
                    "timeout_seconds": dict(_TIMEOUT),
                }
            ) | {"anyOf": [{"required": ["doi"]}, {"required": ["openalex_id"]}]},
            handler=literature_openalex_work,
            examples=({"openalex_id": "W1981368803", "doi": "10.1103/PhysRevLett.77.3865"},),
        ),
        ToolSpec(
            name="literature_arxiv_query",
            description="Query arXiv Atom API and return bounded entry metadata.",
            input_schema=object_schema(
                {
                    "query": dict(_NONBLANK),
                    "max_results": dict(_RESULT_LIMIT),
                    "timeout_seconds": dict(_TIMEOUT),
                },
                required=["query"],
            ),
            handler=literature_arxiv_query,
        ),
        ToolSpec(
            name="literature_pubmed_summary",
            description=(
                "Search PubMed or use PMID:10062328 for an exact record. Search and summary "
                "share timeout_seconds. Returned records include DOI when available."
            ),
            input_schema=object_schema(
                {
                    "term": dict(_NONBLANK),
                    "retmax": dict(_RESULT_LIMIT),
                    "timeout_seconds": dict(_TIMEOUT),
                },
                required=["term"],
            ),
            handler=literature_pubmed_summary,
            examples=({"term": "PMID:10062328", "retmax": 1},),
        ),
    ]


def literature_source_profile(_arguments: JsonDict) -> JsonDict:
    return {
        "status": "ok",
        "sources": ["Crossref Works", "OpenAlex Works", "arXiv Atom", "NCBI PubMed E-utilities"],
        "transport": "stdlib urllib",
        "api_keys_required": False,
    }


def literature_crossref_work(arguments: JsonDict) -> JsonDict:
    doi = _doi(arguments["doi"])
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    payload = http_json(url, arguments.get("timeout_seconds", 20))
    message = payload.get("message", {})
    if payload.get("status", "ok") != "ok" or payload.get("error") or not isinstance(message, dict):
        raise ValueError("Invalid Crossref work response")
    metadata = normalize_crossref_work(message)
    if metadata["normalized_doi"] != doi:
        raise ValueError("Crossref returned a different DOI")
    return {"status": "ok", "source": "crossref", **metadata}


def _openalex_work_id(value: object) -> str:
    match = re.fullmatch(r"(?:https?://openalex\.org/)?(W[0-9]+)/?", str(value or "").strip(), re.I)
    if not match:
        raise ValueError("Expected an OpenAlex work ID or work URL")
    return match[1].upper()


def literature_openalex_work(arguments: JsonDict) -> JsonDict:
    doi = optional_string(arguments.get("doi"))
    openalex_id = optional_string(arguments.get("openalex_id"))
    if openalex_id:
        openalex_id = _openalex_work_id(openalex_id)
    if doi:
        doi = _doi(doi)
        identifier = "https://doi.org/" + doi
    elif openalex_id:
        identifier = openalex_id
    else:
        raise ValueError("doi or openalex_id is required")
    url = "https://api.openalex.org/works/" + urllib.parse.quote(identifier, safe=":/")
    payload = http_json(url, arguments.get("timeout_seconds", 20))
    ids = payload.get("ids", {})
    if payload.get("error") or not isinstance(ids, dict):
        raise ValueError("Invalid OpenAlex work response")
    returned_id = _openalex_work_id(payload.get("id"))
    if (openalex_id and returned_id != openalex_id) or (
        ids.get("openalex") and _openalex_work_id(ids["openalex"]) != returned_id
    ):
        raise ValueError("OpenAlex returned a different work ID")
    returned_doi = _doi(payload["doi"]) if payload.get("doi") else None
    if (doi and returned_doi != doi) or (ids.get("doi") and _doi(ids["doi"]) != returned_doi):
        raise ValueError("OpenAlex returned a different DOI")
    return {
        "status": "ok",
        "source": "openalex",
        "id": payload.get("id"),
        "openalex_id": returned_id,
        "doi": payload.get("doi"),
        "normalized_doi": returned_doi,
        "title": normalize_space(payload.get("title")),
        "type": payload.get("type"),
        "publication_year": payload.get("publication_year"),
    }


def literature_arxiv_query(arguments: JsonDict) -> JsonDict:
    query = str(arguments["query"])
    max_results = arguments.get("max_results", 1)
    params = urllib.parse.urlencode(
        {"search_query": f"all:{query}", "start": 0, "max_results": max_results}
    )
    text = http_text(
        "https://export.arxiv.org/api/query?" + params,
        arguments.get("timeout_seconds", 20),
    )
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("Unexpected arXiv document declaration")
    root = ET.fromstring(text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    if root.tag != "{http://www.w3.org/2005/Atom}feed":
        raise ValueError("Expected an arXiv Atom feed")
    entries = []
    seen = set()
    for entry in root.findall("atom:entry", ns):
        identifier = text_or_none(entry.find("atom:id", ns))
        title = normalize_space(text_or_none(entry.find("atom:title", ns)))
        if not title or not re.fullmatch(r"https?://arxiv\.org/abs/\S+", identifier or ""):
            raise ValueError("Invalid arXiv record or provider error")
        key = urllib.parse.urlsplit(identifier).path
        if key in seen:
            raise ValueError("Duplicate arXiv record")
        seen.add(key)
        if len(entries) >= max_results:
            raise ValueError("arXiv exceeded max_results")
        entries.append(
            {
                "id": identifier,
                "title": title,
                "published": text_or_none(entry.find("atom:published", ns)),
            }
        )
    return {
        "status": "ok",
        "source": "arxiv",
        "query": query,
        "entry_count": len(entries),
        "entries": entries,
    }


def _pubmed_record(pmid: str, item: object) -> JsonDict:
    if not isinstance(item, dict) or item.get("error") or item.get("uid") != pmid:
        raise ValueError("PubMed returned a missing or mismatched record")
    title = normalize_space(item.get("title"))
    identifiers = item.get("articleids", [])
    if not title or not isinstance(identifiers, list):
        raise ValueError("PubMed returned incomplete metadata")
    dois = set()
    for identifier in identifiers:
        if not isinstance(identifier, dict):
            raise ValueError("PubMed returned invalid identifiers")
        if identifier.get("idtype") == "pubmed" and identifier.get("value") != pmid:
            raise ValueError("PubMed returned conflicting article identifiers")
        if identifier.get("idtype") == "doi":
            dois.add(_doi(identifier.get("value")))
    if len(dois) > 1:
        raise ValueError("PubMed returned conflicting DOIs")
    return {
        "pmid": pmid, "title": title, "pubdate": item.get("pubdate"),
        "doi": next(iter(dois), None),
    }


def literature_pubmed_summary(arguments: JsonDict) -> JsonDict:
    term = str(arguments["term"]).strip()
    exact = re.fullmatch(r"PMID:\s*([1-9][0-9]*)|([1-9][0-9]*)\s*\[PMID\]", term, re.I)
    expected = (exact[1] or exact[2]) if exact else None
    if not expected and (term.lower().startswith("pmid:") or re.fullmatch(r"[+-]?\d+\s*\[PMID\]", term, re.I)):
        raise ValueError("Expected PMID: followed by a positive numeric identifier")
    search_term = f"{expected}[PMID]" if expected else term
    retmax = arguments.get("retmax", 1)
    timeout = arguments.get("timeout_seconds", 20)
    deadline = monotonic() + timeout
    search_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
        + urllib.parse.urlencode(
            {"db": "pubmed", "term": search_term, "retmode": "json", "retmax": retmax}
        )
    )
    search = http_json(search_url, timeout)
    result = search.get("esearchresult")
    if not isinstance(result, dict) or result.get("errorlist") or result.get("error") or result.get("ERROR"):
        raise ValueError("Invalid PubMed search response")
    ids = result.get("idlist")
    if (
        not isinstance(ids, list)
        or len(ids) > retmax
        or not all(isinstance(uid, str) and re.fullmatch(r"[1-9][0-9]*", uid) for uid in ids)
        or len(ids) != len(set(ids))
        or (expected and ids and ids != [expected])
    ):
        raise ValueError("PubMed returned invalid or mismatched PMIDs")
    if "count" in result:
        count = str(result["count"])
        if not count.isdecimal() or min(int(count), retmax) != len(ids):
            raise ValueError("PubMed search count and ID list disagree")
    if not ids:
        return {"status": "ok", "source": "pubmed", "term": term, "ids": [], "records": []}
    summary_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
        + urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "json"})
    )
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("PubMed search exhausted the metadata time budget")
    summary = http_json(summary_url, remaining)
    items = summary.get("result")
    uids = items.get("uids") if isinstance(items, dict) else None
    if not isinstance(uids, list) or not all(isinstance(uid, str) for uid in uids) or sorted(uids) != sorted(ids):
        raise ValueError("PubMed summary IDs do not match the search")
    records = [_pubmed_record(pmid, items.get(pmid)) for pmid in ids]
    return {"status": "ok", "source": "pubmed", "term": term, "ids": ids, "records": records}


def http_json(url: str, timeout_seconds: float) -> JsonDict:
    payload = json.loads(http_text(url, timeout_seconds))
    if not isinstance(payload, dict) or payload.get("error") or payload.get("ERROR"):
        raise ValueError("Metadata service returned an invalid response")
    return payload


def http_text(url: str, timeout_seconds: float) -> str:
    # urllib times out individual connection attempts and socket reads. Keep the
    # client deadline independent and cap outstanding reads even on slow DNS.
    deadline = monotonic() + timeout_seconds
    if not _HTTP_SLOTS.acquire(timeout=timeout_seconds):
        raise TimeoutError("Metadata request capacity exhausted")
    result: Future[str] = Future()

    def read() -> None:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            context = ssl.create_default_context()
            if monotonic() >= deadline:
                raise TimeoutError("Metadata request timed out")
            # Reserve time for alternate addresses and PubMed's summary lookup.
            with urllib.request.urlopen(request, timeout=min(8, timeout_seconds), context=context) as response:
                body = response.read(_MAX_METADATA_BYTES + 1)
                if len(body) > _MAX_METADATA_BYTES:
                    raise ValueError("Metadata response exceeds size limit")
            if monotonic() >= deadline:
                raise TimeoutError("Metadata request timed out")
            result.set_result(body.decode("utf-8"))
        except Exception as exc:
            result.set_exception(exc)
        finally:
            _HTTP_SLOTS.release()

    try:
        Thread(target=read, daemon=True, name="literature-metadata").start()
    except RuntimeError:
        _HTTP_SLOTS.release()
        raise
    return result.result(timeout=max(0, deadline - monotonic()))


def text_or_none(element: ET.Element | None) -> str | None:
    return element.text if element is not None else None


def normalize_space(value: str | None) -> str | None:
    return " ".join(value.split()) if isinstance(value, str) else None
