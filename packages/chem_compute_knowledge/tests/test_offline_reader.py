"""Exercise the standalone reader without a personal catalogue or network."""

import importlib
import json
import sqlite3
import struct
import sys
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parents[3] / ".codex/skills/chem-knowledge/assets/chemexpert-73"


@pytest.fixture
def reader(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ASSETS))
    previous = set(sys.modules)
    monkeypatch.setenv("CHEM_COMPUTE_KNOWLEDGE_ROOT", str(tmp_path))
    try:
        module = importlib.import_module("search")
        assert Path(module.__file__).resolve() == ASSETS / "search.py"
        monkeypatch.setattr(module, "__file__", str(tmp_path / "search.py"))
        (tmp_path / "integration").mkdir()
        (tmp_path / "integration/library.sqlite3").touch()
        yield module
    finally:
        for name in set(sys.modules) - previous:
            if name in {"search", "integration"} or name.startswith("integration."):
                sys.modules.pop(name)


@pytest.mark.parametrize("raw", ["null", "[]", "{}", "[false]", '[{"row":1,"row":2}]', "[NaN]"])
def test_invalid_selectors_never_run_an_unfiltered_lookup(reader, monkeypatch, capsys, raw):
    monkeypatch.setattr(reader, "search_library", lambda *_a, **_k: pytest.fail("unexpected lookup"))
    monkeypatch.setattr(sys, "argv", ["search.py", "key", "--action", "fields", "--requirements", raw])
    with pytest.raises(SystemExit) as error:
        reader.main()
    assert error.value.code == 2
    assert "--requirements" in capsys.readouterr().err


def test_workflow_preserves_order_and_explicit_method(reader, monkeypatch, capsys):
    conditions = [{"record_id": "b"}, {"record_id": "a"}]

    def query(text, **kwargs):
        assert text == "chem-orca"
        assert kwargs["action"] == "workflow" and kwargs["mode"] == "hybrid"
        assert kwargs["requirements"] == conditions
        return {"action": "workflow", "hits": [], "selection": conditions}

    monkeypatch.setattr(reader, "search_library", query)
    monkeypatch.setattr(sys, "argv", [
        "search.py", "chem-orca", "--action", "workflow", "--mode", "hybrid",
        "--other", "Hessian", "--requirements", json.dumps(conditions),
    ])
    reader.main()
    assert json.loads(capsys.readouterr().out)["selection"] == conditions


def test_text_result_identifies_its_scope_and_continuation(reader, monkeypatch, capsys):
    def query(text, **kwargs):
        return {
            "action": "search", "index_only": True, "snapshot": 73, "next_offset": 5,
            "hits": [dict(id="entry", title="A", subject="B", level_label="C",
                          quality_alerts=[{"review_required": True}], trace_query={"query": "entry"},
                          locator="p.1", excerpt="value", file="local")],
        }

    monkeypatch.setattr(reader, "search_library", query)
    monkeypatch.setattr(sys, "argv", ["search.py", "value"])
    reader.main()
    output = capsys.readouterr().out
    assert "entry" in output and "快照 73" in output
    assert "仅索引" in output and "--offset 5" in output
    assert "--json" in output and "quality_alerts" in output and "--action trace" in output


@pytest.fixture
def library(reader, tmp_path):
    from integration.offline import library_documents as documents
    from integration.offline import library_science as science
    from integration.offline import library_store as store

    source = tmp_path / "paper.xml"
    paragraph = "Synthetic palladium adsorption method uses a plane wave cutoff of 450 eV."
    source.write_text(f"""<article><body><sec><title>Method</title><p>{paragraph}</p>
        <table-wrap id="t"><caption>Cutoff (eV)</caption><table>
        <thead><tr><th>Method</th><th>Energy</th></tr></thead>
        <tbody><tr><td>A</td><td>450</td></tr><tr><td>B</td><td>500</td></tr></tbody>
        </table></table-wrap></sec></body>
        <back><ref-list><ref id="r"><pub-id pub-id-type="doi">10.1234/EXAMPLE</pub-id>
        <article-title>Related</article-title></ref></ref-list></back></article>""", encoding="utf-8")
    path = tmp_path / store.INDEX
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        store.schema(db)
        for name in ("first", "second"):
            store.materialize(db, {
                "id": "paper:" + name, "subject": "周期 DFT", "title": "Palladium " + name,
                "meta": {"file": source.name, "sha256": store.sha(source), "doi": "10.1234/" + name},
                "parts": [("Methods", paragraph)],
            })
        documents.sync(db, tmp_path)
        documents.verify(db)
        assert science.sync(db) == 2
    db.close()
    return reader.search_library, path


def test_jats_identity_readback_and_index_only(library, tmp_path):
    from integration.offline import library_store as store

    search, path = library
    before = store.sha(path)
    status = search(action="status")
    assert status["passages"] == 2 and status["counts"] == {"paper": 2}
    first, second = [search("palladium", mode="lexical", offset=n, limit=1)["hits"][0]
                     for n in (0, 1)]
    assert first["id"] != second["id"]
    uid = first["id"]
    assert search(uid, action="get")["hits"][0]["fingerprint"] == first["fingerprint"]
    assert search(uid, action="sections")["hits"] == [{"part": 0, "path": ["Method"]}]
    assert search(uid, action="citations")["hits"][0]["doi"] == "10.1234/example"
    table = search(uid, action="tables", part=1, limit=1)
    assert table["next_offset"] == 1 and table["screening_only"]
    assert table["hits"][0]["cells"] == ["A", "450"]
    page = search(uid, action="tables", part=1, limit=1, offset=table["next_offset"])
    assert page["hits"][0]["cells"] == ["B", "500"] and page["next_offset"] is None
    assert page["hits"][0]["anchor"] != table["hits"][0]["anchor"]
    (tmp_path / "integration/INDEX_ONLY").touch()
    detail = search(uid, action="get")
    assert detail["index_only"] and detail["original_status"] == "not_bundled"
    assert detail["hits"][0]["local_file"] is None
    assert detail["evidence_ceiling"] == "background_only" and detail["no_claim_boundary"]
    with pytest.raises(ValueError, match="read-only"), store.connect(tmp_path, write=True):
        pytest.fail("detached snapshot opened for writing")
    assert store.sha(path) == before


def test_citation_pages_and_field_numbers_do_not_depend_on_local_copy_count(library, tmp_path):
    from integration.offline import library_documents as documents
    from integration.offline import library_science as science
    from integration.offline import library_store as store

    search, path = library
    article = tmp_path / "citations.xml"
    article.write_text("""<article xmlns:xlink="http://www.w3.org/1999/xlink">
        <body><sec><title>Methods</title><p>Cutoff.</p></sec></body>
        <back><ref-list>
          <ref id="R1"><ext-link>https://doi.org/10.1234/DUP</ext-link></ref>
          <ref id="R2"><pub-id pub-id-type="doi">10.1234/SECOND</pub-id>
            <related-article related-article-type="correction" xlink:href="PMC2345"/></ref>
          <ref id="R3"><article-title>Unlinked source</article-title></ref>
        </ref-list></back></article>""", encoding="utf-8")
    with store.connect(tmp_path, write=True) as db:
        for name in ("citing", "copy-b", "copy-a"):
            source = article if name == "citing" else tmp_path / "paper.xml"
            store.materialize(db, {
                "id": "paper:" + name, "subject": "周期 DFT", "title": name,
                "meta": {"file": source.name, "sha256": store.sha(source),
                         "doi": "10.1234/citing" if name == "citing" else "10.1234/dup"},
                "parts": [("Methods", "Cutoff.")],
            })
        documents.sync(db, tmp_path)
        science.sync(db)
    before = store.sha(path)
    field = search("paper:citing", action="fields", other="citations", part=2)
    assert field["fields"][0]["path"] == "citation/2"
    assert field["hits"][0]["ref"] == "R2" and field["hits"][0]["local_id"] == "paper:second"
    assert field["fields"][1]["path"] == "citation/2/notice/0"
    assert field["fields"][1]["value"] == "PMC2345"
    pages = [search("paper:citing", action="citations", limit=1, offset=n) for n in range(3)]
    assert [p["next_offset"] for p in pages] == [1, 2, None]
    first, second, third = [p["hits"][0] for p in pages]
    assert first["local_id"] is None and first["local_ids"] == ["paper:copy-a", "paper:copy-b"]
    assert "jats_notices" not in first and "jats_notices" not in third
    assert search("paper:citing", action="citations")["hits"] == [first, second, third]
    assert second == field["hits"][0] and third["local_id"] is None
    assert search("paper:copy-a", action="citations", other="in")["hits"][0]["local_id"] == "paper:citing"
    assert not search("paper:citing", action="fields", other="citations", part=4)["hits"]
    with store.connect(tmp_path) as db:
        assert documents.stats(db)["local_citations"] == 2
    assert before == store.sha(path)
    with store.connect(tmp_path, write=True) as db:
        db.execute("UPDATE records SET state='held' WHERE id='paper:copy-a'")
    unique = search("paper:citing", action="fields", other="citations", part=1)["hits"][0]
    assert unique["local_id"] == "paper:copy-b" and "local_ids" not in unique
    with store.connect(tmp_path, write=True) as db:
        db.execute("DELETE FROM citations WHERE ref='R1'")
    with pytest.raises(ValueError, match="citation number"):
        search("paper:citing", action="fields", other="citations", part=1)


def test_quality_issue_reopens_after_evidence_is_held(library, tmp_path):
    from integration.offline import library_quality as quality
    from integration.offline import library_store as store

    search, _ = library
    uid = "paper:first"
    fp = search(uid, action="get")["hits"][0]["fingerprint"]
    proof = search("paper:second", action="get")["hits"][0]["fingerprint"]
    issue = dict(event_id="one", task="cutoff", outcome="wrong_unit", id=uid, fingerprint=fp,
                 note="check cutoff")
    close = dict(event_id="two", task="cutoff", outcome="resolved", ref="one", note="verified",
                 evidence="second paper", evidence_id="paper:second", evidence_fp=proof)
    for i, item in enumerate((issue, close)):
        with store.connect(tmp_path, write=True) as db:
            payload, skipped = quality.validate(db, [item])
            assert not skipped
            db.execute("INSERT INTO history(created,action,payload) VALUES('test','feedback',?)",
                       (store.packed(payload),))
            assert quality.validate(db, [item])[1] == [item["event_id"]]
        assert search(action="quality")["open_issues"] == 1 - i
    with store.connect(tmp_path, write=True) as db:
        db.execute("UPDATE records SET state='held' WHERE fp=?", (proof,))
    issue, = search("cutoff", action="quality")["hits"]
    assert issue["evidence_stale"] and issue["evidence_chain"][0]["stale"]
    assert search(uid, action="get")["hits"][0]["quality_alerts"]


def test_changed_table_cell_cannot_reuse_original_anchor(library, tmp_path):
    from integration.offline import library_store as store

    search, _ = library
    with store.connect(tmp_path, write=True) as db:
        db.execute("UPDATE table_rows SET cells=? WHERE line=1", ('["A","550"]',))
    with pytest.raises(ValueError, match="changed table"):
        search("paper:first", action="tables", part=1, limit=1)


@pytest.mark.parametrize("bad", ["shift", "nonfinite"])
@pytest.mark.parametrize("neural", [False, True])
def test_malformed_embeddings_cannot_shift_other_rows(library, tmp_path, monkeypatch, bad, neural):
    import numpy as np
    from integration.offline import library_neural, local_library
    from integration.offline import library_store as store

    width = 384 if neural else 2
    q = np.eye(1, width, dtype="<f4")
    monkeypatch.setattr(library_neural, "encode", lambda *a, **kw: q)
    monkeypatch.setattr(local_library, "embed", lambda *a: q[0])
    first, second = q.tobytes(), q.tobytes()
    if bad == "shift":
        first, second = first[:-4], first[-4:] + second
    else:
        first = struct.pack("<f", float("nan")) + first[4:]
    with store.connect(tmp_path, write=True) as db:
        db.execute("CREATE TABLE dense(fp TEXT PRIMARY KEY, embedding BLOB)")
        for rid, blob in enumerate((first, second), 1):
            db.execute("INSERT INTO vectors VALUES(?, ?)", (rid, blob))
            db.execute("INSERT INTO dense SELECT fp,? FROM current WHERE rid=?", (blob, rid))
        with pytest.raises(ValueError, match="embedding"):
            if neural:
                library_neural.nearest(db, tmp_path, "cutoff", "1", [], 2)
            else:
                local_library._semantic(db, "cutoff", "1", [], 2)
    search, _ = library
    assert search("palladium", mode="lexical")["returned"] == 2


@pytest.mark.parametrize("action", ["search", "browse", "sources"])
def test_screening_pages_have_continuation_only_when_needed(library, action):
    search, _ = library
    query = "palladium" if action == "search" else ""
    args = dict(action=action, mode="lexical", limit=1)
    first = search(query, **args)
    assert first["next_offset"] == 1
    second = search(query, **args, offset=first["next_offset"])
    assert second["next_offset"] is None and first["hits"] != second["hits"]


@pytest.mark.parametrize("action", ["explore", "assertions", "history", "related"])
def test_related_and_annotation_views_have_exact_continuations(library, action):
    search, path = library
    with sqlite3.connect(path) as db:
        for key in ("one", "two"):
            db.execute("INSERT INTO history(created,action,payload) VALUES('test', ?, '{}')", (key,))
            db.execute("INSERT INTO mentions SELECT fp, ?, 0, ? FROM current", (key, key))
            db.execute(
                "INSERT INTO assertions SELECT fp,0,'A','binds','B','fixture',? FROM current",
                (key,),
            )
            db.execute(
                "INSERT INTO links SELECT rid,'paper:second',? FROM current WHERE id='paper:first'",
                (key,),
            )
    query = "paper:first" if action == "related" else ""
    field = "history" if action == "history" else "hits"
    complete = search(query, action=action, limit=20)[field]
    assert 2 <= len(complete) < 20
    for index, expected in enumerate(complete):
        page = search(query, action=action, offset=index, limit=1)
        assert page[field] == [expected]
        assert page["next_offset"] == (index + 1 if index + 1 < len(complete) else None)


def test_correction_checks_every_row_in_both_versions(library, tmp_path):
    from integration.offline import library_documents as documents
    from integration.offline import library_store as store

    search, path = library
    uid = "paper:first"
    fp = search(uid, action="get")["hits"][0]["fingerprint"]
    assert search(uid, action="corrections", part=1)["comparison_status"] == "no_current_mapping"
    notice = tmp_path / "notice.xml"
    notice.write_text((tmp_path / "paper.xml").read_text(encoding="utf-8").replace("500", "525")
                      .replace("</tbody>", "<tr><td>C</td><td>550</td></tr></tbody>"), encoding="utf-8")
    with store.connect(tmp_path, write=True) as db:
        store.materialize(db, {
            "id": "paper:correction", "subject": "周期 DFT", "title": "Corrected energy",
            "meta": {"file": notice.name, "sha256": store.sha(notice), "doi": "10.1234/notice",
                     "corrected_fingerprint": fp, "corrected_tables": [{"original": 1, "replacement": 1}]},
            "parts": [("Methods", "Synthetic palladium adsorption method uses a plane wave cutoff of 450 eV.")],
            "links": [(uid, "corrects")],
        })
        documents.sync(db, tmp_path)
        documents.verify_mappings(db, "paper:correction")
    page = search(uid, action="corrections", part=1, limit=1)
    replacement = search("paper:correction", action="evidence")["hits"][0]
    assert "correction_record" in replacement["review_flags"]
    linked, = replacement["corrected_sources"]
    assert linked["id"] == uid and linked["fingerprint"] == fp
    assert search("paper:correction", action="tables", part=1)["corrected_sources"] == [linked]
    assert search(**linked["queries"][0])["all_counts"] == page["all_counts"]
    assert page["all_counts"] == {"same_printed_value": 1, "changed": 1, "only_replacement": 1}
    assert page["comparison_status"] == "mapped" and page["next_offset"] == 1
    assert not page["authorizes_execution"] and not page["answer_verified"]
    row = search(uid, action="corrections", part=1, offset=1)["hits"][0]
    assert row["original"]["value"] == "500" and row["replacement"]["value"] == "525"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE table_rows SET cells=? WHERE fp=? AND line=3",
                   ('["C","650"]', page["replacement"]["fingerprint"]))
        assert db.total_changes == 1
    with pytest.raises(ValueError, match="changed table row"):
        search(uid, action="corrections", part=1, requirements=[{"row_key": "C", "header": ["Energy"]}])
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM table_rows WHERE fp=? AND line=3", (page["replacement"]["fingerprint"],))
    with pytest.raises(ValueError, match="missing table rows"):
        search(uid, action="corrections", part=1)


def test_review_trace_recomputes_difference_from_verified_cells(library, tmp_path):
    from integration.offline import library_store as store

    search, _ = library
    uid = "paper:first"
    table = search(uid, action="tables", part=1)
    anchors = [{k: row[k] for k in ("line", "anchor", "ordinal")} for row in table["hits"]]
    with store.connect(tmp_path, write=True) as db:
        store.materialize(db, {
            "id": "review:cutoff", "subject": "周期 DFT", "title": "Check cutoffs",
            "meta": {"file": "paper.xml", "sha256": store.sha(tmp_path / "paper.xml"),
                     "source_fp": table["fingerprint"], "table_anchors": anchors},
            "links": [(uid, "reviews")], "parts": [("Review", "Check A and B")],
        })
    args = {"query": "review:cutoff", "action": "trace", "limit": 1}
    view = search(**args)
    assert view["location_counts"]["primary_rows"] == 2 and view["next_offset"] == 1
    rows = [page["hits"][0] for page in (view, search(**args, offset=1))]
    request = {
        "question": "What is B minus A?", "answer": "50",
        "location_ids": [row["location_id"] for row in rows],
        "readings": [dict(location_id=row["location_id"], row_key=row["cells"][0],
                          header=["Energy"], component="whole", reported=row["cells"][1]) for row in rows],
        "calculation": dict(operation="difference", left=2, right=1, places=0, reported="50"),
    }
    good = search(**args, requirements=[request])["selection"][0]
    assert not good["answer_verified"] and good["calculation"]["status"] == "matches"
    assert not good["calculation"]["unit_compatibility_verified"]
    request["readings"][1]["reported"] = "600"
    request["calculation"]["reported"] = "150"
    bad = search(**args, requirements=[request])["selection"][0]
    assert bad["status"] == "needs_review" and bad["readings"][1]["status"] == "different"
    assert bad["calculation"]["derived_value"] == "50" and bad["calculation"]["status"] == "different"


def test_evidence_exposes_raw_passage_and_rejects_excluded_source(library, tmp_path):
    from integration.offline import library_store as store

    search, _ = library
    evidence = search("palladium", mode="lexical", action="evidence", other="search", limit=1)
    hit, = evidence["hits"]
    assert "450 eV" in hit["excerpt"] and "[" not in hit["excerpt"]
    assert hit["passage_id"] and hit["spans"] and not evidence["answer_verified"]
    assert not evidence["authorizes_execution"]
    with store.connect(tmp_path, write=True) as db:
        db.execute("UPDATE records SET state='held' WHERE fp=?", (hit["fingerprint"],))
    with pytest.raises(ValueError, match="excluded"):
        search(hit["id"], action="evidence")
    assert search("palladium", mode="lexical")["returned"] == 1


@pytest.fixture
def guide(reader, tmp_path, monkeypatch):
    import runpy

    namespace = runpy.run_path(str(ASSETS / "guide.py"))
    monkeypatch.setitem(namespace["main"].__globals__, "ROOT", tmp_path)
    return namespace


def test_guide_applies_limit_to_skill_filter_without_free_text(guide, tmp_path, monkeypatch, capsys):
    name = "chem-vasp-real-compute-runbook"
    card = dict(skill=name, title="VASP", keywords="cutoff", field="input", text="fixture")
    (tmp_path / "evidence.json").write_text(json.dumps({"topics": {f"VR{i}": card for i in range(5)}}))
    monkeypatch.setattr(sys, "argv", ["guide.py", "--skill", name, "--limit", "3", "--json"])
    guide["main"]()
    assert len(json.loads(capsys.readouterr().out)) == 3


def test_guide_binds_section_and_table_to_snapshot(guide, library, tmp_path):
    import hashlib

    (tmp_path / "integration/INDEX_ONLY").touch()
    search, _ = library
    uid = "paper:first"
    detail = search(uid, action="get")
    hit = detail["hits"][0]
    content = json.dumps([[["Method", "Energy"]], [["A", "450"], ["B", "500"]]])
    index = {
        "snapshot": detail["snapshot"], "sources": {uid: hit},
        "locations": {
            uid+"@0": {"text_sha256": hashlib.sha256(hit["excerpt"].encode()).hexdigest()},
            uid+"@T1": {"table_sha256": hashlib.sha256(content.encode()).hexdigest(),
                        "locator": "T1", "rows": 2},
        },
    }
    get = guide["lookup"]
    assert get(index, uid+"@0")["record"]["excerpt"] == hit["excerpt"]
    table = get(index, uid+"@T1")["record"]
    assert "excerpt" not in table and table["table"]["rows"][0][1] == "450"
    with pytest.raises(ValueError, match="Snapshot"):
        get({**index, "snapshot": detail["snapshot"]+1}, uid+"@0")
    index["locations"][uid+"@0"]["text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Changed passage"):
        get(index, uid+"@0")
    index["sources"].clear()
    with pytest.raises(ValueError, match="Unverified"):
        get(index, uid+"@T1")


def test_guide_image_extremum_does_not_fill_a_missing_barrier(guide):
    item = dict(terms=[["start", -1, "a"], ["middle", 0, "b"], ["end", 1, "c"]],
                reported_eV=-0.5, delta_eV=-0.5, image_max_eV=0.25, activation_eV=None,
                basis="image endpoints")
    ledger = dict(snapshot=73, structures={name: {"energy_eV": value}
                  for name, value in zip("abc", (-5.0, -4.75, -5.5), strict=True)},
                  reactions={"example": item})
    result = guide["reaction"](ledger, "example")
    assert result["terms"][1]["relative_eV"] == 0.25 and result["activation_eV"] is None
    item.update(terms=[["start", -1, "a"], ["middle", 1, "b"], ["end", 0, "c"]],
                reported_eV=0.25, delta_eV=0.25)
    with pytest.raises(ValueError, match="endpoint"):
        guide["reaction"](ledger, "example")


def test_zero_embedding_cannot_be_indexed_as_cosine_direction(reader, tmp_path, monkeypatch):
    import numpy as np
    from integration.offline import library_neural

    monkeypatch.setattr(library_neural, "_forward", lambda *_: (
        np.zeros((1, 2, 384), dtype="<f4"), np.ones((1, 2), dtype="<f4")))
    with pytest.raises(ValueError, match="encoder"):
        library_neural.encode(tmp_path, ["example"])


@pytest.mark.parametrize(("quantity", "expected", "error"), [
    ("1 \u00d7 10\u22125", 1e-5, None),
    ("\u22121.5E\u22123", -0.0015, None),
    ("1.2 x 10^-4", 0.00012, None),
    ("1.5 ± 1e-2", 1.5, 0.01),
    ("\u2212.25 ± .04", -0.25, 0.04),
    ("0.05 ± 0.02", 0.05, 0.02),
])
def test_literal_scientific_notation(reader, quantity, expected, error):
    from integration.offline import library_fields, library_science

    text = f"Energy = {quantity} eV"
    item, = library_science.measurements(text, 8)
    assert item == dict(value=expected, error=error, unit="eV", context=text, part=8)
    assert [m[0] for m in library_fields.SPAN.finditer(text)] == quantity.split(" ± ")


def test_read_old_exponent_summary_from_bound_passage(library, tmp_path):
    from integration.offline import library_science as science
    from integration.offline import library_store as store

    search, db_path = library
    uid = "paper:threshold"
    text = "Converged at 1 \u00d7 10\u22125 eV."
    with store.connect(tmp_path, write=True) as db:
        store.materialize(db, {
            "id": uid, "subject": "周期 DFT", "title": "Threshold",
            "meta": {"file": "paper.xml", "sha256": store.sha(tmp_path / "paper.xml")},
            "parts": [("Settings", "Cutoff 400 eV."), ("Tolerance", text)],
        })
        assert science.sync(db) == 1
        fp = db.execute("SELECT fp FROM current WHERE id=?", (uid,)).fetchone()[0]
        db.execute("UPDATE science SET detail=json_set(detail,'$.quantities[1].value',5) WHERE fp=?", (fp,))
    (tmp_path / "integration/INDEX_ONLY").touch()
    before = store.sha(db_path)
    view = search(uid, action="fields", part=1, requirements=[{"unit_after": "eV"}])
    quantities = view["hits"][0]["science"]["quantities"]
    assert [(q["part"], q["value"]) for q in quantities] == [(0, 400), (1, 1e-5)]
    selected, = view["selection"]
    assert selected["status"] == "unique" and selected["field"]["value"] == "1 \u00d7 10\u22125"
    assert selected["field"]["path"] == f"part/1/chars/{text.index('1')}:{text.index(' eV')}"
    pid = search(uid, action="evidence", part=1)["hits"][0]["passage_id"]
    full, cut, tail = search(uid, action="evidence", part=1, requirements=[
        {"passage_id": pid, "quote": text[13:-1]},
        {"passage_id": pid, "quote": "5 eV"},
        {"passage_id": pid, "quote": "1 \u00d7 10"},
    ])["selection"]
    assert full["status"] == "located"
    for truncated in (cut, tail):
        assert truncated["status"] == "needs_review"
        assert "partial_numeric_span" in truncated["flags"]
    assert store.sha(db_path) == before


def test_measurements_reject_detached_exponents_and_incomplete_units(reader):
    from integration.offline import library_fields, library_science

    for phrase in ("0.32 \u00d7 102 M", "0.4 M\u22121\u00b7s\u22121", "1e999 V", "1e-999 eV"):
        assert library_science.measurements(phrase, 0) == []
    value, = library_science.measurements("1 x 10^-2 eV Å\u22121", 2)
    assert value["value"] == 0.01 and value["unit"] == "eV Å\u22121"
    assert library_science.measurements("Energy max 100 eV", 0)[0]["value"] == 100.0
    fields = library_fields._record(dict(kind="paper", part=2, excerpt="0.32 \u00d7 102 M"))
    assert all(value != "102" for _, value, _ in fields)


@pytest.mark.parametrize("unit", ["eV Å\u22122", "eV K\u22121", "mM s^-1", "eV unit-1", "Å\u22122"])
def test_compound_units_survive_readback_and_selection(reader, unit):
    from integration.offline import library_evidence, library_fields, library_science

    text = "Tolerance 2.0 x 10^-2 " + unit
    value, = library_science.measurements(text, 0)
    assert value["value"] == 0.02 and value["unit"] == unit
    item = dict(id="paper:test", kind="paper", fingerprint="f", part=0, excerpt=text)
    view = library_fields.field_view(dict(action="get", base="b", snapshot=73, hits=[item]))
    full, partial = library_fields.select_fields(
        view, [dict(unit_after=unit), dict(unit_after=unit.split()[0] if " " in unit else "Å")], offset=0
    )
    assert full["status"] == "unique" and partial["status"] == "missing"
    passage = dict(item, review_flags=[], review_sources=[], support_sources=[], human_reviewed=False,
                   locator="Tolerance", passage_id="p")
    clipped = library_evidence._resolve(
        {"passage_id": "p", "quote": text[:-2]}, {"p": passage}, {}, ""
    )
    assert clipped["status"] == "needs_review" and "partial_unit" in clipped["flags"]


def test_bound_method_issue_on_search_and_literal_quote(library, tmp_path, monkeypatch):
    from integration.offline import library_quality as quality
    from integration.offline import library_store as store

    search, _ = library
    uid = "method:cutoff"
    with store.connect(tmp_path, write=True) as db:
        for name in (uid, "method:tested"):
            store.materialize(db, {
                "id": name, "subject": "周期 DFT", "title": "Energy cutoff",
                "meta": {"file": "paper.xml", "sha256": store.sha(tmp_path / "paper.xml")},
                "parts": [("Parameter", "Cutoff 400 eV.")],
            })
        fp = db.execute("SELECT fp FROM current WHERE id=?", (uid,)).fetchone()[0]
        issue = dict(event_id="one", task="cutoff", outcome="wrong_unit", id=uid,
                     fingerprint=fp, note="check unit")
        payload, _ = quality.validate(db, [issue])
        db.execute("INSERT INTO history(created,action,payload) VALUES('test','feedback',?)",
                   (store.packed(payload),))

    logs = []
    events = quality.events

    def counted(db):
        logs.append(1)
        return events(db)

    monkeypatch.setattr(quality, "events", counted)
    results = search("cutoff", kind="method", mode="lexical")["hits"]
    assert [r["id"] for r in results if r.get("quality_alerts")] == [uid]
    assert len(logs) == 1
    pid = search(uid, action="evidence")["hits"][0]["passage_id"]
    selected, = search(uid, action="evidence", requirements=[
        {"passage_id": pid, "quote": "400 eV"}
    ])["selection"]
    assert selected["status"] == "needs_review" and selected["flags"] == ["open_quality_issue"]
    assert selected["citation"]["quality_alerts"][0]["event_id"] == "one"


def test_science_comparison_requires_real_values_and_context(reader):
    from integration.offline.library_science import comparison, comparison_key

    scope = dict(system="Pd", observable="cutoff", absolute_tolerance=0.05)
    for bad in (True, float("inf")):
        assert comparison_key({"kind": "case"}, dict(conditions=dict(scope, value=bad), units="eV")) is None
    for extra, verdict in [
        ({}, "within_reported_tolerance"),
        ({"absolute_tolerance": True}, "tolerance_unspecified"),
        ({"structure_ids": []}, "insufficient_context"),
        ({"structure_ids": ["A", "B"]}, "numeric_conflict_candidate"),
    ]:
        a = dict(conditions=json.dumps(scope | extra), amount=0.01, unit="eV", family="Pd")
        answer = comparison(a, dict(a, amount=0.02))
        assert answer["verdict"] == verdict and answer["review_required"]
        if verdict in {"tolerance_unspecified", "insufficient_context"}:
            assert answer["right_minus_left"] is None


def test_guide_checks_unlisted_parameter_provenance(guide, library, tmp_path, monkeypatch):
    import os

    from integration.offline import library_store as store

    uid = "method:energy"
    key = uid + "@0"
    text = "Energy tolerance"
    with store.connect(tmp_path, write=True) as db:
        store.materialize(db, {
            "id": uid, "subject": "周期 DFT", "title": "Threshold",
            "meta": {"file": "paper.xml", "sha256": store.sha(tmp_path / "paper.xml"),
                     "source_hash": "a" * 64},
            "parts": [("Tolerance", text)],
        })
    (tmp_path / "integration/INDEX_ONLY").touch()
    index = {"snapshot": 0, "locations": {}, "sources": {}, "parameters": {
        key: {"source_hash": "b" * 64, "text_sha256": store.digest(text)},
    }}
    outside = str(tmp_path / "outside")
    monkeypatch.setenv("CHEM_COMPUTE_KNOWLEDGE_ROOT", outside)
    with pytest.raises(ValueError, match="Unverified source"):
        guide["lookup"](index, key)
    assert os.environ["CHEM_COMPUTE_KNOWLEDGE_ROOT"] == outside
    index["parameters"][key]["source_hash"] = "a" * 64
    result = guide["lookup"](index, key)
    assert result["record"]["method_context"]["source_hash"] == "a" * 64
    assert result["evidence_ceiling"] == "background_only" and not result["authorizes_execution"]
    assert os.environ["CHEM_COMPUTE_KNOWLEDGE_ROOT"] == outside


def test_legacy_trace_needs_registered_transcript_and_matching_manifest(library, tmp_path):
    from integration.offline import library_store as store
    from integration.offline import library_trace as trace

    search, _ = library
    uid = "review:old"
    book = tmp_path / "manual.txt"
    book.write_text("Intro\nParameter 400 eV\nConclusion", encoding="utf8")
    meta = {"file": "paper.xml", "sha256": store.sha(tmp_path / "paper.xml")}
    source = dict(meta, reader=book.name)
    with store.connect(tmp_path, write=True) as db:
        store.materialize(db, {
            "id": "manual:old", "subject": "周期 DFT", "title": "Manual",
            "meta": source, "parts": [("p.1", "Intro"), ("p.2", "Parameter 400 eV Conclusion")],
        })
        store.materialize(db, {
            "id": uid, "subject": "周期 DFT", "title": "Old review",
            "meta": dict(meta, locator="第 2 行"), "links": [("manual:old", "reviews")],
            "parts": [("Note", "Review of parameter")],
        })
        db.execute("INSERT INTO assets VALUES(?,?,?)", (book.name, store.sha(book), book.stat().st_size))
    assert search(uid, action="trace")["issues"][0]["reason"] == "no_verified_location"
    with store.connect(tmp_path) as db:
        name = trace.export_locations(db, tmp_path, search(action="status"))
    cache = tmp_path / "integration" / name
    (tmp_path / "database.json").write_text(json.dumps({"exports": {name: store.sha(cache)}}))
    (tmp_path / "integration/INDEX_ONLY").touch()
    view = search(uid, action="trace")
    hit, = view["hits"]
    assert hit["binding"] == "link_only" and hit["part"] == 1
    assert "review_source_unpinned" in view["review"]["review_flags"]
    source = search(**hit["query_args"])["hits"][0]
    assert source["passage_id"] == hit["passage_id"] and source["excerpt"] == hit["excerpt"]
    cache.write_text(cache.read_text().replace("p.2", "p.1"))
    assert not search(uid, action="trace")["hits"]


@pytest.mark.parametrize("bad_part", [False, 2**63, "0"])
def test_trace_refuses_invalid_anchor_without_losing_other_hits(library, tmp_path, bad_part):
    from integration.offline import library_store as store

    search, _ = library
    source = search("paper:first", action="get")["hits"][0]
    anchor = dict(part=0, locator=source["locator"], text_sha256=store.digest(source["excerpt"]))
    meta = {"file": "paper.xml", "sha256": store.sha(tmp_path / "paper.xml"),
            "source_fp": source["fingerprint"], "anchors": [dict(anchor, part=bad_part), anchor]}
    with store.connect(tmp_path, write=True) as db:
        store.materialize(db, {
            "id": "review:note", "subject": "周期 DFT", "title": "Review of paper", "meta": meta,
            "links": [("paper:first", "reviews")], "parts": [("Note", "Cutoff")],
        })
    view = search("review:note", action="trace")
    assert view["total"] == 1 and view["issues"][0]["reason"] == "passage_mismatch"
    assert view["hits"][0]["query_args"] == dict(action="evidence", query="paper:first", part=0)
    with sqlite3.connect(tmp_path / store.INDEX) as db:
        db.execute("UPDATE records SET state='held' WHERE id='paper:first'")
    view = search("review:note", action="trace")
    assert not view["hits"] and view["issues"] == [{"id": "paper:first", "reason": "unavailable"}]
    assert "review_source_requires_check" in view["review"]["review_flags"]


@pytest.mark.parametrize("changed", ["math_expressions", "jats_expressions"])
def test_formula_read_and_correction_recheck_anchors(library, tmp_path, changed):
    from integration.offline import library_documents as docs
    from integration.offline import library_store as store

    search, _ = library
    base = "paper:formula"
    replacement = "paper:replacement"
    with store.connect(tmp_path, write=True) as db:
        for uid, exponent in ((base, "2"), (replacement, "3")):
            xml = tmp_path / f"equation-{exponent}.xml"
            xml.write_text(f"""<article xmlns:m="http://www.w3.org/1998/Math/MathML"><body>
              <p><m:math><m:mfrac><m:mi>a</m:mi><m:mn>2</m:mn></m:mfrac></m:math></p>
              <disp-formula><label>1</label>A<sup>{exponent}</sup> + B</disp-formula>
              <disp-formula><label>2</label><graphic/></disp-formula>
            </body></article>""")
            meta = dict(file=xml.name, sha256=store.sha(xml))
            if uid == replacement:
                meta["corrected_fingerprint"] = db.execute(
                    "SELECT fp FROM current WHERE id=?", (base,)
                ).fetchone()[0]
            store.materialize(db, {
                "id": uid, "subject": "周期 DFT", "title": "Equation", "meta": meta,
                "links": [] if uid == base else [(base, "corrects")],
                "parts": [("Summary", "Check the printed equation")],
            })
        docs.sync(db, tmp_path)
        docs.verify(db)
    view = search(base, action="formulas")
    formula, eq, graphic = view["hits"]
    assert formula["expression"] == "(a) / (2)" and view["display_only"]
    assert eq["expression"] == "A^{2} + B" and graphic["status"] == "read_source"
    link, = eq["formula_candidates"]
    assert not link["automatic_replacement"] and link["review_required"]
    current, = search(**link["query_args"])["hits"]
    assert current["anchor"] == link["anchor"] and current["expression"] == "A^{3} + B"

    def tamper(db, uid):
        db.execute(f"""UPDATE {changed} SET item=json_set(item,'$.expression','unverified')
                   WHERE fp=(SELECT fp FROM current WHERE id=?) AND n=?""",
                   (uid, 1 if changed == "math_expressions" else 2))
        assert db.total_changes == 1

    with store.connect(tmp_path, write=True) as db:
        tamper(db, replacement)
    with pytest.raises(ValueError, match=r"changed .* expression"):
        search(replacement, action="formulas")
    if changed == "jats_expressions":
        with pytest.raises(ValueError, match="changed JATS expression"):
            search(base, action="formulas")
    with store.connect(tmp_path) as db, pytest.raises(ValueError, match=r"changed .* expression"):
        docs.verify(db)


def test_projection_cannot_rank_arbitrary_records_on_zero_direction(library, tmp_path, monkeypatch):
    import hashlib

    import numpy as np
    from integration.offline import library_neural as neural
    from integration.offline import library_store as store

    query = np.eye(1, 384, dtype="<f4")
    monkeypatch.setattr(neural, "encode", lambda *a, **kw: query)
    weights = np.zeros((384, 384), dtype="<f4").tobytes()
    with store.connect(tmp_path, write=True) as db:
        neural.configure(db, tmp_path)
        db.execute("CREATE TABLE domain_encoder(encoder TEXT PRIMARY KEY, weights BLOB)")
        db.execute("INSERT INTO domain_encoder VALUES(?,?)", (neural.REVISION, weights))
        db.execute("INSERT INTO config VALUES('projection',?)", (hashlib.sha256(weights).hexdigest(),))
        db.execute("INSERT INTO dense SELECT fp,? FROM current", (query.tobytes(),))
    search, _ = library
    with pytest.raises(ValueError, match="invalid domain projection"):
        search("palladium", mode="domain")
    assert search("palladium", mode="lexical")["returned"] == 2


def test_semantic_ranking_respects_cutoff_and_ties_across_pages(reader, monkeypatch):
    import numpy as np
    from integration.offline import local_library

    query = np.array([1.0, 0.0], dtype="<f4")
    monkeypatch.setattr(local_library, "embed", lambda *a: query)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE current(rid INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE vectors(rid INTEGER PRIMARY KEY, embedding BLOB)")
        db.executemany("INSERT INTO current VALUES(?)", ((i,) for i in range(4100)))
        db.executemany("INSERT INTO vectors VALUES(?,?)", (
            (i, struct.pack("<ff", 1.0 if i in (1, 4097) else 0.1, 0)) for i in range(4100)
        ))
        assert list(local_library._semantic(db, "abc", "1", [], 3)) == [1, 4097]
        db.execute("UPDATE vectors SET embedding=? WHERE rid=4099", (b"x",))
        with pytest.raises(ValueError, match="embedding dimensions"):
            local_library._semantic(db, "abc", "1", [], 1)
    db.close()


def test_quality_pagination_uses_filtered_matches(library, tmp_path):
    from integration.offline import library_quality as quality
    from integration.offline import library_store as store

    search, _ = library
    observations = [
        dict(event_id=str(i), task="methods", query=name, note="not located", outcome="miss")
        for i, name in enumerate(("ENCUT A", "EDIFFG", "ENCUT B"))
    ]
    with store.connect(tmp_path, write=True) as db:
        payload, _ = quality.validate(db, observations)
        db.execute("INSERT INTO history(created,action,payload) VALUES('test','feedback',?)",
                   (store.packed(payload),))
    page = search("encut", action="quality", limit=1)
    assert page["open_issues"] == 3 and page["matched"] == 2
    assert page["returned"] == 1 and page["offset"] == 0 and page["next_offset"] == 1
    last = search("encut", action="quality", limit=1, offset=page["next_offset"])
    assert last["offset"] == 1 and last["next_offset"] is None
    assert [p["hits"][0]["event_id"] for p in (page, last)] == ["0", "2"]


@pytest.mark.parametrize("missing", ["license", "version", "receipt", "none"])
def test_feed_review_requires_source_and_receipt_details(library, tmp_path, missing):
    from integration.offline import library_store as store

    search, _ = library
    uid = "paper:PMC101"
    digest = "a" * 64 if missing != "receipt" else ""
    xml_hash = store.sha(tmp_path / "paper.xml")
    doi = "10.1234/version"
    event = dict(id=uid, doi=doi, reason="missing_license", status="rights_or_identifier_review",
                 isOpenAccess="Y", response_sha256=digest, observation=digest + ":0")
    proof = dict(observation=event["observation"], doi=doi, xml_sha256=xml_hash)
    meta = dict(file="paper.xml", sha256=xml_hash, doi=doi, feed_license=proof)
    if missing != "license":
        meta["license"] = "fixture license"
    if missing != "version":
        proof["version"] = meta["version"] = "v1"
    with store.connect(tmp_path, write=True) as db:
        store.materialize(db, {
            "id": uid, "subject": "周期 DFT", "title": "Palladium", "meta": meta,
            "parts": [("Abstract", "Methods")],
        })
    rec = dict(feed="fixture", run_at="2026-01-01", next_check="2026-01-02",
               response_sha256=digest, events=[event])
    (tmp_path / "integration/feed-status.json").write_text(json.dumps({"sample": rec}))
    feed, = search(action="quality")["feeds"]
    if missing == "none":
        assert not feed["review"] and feed["resolved_licenses"][0]["tracking"] == "verified_license"
        with store.connect(tmp_path, write=True) as db:
            db.execute("UPDATE records SET state='held' WHERE id=?", (uid,))
        feed, = search(action="quality")["feeds"]
    assert feed["review"][0]["tracking"] == "unlinked"
    assert "resolved_licenses" not in feed
