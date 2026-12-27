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
                          locator="p.1", excerpt="value", file="local")],
        }

    monkeypatch.setattr(reader, "search_library", query)
    monkeypatch.setattr(sys, "argv", ["search.py", "value"])
    reader.main()
    output = capsys.readouterr().out
    assert "entry" in output and "快照 73" in output
    assert "仅索引" in output and "--offset 5" in output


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
    page = search(uid, action="corrections", part=1, limit=1)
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
