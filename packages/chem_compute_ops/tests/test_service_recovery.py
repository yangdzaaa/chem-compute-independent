"""Durability and provenance across independent project service clients."""

import json
import os
import secrets
import sqlite3
import subprocess
import sys
from contextlib import closing, nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest
from chem_compute_core.service_backends import EmbeddingSettings, SearchRecord, SearchSnapshot
from chem_compute_ops.service_backends import ServiceRuntime, file_digest, service_action
from chem_compute_ops.service_files import copy_file, file_action, verify_location
from chem_compute_ops.service_migration import migration_action
from chem_compute_ops.service_search import embed, search_action, verify_qdrant_snapshot
from qdrant_client import QdrantClient

from .test_service_backends import connect, write_vectors
from .test_service_backends import runtime as runtime


def peer(runtime):
    return ServiceRuntime(runtime.project, config_path=runtime.config_path)


def copied(runtime):
    (runtime.project / "report.md").write_text("adsorption")
    plan = migration_action(
        runtime, "plan", {"source": "report.md", "settings": {"cache_ttl_seconds": 75}}
    )
    args = {"migration_id": plan["migration_id"]}
    migration_action(runtime, "apply", args)
    return args


def test_stale_profile_writer_preserves_other_profiles_and_failed_connect(runtime):
    other = peer(runtime)
    runtime.connect("redis", {"endpoint": "redis://127.0.0.1:6380"})
    other.connect("minio", {"endpoint": "http://127.0.0.1:9000"})
    assert peer(runtime).connection("redis").endpoint.endswith(":6380")
    before = runtime.config_path.read_bytes()
    with pytest.raises(ValueError, match="scheme"):
        other.connect("minio", {"endpoint": "redis://127.0.0.1:6380"})
    assert other.connection("minio").endpoint.endswith(":9000")
    assert runtime.config_path.read_bytes() == before


def test_distinct_plans_cannot_claim_an_identical_settings_switch(runtime):
    first, second = copied(runtime), copied(runtime)
    migration_action(runtime, "activate", first)
    for _ in range(2):
        with pytest.raises(ValueError, match="changed_concurrently"):
            migration_action(peer(runtime), "activate", second)
    with pytest.raises(ValueError, match="only_active"):
        migration_action(peer(runtime), "rollback", second)
    assert runtime.settings().cache_ttl_seconds == 75
    assert migration_action(runtime, "rollback", first)["phase"] == "rolled_back"


def test_late_verification_cannot_demote_active_migration(runtime, monkeypatch):
    from chem_compute_ops import service_migration

    args = copied(runtime)
    verify = service_migration.verify_migration

    def interleave(*params):
        verify(*params)
        monkeypatch.setattr(service_migration, "verify_migration", verify)
        migration_action(peer(runtime), "activate", args)

    monkeypatch.setattr(service_migration, "verify_migration", interleave)
    with pytest.raises(ValueError, match="changed_concurrently"):
        migration_action(runtime, "verify", args)
    assert migration_action(runtime, "status", args)["phase"] == "active"


@pytest.mark.parametrize("action", ["activate", "rollback"])
def test_process_killed_after_settings_commit_can_resume(runtime, action):
    args = copied(runtime)
    if action == "rollback":
        migration_action(runtime, "activate", args)
    program = """
import os, sys
from chem_compute_ops.service_backends import ServiceRuntime
from chem_compute_ops.service_migration import migration_action
runtime = ServiceRuntime(sys.argv[1], config_path=sys.argv[2])
original = runtime.save
def interrupted(scope, key, payload, **kwargs):
    if scope == "service_migration" and payload["phase"] in ("active", "rolled_back"):
        os._exit(76)
    return original(scope, key, payload, **kwargs)
runtime.save = interrupted
migration_action(runtime, sys.argv[3], {"migration_id": sys.argv[4]})
"""
    child = subprocess.run(
        [sys.executable, "-c", program, str(runtime.project), str(runtime.config_path),
         action, args["migration_id"]],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, timeout=30, check=False,
    )
    assert child.returncode == 76
    observed = runtime.read("service_settings", "current")
    for _ in range(2):
        result = migration_action(peer(runtime), action, args)
        assert result["phase"] == ("active" if action == "activate" else "rolled_back")
        assert runtime.read("service_settings", "current") == observed


def test_same_bytes_from_concurrent_sources_preserve_both_references(runtime, monkeypatch):
    from chem_compute_ops import service_files

    for name in ("a", "b"):
        (runtime.project / name).write_bytes(b"same")
    copy = service_files.copy_file

    def interleave(*args):
        copy(*args)
        monkeypatch.setattr(service_files, "copy_file", copy)
        file_action(peer(runtime), "put", {"source": "b"})

    monkeypatch.setattr(service_files, "copy_file", interleave)
    result = file_action(runtime, "put", {"source": "a"})
    assert result["status"] == "ok"
    receipt, = file_action(peer(runtime), "list", {})["files"]
    assert set(receipt["sources"]) == {"a", "b"}
    assert len(receipt["locations"]) == 1


def test_snapshot_digest_must_match_queried_generation(runtime):
    (runtime.project / "a.md").write_text("identity")
    index = search_action(runtime, "import", {"source": "a.md", "activate": True})
    key = index["index_id"]
    state = runtime.read("service_index", key).payload
    state["snapshot"]["records"][0]["source_ref"] = "unrelated.md"
    runtime.save("service_index", key, state)
    with pytest.raises(ValueError, match="index_hash_mismatch"):
        search_action(runtime, "query", {"query": "identity"})


def test_file_receipt_cannot_be_substituted_for_another_artifact(runtime):
    refs = []
    for name in ("first", "second"):
        (runtime.project / name).write_text(name)
        refs.append(file_action(runtime, "put", {"source": name})["receipt"])
    key = refs[0]["artifact_id"]
    runtime.save("service_file", key, refs[1])
    with pytest.raises(ValueError, match="file_receipt"):
        file_action(runtime, "get", {"artifact_id": key, "destination": "copy"})
    assert not (runtime.project / "copy").exists()


def test_status_describes_the_observed_settings_revision(runtime, monkeypatch):
    first = runtime.configure({"cache_ttl_seconds": 67})
    original = runtime.read

    def switch_after_read(scope, key):
        before = original(scope, key)
        if scope == "service_settings":
            monkeypatch.setattr(runtime, "read", original)
            peer(runtime).configure({"cache_ttl_seconds": 77})
        return before

    monkeypatch.setattr(runtime, "read", switch_after_read)
    status = runtime.status()
    assert (status["settings"], status["revision"]) == (first["settings"], first["revision"])


def test_cache_rejects_other_query_and_corrupt_response(runtime, monkeypatch):
    (runtime.project / "a.md").write_text("copper")
    search_action(runtime, "import", {"source": "a.md", "activate": True})
    connect(runtime, "redis")
    runtime.configure({"cache": "redis"})
    cache = {}
    client = SimpleNamespace(get=cache.get, set=lambda k, v, **kw: cache.update({k: v}))
    monkeypatch.setattr(runtime, "redis", lambda *_: nullcontext(client))
    original = search_action(runtime, "query", {"query": "copper"})
    key, = cache
    other = json.loads(cache[key])
    alternate = search_action(runtime, "query", {"query": "iron"})
    assert not alternate["results"]
    swapped = next(value for k, value in cache.items() if k != key)
    other["result"]["results"][0]["text"] = "unrelated"
    for value in (swapped, json.dumps(other), "not JSON", "[]"):
        cache[key] = value
        recovered = search_action(runtime, "query", {"query": "copper"})
        assert recovered["results"] == original["results"] and recovered["cache_status"] != "hit"


@pytest.mark.parametrize("magnitude", [1.0e-300, 1.0e300])
def test_local_cosine_is_scale_invariant(runtime, magnitude):
    source, identity = write_vectors(runtime)
    search_action(runtime, "import", {
        "format": "jsonl", "source": source.name, "embedding": identity, "activate": True,
    })
    result = search_action(runtime, "query", {"vector": [magnitude, 0, 0]})
    assert [row["score"] for row in result["results"]] == [1, 0]


@pytest.mark.parametrize("drift", ["source", "payload", "repeat", "short", "vector", "missing", "malformed"])
def test_qdrant_query_and_verification_reject_unrelated_points(runtime, monkeypatch, drift):
    connect(runtime, "qdrant")
    source, identity = write_vectors(runtime)
    runtime.configure({"retrieval": "compare", "embedding": identity})
    with nullcontext(QdrantClient(":memory:")) as client:
        monkeypatch.setattr(runtime, "qdrant", lambda *_: nullcontext(client))
        imported = search_action(runtime, "import", {"format": "jsonl", "source": source.name, "activate": True})
        state = runtime.read("service_index", imported["index_id"]).payload
        collection = state["qdrant"]["collection"]
        points, _ = client.scroll(collection_name=collection, with_vectors=True, with_payload=True)
        if drift == "short":
            points.pop()
        elif drift == "repeat":
            points[1] = points[0]
        elif drift == "source":
            points[0].payload["authoritative_source_ref"] = "another.index"
        elif drift == "payload":
            points[0].payload["metadata"]["record"] = points[1].payload["metadata"]["record"]
        elif drift == "missing":
            points[0].payload.pop("metadata")
        elif drift == "malformed":
            points[0].payload["metadata"]["record"] = "{"
        else:
            points[0].vector = [0, 0, 1]
        monkeypatch.setattr(client, "scroll", lambda **kw: (points, None))
        with pytest.raises(ValueError, match="qdrant_"):
            verify_qdrant_snapshot(runtime, state)
        if drift != "vector":
            response = SimpleNamespace(points=[
                SimpleNamespace(score=p.vector[0], payload=p.payload) for p in points
            ])
            monkeypatch.setattr(client, "query_points", lambda **kw: response)
            expected = "qdrant_record_count_mismatch" if drift == "short" else "qdrant_record_readback_mismatch"
            with pytest.raises(ValueError, match=expected):
                search_action(runtime, "query", {"vector": [1, 0, 0]})
        client.close()


def test_private_credentials_and_receipt_scope(runtime, monkeypatch):
    path = runtime.project.parent / "private.json"
    path.write_text("{}")
    runtime.connect("minio", {"endpoint": "http://127.0.0.1:9000", "credentials_file": str(path)})
    connection = runtime.connection("minio")
    if os.name != "nt":
        path.chmod(0o644)
        with pytest.raises(ValueError, match="requires_private"):
            runtime.credentials(connection)
    path.chmod(0o600)
    with pytest.raises(ValueError, match="not_configured"):
        runtime.s3()
    location = {"backend": "minio", "profile": "default", "endpoint": connection.endpoint,
                "bucket": connection.bucket, "key": "unrelated"}
    monkeypatch.setattr(runtime, "s3", lambda *_: pytest.fail("must not contact a different bucket"))
    with pytest.raises(ValueError, match="object_key"):
        verify_location(runtime, location, "f" * 64)
    with pytest.raises(ValueError, match="endpoint_changed"):
        verify_location(runtime, {**location, "bucket": "another"}, "f" * 64)


def test_invalid_vector_identity_precedes_index_activation(runtime, monkeypatch):
    identity = EmbeddingSettings(provider="existing", model="v1", dimension=2)
    item = SearchRecord(vector_id="one", source_ref="report", embedding=[1, 0])
    with pytest.raises(ValueError, match="duplicate_search"):
        SearchSnapshot(embedding=identity, records=[item, item])
    with pytest.raises(ValueError, match="identity_or_dimension"):
        SearchSnapshot(records=[item])
    with pytest.raises(ValueError, match="nonzero"):
        SearchRecord(vector_id="one", source_ref="report", embedding=[0, 0])
    with pytest.raises(ValueError, match="explicit_query_vector"):
        embed(["item"], identity)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="environment_not_set"):
        embed(["item"], identity.model_copy(update={"provider": "openai"}))
    assert runtime.settings().index_id is None


def test_import_cannot_activate_over_a_concurrent_operator_change(runtime, monkeypatch):
    from chem_compute_ops import service_search

    source = runtime.project / "a.md"
    source.write_text("adsorption")
    install = service_search.install_snapshot

    def interleave(*args):
        result = install(*args)
        peer(runtime).configure({"cache_ttl_seconds": 85})
        return result

    monkeypatch.setattr(service_search, "install_snapshot", interleave)
    with pytest.raises(ValueError, match="changed_concurrently"):
        search_action(runtime, "import", {"source": source.name, "activate": True})
    assert runtime.settings().cache_ttl_seconds == 85 and runtime.settings().index_id is None


def test_embedding_response_alignment_and_validation_with_local_sdk(runtime, monkeypatch):
    pytest.importorskip("openai")
    rows = [[1.0, 0.0], [0.0, 1.0]]

    class Reply(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/embeddings" and body["model"] == "local-fixture"
            reply = {
                "object": "list", "model": body["model"],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
                "data": [{"object": "embedding", "index": i, "embedding": row}
                         for i, row in reversed(list(enumerate(rows)))],
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("LOCAL_EMBEDDING_SESSION", secrets.token_hex(16))
    with HTTPServer(("127.0.0.1", 0), Reply) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = EmbeddingSettings(
                provider="openai", model="local-fixture", dimension=2,
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                api_key_env="LOCAL_EMBEDDING_SESSION",
            )
            (runtime.project / "notes.md").write_text("x" * 3000 + "second")
            args = {"source": "notes.md", "embedding": model.model_dump(), "activate": True}
            search_action(runtime, "import", args)
            rows.pop()
            hits = search_action(runtime, "query", {"mode": "semantic", "query": "first"})
            assert hits["results"][0]["metadata"]["start_character"] == 0
            before = runtime.settings().index_id
            with pytest.raises(ValueError, match="count_mismatch"):
                search_action(runtime, "import", args)
            rows.append([1.0])
            with pytest.raises(ValueError, match="dimension_mismatch"):
                search_action(runtime, "import", args)
            rows[1] = [0.0, 0.0]
            with pytest.raises(ValueError, match="nonzero"):
                search_action(runtime, "import", args)
            assert runtime.settings().index_id == before
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_sqlite_import_requires_matching_model_before_copy(runtime):
    path = runtime.project / "chunks.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("create table metadata (key text, value text)")
        db.execute("insert into metadata values ('model', 'original')")
    before = path.read_bytes()
    args = {"source": path.name, "format": "sqlite", "kind": "search", "settings": {}}
    with pytest.raises(ValueError, match="explicit_embedding_identity"):
        migration_action(runtime, "plan", args)
    args["settings"]["embedding"] = {"provider": "existing", "model": "other", "dimension": 2}
    with pytest.raises(ValueError, match="source_embedding_identity_mismatch"):
        migration_action(runtime, "plan", args)
    assert path.read_bytes() == before and not runtime.database.exists()


def test_failed_copy_is_retriable_and_drops_resolved_failures(runtime, monkeypatch):
    from chem_compute_ops import service_files

    args = copied(runtime)
    with monkeypatch.context() as patch:
        patch.setattr(service_files, "copy_file", lambda *_: (_ for _ in ()).throw(OSError()))
        partial = migration_action(runtime, "apply", args)
        assert partial["phase"] == "partial" and partial["failures"]
    repaired = migration_action(peer(runtime), "apply", args)
    assert repaired["phase"] == "copied" and "failures" not in repaired
    assert migration_action(runtime, "activate", args)["phase"] == "active"
    assert migration_action(runtime, "activate", args)["phase"] == "active"
    with pytest.raises(ValueError, match="already_activated"):
        migration_action(runtime, "apply", args)
    runtime.configure({"cache_ttl_seconds": 82})
    with pytest.raises(ValueError, match="changed_concurrently"):
        migration_action(runtime, "activate", args)


def test_invalid_or_incomplete_migration_is_not_activated(runtime):
    source = runtime.project / "empty"
    source.mkdir()
    request = {"source": "empty", "settings": {}}
    with pytest.raises(ValueError, match="source_empty"):
        migration_action(runtime, "plan", request)
    with pytest.raises(ValueError, match="unsupported_migration_kind"):
        migration_action(runtime, "plan", {**request, "kind": "other"})
    with pytest.raises(ValueError, match="migration_not_found"):
        migration_action(runtime, "status", {"migration_id": "missing"})
    (source / "document.md").write_text("report")
    plan = migration_action(runtime, "plan", request)
    args = {"migration_id": plan["migration_id"]}
    with pytest.raises(ValueError, match="not_ready"):
        migration_action(runtime, "activate", args)
    state = runtime.read("service_migration", plan["migration_id"]).payload
    state["phase"] = "copied"
    runtime.save("service_migration", plan["migration_id"], state)
    with pytest.raises(ValueError, match="receipt_missing"):
        migration_action(runtime, "activate", args)
    state["inventory"][0]["size"] += 1
    runtime.save("service_migration", plan["migration_id"], state)
    with pytest.raises(ValueError, match="identity_mismatch"):
        migration_action(runtime, "apply", args)
    assert runtime.read("service_settings", "current") is None


def test_profile_feature_evidence_stays_in_its_bucket(runtime):
    config = {"endpoint": "http://127.0.0.1:9000", "bucket": "original"}
    runtime.connect("minio", config, profile="archive")
    runtime.configure({"minio_profile": "archive"})
    runtime.verified_use("minio", "archive", "file_put_readback_sha256", "original-file")
    assert runtime.status()["services"]["minio"]["feature_verified"]
    runtime.connect("minio", {**config, "bucket": "replacement"}, profile="archive")
    assert not runtime.status()["services"]["minio"]["feature_verified"]


def test_configuration_boundaries_fail_without_implicit_writes(runtime, monkeypatch):
    import socket

    bad = runtime.project / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="directory"):
        ServiceRuntime(bad, config_path=runtime.config_path)
    with pytest.raises(ValueError, match="configuration_version"):
        ServiceRuntime(runtime.project, config_path=bad)
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(runtime.project / "evidence"))
    with pytest.raises(ValueError, match="external_evidence"):
        peer(runtime)
    monkeypatch.delenv("CHEM_COMPUTE_EVIDENCE_ROOT")
    local = peer(runtime)
    assert local.settings().artifacts == "local"
    with pytest.raises(ValueError, match="EVIDENCE_ROOT"):
        file_action(local, "put", {"source": bad.name})
    assert service_action("invalid", {
        "project_root": str(runtime.project), "config_path": str(runtime.config_path),
    })["error"] == "unknown_service_action"
    with pytest.raises(ValueError, match="invalid_service"):
        runtime.connect("redis", {}, profile=" ")
    runtime.connect("redis", {"endpoint": "redis://127.0.0.1:1", "credentials_file": "private.json"})
    private = runtime.config_path.parent / "private.json"
    private.write_text("{}")
    private.chmod(0o600)
    assert runtime.credentials(runtime.connection("redis")) == {}
    monkeypatch.setattr(socket, "create_connection", lambda *_a, **_kw: (_ for _ in ()).throw(OSError()))
    state = runtime.status(probe=True)["services"]["redis"]
    assert state["authenticated"] is False and state["running"] is False


def test_partial_or_redirected_file_is_never_published(runtime, monkeypatch):
    source = runtime.project / "input"
    source.write_bytes(b"original")
    link = runtime.project / "link"
    link.symlink_to(source)
    for name, error in (("link", "symlink"), ("..", "outside_project"), (".", "source_requires_file")):
        with pytest.raises(ValueError, match=error):
            file_action(runtime, "put", {"source": name})
    with pytest.raises(ValueError, match="receipt_not_found"):
        file_action(runtime, "inspect", {"artifact_id": "unknown"})
    candidate = runtime.project / "copy"
    with pytest.raises(ValueError, match="source_changed"):
        copy_file(source, candidate, "0" * 64)
    assert not candidate.exists()
    artifact = file_action(runtime, "put", {"source": source.name})["receipt"]
    key = artifact["artifact_id"]
    with pytest.raises(ValueError, match="unknown_file_action"):
        file_action(runtime, "other", {"artifact_id": key})
    for backend, reason in (("local", "identity_mismatch"), ("other", "backend_invalid")):
        with pytest.raises(ValueError, match=reason):
            verify_location(runtime, {"backend": backend, "path": str(source)}, file_digest(source))

    def collide(_, target):
        target.write_bytes(b"newer")
        raise FileExistsError

    monkeypatch.setattr(os, "link", collide)
    with pytest.raises(ValueError, match="already_exists"):
        file_action(runtime, "get", {"artifact_id": key, "destination": candidate.name})
    second = runtime.project / "second"
    for _ in range(2):
        with pytest.raises(ValueError, match="hash_mismatch"):
            copy_file(source, second, file_digest(source))
    assert second.read_bytes() == candidate.read_bytes() == b"newer"
    assert not list(runtime.project.glob(".*-*"))


def test_query_mode_and_index_identity_errors(runtime):
    with pytest.raises(ValueError, match="index_not_selected"):
        search_action(runtime, "query", {})
    (runtime.project / "a.md").write_text("copper")
    (runtime.project / "other.bin").write_bytes(b"binary")
    ignored = runtime.project / ".git"
    ignored.mkdir()
    (ignored / "note.md").write_text("unrelated")
    assert search_action(runtime, "import", {"source": ".", "activate": True})["records"] == 1
    for request, error in (
        ({"mode": "semantic"}, "requires_embedding"), ({"mode": "other"}, "unsupported_search"),
        ({"vector": [1]}, "dimension_mismatch"), ({"top_k": 101}, "limit"),
    ):
        with pytest.raises(ValueError, match=error):
            search_action(runtime, "query", request)
    with pytest.raises(ValueError, match="unknown_search_action"):
        search_action(runtime, "other", {})
    with pytest.raises(ValueError, match="unsupported_search_source"):
        search_action(runtime, "import", {"source": ".", "format": "unknown"})
    with (runtime.project / "huge.md").open("wb") as f:
        f.truncate(10 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="text_import_limit"):
        search_action(runtime, "import", {"source": "."})


def test_missing_query_vector_and_unusable_destination_never_open_a_client(runtime, monkeypatch):
    source, identity = write_vectors(runtime)
    index = search_action(runtime, "import", {
        "format": "jsonl", "source": source.name, "embedding": identity, "activate": True,
    })
    connect(runtime, "qdrant")
    runtime.configure({"retrieval": "qdrant"})
    monkeypatch.setattr(runtime, "qdrant", lambda *_: pytest.fail("opened an unbound collection"))
    result = search_action(runtime, "query", {"mode": "lexical", "query": "unmatchedzzz"})
    assert result["backend"] == "local" and result["results"] == []
    with pytest.raises(ValueError, match="index_not_selected"):
        search_action(runtime, "query", {"index_id": "index." + "0" * 64, "query": "adsorption"})
    with pytest.raises(ValueError, match="explicit_query_vector"):
        search_action(runtime, "query", {"mode": "semantic", "query": "energy"})
    with pytest.raises(ValueError, match="dimension_mismatch"):
        search_action(runtime, "query", {"vector": []})
    state = runtime.read("service_index", index["index_id"]).payload
    candidate = {"profile": "default", "endpoint": runtime.connection("qdrant").endpoint}
    for selected, copies in ((candidate, []), ({**candidate, "collection": ""}, []),
                             ("malformed", []), (candidate, None), (dict(candidate, profile="other"), [None])):
        runtime.save("service_index", index["index_id"],
                     {**state, "qdrant": selected, "qdrant_copies": copies})
        with pytest.raises(ValueError, match="qdrant_copy_invalid"):
            search_action(runtime, "query", {"vector": [1, 0, 0]})


def test_vector_rollback_selects_bound_source_without_copying_credentials(runtime, monkeypatch):
    connect(runtime, "qdrant")
    source, identity = write_vectors(runtime)
    runtime.configure({"retrieval": "qdrant", "embedding": identity})
    marker = secrets.token_hex(24)
    monkeypatch.setattr(runtime, "credentials", lambda *_: {"qdrant_api_key": marker})
    with closing(QdrantClient(":memory:")) as client:
        monkeypatch.setattr(runtime, "qdrant", lambda *_: nullcontext(client))
        index = search_action(runtime, "import", {"format": "jsonl", "source": source.name, "activate": True})
        state = runtime.read("service_index", index["index_id"]).payload
        state["qdrant_copies"] = [state["qdrant"]]
        state["qdrant"] = {**state["qdrant"], "profile": "staged", "collection": "other"}
        runtime.save("service_index", index["index_id"], state)
        result = search_action(runtime, "query", {"vector": [1, 0, 0], "top_k": 1})
        assert result["results"][0]["source_ref"] == "report-a.md"
        if marker in json.dumps([state, index, result]):
            pytest.fail("credential leaked to a durable receipt")


def test_vector_import_preserves_artifact_refs_and_demands_complete_remote_index(runtime):
    source, identity = write_vectors(runtime)
    item = json.loads(source.read_text().splitlines()[0])
    item["artifact_receipt_refs"] = ["artifact.one"]
    missing = {"vector_id": "empty", "source_ref": "empty.md", "text": "no embedding"}
    source.write_text(json.dumps(item) + "\n\n" + json.dumps(missing))
    args = {"source": source.name, "format": "jsonl", "embedding": identity}
    index = search_action(runtime, "import", {**args, "activate": True})
    query = {"vector": [1, 0, 0]}
    hit, = search_action(runtime, "query", query)["results"]
    assert hit["metadata"]["artifact_receipt_refs"] == ["artifact.one"]
    connect(runtime, "qdrant")
    runtime.configure({"retrieval": "qdrant"})
    state = runtime.read("service_index", index["index_id"]).payload
    with pytest.raises(ValueError, match="index_not_migrated"):
        verify_qdrant_snapshot(runtime, state)
    with pytest.raises(ValueError, match="index_not_migrated"):
        search_action(runtime, "query", query)
    assert search_action(runtime, "query", {"query": "copper"})["backend"] == "local"
    with pytest.raises(ValueError, match="complete_embeddings"):
        search_action(runtime, "import", args)
    state["qdrant"] = {"profile": "default", "endpoint": "http://127.0.0.1:1"}
    runtime.save("service_index", index["index_id"], state)
    with pytest.raises(ValueError, match="endpoint_changed"):
        verify_qdrant_snapshot(runtime, state)
    with pytest.raises(ValueError, match="endpoint_changed"):
        search_action(runtime, "query", query)
    state["index_id"] = "other"
    runtime.save("service_index", index["index_id"], state)
    with pytest.raises(ValueError, match="index_hash_mismatch"):
        search_action(runtime, "import", args)
