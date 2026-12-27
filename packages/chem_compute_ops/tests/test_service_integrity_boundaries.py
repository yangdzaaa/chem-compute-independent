"""A failed verification must leave the source, service selection and other stores intact."""

import errno
import os
import sqlite3
from contextlib import closing, nullcontext
from multiprocessing import get_context
from types import SimpleNamespace

import pytest
from chem_compute_ops.service_backends import ServiceRuntime, file_digest
from chem_compute_ops.service_files import file_action
from chem_compute_ops.service_migration import migration_action
from chem_compute_ops.service_search import search_action
from qdrant_client import QdrantClient

from .test_service_backends import connect, write_vectors
from .test_service_backends import runtime as runtime


def test_invalid_configuration_creates_no_state_database(runtime):
    with pytest.raises(ValueError, match="artifacts"):
        runtime.configure({"artifacts": "invalid"})
    assert not runtime.database.exists()


def test_configuration_requires_external_state(runtime, monkeypatch):
    monkeypatch.delenv("CHEM_COMPUTE_EVIDENCE_ROOT")
    local = ServiceRuntime(runtime.project, config_path=runtime.config_path)
    with pytest.raises(ValueError, match="EVIDENCE_ROOT_required"):
        local.configure({})


def _concurrent_put(root, config, name, ready):
    local = ServiceRuntime(root, config_path=config)
    ready.wait(timeout=20)
    local.connect("redis", {"endpoint": "redis://127.0.0.1:1"}, profile=name)
    assert file_action(local, "put", {"source": name})["status"] == "ok"


def test_independent_processes_merge_catalog_and_receipts_on_cold_start(runtime):
    context = get_context("spawn")
    barrier = context.Barrier(2)
    children = []
    try:
        for name in ("first", "second"):
            (runtime.project / name).write_bytes(b"identical")
            child = context.Process(
                target=_concurrent_put, args=(runtime.project, runtime.config_path, name, barrier),
            )
            child.start()
            children.append(child)
        for child in children:
            child.join(timeout=30)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(timeout=5)
    reopened = ServiceRuntime(runtime.project, config_path=runtime.config_path)
    assert set(reopened.catalog["profiles"]) == {"first", "second"}
    receipt, = file_action(reopened, "list", {})["files"]
    assert set(receipt["sources"]) == {"first", "second"}
    assert len(receipt["locations"]) == 1


def test_migration_does_not_send_bytes_to_retargeted_profile(runtime, monkeypatch):
    path = runtime.project / "report"
    path.write_bytes(b"private report")
    config = {"endpoint": "http://127.0.0.1:9000", "bucket": "intended"}
    runtime.connect("minio", config)
    plan = migration_action(runtime, "plan", {"source": path.name, "settings": {"artifacts": "minio"}})
    runtime.connect("minio", {**config, "bucket": "unrelated"})
    monkeypatch.setattr(runtime, "s3", lambda *_: pytest.fail("contacted unrelated bucket"))
    with pytest.raises(ValueError, match="migration_connection_changed"):
        migration_action(runtime, "apply", {"migration_id": plan["migration_id"]})


def test_missing_profile_can_be_previewed_but_connecting_requires_fresh_plan(runtime):
    path = runtime.project / "report"
    path.write_bytes(b"private report")
    plan = migration_action(runtime, "plan", {"source": path.name, "settings": {"artifacts": "minio"}})
    connect(runtime, "minio")
    with pytest.raises(ValueError, match="migration_connection_changed"):
        migration_action(runtime, "apply", {"migration_id": plan["migration_id"]})


def test_rollback_refuses_retargeted_destination_before_configuration_switch(runtime):
    path = runtime.project / "report"
    path.write_bytes(b"report")
    connect(runtime, "minio")
    runtime.configure({"artifacts": "minio"})
    plan = migration_action(runtime, "plan", {"source": path.name, "settings": {"artifacts": "local"}})
    args = {"migration_id": plan["migration_id"]}
    migration_action(runtime, "apply", args)
    migration_action(runtime, "activate", args)
    runtime.connect("minio", {"endpoint": "http://localhost:9000", "bucket": "other"})
    with pytest.raises(ValueError, match="restore_previous_profile"):
        migration_action(runtime, "rollback", args)
    assert migration_action(runtime, "status", args)["phase"] == "active"
    assert runtime.settings().artifacts == "local"
    connect(runtime, "minio")
    assert migration_action(runtime, "rollback", args)["phase"] == "rolled_back"


def test_replanned_migration_checks_current_copy_and_retains_old_bucket(runtime, monkeypatch):
    path = runtime.project / "report"
    path.write_bytes(b"private report")
    config = {"endpoint": "http://127.0.0.1:9000", "bucket": "original"}
    verified = []
    monkeypatch.setattr(runtime, "s3", lambda *_: SimpleNamespace(close=lambda: None))
    from chem_compute_ops.service_files import S3FileTransfer

    monkeypatch.setattr(S3FileTransfer, "put_file", lambda *args, **kwargs: None)
    monkeypatch.setattr(S3FileTransfer, "verify", lambda self, *_: verified.append(self.bucket))
    for bucket in ("original", "replacement"):
        runtime.connect("minio", {**config, "bucket": bucket})
        plan = migration_action(runtime, "plan", {"source": path.name, "settings": {"artifacts": "minio"}})
        args = {"migration_id": plan["migration_id"]}
        assert migration_action(runtime, "apply", args)["status"] == "ok"
        assert migration_action(runtime, "verify", args)["phase"] == "verified"
    receipt, = file_action(runtime, "list", {})["files"]
    assert [row["bucket"] for row in receipt["locations"]] == verified == ["original", "replacement"]


def test_staged_vector_profile_keeps_previous_search_available_through_rollback(runtime, monkeypatch):
    source, embedding = write_vectors(runtime)
    connect(runtime, "qdrant")
    runtime.connect("qdrant", {"endpoint": "http://127.0.0.1:1"}, profile="other")
    clients = {profile: QdrantClient(":memory:") for profile in ("default", "other")}
    queried = []

    def select(profile):
        queried.append(profile)
        return nullcontext(clients[profile])

    monkeypatch.setattr(runtime, "qdrant", select)
    try:
        runtime.configure({"embedding": embedding, "retrieval": "qdrant"})
        inputs = {"format": "jsonl", "source": source.name}
        original = search_action(runtime, "import", {**inputs, "activate": True})
        plan = migration_action(runtime, "plan", {
            **inputs, "kind": "search", "settings": {"qdrant_profile": "other"},
        })
        args = {"migration_id": plan["migration_id"]}
        for step, expected in (("apply", "default"), ("activate", "other"), ("rollback", "default")):
            assert migration_action(runtime, step, args)["status"] == "ok"
            assert runtime.settings().index_id == original["index_id"]
            assert search_action(runtime, "query", {"vector": [1, 0, 0]})["backend"] == "qdrant"
            assert queried[-1] == expected
    finally:
        for client in clients.values():
            client.close()


def test_vector_metadata_survives_canonical_database_key_order(runtime, monkeypatch):
    import json

    source, embedding = write_vectors(runtime)
    row = json.loads(source.read_text().splitlines()[0])
    row["metadata"] = {"z": "coordinate", "a": {"units": "eV", "reference": "test"}}
    source.write_text(json.dumps(row))
    connect(runtime, "qdrant")
    client = QdrantClient(":memory:")
    try:
        monkeypatch.setattr(runtime, "qdrant", lambda *_: nullcontext(client))
        runtime.configure({"embedding": embedding, "retrieval": "compare"})
        original = search_action(runtime, "import", {
            "format": "jsonl", "source": source.name, "activate": True,
        })
        direct = search_action(runtime, "query", {"vector": [1, 0, 0]})
        assert direct["results"][0]["metadata"] == row["metadata"]
        plan = migration_action(runtime, "plan", {
            "kind": "search", "format": "jsonl", "source": source.name,
            "settings": {"embedding": embedding, "retrieval": "compare"},
        })
        args = {"migration_id": plan["migration_id"]}
        migration_action(runtime, "apply", args)
        migration_action(runtime, "activate", args)
        # Direct import also has to reuse the original generation.
        imported = search_action(runtime, "import", {"format": "jsonl", "source": source.name})
        assert imported["index_id"] == original["index_id"] == runtime.settings().index_id
        assert len(client.get_collections().collections) == 1
        result = search_action(runtime, "query", {"vector": [1.0, 0.0, 0.0]})
        assert result["results"][0]["metadata"] == row["metadata"] and result["overlap"] == 1
    finally:
        client.close()


def test_copy_rechecks_user_input_after_inventory(runtime, monkeypatch):
    from chem_compute_ops import service_migration

    path = runtime.project / "report"
    path.write_bytes(b"original")
    plan = migration_action(runtime, "plan", {"settings": {}, "source": path.name})
    inventory = service_migration.inventory

    def updated(*args):
        initial = inventory(*args)
        path.write_bytes(b"changed")
        return initial

    monkeypatch.setattr(service_migration, "inventory", updated)
    with pytest.raises(ValueError, match="migration_source_changed"):
        migration_action(runtime, "apply", {"migration_id": plan["migration_id"]})
    assert not file_action(runtime, "list", {})["files"]
    assert path.read_bytes() == b"changed"


def test_sqlite_vector_plan_detects_commits_in_wal_before_applying(runtime):
    source = runtime.project / "search.sqlite"
    with closing(sqlite3.connect(source)) as db:
        assert db.execute("pragma journal_mode=wal").fetchone() == ("wal",)
        db.executescript(
            "create table metadata(key text, value text);"
            "create table chunks(chunk_id text,path text,content text,embedding text);"
            "insert into chunks values ('1','report','old','[1,0,0]');"
        )
        db.execute("pragma wal_checkpoint(truncate)")
        fingerprint = file_digest(source)
        plan = migration_action(runtime, "plan", {
            "format": "sqlite", "kind": "search", "source": source.name,
            "settings": {"embedding": {"provider": "existing", "model": "v1", "dimension": 3}},
        })
        db.execute("update chunks set content='new',embedding='[0,1,0]'")
        db.commit()
        assert file_digest(source) == fingerprint
        args = {"migration_id": plan["migration_id"]}
        with pytest.raises(ValueError, match="migration_source_changed"):
            migration_action(runtime, "apply", args)
        assert migration_action(runtime, "status", args)["phase"] == "planned"
        assert not runtime.store().read_scope("service_index")


def test_symlinked_object_directory_cannot_redirect_bytes(runtime):
    path = runtime.project / "file"
    path.write_bytes(b"data")
    runtime.store(write=True)
    elsewhere = runtime.project.parent / "unrelated"
    elsewhere.mkdir()
    (runtime.directory / "objects").symlink_to(elsewhere, target_is_directory=True)
    receipt = file_action(runtime, "put", {"source": path.name})
    assert receipt["status"] == "error" and not receipt["receipt"]["locations"]
    assert not list(elsewhere.iterdir())


def test_file_transfer_without_hard_links_keeps_exclusive_creation(runtime, monkeypatch):
    source = runtime.project / "source"
    source.write_bytes(b"transfer")

    def unsupported(_, path):
        if path.name == "occupied":
            path.write_bytes(b"other writer")
        raise OSError(errno.ENOTSUP, "hard links unavailable")

    monkeypatch.setattr(os, "link", unsupported)
    result = file_action(runtime, "put", {"source": source.name})
    assert result["status"] == "ok"
    args = {"artifact_id": result["receipt"]["artifact_id"]}
    recovered = file_action(runtime, "get", {**args, "destination": "copy"})
    assert recovered["sha256"] == file_digest(source) == file_digest(runtime.project / "copy")
    with pytest.raises(ValueError, match="already_exists"):
        file_action(runtime, "get", {**args, "destination": "occupied"})
    assert (runtime.project / "occupied").read_bytes() == b"other writer"


def test_exclusive_copy_must_pass_final_digest_without_hard_links(runtime, monkeypatch):
    import shutil

    source = runtime.project / "source"
    source.write_bytes(b"complete")
    receipt = file_action(runtime, "put", {"source": source.name})["receipt"]
    monkeypatch.setattr(os, "link", lambda *_: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "link")))
    monkeypatch.setattr(shutil, "copyfileobj", lambda _, output: output.write(b"truncated"))
    result = file_action(runtime, "get", {"artifact_id": receipt["artifact_id"], "destination": "partial"})
    assert result["status"] == "error" and result["failures"][0]["error_type"] == "ValueError"
    assert (runtime.project / "partial").read_bytes() == b"truncated"
    assert source.read_bytes() == b"complete"


@pytest.mark.parametrize("field", ["sources", "locations"])
def test_activation_requires_each_source_and_copy(runtime, field):
    path = runtime.project / "report"
    path.write_bytes(b"raw")
    plan = migration_action(runtime, "plan", {"settings": {}, "source": path.name})
    args = {"migration_id": plan["migration_id"]}
    with pytest.raises(ValueError, match="unknown_migration_action"):
        migration_action(runtime, "unknown", args)
    migration_action(runtime, "apply", args)
    key = "file." + file_digest(path)
    receipt = runtime.read("service_file", key).payload
    runtime.save("service_file", key, {**receipt, field: []})
    with pytest.raises(ValueError, match=r"receipt_missing|copy_missing"):
        migration_action(runtime, "activate", args)
    assert runtime.read("service_settings", "current") is None
    runtime.save("service_file", key, receipt)
    assert migration_action(runtime, "activate", args)["phase"] == "active"


def test_search_plan_cannot_verify_another_generation(runtime):
    source, embedding = write_vectors(runtime)
    plan = migration_action(runtime, "plan", {
        "format": "jsonl", "kind": "search", "source": source.name, "settings": {"embedding": embedding},
    })
    args = {"migration_id": plan["migration_id"]}
    result = migration_action(runtime, "apply", args)
    index_id = result["target_settings"]["index_id"]
    state = runtime.read("service_index", index_id).payload
    state["snapshot"]["records"][0]["text"] = "different"
    runtime.save("service_index", index_id, state)
    with pytest.raises(ValueError, match="index_hash_mismatch"):
        migration_action(runtime, "activate", args)
    assert runtime.settings().index_id is None


def test_repeated_search_reuses_only_an_unchanged_validated_payload(runtime, monkeypatch):
    from chem_compute_ops import service_search

    path = runtime.project / "report.md"
    path.write_text(f"adsorption {runtime.project_id}")
    result = search_action(runtime, "import", {"source": path.name, "activate": True})
    index_id = result["index_id"]
    digest = service_search.digest
    hashed_snapshots = []

    def traced(value):
        if isinstance(value, dict) and "records" in value:
            hashed_snapshots.append(1)
        return digest(value)

    monkeypatch.setattr(service_search, "digest", traced)
    for query in ("adsorption", runtime.project_id):
        assert search_action(runtime, "query", {"query": query})["results"]
    assert len(hashed_snapshots) == 1
    altered = runtime.read("service_index", index_id).payload
    altered["snapshot"]["records"][0]["text"] = "another report"
    runtime.save("service_index", index_id, altered)
    with pytest.raises(ValueError, match="search_index_hash_mismatch"):
        search_action(runtime, "query", {"query": "another"})
    assert len(hashed_snapshots) == 2
    runtime.save("service_index", index_id, {**altered, "index_id": "index." + "0" * 64})
    with pytest.raises(ValueError, match="search_index_hash_mismatch"):
        search_action(runtime, "query", {"query": "another"})


def test_activation_rechecks_bytes_after_successful_verification(runtime):
    path = runtime.project / "result"
    path.write_bytes(b"original")
    plan = migration_action(runtime, "plan", {"source": path.name, "settings": {"cache_ttl_seconds": 120}})
    args = {"migration_id": plan["migration_id"]}
    assert migration_action(runtime, "apply", args)["phase"] == "copied"
    assert migration_action(runtime, "verify", args)["phase"] == "verified"
    digest = file_digest(path)
    copy = runtime.directory / "objects" / digest[:2] / digest
    copy.write_bytes(b"modified")
    with pytest.raises(ValueError, match="local_object_hash_mismatch"):
        migration_action(runtime, "activate", args)
    assert path.read_bytes() == b"original" and copy.read_bytes() == b"modified"
    assert runtime.read("service_settings", "current") is None
    copy.write_bytes(path.read_bytes())
    assert migration_action(runtime, "activate", args)["phase"] == "active"


def test_failed_vector_rebuild_and_query_never_claim_remote_success(runtime, monkeypatch):
    from chem_compute_ops.qdrant_vector_index import QdrantVectorIndexAdapter

    source, embedding = write_vectors(runtime)
    connect(runtime, "qdrant")
    runtime.configure({"retrieval": "qdrant", "embedding": embedding})
    args = {"source": source.name, "format": "jsonl", "activate": True}
    client = QdrantClient(":memory:")
    try:
        monkeypatch.setattr(runtime, "qdrant", lambda *_: nullcontext(client))
        failed = SimpleNamespace(status=SimpleNamespace(value="failed"))
        with monkeypatch.context() as patch:
            patch.setattr(QdrantVectorIndexAdapter, "rebuild", lambda *_: failed)
            with pytest.raises(ValueError, match="index_verification_failed"):
                search_action(runtime, "import", args)
            assert runtime.settings().index_id is None
        assert search_action(runtime, "import", args)["qdrant_verified"]
        monkeypatch.setattr(runtime, "qdrant", lambda *_: (_ for _ in ()).throw(ConnectionError()))
        with pytest.raises(ConnectionError):
            search_action(runtime, "query", {"vector": [1, 0, 0]})
    finally:
        client.close()


def test_remote_search_checks_returned_cosine_without_scoring_every_local_row(runtime, monkeypatch):
    from chem_compute_ops import service_search

    source, embedding = write_vectors(runtime)
    connect(runtime, "qdrant")
    runtime.configure({"retrieval": "qdrant", "embedding": embedding})
    with closing(QdrantClient(":memory:")) as client:
        monkeypatch.setattr(runtime, "qdrant", lambda *_: nullcontext(client))
        search_action(runtime, "import", {"source": source.name, "format": "jsonl", "activate": True})
        query = {"vector": [3, 0, 0], "top_k": 1}
        fetch = client.query_points

        def drift(**kwargs):
            response = fetch(**kwargs)
            response.points[0].score = -0.5
            return response

        with monkeypatch.context() as patch:
            patch.setattr(client, "query_points", drift)
            with pytest.raises(ValueError, match="qdrant_score_mismatch"):
                search_action(runtime, "query", query)
        normalize = service_search._unit_vector
        normalized = []

        def counted(values):
            normalized.append(values)
            return normalize(values)

        monkeypatch.setattr(service_search, "_unit_vector", counted)
        hit, = search_action(runtime, "query", query)["results"]
        assert hit["score"] == pytest.approx(1)
        assert normalized == [[3, 0, 0], [1, 0, 0]]
