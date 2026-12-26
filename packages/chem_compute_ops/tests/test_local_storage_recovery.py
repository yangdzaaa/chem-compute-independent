"""Local storage must preserve identity across competing installs and failed DDL."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, get_ident

import pytest
from chem_compute_ops.local_metadata_store import (
    apply_local_metadata_migrations,
    rollback_local_metadata_migrations,
)

from chem_compute_core import ArtifactStoreIntegrityError, MetadataStoreMigration
from chem_compute_ops import LocalArtifactStoreAdapter, local_artifact_store

from .test_local_artifact_store import _base_path, _path_from_uri, _profile, _write_request
from .test_local_metadata_store import _profile as _metadata_profile
from .test_local_metadata_store import _records_migration, _table_exists


def test_concurrent_install_only_object_owner_can_publish_manifest(tmp_path, monkeypatch):
    profile = _profile(tmp_path)
    request = _write_request(profile, content=b"payload")
    barrier = Barrier(2, timeout=10)
    loser_done = Event()
    installed = {}
    install = local_artifact_store._install_immutable_file

    def interleave(path, content):
        manifest = path.name.endswith(".metadata.json")
        if not manifest:
            barrier.wait()
        created = install(path, content)
        if created:
            installed["manifest" if manifest else "object"] = get_ident()
            if not manifest:
                assert loser_done.wait(10)
        return created

    monkeypatch.setattr(local_artifact_store, "_install_immutable_file", interleave)

    def publish(run_id):
        try:
            result = LocalArtifactStoreAdapter(profile).write(
                request.model_copy(update={"producing_run_id": run_id})
            )
            return result
        except ArtifactStoreIntegrityError:
            return None
        finally:
            loser_done.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(publish, ["run-first", "run-second"]))
    assert attempts.count(None) == 1
    assert installed["object"] == installed["manifest"]
    winner = next(item for item in attempts if item)
    assert _path_from_uri(winner.object_uri).read_bytes() == b"payload"
    assert _path_from_uri(winner.manifest_uri).is_file()


def test_retry_requiring_a_prior_manifest_never_creates_new_local_artifact(tmp_path):
    profile = _profile(tmp_path)
    prior = _write_request(profile, content=b"payload").model_copy(
        update={"expected_existing_manifest_sha256": "a" * 64}
    )
    with pytest.raises(ArtifactStoreIntegrityError):
        LocalArtifactStoreAdapter(profile).write(prior)
    assert not _base_path(profile).exists()


def _second(**updates):
    return MetadataStoreMigration(
        migration_id="metadata.0002.events",
        target_version=2,
        apply_sql=("create table events (id integer)",),
        rollback_sql=("drop table events",),
    ).model_copy(update=updates)


def test_failed_local_migration_undoes_ddl_and_retries_whole_plan(tmp_path):
    profile = _metadata_profile(tmp_path)
    path = tmp_path / "metadata.sqlite"
    first = _records_migration()
    broken = _second(apply_sql=(*_second().apply_sql, "insert into absent values (1)"))
    failed = apply_local_metadata_migrations(profile, (first, broken))
    assert failed.status == "failed" and not failed.applied_versions
    assert not _table_exists(path, "events") and not _table_exists(path, "metadata_records")
    done = apply_local_metadata_migrations(profile, (first, _second()))
    assert done.applied_versions == (1, 2) and done.database_write_performed
    replay = apply_local_metadata_migrations(profile, (first, _second()))
    assert replay.idempotent_replay and not replay.database_write_performed


@pytest.mark.parametrize("failure", ["missing", "wrong_id", "sql_error"])
def test_failed_rollback_preserves_schema_and_history(tmp_path, failure):
    profile = _metadata_profile(tmp_path)
    path = tmp_path / "metadata.sqlite"
    first, second = _records_migration(), _second()
    plan = (first, second)
    assert apply_local_metadata_migrations(profile, plan).status == "applied"
    if failure == "missing":
        bad = (second,)
    elif failure == "wrong_id":
        bad = (first.model_copy(update={"migration_id": "other"}), second)
    else:
        bad = (first.model_copy(update={"rollback_sql": (*first.rollback_sql, "invalid")}), second)
    failed = rollback_local_metadata_migrations(profile, bad, target_version=0)
    assert failed.status == "failed" and not failed.rolled_back_versions
    assert _table_exists(path, "events") and _table_exists(path, "metadata_records")
    retry = rollback_local_metadata_migrations(profile, plan, target_version=0)
    assert retry.rolled_back_versions == (2, 1) and retry.database_write_performed


def test_concurrent_local_migrations_publish_a_single_history(tmp_path):
    profile = _metadata_profile(tmp_path)
    plan = (_records_migration(), _second())
    gate = Barrier(4, timeout=10)

    def migrate(_):
        gate.wait()
        return apply_local_metadata_migrations(profile, plan)

    with ThreadPoolExecutor(max_workers=gate.parties) as pool:
        results = list(pool.map(migrate, range(gate.parties)))
    assert all(result.status == "applied" for result in results)
    assert [r.applied_versions for r in results if r.applied_versions] == [(1, 2)]
