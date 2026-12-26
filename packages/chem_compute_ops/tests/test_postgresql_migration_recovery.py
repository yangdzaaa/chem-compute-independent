"""Exercise migration races and recovery using the isolated test schema."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import psycopg
import pytest

from chem_compute_core import MetadataStoreMigration
from chem_compute_ops import PostgresqlMetadataStoreAdapter

from .test_postgresql_metadata_store import (
    PROFILE_ID,
    _isolated_postgres,
    _profile,
    _records_migration,
    _ticket,
)


@pytest.fixture
def database(monkeypatch):
    yield from _isolated_postgres(monkeypatch, "CHEM_COMPUTE_TEST_POSTGRES")


def _store(database, connect_factory=None):
    uri, schema = database
    return PostgresqlMetadataStoreAdapter(
        _profile(database_uri=uri, schema_name=schema),
        ticket=_ticket(
            allowed_commands=[
                f"metadata.migrate:{PROFILE_ID}:1",
                f"metadata.migrate:{PROFILE_ID}:2",
                f"metadata.rollback:{PROFILE_ID}:0",
            ]
        ),
        operator="test",
        purpose="isolated migration recovery",
        connect_factory=connect_factory,
    )


@pytest.mark.integration
@pytest.mark.parametrize("rollback", [False, True])
def test_concurrent_migration_writes_once_and_replays(database, rollback):
    plan = (_records_migration(),)
    if rollback:
        assert _store(database).apply_migrations(plan).applied_versions == (1,)
    gate = Barrier(4, timeout=10)

    def connect(*args, **kwargs):
        connection = psycopg.connect(*args, **kwargs)
        try:
            gate.wait()
        except BaseException:
            connection.close()
            raise
        return connection

    def execute(_):
        adapter = _store(database, connect)
        if rollback:
            return adapter.rollback_migrations(plan, target_version=0)
        return adapter.apply_migrations(plan)

    with ThreadPoolExecutor(max_workers=gate.parties) as pool:
        results = list(pool.map(execute, range(gate.parties)))
    assert {r.status for r in results} == {"rolled_back" if rollback else "applied"}
    assert sum(r.database_write_performed for r in results) == 1
    assert len({r.migration_history_sha256 for r in results}) == 1
    if not rollback:
        assert sum(r.idempotent_replay for r in results) == gate.parties - 1


@pytest.mark.integration
@pytest.mark.parametrize("rollback", [False, True])
def test_conflict_reports_history_preserved_by_transaction_rollback(database, rollback):
    first = _records_migration()
    second = MetadataStoreMigration(
        migration_id="metadata.recovery.second",
        target_version=2,
        apply_sql=("create table {schema}.recovery (id integer)",),
        rollback_sql=("drop table {schema}.recovery",),
    )
    prior = (first, second) if rollback else (second,)
    adapter = _store(database)
    before = adapter.apply_migrations(prior)
    assert before.status == "applied"
    if rollback:
        changed = first.model_copy(update={"migration_id": "changed.first"})
        conflict = adapter.rollback_migrations((changed, second), target_version=0)
    else:
        changed = second.model_copy(update={"migration_id": "changed.second"})
        conflict = adapter.apply_migrations((first, changed))
    assert conflict.failure_class == "migration_history_conflict"
    assert not conflict.database_write_performed
    after = _store(database).apply_migrations(prior)
    assert after.idempotent_replay
    assert before.migration_history_sha256 == after.migration_history_sha256
    assert conflict.migration_history_sha256 == before.migration_history_sha256
    assert adapter.rollback_migrations(prior, target_version=0).status == "rolled_back"
