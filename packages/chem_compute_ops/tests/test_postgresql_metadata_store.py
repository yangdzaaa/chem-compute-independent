from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
from chem_compute_core.authorization import (
    AuthorizationTicketIssueRequest,
    SideEffectLevel,
    issue_authorization_ticket_from_decision,
)
from chem_compute_core.contracts import GateStatus, SecretRef, SecretScope
from psycopg import sql

from chem_compute_core import (
    MetadataStoreMigration,
    MetadataStoreProfile,
    MetadataStoreRecord,
    MetadataStoreTransactionRequest,
    build_postgresql_metadata_store_profile,
)
from chem_compute_ops import PostgresqlMetadataStoreAdapter

PROFILE_ID = "metadata.postgresql.prom-t0025-v3"
TARGET_ENVIRONMENT = "database:postgresql:prom-t0025-v3"
AUTHORIZATION_ID = "auth.prom-t0025-postgresql-v3-20260717"
SCHEMA_NAME = "prom_t0025_v3"


def _isolated_postgres(monkeypatch: pytest.MonkeyPatch, prefix: str) -> Iterator[tuple[str, str]]:
    """Use an explicit acceptance profile or the local test wrapper's passfile."""
    uri = os.getenv(prefix + "_URI")
    endpoint = None
    user_env, password_env = prefix + "_USER", prefix + "_PASSWORD"
    if uri:
        if not os.getenv(user_env) or not os.getenv(password_env):
            pytest.skip("isolated PostgreSQL credential environment is incomplete")
        # Validate the credential-free endpoint before opening the setup connection.
        _profile(database_uri=uri)
        connection = psycopg.connect(
            uri, user=os.environ[user_env], password=os.environ[password_env], connect_timeout=10
        )
    else:
        dsn = os.getenv("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN")
        if not dsn or not os.getenv("PGPASSFILE"):
            pytest.skip("isolated PostgreSQL acceptance profile is not configured")
        endpoint = urlsplit(dsn)
        if (
            endpoint.scheme != "postgresql"
            or not endpoint.username
            or endpoint.hostname != "localhost"
            or endpoint.port != 54329
            or endpoint.path != "/chem_compute_test"
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
        ):
            pytest.skip("only the local PostgreSQL test wrapper may supply a fallback DSN")
        uri = endpoint._replace(netloc=endpoint.netloc.rsplit("@", 1)[-1]).geturl()
        connection = psycopg.connect(dsn, connect_timeout=10)

    with connection:
        if endpoint is not None:
            assert connection.info.user == endpoint.username
            assert connection.execute(
                "select current_database(), inet_server_port(), host(inet_server_addr())"
            ).fetchone() in {
                ("chem_compute_test", 54329, "127.0.0.1"),
                ("chem_compute_test", 54329, "::1"),
            }
            if not connection.info.password:
                pytest.fail("test wrapper did not authenticate with its passfile")
            monkeypatch.setenv(user_env, connection.info.user)
            monkeypatch.setenv(password_env, connection.info.password)
        schema = "test_metadata_" + uuid4().hex
        name = sql.Identifier(schema)
        identity = (
            "select oid from pg_namespace where nspname = %s and nspowner = current_user::regrole"
        )
        assert connection.execute("select to_regnamespace(%s)", (schema,)).fetchone() == (None,)
        connection.execute(sql.SQL("create schema {}").format(name))
        owned = connection.execute(identity, (schema,)).fetchone()
        assert owned
        connection.commit()
        try:
            yield uri, schema
        finally:
            assert connection.execute(identity, (schema,)).fetchone() == owned
            connection.execute(sql.SQL("drop schema {} cascade").format(name))
            connection.commit()
            assert connection.execute("select to_regnamespace(%s)", (schema,)).fetchone() == (None,)


@pytest.fixture
def metadata_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, str]]:
    yield from _isolated_postgres(monkeypatch, "CHEM_COMPUTE_TEST_POSTGRES")


def test_unrelated_durable_state_dsn_never_opens_a_metadata_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CHEM_COMPUTE_TEST_POSTGRES_URI", raising=False)
    monkeypatch.setenv("PGPASSFILE", "unused")
    monkeypatch.setenv(
        "CHEM_COMPUTE_TEST_DURABLE_STATE_DSN",
        "postgresql://tester@localhost:54329/unrelated",
    )
    monkeypatch.setattr(psycopg, "connect", lambda *a, **kw: pytest.fail("unexpected connection"))
    with pytest.raises(pytest.skip.Exception, match="local PostgreSQL test wrapper"):
        next(_isolated_postgres(monkeypatch, "CHEM_COMPUTE_TEST_POSTGRES"))


def test_postgresql_metadata_store_refuses_unauthorized_write_before_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    ticket = _ticket(
        allowed_actions=["storage.metadata.read"],
        allowed_commands=[f"metadata.read:{PROFILE_ID}:mission.denied"],
    )
    connect_calls: list[dict[str, Any]] = []

    def forbidden_connect(*_args: object, **kwargs: Any) -> None:
        connect_calls.append(kwargs)
        raise AssertionError("authorization refusal must happen before connect")

    adapter = PostgresqlMetadataStoreAdapter(
        profile,
        ticket=ticket,
        operator="codex.test",
        purpose="prove PostgreSQL writes refuse before connect",
        connect_factory=forbidden_connect,
    )

    receipt = adapter.apply_migrations((_records_migration(),))

    assert receipt.status == "blocked"
    assert receipt.failure_class == "authorization_denied"
    assert receipt.connection_attempted is False
    assert receipt.database_write_performed is False
    assert receipt.authorization_receipt_ref is not None
    authorization_receipt = adapter.get_authorization_receipt(receipt.authorization_receipt_ref)
    assert authorization_receipt.gate_status == GateStatus.FAIL
    assert authorization_receipt.authorization_status == "refused"
    assert "action_not_authorized" in authorization_receipt.blockers
    assert connect_calls == []

    monkeypatch.delenv("CHEM_COMPUTE_TEST_POSTGRES_USER", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_TEST_POSTGRES_PASSWORD", raising=False)


@pytest.mark.integration
def test_postgresql_metadata_store_real_migrate_idempotency_write_and_rollback(
    metadata_database: tuple[str, str],
) -> None:
    database_uri, schema = metadata_database
    profile = _profile(database_uri=database_uri, schema_name=schema)
    ticket = _ticket()
    adapter = PostgresqlMetadataStoreAdapter(
        profile,
        ticket=ticket,
        operator="yangz / Codex",
        purpose="PROM-T0025 isolated PostgreSQL migration acceptance",
    )
    migration = _records_migration()

    first = adapter.apply_migrations((migration,))
    second = adapter.apply_migrations((migration,))
    drift = adapter.apply_migrations(
        (
            migration.model_copy(
                update={
                    "migration_id": "metadata.postgresql.0001.conflicting",
                }
            ),
        )
    )

    assert first.status == "applied"
    assert first.applied_versions == (1,)
    assert first.database_write_performed is True
    assert second.status == "applied"
    assert second.applied_versions == ()
    assert second.idempotent_replay is True
    assert second.migration_history_sha256 == first.migration_history_sha256
    assert drift.status == "failed"
    assert drift.failure_class == "migration_history_conflict"
    assert drift.database_write_performed is False

    write = adapter.write_records(
        MetadataStoreTransactionRequest(
            transaction_id="txn.prom-t0025.real.001",
            profile=profile,
            records=(
                MetadataStoreRecord(
                    record_id="mission.prom-t0025.real",
                    record_type="mission_state",
                    payload={"state": "created", "source": "PROM-T0025"},
                    authoritative_refs=("mission.prom-t0025.real",),
                    artifact_receipt_refs=("artifact.prom-t0025.audit",),
                    idempotency_key="mission.prom-t0025.real:created",
                ),
            ),
            requested_side_effect_level=SideEffectLevel.P4,
        )
    )
    record = adapter.read_record("mission.prom-t0025.real")

    assert write.status == "committed"
    assert write.record_ids == ("mission.prom-t0025.real",)
    assert write.database_write_performed is True
    assert record is not None
    assert record.payload == {"state": "created", "source": "PROM-T0025"}

    # A second row conflicting with an existing idempotency key must undo the first.
    partial = record.model_copy(
        update={"record_id": "mission.partial", "idempotency_key": "mission.partial:created"}
    )
    conflict = adapter.write_records(
        MetadataStoreTransactionRequest(
            transaction_id="txn.prom-t0025.real.002",
            profile=profile,
            records=(partial, record.model_copy(update={"record_id": "mission.conflict"})),
            requested_side_effect_level=SideEffectLevel.P4,
        )
    )
    assert conflict.status == "failed"
    assert conflict.failure_class == "postgresql_integrity_error"
    assert conflict.database_write_performed is False
    assert adapter.read_record(partial.record_id) is None
    assert adapter.read_record(record.record_id) == record

    rollback = adapter.rollback_migrations((migration,), target_version=0)

    assert rollback.status == "rolled_back"
    assert rollback.rolled_back_versions == (1,)
    assert rollback.database_write_performed is True
    assert adapter.read_record("mission.prom-t0025.real") is None
    receipts = [
        adapter.get_authorization_receipt(ref) for ref in adapter.authorization_receipt_refs()
    ]
    assert receipts
    assert all(receipt.gate_status == GateStatus.PASS for receipt in receipts)
    serialized = "".join(receipt.model_dump_json() for receipt in receipts)
    if os.environ["CHEM_COMPUTE_TEST_POSTGRES_PASSWORD"] in serialized:
        pytest.fail("metadata authorization receipt contains a credential")


def _profile(
    *,
    database_uri: str = "postgresql://127.0.0.1:55427/chem_compute_prom_t0025_v3",
    schema_name: str = SCHEMA_NAME,
) -> MetadataStoreProfile:
    return build_postgresql_metadata_store_profile(
        profile_id=PROFILE_ID,
        database_uri=database_uri,
        authorization_ref=AUTHORIZATION_ID,
        target_environment=TARGET_ENVIRONMENT,
        schema_name=schema_name,
        username_secret_ref=SecretRef(
            secret_id="secret.prom-t0025.postgresql.user",
            env_var="CHEM_COMPUTE_TEST_POSTGRES_USER",
            scope=SecretScope.STAGING,
        ),
        password_secret_ref=SecretRef(
            secret_id="secret.prom-t0025.postgresql.password",
            env_var="CHEM_COMPUTE_TEST_POSTGRES_PASSWORD",
            scope=SecretScope.STAGING,
        ),
    )


def _ticket(
    *,
    allowed_actions: list[str] | None = None,
    allowed_commands: list[str] | None = None,
):
    actions = allowed_actions or [
        "storage.metadata.migrate",
        "storage.metadata.write",
        "storage.metadata.read",
        "storage.metadata.rollback",
    ]
    commands = allowed_commands or [
        f"metadata.migrate:{PROFILE_ID}:1",
        f"metadata.write:{PROFILE_ID}:txn.prom-t0025.real.001",
        f"metadata.write:{PROFILE_ID}:txn.prom-t0025.real.002",
        f"metadata.read:{PROFILE_ID}:mission.partial",
        f"metadata.read:{PROFILE_ID}:mission.prom-t0025.real",
        f"metadata.rollback:{PROFILE_ID}:0",
    ]
    return issue_authorization_ticket_from_decision(
        AuthorizationTicketIssueRequest(
            authorization_ticket_id=AUTHORIZATION_ID,
            approval_decision_ref="operator.yangz.production-first-validation.20260717",
            side_effect_level=SideEffectLevel.P4,
            allowed_actions=actions,
            runner_profile_refs=[PROFILE_ID],
            allowed_commands=commands,
            resource_limits={"max_storage_mb": 16.0},
            target_environment=TARGET_ENVIRONMENT,
            stop_conditions=[
                "stop on profile, schema, authorization, migration, or rollback mismatch"
            ],
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
    )


def _records_migration() -> MetadataStoreMigration:
    return MetadataStoreMigration(
        migration_id="metadata.postgresql.0001.records",
        target_version=1,
        apply_sql=(
            """
            create table {schema}.metadata_records (
                record_id text primary key,
                record_type text not null,
                payload_json jsonb not null,
                authoritative_refs_json jsonb not null,
                artifact_receipt_refs_json jsonb not null,
                idempotency_key text not null unique,
                created_at timestamptz not null default now()
            )
            """,
        ),
        rollback_sql=("drop table {schema}.metadata_records",),
    )
