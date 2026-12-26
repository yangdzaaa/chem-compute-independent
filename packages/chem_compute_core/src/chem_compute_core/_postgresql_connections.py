"""Profile-bound connections for the PostgreSQL queue and runner registry."""

import os
from typing import Any
from urllib.parse import urlsplit

from chem_compute_core.metadata_store import MetadataStoreProfile


def connect_profile(profile: MetadataStoreProfile) -> Any:
    import psycopg2

    uri = urlsplit(profile.database_uri)
    return psycopg2.connect(
        host=uri.hostname,
        port=uri.port or 5432,
        database=uri.path.lstrip("/"),
        user=os.getenv(profile.username_secret_ref.env_var) if profile.username_secret_ref else None,
        password=os.getenv(profile.password_secret_ref.env_var) if profile.password_secret_ref else None,
        sslmode=profile.ssl_mode,
        connect_timeout=profile.connect_timeout_seconds,
        options=f"-c search_path={profile.schema_name} -c statement_timeout={profile.statement_timeout_ms}",
    )


def lock_schema_initialization(cur: Any, schema: str) -> None:
    """Serialize first-use DDL across queue, runner and durable-state processes."""
    # IF NOT EXISTS alone can race on an uncommitted catalog entry. Hold
    # through the caller's table/index creation, using a separate lock namespace.
    cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))", ("chem-compute:" + schema,))


def needs_schema_setup(
    cur: Any, schema: str, table: str, *, columns: tuple[str, ...], relations: tuple[str, ...],
) -> bool:
    """Skip DDL on a warm worker; even ALTER ... IF NOT EXISTS takes an exclusive lock."""
    from psycopg2 import sql

    query = """
        SELECT count(*) = %s AND NOT EXISTS (
            SELECT 1 FROM unnest(%s::text[]) AS names(name) WHERE to_regclass(name) IS NULL
        )
        FROM pg_catalog.pg_attribute
        WHERE attrelid = to_regclass(%s) AND NOT attisdropped AND attname = ANY(%s)
        """
    params = (len(columns), [f"{schema}.{name}" for name in relations], f"{schema}.{table}", list(columns))
    cur.execute(query, params)
    if cur.fetchone()[0]:
        return False
    lock_schema_initialization(cur, schema)
    # Recheck after waiting for a peer that might have just finished setup.
    cur.execute(query, params)
    if cur.fetchone()[0]:
        return False
    cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
    return True


def reusable_connection(conn: Any) -> bool:
    if conn.closed:
        return False
    # libpq PQTRANS_IDLE. Only unfinished transactions need a rollback.
    if conn.get_transaction_status() == 0:
        return True
    import psycopg2

    try:
        conn.rollback()
    except psycopg2.Error:
        conn.close()
        return False
    return True
