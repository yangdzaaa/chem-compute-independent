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
        options=f"-c search_path={profile.schema_name}",
    )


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
