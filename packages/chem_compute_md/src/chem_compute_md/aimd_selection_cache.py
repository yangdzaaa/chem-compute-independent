"""Bounded, transactional representative-selection pages in the trajectory store."""

from __future__ import annotations

import hashlib
import json
from itertools import chain

from .aimd_trajectory import _json

SELECTION_PAGE_SCHEMA = "chem.compute.md.aimd-selection-page.v2"
MAX_SNAPSHOTS = 4
MAX_SNAPSHOT_BYTES = 32 * 1024 * 1024


class SelectionCacheError(ValueError):
    pass


def _checksum(evidence, ordinal, payload):
    return hashlib.sha256(f"{evidence}:{ordinal}:{payload}".encode()).hexdigest()


def _read_payload(row, evidence):
    ordinal, payload, checksum = row
    if _checksum(evidence, ordinal, payload) != checksum:
        raise SelectionCacheError("selection_cache_damaged_repeat_page_with_cache_selection")
    return json.loads(payload)


def read_selection_page(connection, evidence, offset, limit):
    if (
        connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='aimd_selection_cache'"
        ).fetchone()
        is None
    ):
        return None
    header = connection.execute(
        "SELECT ordinal, payload, checksum FROM aimd_selection_cache "
        "WHERE evidence=? AND ordinal=-1",
        (evidence,),
    ).fetchone()
    if header is None:
        return None
    result, previous, count = _read_payload(header, evidence)
    end = min(offset + limit, count)
    if end <= offset:
        return result, previous, [], count
    rows = connection.execute(
        "SELECT ordinal, payload, checksum FROM aimd_selection_cache "
        "WHERE evidence=? AND ordinal>=? AND ordinal<? ORDER BY ordinal",
        (evidence, offset, end),
    )
    entries = [_read_payload(row, evidence) for row in rows]
    if len(entries) != end - offset:
        raise SelectionCacheError("selection_cache_damaged_repeat_page_with_cache_selection")
    return result, previous, entries, count


def write_selection_pages(connection, evidence, result, previous, entries):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS aimd_selection_cache (
            id INTEGER PRIMARY KEY, evidence TEXT NOT NULL, ordinal INTEGER NOT NULL,
            payload TEXT NOT NULL, checksum TEXT NOT NULL, UNIQUE(evidence, ordinal)
        )
    """)
    connection.execute("""
        CREATE INDEX IF NOT EXISTS aimd_selection_cache_headers
        ON aimd_selection_cache (id) WHERE ordinal=-1
    """)
    connection.execute("DELETE FROM aimd_selection_cache WHERE evidence=?", (evidence,))

    def records():
        size = 0
        items = chain(([result, previous, len(entries)],), entries)
        for ordinal, item in enumerate(items, start=-1):
            payload = _json(item)
            size += len(payload)
            if size > MAX_SNAPSHOT_BYTES:
                raise ValueError("selection_cache_budget_exceeded_narrow_the_window_or_strata")
            yield evidence, ordinal, payload, _checksum(evidence, ordinal, payload)

    connection.executemany(
        "INSERT INTO aimd_selection_cache (evidence, ordinal, payload, checksum) VALUES (?,?,?,?)",
        records(),
    )
    connection.execute(
        "DELETE FROM aimd_selection_cache WHERE evidence IN ("
        "SELECT evidence FROM aimd_selection_cache WHERE ordinal=-1 "
        "ORDER BY id DESC LIMIT -1 OFFSET ?)",
        (MAX_SNAPSHOTS,),
    )
