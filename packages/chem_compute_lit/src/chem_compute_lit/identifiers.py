"""Canonical public identifiers shared by metadata lookup and fixture replay."""

from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit


def normalize_doi(value: object) -> str:
    """Accept DOI text and resolver links, decoding only the URL path."""
    raw = value.strip() if isinstance(value, str) else ""
    raw = re.sub(r"^doi:\s*", "", raw, flags=re.IGNORECASE)
    if re.match(r"^https?://(?:dx\.)?doi\.org/", raw, re.IGNORECASE):
        raw = unquote(urlsplit(raw).path[1:], errors="strict")
    if not re.fullmatch(r"10\.[0-9]+(?:\.[0-9]+)*/[^\s\x00-\x1f\x7f]+", raw):
        raise ValueError("Expected a DOI or doi.org link")
    return raw.lower()
