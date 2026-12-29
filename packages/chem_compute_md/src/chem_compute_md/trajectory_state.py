"""Bounded transport for caller-held MD analysis state."""

import base64
import gzip
import hashlib
import io
import json
import zlib

ENCODING = "gzip_base64"
ANALYSIS_REFS = ("topology_ref", "force_field_ref", "method_profile_ref", "sampling_ref")
MAX_RAW_BYTES = 32 * 1024**2
MAX_ENCODED_BYTES = 4 * ((MAX_RAW_BYTES + 2) // 3) + 32_768


def json_state_numbers(value):
    """Keep state digests stable when a JSON client writes 1.0 as 1."""
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 2**53:
            return int(value)
    elif isinstance(value, (list, tuple)):
        return [json_state_numbers(item) for item in value]
    elif isinstance(value, dict):
        return {key: json_state_numbers(item) for key, item in value.items()}
    return value


def pack_state(state):
    source = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
    if len(source) > MAX_RAW_BYTES:
        raise ValueError("packed MD state exceeds 32 MiB uncompressed")
    return dict(
        encoding=ENCODING,
        bytes_uncompressed=len(source),
        sha256=hashlib.sha256(source).hexdigest(),
        payload=base64.b64encode(gzip.compress(source, compresslevel=3, mtime=0)).decode("ascii"),
    )


def unpack_state(envelope):
    payload = envelope.get("payload")
    count = envelope.get("bytes_uncompressed")
    if (
        envelope.get("encoding") != ENCODING
        or not isinstance(payload, str)
        or len(payload) > MAX_ENCODED_BYTES
        or type(count) is not int
        or not 1 <= count <= MAX_RAW_BYTES
    ):
        raise ValueError("invalid or oversized packed MD state")
    try:
        packed = base64.b64decode(payload, validate=True)
        with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
            data = stream.read(count + 1)
        if len(data) != count or hashlib.sha256(data).hexdigest() != envelope.get("sha256"):
            raise ValueError("packed MD state content mismatch")
        state = json.loads(data)
    except (ValueError, EOFError, OSError, zlib.error, RecursionError) as exc:
        raise ValueError(
            "damaged packed MD state; restore the receipt or omit it and rebuild from the input"
        ) from exc
    if not isinstance(state, dict):
        raise ValueError("packed MD state must contain an object")
    return state
