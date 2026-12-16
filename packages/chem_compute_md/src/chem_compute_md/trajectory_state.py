"""Transport trajectory resume state without changing the saved scientific settings."""

import base64
import gzip
import hashlib
import io
import json
import zlib

ENCODING = "gzip_base64"
MAX_RAW_BYTES = 32 * 1024**2
MAX_ENCODED_BYTES = 4 * ((MAX_RAW_BYTES + 2) // 3) + 32_768


def pack_state(state):
    source = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
    if len(source) > MAX_RAW_BYTES:
        raise ValueError("packed trajectory state exceeds 32 MiB uncompressed")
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
        raise ValueError("invalid or oversized packed trajectory state")
    try:
        packed = base64.b64decode(payload, validate=True)
        with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
            data = stream.read(count + 1)
        if len(data) != count or hashlib.sha256(data).hexdigest() != envelope.get("sha256"):
            raise ValueError("packed trajectory state content mismatch")
        state = json.loads(data)
    except (ValueError, EOFError, OSError, zlib.error, RecursionError) as exc:
        raise ValueError(
            "damaged packed trajectory state; restore the receipt or omit resume_state"
        ) from exc
    if not isinstance(state, dict):
        raise ValueError("packed trajectory state must contain an object")
    return state
