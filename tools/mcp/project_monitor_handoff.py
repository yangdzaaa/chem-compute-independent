"""Offer urgent events to an in-flight tool reply on the same local Codex thread.

There is no daemon or second inbox. The worker owns a short-lived, private
socket for one attempt. If no response is available it can still queue once.
After sending any data, only an explicit event acknowledgement settles it.
"""
from __future__ import annotations

import hashlib
import os
import socket
import stat
import tempfile
from contextlib import suppress
from pathlib import Path

from chem_mcp_shared import JsonDict

# A desktop tool result can arrive after model and tool latency, even for
# short local tasks. Keep the wait bounded and below the CLI send timeout.
OFFER_SECONDS = 25
_MAX_BYTES = 65536


def _directory(thread_id: str, *, create: bool) -> Path | None:
    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not root or not os.path.isabs(root) or not hasattr(os, "getuid") or not hasattr(socket, "AF_UNIX"):
        return None
    digest = hashlib.sha256(f"{root}\0{thread_id}".encode()).hexdigest()[:24]
    directory = Path(tempfile.gettempdir()) / f"ccm-{os.getuid()}-{digest}"
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        return None
    return directory


def offer_to_reply(thread_id: str, message: str, attempt_id: str) -> JsonDict | None:
    body = message.encode("utf-8")
    if len(body) > _MAX_BYTES:
        return None
    sending = False
    bound = False
    directory = None
    try:
        directory = _directory(thread_id, create=True)
        if not directory:
            return None
        endpoint = directory / attempt_id[:12]
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(endpoint))
            bound = True
            listener.listen(1)
            listener.settimeout(OFFER_SECONDS)
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(0.5)
                if connection.recv(256) != thread_id.encode():
                    return None
                sending = True
                connection.sendall(len(body).to_bytes(4) + body)
    except OSError:
        if not sending:
            return None
    finally:
        if bound:
            with suppress(OSError):
                endpoint.unlink()
        if directory:
            with suppress(OSError):
                directory.rmdir()
    return {"transport": "mcp_response", "status": "uncertain",
            "confirmation_required": "acknowledge", "method": "tools/call"}


def take_for_reply(thread_id: str) -> str | None:
    """Called only with a host-provided thread ID, never a tool argument."""
    try:
        directory = _directory(thread_id, create=False)
        if not directory:
            return None
        for endpoint in directory.iterdir():
            if len(endpoint.name) != 12 or not stat.S_ISSOCK(endpoint.lstat().st_mode):
                continue
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(0.25)
                try:
                    client.connect(str(endpoint))
                except (FileNotFoundError, ConnectionRefusedError):
                    continue
                client.sendall(thread_id.encode())
                with client.makefile("rb") as stream:
                    size = int.from_bytes(stream.read(4))
                    if 0 < size <= _MAX_BYTES:
                        data = stream.read(size)
                        if len(data) == size:
                            return data.decode("utf-8")
                break
    except (OSError, ValueError):
        return None
    return None
