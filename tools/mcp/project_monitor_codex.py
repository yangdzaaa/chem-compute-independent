"""Local Codex App Server transport. Only the current owner may steer a turn."""
from __future__ import annotations

import asyncio
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from chem_mcp_shared import JsonDict

if TYPE_CHECKING:
    from aiohttp import ClientWebSocketResponse

SOCKET_ENV = "CHEM_COMPUTE_CODEX_APP_SERVER_SOCKET"
DIRECT_TIMEOUT_SECONDS = 8


def control_socket() -> Path | None:
    """Use a private same-user listener, never an endpoint supplied in a project or event."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    configured = os.environ.get(SOCKET_ENV)
    path = Path(configured) if configured else home / "app-server-control" / "app-server-control.sock"
    if not path.is_absolute() or not hasattr(os, "getuid"):
        return None
    try:
        link, parent = path.lstat(), path.parent.lstat()
        if (not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid()
                or parent.st_mode & 0o022 or link.st_uid != os.getuid()):
            return None
        # Codex on macOS publishes a private symlink to a short Unix socket.
        # Verify both locations and connect to the checked target itself.
        if stat.S_ISLNK(link.st_mode):
            path = path.resolve(strict=True)
        info, parent = path.lstat(), path.parent.lstat()
    except (OSError, RuntimeError, ValueError):
        return None
    if (
        not stat.S_ISSOCK(info.st_mode) or not stat.S_ISDIR(parent.st_mode)
        or info.st_uid != os.getuid() or parent.st_uid != os.getuid()
        or (parent.st_mode & 0o022) or (info.st_mode & 0o077 and parent.st_mode & 0o077)
    ):
        return None
    return path


def queue_target() -> list[str]:
    """Keep --resume on the explicitly selected local server, when available."""
    path = control_socket() if os.environ.get(SOCKET_ENV) else None
    return ["--remote", "unix://" + str(path)] if path else []


class _Rejected(Exception):
    """The request was rejected before a message was accepted."""


async def _rpc(
    ws: ClientWebSocketResponse, request_id: int, method: str, params: JsonDict,
) -> JsonDict:
    await ws.send_json({"id": request_id, "method": method, "params": params})
    while True:
        response = await ws.receive_json()
        if not isinstance(response, dict):
            raise ValueError("invalid_response")
        # Notifications and server-initiated requests are not RPC results.
        if "method" in response or response.get("id") != request_id:
            continue
        if "error" in response:
            error = response["error"]
            if (isinstance(error, dict) and error.get("code") in (-32600, -32601, -32602)
                    and "result" not in response):
                raise _Rejected(method)
            raise ValueError("app_server_error")
        if not isinstance(response.get("result"), dict):
            raise ValueError("invalid_result")
        return response["result"]


async def _send(
    ws: ClientWebSocketResponse, thread_id: str, message: str, attempt_id: str, progress: JsonDict,
) -> JsonDict:
    await _rpc(ws, 1, "initialize", {
        "clientInfo": {"name": "chem_compute_monitor", "version": "1.0"},
        "capabilities": {},
    })
    await ws.send_json({"method": "initialized"})
    thread = (await _rpc(ws, 2, "thread/read", {"threadId": thread_id}))["thread"]
    if thread.get("id") != thread_id:
        return {"status": "failed", "failure_class": "codex_thread_mismatch"}
    phase = thread["status"]["type"]
    params: JsonDict = {
        "threadId": thread_id,
        "clientUserMessageId": attempt_id,
        "input": [{"type": "text", "text": message}],
    }
    if phase == "active":
        # Never load a transcript, guess a turn ID, or start over a busy turn.
        turns = (await _rpc(ws, 3, "thread/turns/list", {
            "threadId": thread_id, "limit": 1, "sortDirection": "desc", "itemsView": "notLoaded",
        }))["data"]
        if len(turns) != 1 or turns[0].get("status") != "inProgress" or not turns[0].get("id"):
            return {"fallback_reason": "codex_active_turn_unavailable"}
        params["expectedTurnId"] = turns[0]["id"]
        method = "turn/steer"
    elif phase == "idle":
        method = "turn/start"
    else:
        # A second server can read a saved conversation without owning it.
        # Do not resume, fork or create a thread from the worker.
        return {"fallback_reason": "codex_thread_not_active_or_idle"}

    progress["method"] = method
    result = await _rpc(ws, 4, method, params)
    if method == "turn/steer":
        if result.get("turnId") != params["expectedTurnId"]:
            raise ValueError("unconfirmed_steer")
        return {"status": "steered", "method": method, "turn_id": result["turnId"]}
    turn = result["turn"]
    if not isinstance(turn.get("id"), str) or not turn["id"] or turn.get("status") not in {"inProgress", "completed"}:
        raise ValueError("unconfirmed_start")
    return {"status": "started", "method": method, "turn_id": turn["id"]}


async def _direct(path: Path, thread_id: str, message: str, attempt_id: str) -> JsonDict:
    try:
        import aiohttp
    except ImportError:
        return {"fallback_reason": "codex_local_websocket_unavailable"}
    progress: JsonDict = {}
    result = None
    try:
        async with (
            asyncio.timeout(DIRECT_TIMEOUT_SECONDS),
            aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(path)), trust_env=False) as client,
            client.ws_connect("http://localhost/", max_msg_size=2**20) as ws,
        ):
            result = await _send(ws, thread_id, message, attempt_id, progress)
    except _Rejected as exc:
        return {"fallback_reason": "codex_rpc_rejected", "rejected_method": str(exc)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, aiohttp.ClientError) as exc:
        if result is None:
            if progress:
                return {"status": "uncertain", "failure_class": "codex_direct_unconfirmed",
                        "method": progress["method"], "error_type": type(exc).__name__}
            return {"fallback_reason": "codex_app_server_unavailable", "error_type": type(exc).__name__}
    return result


def send_direct(thread_id: str, message: str, attempt_id: str) -> JsonDict:
    path = control_socket()
    if path is None:
        return {"fallback_reason": "codex_app_server_socket_unavailable"}
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_direct(path, thread_id, message, attempt_id))
    # A synchronous control action can also run on the MCP SDK's event loop.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _direct(path, thread_id, message, attempt_id)).result()
