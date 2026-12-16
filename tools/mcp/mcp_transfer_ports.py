"""Default file transfer ports composed over the shared process executor."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

from chem_compute_core.runtime_support import (
    _snapshot_socket,
    run_remote_snapshot_process,
    snapshot_connection_scope,
)
from chem_compute_core.runtime_support import run_process as run_process_group
from chem_mcp_shared import JsonDict
from mcp_execution_ports import run_remote_process as execute_remote_process
from mcp_gaussian_contracts import gaussian_remote_boundary as gaussian_remote_boundary
from mcp_operation_values import normalize_remote_target
from mcp_process import run_process as run_legacy_process
from mcp_process import run_remote_process as run_bound_remote_process
from mcp_transfer import _execute_remote_transfer_put as implementation__execute_remote_transfer_put
from mcp_transfer import remote_checksum as implementation_remote_checksum
from mcp_transfer import remote_pack as implementation_remote_pack
from mcp_transfer import remote_rclone as implementation_remote_rclone
from mcp_transfer import remote_rsync as implementation_remote_rsync
from mcp_transfer import remote_sftp_batch as implementation_remote_sftp_batch
from mcp_transfer import remote_transfer_get as implementation_remote_transfer_get
from mcp_transfer import remote_transfer_put as implementation_remote_transfer_put
from mcp_transfer_paths import _AuthorizedStageTransfer as _AuthorizedStageTransfer
from mcp_transfer_paths import (
    _prepare_authorized_stage_transfer as implementation__prepare_authorized_stage_transfer,
)
from mcp_transfer_paths import _RemoteTransferPutReceipt as _RemoteTransferPutReceipt
from mcp_transfer_paths import (
    resolve_remote_transfer_destination as implementation_resolve_remote_transfer_destination,
)
from mcp_transfer_paths import (
    resolve_remote_transfer_source as implementation_resolve_remote_transfer_source,
)
from mcp_transfer_plan import collect_transfer_plan

_TRANSFER_CLIENT_TOOLS = {"remote-transfer-small-file-read", "scp", "sftp"}
_GUARDED_READ_TOOLS = {"remote-transfer-source-guard", "remote-transfer-small-file-read"}

_WATCH_CLIENT = """\
import os, signal, subprocess, sys
parent = int(sys.argv[1])
if os.getppid() != parent:
    sys.exit(125)
with subprocess.Popen(sys.argv[2:]) as client:
    while True:
        if os.getppid() != parent:
            os.killpg(os.getpgrp(), signal.SIGKILL)
        try:
            sys.exit(client.wait(timeout=0.1))
        except subprocess.TimeoutExpired:
            pass
"""


def _execute_remote_transfer_put(receipt: _RemoteTransferPutReceipt) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation__execute_remote_transfer_put(receipt, process_executor=run_process)


def resolve_remote_transfer_destination(
    target: str | None,
    path: str,
    *,
    timeout_seconds: int = 120,
    remote_root: str | None = None,
) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_resolve_remote_transfer_destination(target, path, timeout_seconds=timeout_seconds, remote_root=remote_root, process_executor=run_process, remote_executor=run_remote_process)


def _prepare_authorized_stage_transfer(
    arguments: JsonDict,
    *,
    local_path: Path,
    archive_name: str,
    authorization: JsonDict,
) -> tuple[JsonDict | None, _AuthorizedStageTransfer | None]:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation__prepare_authorized_stage_transfer(arguments, local_path=local_path, archive_name=archive_name, authorization=authorization, process_executor=run_process, remote_executor=run_remote_process)


def resolve_remote_transfer_source(
    target: str | None,
    path: str,
    *,
    timeout_seconds: int = 120,
    scan_descendants: bool = True,
    max_file_bytes: int | None = None,
    remote_root: str | None = None,
) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_resolve_remote_transfer_source(target, path, timeout_seconds=timeout_seconds, scan_descendants=scan_descendants, max_file_bytes=max_file_bytes, remote_root=remote_root, process_executor=run_process, remote_executor=run_remote_process)


def run_process(**kwargs):
    if _snapshot_socket.get() is not None and kwargs["tool_id"] in (
        _GUARDED_READ_TOOLS | _TRANSFER_CLIENT_TOOLS
    ):
        if os.name == "posix" and kwargs["tool_id"] in _TRANSFER_CLIENT_TOOLS:
            command = kwargs["command"]
            kwargs["command"] = [
                sys.executable,
                "-I",
                "-c",
                _WATCH_CLIENT,
                str(os.getpid()),
                *command,
            ]
        return run_process_group(**kwargs)
    return run_legacy_process(**kwargs)


def _transfer_process(**kwargs):
    scope = _snapshot_socket.get()
    command = kwargs["command"]
    if scope is not None and kwargs["tool_id"] in (_GUARDED_READ_TOOLS | _TRANSFER_CLIENT_TOOLS):
        kwargs["command"] = [
            command[0],
            "-oBatchMode=yes",
            "-oConnectionAttempts=1",
            f"-oConnectTimeout={max(1, min(10, math.ceil(kwargs['timeout_seconds'])))}",
            "-oServerAliveInterval=5",
            "-oServerAliveCountMax=2",
            "-oControlMaster=auto",
            "-oControlPersist=5s",
            f"-oControlPath={scope[1]}",
            *command[1:],
        ]
    return run_process(**kwargs)


def run_remote_process(**kwargs):
    scope = _snapshot_socket.get()
    if (
        scope is not None
        and kwargs["tool_id"] in _GUARDED_READ_TOOLS
        and scope[0] == normalize_remote_target(kwargs["target"])
    ):
        return run_bound_remote_process(**kwargs, process_executor=_transfer_process)
    return execute_remote_process(**kwargs)


def remote_transfer_get(arguments: JsonDict) -> JsonDict:
    if "files" not in arguments and (
        arguments.keys()
        & {
            "file_page",
            "file_timeout_seconds",
            "file_sha256",
            "collection_identity",
            "batch_small_files",
            "repair_ranges",
        }
        or arguments.get("report") == "changes"
    ):
        return {
            "status": "BLOCK",
            "blockers": ["transfer_plan_options_require_files"],
            "artifacts": [],
            "can_promote_to_success": False,
        }
    target = normalize_remote_target(arguments.get("target"))
    with snapshot_connection_scope(target):
        if "files" in arguments:
            return collect_transfer_plan(
                arguments,
                process_executor=_transfer_process,
                remote_executor=run_remote_process,
                range_executor=run_remote_snapshot_process,
            )
        return implementation_remote_transfer_get(
            arguments, process_executor=_transfer_process, remote_executor=run_remote_process
        )


def remote_transfer_put(arguments: JsonDict) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_remote_transfer_put(arguments, process_executor=run_process, remote_executor=run_remote_process)


def remote_rsync(arguments: JsonDict) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_remote_rsync(arguments, process_executor=run_process)


def remote_sftp_batch(arguments: JsonDict) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_remote_sftp_batch(arguments, process_executor=run_process)


def remote_rclone(arguments: JsonDict) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_remote_rclone(arguments, process_executor=run_process)


def remote_checksum(arguments: JsonDict) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_remote_checksum(arguments, process_executor=run_process, remote_executor=run_remote_process)


def remote_pack(arguments: JsonDict) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation_remote_pack(arguments, process_executor=run_process, remote_executor=run_remote_process)


def remote_gaussian_hash_check(arguments: JsonDict) -> JsonDict:
    backend = str(arguments.get("backend") or "remote").lower()
    requested_path = str(arguments["path"])
    result = remote_checksum(
        {
            "target": arguments.get("target"),
            "location": "local" if backend == "local" else "remote",
            "path": requested_path,
            "algorithm": arguments.get("algorithm") or "sha256",
            "timeout_seconds": arguments.get("timeout_seconds") or 120,
        }
    )
    return gaussian_remote_boundary(
        {
            "hash": result,
            "path": result.get("resolved_remote_path") or requested_path,
            "requested_path": requested_path,
            "blockers": list(result.get("blockers") or []),
        },
        status="ok" if result.get("status") in {"ok", "completed"} else "BLOCK",
        side_effect_level="P0_readonly" if backend == "local" else "P3_remote_read",
    )
