"""Remote path admission and transport command construction."""

from __future__ import annotations

import posixpath
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from chem_mcp_shared import (
    REMOTE_PROJECT_ROOT,
    JsonDict,
    is_remote_sensitive_content_name,
    is_transient_ssh_disconnect,
    remote_project_root_for_target,
    remote_read_path_blocker,
)
from mcp_operation_values import (
    local_command_path,
    normalize_remote_target,
    optional_string,
    quote_linux,
    quote_linux_args,
    remote_path_under,
)
from mcp_paths import PROJECT_ROOT as PROJECT_ROOT
from mcp_remote_admission import remote_policy_block
from mcp_transfer_retry import attempt_read, checked_transfer_receipt
from servers.authorization import path_in_scope


@dataclass(frozen=True, slots=True)
class _RemoteTransferPutReceipt:
    target: str
    local_path: str
    requested_remote_path: str
    resolved_remote_path: str
    method: str
    timeout_seconds: int
    expected_artifacts: tuple[str, ...]
    authorization: JsonDict


@dataclass(frozen=True, slots=True)
class _AuthorizedStageTransfer:
    resolved_workdir: str
    transfer: _RemoteTransferPutReceipt
    authorization: JsonDict


def remote_transfer_reference_path(
    value: str,
    *,
    target: str,
    remote_root: str | None = None,
) -> tuple[str | None, str | None]:
    text = value.strip()
    if re.match(r"^[A-Za-z]:[\\/]", text) or ":" not in text:
        return None, None
    remote_name, remote_path = text.split(":", 1)
    if normalize_remote_target(remote_name) != target:
        return None, "remote_transfer_target_mismatch"
    if not remote_path.startswith("/"):
        return None, "remote_path_outside_configured_root"
    configured_root, root_error = remote_project_root_for_target(
        target,
        fallback_root=REMOTE_PROJECT_ROOT,
    )
    effective_root = remote_root or configured_root
    if not effective_root:
        return None, root_error or "remote_root_not_configured"
    return remote_path, remote_read_path_blocker(remote_path, remote_root=effective_root)


def remote_transfer_reference_paths(
    values: list[str], *, target: str, remote_root: str | None = None
) -> tuple[list[str], str | None]:
    paths: list[str] = []
    for value in values:
        path, blocker = remote_transfer_reference_path(
            value, target=target, remote_root=remote_root
        )
        if blocker:
            return [], blocker
        if path:
            paths.append(path)
    return paths, None


def sftp_batch_remote_paths(
    batch_lines: list[str], *, remote_root: str = REMOTE_PROJECT_ROOT
) -> tuple[list[str], str | None]:
    remote_paths: list[str] = []
    no_path_commands = {"bye", "exit", "help", "lpwd", "progress", "pwd", "quit", "version", "?"}
    last_path_commands = {
        "cd",
        "chgrp",
        "chmod",
        "chown",
        "df",
        "ls",
        "lstat",
        "mkdir",
        "rm",
        "rmdir",
        "stat",
    }
    for raw_line in batch_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens = shlex.split(line, posix=True)
        except ValueError:
            return [], "sftp_batch_command_forbidden"
        if not tokens:
            continue
        command = tokens[0].lstrip("-").lower()
        if command.startswith("!"):
            return [], "sftp_batch_command_forbidden"
        args = [token for token in tokens[1:] if not token.startswith("-")]
        paths: list[str]
        if command in no_path_commands:
            paths = []
        elif command in last_path_commands:
            if not args:
                return [], "sftp_batch_command_forbidden"
            paths = [args[-1]]
        elif command in {"get", "reget"}:
            if not args:
                return [], "sftp_batch_command_forbidden"
            paths = [args[0]]
            if is_remote_sensitive_content_name(args[0]):
                return [], "remote_sensitive_content_forbidden"
            return [], "generic_remote_read_requires_remote_transfer_get"
        elif command in {"put", "reput"}:
            if len(args) < 2:
                return [], "sftp_batch_remote_destination_required"
            paths = [args[-1]]
        elif command in {"ln", "rename", "symlink"}:
            if len(args) != 2:
                return [], "sftp_batch_command_forbidden"
            paths = args
        else:
            return [], "sftp_batch_command_forbidden"
        for path in paths:
            blocker = remote_read_path_blocker(path, remote_root=remote_root)
            if blocker:
                return [], blocker
            remote_paths.append(path)
    if not remote_paths:
        return [], "sftp_batch_remote_path_required"
    return remote_paths, None


def build_guarded_remote_transfer_destination_command(
    remote_path: str, *, remote_root: str | None = None
) -> str:
    effective_root = (remote_root or "").strip() or REMOTE_PROJECT_ROOT
    script = "\n".join(
        [
            "set -eu",
            'transfer_write_block() { printf \'remote_transfer_write_block|%s\\n\' "$1" >&2; exit "$2"; }',
            'resolved_root=$(readlink -f -- "$1") || transfer_write_block root_unresolved 64',
            'resolved_destination=$(readlink -m -- "$2") || transfer_write_block destination_unresolved 65',
            'case "$resolved_destination" in',
            '  "$resolved_root"|"$resolved_root"/*) ;;',
            "  *) transfer_write_block destination_outside_configured_root 66 ;;",
            "esac",
            'printf "%s\\n" "$resolved_destination"',
        ]
    )
    return (
        "bash -lc " + quote_linux(script) + " -- " + quote_linux_args([effective_root, remote_path])
    )


def resolve_remote_transfer_destination(
    target: str | None,
    path: str,
    *,
    timeout_seconds: int = 120,
    remote_root: str | None = None,
    process_executor,
    remote_executor,
) -> JsonDict:
    configured_root, root_error = remote_project_root_for_target(
        target,
        fallback_root=REMOTE_PROJECT_ROOT,
    )
    effective_root = (remote_root or "").strip() or configured_root
    if not effective_root:
        return {
            "status": "BLOCK",
            "failure_class": "remote_read_policy",
            "blockers": [root_error or "remote_root_not_configured"],
            "target": target,
            "requested_remote_path": path,
            "configuration_hint": "Set CHEM_REMOTE_PROJECT_ROOTS for this target or pass remote_root.",
            "can_promote_to_success": False,
        }
    result = remote_executor(
        target=target,
        remote_command=build_guarded_remote_transfer_destination_command(
            path, remote_root=effective_root
        ),
        timeout_seconds=timeout_seconds,
        expected_outputs=[],
        tool_id="remote-transfer-destination-guard",
        side_effect_level="P0_readonly",
    )
    result = checked_transfer_receipt(result)
    if result.get("stdout_truncated"):
        return {**result, "status": "blocked", "blockers": ["invalid_destination_probe"], "path": None}
    lines = [line.strip() for line in str(result.get("stdout") or "").splitlines() if line.strip()]
    return {**result, "path": lines[-1] if lines else None, "remote_root": effective_root}


def matches_explicit_source(requested: str, resolved: str, root: str | None) -> bool:
    """An explicit task path must not resolve to another authorized sibling."""
    if not root:
        return True
    return posixpath.normpath(requested) == resolved and remote_path_under(resolved, root)


def _prepare_authorized_stage_transfer(
    arguments: JsonDict,
    *,
    local_path: Path,
    archive_name: str,
    authorization: JsonDict,
    process_executor,
    remote_executor,
) -> tuple[JsonDict | None, _AuthorizedStageTransfer | None]:
    target = normalize_remote_target(optional_string(arguments.get("target")))
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    requested_workdir = str(arguments["remote_workdir"])
    transfer_root = optional_string(arguments.get("remote_root")) or optional_string(
        authorization.get("remote_root")
    )
    workdir_result = resolve_remote_transfer_destination(
        target,
        requested_workdir,
        timeout_seconds=timeout_seconds,
        remote_root=transfer_root,
        process_executor=process_executor,
        remote_executor=remote_executor,
    )
    if workdir_result.get("status") != "completed" or not workdir_result.get("path"):
        return (
            remote_policy_block(
                failure_class="remote_path_policy",
                blocker="remote_destination_resolution_failed",
                requested_remote_path=requested_workdir,
                resolve_result=workdir_result,
            ),
            None,
        )
    resolved_workdir = str(workdir_result["path"])
    requested_remote_path = posixpath.join(resolved_workdir, archive_name)
    archive_result = resolve_remote_transfer_destination(
        target,
        requested_remote_path,
        timeout_seconds=timeout_seconds,
        remote_root=transfer_root,
        process_executor=process_executor,
        remote_executor=remote_executor,
    )
    if archive_result.get("status") != "completed" or not archive_result.get("path"):
        return (
            remote_policy_block(
                failure_class="remote_path_policy",
                blocker="remote_destination_resolution_failed",
                requested_remote_path=requested_remote_path,
                resolve_result=archive_result,
            ),
            None,
        )
    resolved_remote_path = str(archive_result["path"])
    if not remote_path_under(resolved_remote_path, resolved_workdir):
        return (
            remote_policy_block(
                failure_class="remote_path_policy",
                blocker="remote_destination_outside_authorized_workdir",
                resolved_workdir=resolved_workdir,
                resolved_remote_path=resolved_remote_path,
            ),
            None,
        )
    path_scopes = [str(scope) for scope in authorization.get("path_scopes") or []]
    if not path_scopes and authorization.get("mode") == "project_lease":
        lease_root = optional_string(authorization.get("remote_root"))
        if lease_root:
            path_scopes = [lease_root]
    resolved_paths = [resolved_workdir, resolved_remote_path]
    if authorization.get("status") != "authorized" or any(
        not any(path_in_scope(path, scope) for scope in path_scopes) for path in resolved_paths
    ):
        blockers = list(authorization.get("blockers") or [])
        if "authorization_remote_path_out_of_scope" not in blockers:
            blockers.append("authorization_remote_path_out_of_scope")
        denied_authorization = {
            **authorization,
            "status": "denied",
            "resolved_paths": resolved_paths,
            "blockers": blockers,
        }
        return (
            {
                "status": "BLOCK",
                "failure_class": "authorization_required",
                "blockers": blockers,
                "authorization": denied_authorization,
                "side_effect_level": "P4_remote_file_write",
                "can_promote_to_success": False,
            },
            None,
        )
    if not matches_explicit_source(requested_workdir, resolved_workdir, transfer_root) or not (
        matches_explicit_source(requested_remote_path, resolved_remote_path, transfer_root)
    ):
        return remote_policy_block(
            failure_class="remote_path_policy", blocker="remote_stage_path_mismatch",
            resolved_paths=resolved_paths,
        ), None
    resolved_authorization = {
        **authorization,
        "resolved_paths": resolved_paths,
        "resolved_scope_validation": "authorized",
    }
    receipt = _RemoteTransferPutReceipt(
        target=target,
        local_path=str(local_path.resolve()),
        requested_remote_path=requested_remote_path,
        resolved_remote_path=resolved_remote_path,
        method="scp",
        timeout_seconds=timeout_seconds,
        expected_artifacts=(Path(archive_name).name,),
        authorization=resolved_authorization,
    )
    return (
        None,
        _AuthorizedStageTransfer(
            resolved_workdir=resolved_workdir,
            transfer=receipt,
            authorization=resolved_authorization,
        ),
    )


def build_guarded_remote_transfer_source_command(
    remote_path: str,
    *,
    remote_root: str = REMOTE_PROJECT_ROOT,
    scan_descendants: bool = True,
    max_file_bytes: int | None = None,
    snapshot_prefix_bytes: int | None = None,
    snapshot_prefix_only: bool = False,
    require_directory: bool = False,
    require_canonical_root: bool = False,
) -> str:
    script = guarded_transfer_source_script(
        scan_descendants=scan_descendants,
        max_file_bytes=max_file_bytes,
        snapshot_prefix_bytes=snapshot_prefix_bytes,
        snapshot_prefix_only=snapshot_prefix_only,
        require_directory=require_directory,
        require_canonical_root=require_canonical_root,
    )
    return "bash -lc " + quote_linux(script) + " -- " + quote_linux_args([remote_root, remote_path])


def guarded_transfer_source_script(
    *,
    scan_descendants,
    max_file_bytes=None,
    snapshot_prefix_bytes=None,
    snapshot_prefix_only=False,
    require_directory=False,
    require_canonical_root=False,
):
    snapshot = []
    if snapshot_prefix_bytes is not None:
        if type(snapshot_prefix_bytes) is not int or snapshot_prefix_bytes < 0:
            raise ValueError("invalid_snapshot_prefix")
        # Hash only the initial byte range even if the engine keeps appending.
        # All reads execute after the ordinary path and sensitive-file guards.
        snapshot = [
            "set -o pipefail",
            '[ -f "$resolved_source" ] || transfer_read_block remote_file_required 71',
            'snapshot_stat() { stat -c "%d:%i:%s:%Y:%Z" -- "$resolved_source" 2>/dev/null || '
            'stat -f "%d:%i:%z:%m:%c" -- "$resolved_source"; }',
            "before=$(snapshot_stat) || transfer_read_block snapshot_source_changed 72",
            'IFS=: read -r dev inode size mtime ctime <<< "$before"',
            f"prefix={snapshot_prefix_bytes}",
            'snapshot_hash() { if [ "$1" = 0 ]; then sha256sum </dev/null; '
            'else head -c "$1" < "$resolved_source" | sha256sum; fi; }',
            'if [ "$prefix" -gt "$size" ]; then prefix=$size; fi',
            *(
                ['prior=$(snapshot_hash "$prefix"); full=$prior']
                if snapshot_prefix_only
                else [
                    'full=$(snapshot_hash "$size")',
                    'if [ "$size" = "$prefix" ]; then prior=$full; else prior=$(snapshot_hash "$prefix"); fi',
                ]
            ),
            "after=$(snapshot_stat) || transfer_read_block snapshot_source_changed 72",
            'IFS=: read -r next_dev next_inode next_size next_mtime next_ctime <<< "$after"',
            'if [ "$dev:$inode" != "$next_dev:$next_inode" ] || [ "$next_size" -lt "$size" ] || '
            '{ [ "$next_size" = "$size" ] && [ "$before" != "$after" ]; }; '
            "then transfer_read_block snapshot_source_changed 72; fi",
            *(["size=$next_size"] if snapshot_prefix_only else []),
            'printf "chem_snapshot|%s|%s|%s\\n" "$size" "${full%% *}" "${prior%% *}"',
        ]
    if max_file_bytes is not None and (
        type(max_file_bytes) is not int or not 1 <= max_file_bytes <= 128_000_000
    ):
        raise ValueError("remote_file_size_limit_invalid")
    descendant_checks = (
        [
            'if [ -d "$resolved_source" ]; then',
            '  symlink_descendant=$(find "$resolved_source" -mindepth 1 -type l -print -quit)',
            '  [ -z "$symlink_descendant" ] || transfer_read_block remote_source_symlink_forbidden 69',
            '  sensitive_descendant=$(find "$resolved_source" -mindepth 1 \\( -iname POTCAR -o -iname WAVECAR -o -iname CHGCAR -o -iname LOCPOT -o -iname "AECCAR*" \\) -print -quit)',
            '  [ -z "$sensitive_descendant" ] || transfer_read_block remote_sensitive_content_forbidden 70',
            "fi",
        ]
        if scan_descendants
        else []
    )
    return "\n".join(
        [
            "set -eu",
            'transfer_read_block() { printf \'remote_transfer_read_block|%s\\n\' "$1" >&2; exit "$2"; }',
            'resolved_root=$(readlink -f -- "$1") || transfer_read_block root_unresolved 64',
            *(
                [
                    '[ "$resolved_root" = "$1" ] || transfer_read_block source_outside_configured_root 66'
                ]
                if require_canonical_root
                else []
            ),
            '[ ! -L "$2" ] || transfer_read_block remote_source_symlink_forbidden 65',
            'resolved_source=$(readlink -f -- "$2") || transfer_read_block source_unresolved 65',
            'case "$resolved_source" in',
            '  "$resolved_root"|"$resolved_root"/*) ;;',
            "  *) transfer_read_block source_outside_configured_root 66 ;;",
            "esac",
            # A failed existence test can also mean EACCES or stale storage.
            # Emit the definite absence marker only on a fresh ENOENT diagnosis.
            'if [ ! -e "$resolved_source" ]; then',
            '  if ! diagnostic=$(LC_ALL=C stat -- "$resolved_source" 2>&1); then',
            '    case "$diagnostic" in *": No such file or directory") transfer_read_block source_missing 65;; esac',
            '  fi',
            '  transfer_read_block source_unverified 65',
            'fi',
            *(
                ['[ -d "$resolved_source" ] || transfer_read_block remote_directory_required 67']
                if require_directory
                else []
            ),
            '[ -f "$resolved_source" ] || [ -d "$resolved_source" ] || transfer_read_block source_type_forbidden 67',
            "source_name=${resolved_source##*/}",
            'source_name_upper=$(printf "%s" "$source_name" | tr "[:lower:]" "[:upper:]")',
            'case "$source_name_upper" in POTCAR|WAVECAR|CHGCAR|LOCPOT|AECCAR*) transfer_read_block remote_sensitive_content_forbidden 68 ;; esac',
            *descendant_checks,
            *(
                [
                    '[ -f "$resolved_source" ] || transfer_read_block remote_file_required 71',
                    'source_size=$(stat -c %s -- "$resolved_source" 2>/dev/null || stat -f %z -- "$resolved_source") || transfer_read_block remote_file_size_unknown 71',
                    f'[ "$source_size" -le {max_file_bytes} ] || transfer_read_block remote_file_too_large 71',
                ]
                if max_file_bytes is not None
                else []
            ),
            *snapshot,
            'printf "%s\\n" "$resolved_source"',
        ]
    )


def resolve_remote_transfer_source(
    target: str | None,
    path: str,
    *,
    timeout_seconds: int = 120,
    scan_descendants: bool = True,
    max_file_bytes: int | None = None,
    snapshot_prefix_bytes: int | None = None,
    snapshot_prefix_only: bool = False,
    require_directory: bool = False,
    require_canonical_root: bool = False,
    remaining=None,
    remote_root: str | None = None,
    process_executor,
    remote_executor,
) -> JsonDict:
    configured_root, root_error = remote_project_root_for_target(
        target,
        fallback_root=REMOTE_PROJECT_ROOT,
    )
    effective_root = (remote_root or "").strip() or configured_root
    if not effective_root:
        return {
            "status": "BLOCK",
            "failure_class": "remote_read_policy",
            "blockers": [root_error or "remote_root_not_configured"],
            "target": target,
            "requested_remote_path": path,
            "configuration_hint": "Set CHEM_REMOTE_PROJECT_ROOTS for this target or pass remote_root.",
            "can_promote_to_success": False,
        }
    command_args = dict(
        target=target,
        remote_command=build_guarded_remote_transfer_source_command(
            path,
            remote_root=effective_root,
            scan_descendants=scan_descendants,
            max_file_bytes=max_file_bytes,
            snapshot_prefix_bytes=snapshot_prefix_bytes,
            snapshot_prefix_only=snapshot_prefix_only,
            require_directory=require_directory,
            require_canonical_root=require_canonical_root,
        ),
        timeout_seconds=timeout_seconds,
        expected_outputs=[],
        tool_id="remote-transfer-source-guard",
        side_effect_level="P0_readonly",
    )
    if remaining is None:
        result = checked_transfer_receipt(remote_executor(**command_args))
        if is_transient_ssh_disconnect(result):
            result = remote_executor(**command_args)
    else:
        result = attempt_read(
            lambda budget: remote_executor(**{**command_args, "timeout_seconds": budget}),
            remaining,
            retry_timeouts=True,
        )
    return transfer_source_result(result, snapshot=snapshot_prefix_bytes is not None)


def transfer_source_result(result, *, snapshot):
    result = checked_transfer_receipt(result)
    if result.get("stdout_truncated"):
        return {**result, "status": "blocked", "blockers": ["invalid_snapshot_probe"], "path": None}
    lines = [line.strip() for line in str(result.get("stdout") or "").splitlines() if line.strip()]
    if snapshot and result.get("status") == "completed":
        match = (
            re.fullmatch(r"chem_snapshot\|([0-9]{1,20})\|([a-f0-9]{64})\|([a-f0-9]{64})", lines[-2])
            if len(lines) >= 2
            else None
        )
        if not match:
            return {**result, "status": "blocked", "blockers": ["invalid_snapshot_probe"]}
        result = {
            **result,
            "snapshot_size": int(match[1]),
            "snapshot_sha256": match[2],
            "prefix_sha256": match[3],
        }
    return {**result, "path": lines[-1] if lines else None}


def sftp_batch_path(path: str) -> str:
    if "\n" in path or "\r" in path:
        raise ValueError("sftp paths must not contain embedded newlines")
    return shlex.quote(path.replace("\\", "/"))


def msys_path_if_windows(path: str) -> str:
    if re.match(r"^[^\\/:\s]+:", path) and not re.match(r"^[A-Za-z]:[\\/]", path):
        return path
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", path)
    if not match:
        return path
    drive = match.group(1).lower()
    tail = match.group(2).replace("\\", "/")
    return f"/{drive}/{tail}"


def ssh_config_for_target(target: str) -> dict[str, str]:
    completed = subprocess.run(
        [local_command_path("ssh"), "-G", target],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    if completed.returncode != 0:
        return {}
    config: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        if " " not in line:
            continue
        key, value = line.split(" ", 1)
        key = key.strip().lower()
        value = value.strip()
        if key in {"hostname", "user", "port", "identityfile"} and value:
            config[key] = value
    return config


def rsync_remote_target(target: str) -> str:
    config = ssh_config_for_target(target)
    hostname = config.get("hostname")
    user = config.get("user")
    if not hostname or hostname == target:
        return target
    return f"{user}@{hostname}" if user else hostname


def rsync_remote_shell_args(target: str) -> list[str]:
    config = ssh_config_for_target(target)
    if not config:
        return []
    ssh_parts = ["ssh"]
    if port := config.get("port"):
        ssh_parts.extend(["-p", port])
    if identity := config.get("identityfile"):
        ssh_parts.extend(["-i", msys_path_if_windows(identity)])
    known_hosts = Path.home() / ".ssh" / "known_hosts"
    if known_hosts.exists():
        ssh_parts.extend(["-o", f"UserKnownHostsFile={msys_path_if_windows(str(known_hosts))}"])
    return ["-e", " ".join(shlex.quote(part) for part in ssh_parts)]
