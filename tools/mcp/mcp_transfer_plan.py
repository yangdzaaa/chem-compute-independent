"""Budgeted collection of explicit file lists through the verified downloader."""

import base64
import errno
import hashlib
import json
import posixpath
import re
import time
from contextlib import ExitStack
from functools import cache
from pathlib import Path, PurePosixPath

from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes
from chem_compute_ops._file_lock import project_file_lock
from chem_mcp_shared import (
    REMOTE_PROJECT_ROOT,
    is_remote_sensitive_content_name,
    remote_project_root_for_target,
    remote_read_path_blocker,
)
from mcp_operation_values import normalize_remote_target, optional_string, quote_linux
from mcp_transfer import _download_lock, _resume_output, remote_transfer_get
from mcp_transfer_paths import (
    guarded_transfer_source_script,
    resolve_remote_transfer_source,
    transfer_source_result,
)
from mcp_transfer_probe import batch_probe_command, decode_probe_rows, range_probe_command
from mcp_transfer_retry import attempt_read, read_failure
from mcp_transfer_timing import collection_timing

MAX_FILES = 10_000
PROBE_BATCH = 300
# Limit the shell argument even for deeply nested names with escaped characters.
PROBE_MAX_NAMES_BYTES = 30_000
INLINE_MAX_FILE = 3072
# Leave room for remote notices within the shared executor's 20,000-byte stdout tail.
INLINE_MAX_FRAME_BYTES = 18_000
_FRAME = re.compile(r"^chem_plan\|(\d+)\|(\d+)$", re.MULTILINE)


def _block(reason):
    return {
        "status": "BLOCK",
        "blockers": [reason],
        "artifacts": [],
        "can_promote_to_success": False,
    }


def _valid_name(name):
    return (
        isinstance(name, str)
        and 0 < len(name.encode()) <= 512
        and not any(ord(char) < 32 or char in "\\*?[]" for char in name)
        and all(
            part not in {"", ".", ".."}
            and not part.startswith(".chem-")
            and not is_remote_sensitive_content_name(part)
            for part in name.split("/")
        )
        and not PurePosixPath(name).is_absolute()
    )


def _shell_probe_batch(target, root, names, remote_executor, remaining):
    guard = guarded_transfer_source_script(
        scan_descendants=False, snapshot_prefix_bytes=0, require_canonical_root=True
    )
    commands = [f"check_source() (\n{guard}\n)"]
    for index, name in enumerate(names):
        path = quote_linux(posixpath.join(root, name))
        commands.append(
            f'check_source {quote_linux(root)} {path} 2>&1\nprintf "chem_plan|{index}|%s\\n" "$?"'
        )
    result = attempt_read(
        lambda timeout: remote_executor(
            target=target,
            remote_command="bash -lc " + quote_linux("\n".join(commands)),
            timeout_seconds=timeout,
            expected_outputs=[],
            tool_id="remote-transfer-source-guard",
            side_effect_level="P0_readonly",
        ),
        remaining,
        retry_timeouts=True,
    )
    if result["status"] != "completed":
        return None, result
    output = result.get("stdout") or ""
    if result.get("stdout_truncated") or not isinstance(output, str):
        return None, {**result, "status": "blocked", "failure_class": "invalid_plan_probe"}
    replies = []
    start = 0
    for index, frame in enumerate(_FRAME.finditer(output)):
        if index >= len(names) or frame[1] != str(index):
            break
        section = output[start : frame.start()].strip()
        start = frame.end()
        if frame[2] == "0":
            try:
                row = transfer_source_result({"status": "completed", "stdout": section}, snapshot=True)
                if row["status"] == "completed":
                    path = row["path"]
                    if remote_read_path_blocker(path, remote_root=root) or not _valid_name(
                        posixpath.relpath(path, root)
                    ):
                        break
            except ValueError:
                break
            replies.append(row)
        else:
            replies.append(
                {"status": "blocked", "failure_class": read_failure({"stderr": section})}
            )
    if len(replies) != len(names) or output[start:].strip():
        return None, {**result, "status": "blocked", "failure_class": "invalid_plan_probe"}
    return replies, result


def _probe_batch(
    target,
    root,
    names,
    remote_executor,
    remaining,
    *,
    segment_size=0,
    fast=True,
    payload_limits=None,
):
    if fast:
        result = attempt_read(
            lambda timeout: remote_executor(
                target=target,
                remote_command=batch_probe_command(root, names, segment_size, payload_limits),
                timeout_seconds=timeout,
                expected_outputs=[],
                tool_id=(
                    "remote-transfer-small-file-read"
                    if payload_limits
                    else "remote-transfer-source-guard"
                ),
                side_effect_level="P0_readonly",
            ),
            remaining,
            retry_timeouts=True,
        )
        if result.get("exit_code") != 127:
            if result["status"] != "completed":
                return None, result
            try:
                replies = []
                if result.get("stdout_truncated") or not isinstance(result.get("stdout"), str):
                    raise ValueError
                for index, row in enumerate(
                    decode_probe_rows(result.get("stdout", ""), len(names))
                ):
                    if not isinstance(row, list):
                        raise ValueError
                    if len(row) == 1:
                        if row[0] not in (
                            "source_missing", "permission", "source_changed", "remote_read_policy", "source_read_failed",
                        ):
                            raise ValueError
                        replies.append({"status": "blocked", "failure_class": row[0]})
                        continue
                    size, digest, alias, *extra = row
                    expects_payload = bool(payload_limits and names[index] in payload_limits)
                    if (
                        type(size) is not int
                        or size < 0
                        or not re.fullmatch(r"[a-f0-9]{64}", digest)
                        or (alias is not None and not _valid_name(alias))
                        or len(extra) != int(bool(segment_size or expects_payload))
                        or (expects_payload and extra[0] is not None and not isinstance(extra[0], str))
                    ):
                        raise ValueError
                    path = posixpath.join(root, alias or names[index])
                    if not _valid_name(alias or names[index]) or remote_read_path_blocker(
                        path, remote_root=root
                    ):
                        raise ValueError
                    if segment_size and (
                        not isinstance(extra[0], list)
                        or len(extra[0]) != (size + segment_size - 1) // segment_size
                        or not all(re.fullmatch(r"[a-f0-9]{64}", value) for value in extra[0])
                    ):
                        raise ValueError
                    replies.append(
                        {
                            "status": "completed",
                            "path": path,
                            "snapshot_size": size,
                            "snapshot_sha256": digest,
                            **({"segments": extra[0]} if segment_size else {}),
                            **({"payload": extra[0]} if payload_limits and extra else {}),
                        }
                    )
            except (TypeError, ValueError, IndexError, RecursionError):
                if len(names) > 1 and not payload_limits and not segment_size:
                    middle = len(names) // 2
                    split = []
                    attempts = result["attempts"]
                    for part in (names[:middle], names[middle:]):
                        rows, receipt = _probe_batch(target, root, part, remote_executor, remaining)
                        attempts += receipt["attempts"]
                        if rows is None:
                            return None, {**receipt, "attempts": attempts}
                        split.extend(rows)
                    return split, {**result, "attempts": attempts}
                return None, {**result, "status": "blocked", "failure_class": "invalid_plan_probe"}
            return replies, result
        if segment_size or payload_limits:
            return None, result
        offset_attempts = result["attempts"]
    else:
        offset_attempts = 0
    replies, receipt = [], {"attempts": offset_attempts, "probe_backend": "shell"}
    for index in range(0, len(names), 16):
        values, result = _shell_probe_batch(
            target, root, names[index : index + 16], remote_executor, remaining
        )
        receipt = {
            **result,
            "attempts": receipt["attempts"] + result["attempts"],
            "probe_backend": "shell",
        }
        if values is None:
            return None, receipt
        replies.extend(values)
    return replies, receipt


def _collect_small_files(target, root, destination, candidates, remote_executor, remaining):
    """Use one bounded guarded read while holding the normal destination locks."""
    collected = {}
    attempts = wire_bytes = 0
    pending = []
    pending_bytes = 0
    batches = []
    for name, snapshot in candidates:
        # Bound both the response and the command, which lists each name twice.
        size = 128 + (snapshot["snapshot_size"] + 2) // 3 * 4 + 2 * len(json.dumps(name))
        if pending and pending_bytes + size > INLINE_MAX_FRAME_BYTES:
            batches.append(pending)
            pending = []
            pending_bytes = 0
        pending.append((name, snapshot))
        pending_bytes += size
    if pending:
        batches.append(pending)
    for group in batches:
        with ExitStack() as locks:
            reserved = {}
            for name, snapshot in group:
                path = destination / name
                try:
                    locks.enter_context(project_file_lock(_download_lock(path), blocking=False, transient=True))
                except (OSError, ValueError):
                    # The normal per-file path reports lock conflicts and I/O errors.
                    continue
                if not path.exists() and path.resolve() == path:
                    reserved[name] = snapshot
            if not reserved:
                continue
            names = list(reserved)
            replies, receipt = _probe_batch(
                target,
                root,
                names,
                remote_executor,
                remaining,
                payload_limits={name: row["snapshot_size"] for name, row in reserved.items()},
            )
            attempts += receipt["attempts"]
            wire_bytes += len(receipt.get("stdout", "").encode())
            if replies is None:
                break
            for name, observed in zip(names, replies, strict=True):
                if observed["status"] != "completed":
                    collected[name] = observed
                    continue
                if any(
                    observed[key] != reserved[name][key]
                    for key in ("path", "snapshot_size", "snapshot_sha256")
                ):
                    collected[name] = {
                        "status": "interrupted",
                        "failure_class": "source_changed",
                        "next_action": "retry_snapshot_probe",
                        "retryable": True,
                    }
                    continue
                payload = observed.get("payload")
                if payload is None:
                    continue
                try:
                    data = base64.b64decode(payload, validate=True)
                except (ValueError, TypeError):
                    collected[name] = {"status": "blocked", "failure_class": "invalid_plan_probe"}
                    continue
                digest = observed["snapshot_sha256"]
                size = observed["snapshot_size"]
                if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                    collected[name] = {"status": "blocked", "failure_class": "checksum_mismatch"}
                    continue
                path = destination / name
                try:
                    remaining()
                    with PinnedOutputDirectory(path.parent) as directory:

                        def before_publish(_name, _identity):
                            remaining()
                            directory.verify()

                        publish_new_bytes(
                            Path(path.name), data, parent_fd=directory.fd, on_staged=before_publish
                        )
                        directory.verify()
                except NotImplementedError:
                    continue
                except (OSError, ValueError) as exc:
                    classification = (
                        "timeout"
                        if isinstance(exc, TimeoutError)
                        else "local_storage_exhausted"
                        if getattr(exc, "errno", None) in {errno.ENOSPC, errno.EDQUOT}
                        else "local_publication"
                    )
                    collected[name] = {"status": "blocked", "failure_class": classification}
                    continue
                collected[name] = {
                    "status": "completed",
                    "source_sha256": digest,
                    "snapshot_current": True,
                    "observed_source_size": size,
                    "source_change": "unchanged",
                    "transfer_status": "downloaded",
                    "bytes_received": size,
                    "artifacts": [
                        {"path": str(path), "size": size, "exists": True, "sha256": digest}
                    ],
                }
    return collected, attempts, wire_bytes


def _repair_staged_ranges(stage, target, root, snapshot, advertised, executor, remaining):
    block, digests = advertised
    total = snapshot["snapshot_size"]
    canonical_name = posixpath.relpath(snapshot["path"], root)
    received = 0
    with stage.open("r+b") as stream:
        for index, expected in enumerate(digests):
            start = index * block
            size = min(block, total - start)
            digest = hashlib.sha256()
            stream.seek(start)
            left = size
            while left:
                remaining()
                data = stream.read(min(left, 1 << 20))
                if not data:
                    break
                digest.update(data)
                left -= len(data)
            if left == 0 and digest.hexdigest() == expected:
                continue
            stream.seek(start)
            patched = hashlib.sha256()
            for position in range(start, start + size, 4 << 20):
                length = min(4 << 20, start + size - position)
                response = attempt_read(
                    lambda budget, position=position, length=length: executor(
                        target=target,
                        remote_command=range_probe_command(root, canonical_name, position, length),
                        timeout_seconds=budget,
                        stdout_limit_bytes=length,
                        tool_id="remote-transfer-range",
                        side_effect_level="P0_readonly",
                        preserve_stdout_bytes=True,
                    ),
                    remaining,
                )
                data = response.get("_stdout_bytes", b"")
                received += len(data)
                if response.get("failure_class") == "permission":
                    raise PermissionError("range_transfer_permission_denied")
                if response.get("failure_class") == "local_storage_exhausted":
                    raise OSError(errno.ENOSPC, "range_transfer_storage_exhausted")
                if response.get("failure_class") == "timeout":
                    # Keep untouched suffix blocks for the next verified repair.
                    raise TimeoutError("range_transfer_deadline_exceeded")
                if response["status"] != "completed" or len(data) != length:
                    # Preserve authoritative blocks up to this point and let SFTP resume.
                    stream.truncate(start)
                    return received
                stream.write(data)
                patched.update(data)
            if patched.hexdigest() != expected:
                stream.truncate(start)
                return received
            stream.flush()
        stream.truncate(total)
    return received


def collect_transfer_plan(
    arguments, *, process_executor, remote_executor, range_executor=None, deadline=None
):
    start = time.monotonic()
    timeout = int(arguments.get("timeout_seconds") or 600)
    if deadline is None:
        deadline = start + timeout

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("transfer_deadline_exceeded")
        return left

    names = arguments["files"]
    if not (0 < len(names) <= MAX_FILES and all(_valid_name(name) for name in names)):
        return _block("invalid_transfer_plan_files")
    if len(set(names)) != len(names):
        return _block("duplicate_transfer_plan_file")
    pins = arguments.get("file_sha256", {})
    if pins.keys() - set(names) or not all(
        re.fullmatch(r"[a-f0-9]{64}", value) for value in pins.values()
    ):
        return _block("invalid_transfer_plan_file_digest")
    page = arguments.get("file_page", {})
    file_offset, file_limit = page.get("offset", 0), page.get("limit", len(names))
    if not 0 <= file_offset < len(names) or not 1 <= file_limit <= MAX_FILES:
        return _block("invalid_transfer_plan_page")
    previous_page = arguments.get("if_page_sha256")
    changes_only = arguments.get("report") == "changes"
    if previous_page is not None and (
        not changes_only
        or not isinstance(previous_page, str)
        or re.fullmatch(r"[a-f0-9]{64}", previous_page) is None
    ):
        return _block("if_page_sha256_requires_changes_report")
    if any(
        arguments.get(key) is not None
        for key in ("expected_sha256", "previous_local_path", "incremental", "expected_outputs")
    ):
        return _block("single_file_options_conflict_with_transfer_plan")
    method = str(arguments.get("method") or "scp").lower()
    if method not in {"scp", "sftp"}:
        return _block("resume_requires_scp_or_sftp")
    target = normalize_remote_target(optional_string(arguments.get("target")))
    source = arguments["remote_path"]
    configured, error = remote_project_root_for_target(target, fallback_root=REMOTE_PROJECT_ROOT)
    allowed_remote = optional_string(arguments.get("remote_root")) or configured
    if error or not allowed_remote:
        return _block(error or "remote_root_not_configured")
    for path, root in ((allowed_remote, configured or allowed_remote), (source, allowed_remote)):
        blocker = remote_read_path_blocker(path, remote_root=root)
        if blocker:
            return _block(blocker)
    try:
        allowed_local = Path(arguments["allowed_local_root"]).expanduser().resolve(strict=True)
        requested = allowed_local / Path(arguments["local_path"]).expanduser()
        destination = requested.resolve()
        if (
            not allowed_local.is_dir()
            or requested.is_symlink()
            or not destination.is_relative_to(allowed_local)
        ):
            return _block("local_destination_outside_allowed_root")
        if arguments.get("create_parents"):
            destination.mkdir(parents=True, exist_ok=True)
        if not destination.is_dir():
            return _block("transfer_plan_destination_directory_required")
    except (OSError, ValueError):
        return _block("invalid_transfer_plan_destination")
    page_end = min(len(names), file_offset + file_limit)
    page_names = names[file_offset:page_end]
    plan_key = hashlib.sha256("\0".join(sorted(page_names)).encode()).hexdigest()
    identity = hashlib.sha256(
        json.dumps(
            [
                target,
                allowed_remote,
                source,
                str(destination),
                names,
                pins,
                arguments.get("collection_identity"),
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    lock = project_file_lock(destination / f".chem-plan-{plan_key}", blocking=False, transient=True)
    try:
        with lock:
            result = _collect(
                page_names,
                target,
                source,
                destination,
                allowed_remote,
                method,
                timeout,
                deadline,
                remaining,
                start,
                process_executor,
                remote_executor,
                changes_only=changes_only,
                file_timeout=arguments.get("file_timeout_seconds"),
                pins=pins,
                batch_small_files=arguments.get("batch_small_files", False),
                range_executor=range_executor if arguments.get("repair_ranges") else None,
            )
            result["plan_sha256"] = identity
            result["file_page"] = {
                "offset": file_offset,
                "count": page_end - file_offset,
                "total": len(names),
                "next_offset": page_end if page_end < len(names) else None,
            }
            if "page_sha256" in result:
                result["page_sha256"] = hashlib.sha256(
                    f"{identity}:{file_offset}:{page_end}:{result['page_sha256']}".encode()
                ).hexdigest()
            if changes_only:
                result.pop("artifacts", None)
            if previous_page is not None:
                unchanged = (
                    previous_page == result.get("page_sha256")
                    and not result.get("parser_inputs")
                    and not result.get("deferred")
                )
                result["not_modified"] = unchanged
                if unchanged:
                    result["failures"] = []
            return result
    except BlockingIOError:
        return {
            "status": "in_progress",
            "next_action": "wait",
            "artifacts": [],
            "can_promote_to_success": False,
        }


def _collect(
    names,
    target,
    source,
    destination,
    allowed_remote,
    method,
    timeout,
    deadline,
    remaining,
    start,
    process_executor,
    remote_executor,
    *,
    changes_only=False,
    file_timeout=None,
    pins,
    batch_small_files=False,
    range_executor=None,
):
    root = resolve_remote_transfer_source(
        target,
        source,
        timeout_seconds=timeout,
        remote_root=allowed_remote,
        scan_descendants=False,
        require_directory=True,
        remaining=remaining,
        process_executor=process_executor,
        remote_executor=remote_executor,
    )
    summary = {
        "bytes_received": 0,
        "source_probe_attempts": root.get("attempts", 0),
        "file_source_recheck_attempts": 0,
        "initial_source_hashes": 0,
        "local_hash_reads": 0,
        "transport_attempts": 0,
        "reused_files": 0,
        "small_file_batches": 0,
        "small_file_response_bytes": 0,
        "range_read_bytes": 0,
    }
    artifacts, failures, deferred = [], [], []
    page_contents = []
    verified_count = 0
    fast_probe = True
    root_path = root.get("path")
    if (
        root["status"] != "completed"
        or not root_path
        or remote_read_path_blocker(root_path, remote_root=allowed_remote)
    ):
        return {
            **_block("transfer_plan_source_resolution_failed"),
            "resolve_result": root,
            "status": root["status"] if root.get("retryable") else "BLOCK",
            "deferred": names,
            "transfer_summary": {**summary, **collection_timing(start, time.monotonic())},
        }

    offset = 0
    while offset < len(names):
        end = offset
        name_bytes = 0
        for name in names[offset : offset + PROBE_BATCH]:
            name_bytes += len(json.dumps(name)) + 2
            if name_bytes > PROBE_MAX_NAMES_BYTES:
                break
            end += 1
        group = names[offset:end]
        snapshots, response = _probe_batch(
            target,
            root_path,
            group,
            remote_executor,
            remaining,
            fast=fast_probe,
        )
        fast_probe = response.get("probe_backend") != "shell"
        summary["source_probe_attempts"] += response["attempts"]
        if snapshots is None:
            failures.append(
                {
                    "phase": "source_probe",
                    "failure_class": response.get("failure_class"),
                    "status": response["status"],
                    "retryable": response.get("retryable", False),
                }
            )
            deferred.extend(names[offset:])
            break
        summary["initial_source_hashes"] += sum(row["status"] == "completed" for row in snapshots)
        inline = {}
        if batch_small_files and fast_probe and file_timeout is None:
            candidates = [
                (name, row)
                for name, row in zip(group, snapshots, strict=True)
                if row["status"] == "completed"
                and row["snapshot_size"] <= INLINE_MAX_FILE
                and row["path"] == posixpath.join(root_path, name)
                and (name not in pins or pins[name] == row["snapshot_sha256"])
                and not (destination / name).exists()
                and (destination / name).parent.is_dir()
                and (destination / name).resolve() == destination / name
            ]
            inline, attempts, wire_bytes = _collect_small_files(
                target,
                root_path,
                destination,
                candidates,
                remote_executor,
                remaining,
            )
            summary["small_file_batches"] += attempts
            summary["small_file_response_bytes"] += wire_bytes
        for index, (name, snapshot) in enumerate(zip(group, snapshots, strict=True), start=offset):
            if time.monotonic() >= deadline and name not in inline:
                if inline:
                    deferred.append(name)
                    continue
                deferred.extend(names[index:])
                break
            local = destination / name
            if name in inline:
                result = inline[name]
            elif local.resolve() != local:
                result = _block("transfer_plan_local_alias")
            elif snapshot["status"] != "completed":
                result = snapshot
            elif name in pins and snapshot["snapshot_sha256"] != pins[name]:
                result = {
                    "status": "blocked",
                    "failure_class": "source_changed",
                    "blockers": ["snapshot_digest_changed"],
                    "expected_sha256": pins[name],
                    "observed_sha256": snapshot["snapshot_sha256"],
                }
            else:
                file_deadline = (
                    min(deadline, time.monotonic() + file_timeout) if file_timeout else deadline
                )

                def remaining_file(file_deadline=file_deadline):
                    left = file_deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("file_transfer_deadline_exceeded")
                    return left

                @cache
                def segments(name=name, snapshot=snapshot, remaining_file=remaining_file):
                    size = snapshot["snapshot_size"]
                    block = max(4 * 1024 * 1024, (size + 127) // 128)
                    replies, _ = _probe_batch(
                        target,
                        root_path,
                        [name],
                        remote_executor,
                        remaining_file,
                        segment_size=block,
                    )
                    if replies and replies[0]["status"] == "completed":
                        observed = replies[0]
                        if all(
                            observed[key] == snapshot[key]
                            for key in ("path", "snapshot_size", "snapshot_sha256")
                        ):
                            return block, observed["segments"]
                    return None

                def repair(
                    stage, snapshot=snapshot, segments=segments, remaining_file=remaining_file
                ):
                    advertised = segments()
                    if advertised is None:
                        return None
                    return _repair_staged_ranges(
                        stage,
                        target,
                        root_path,
                        snapshot,
                        advertised,
                        range_executor,
                        remaining_file,
                    )

                try:
                    result = None
                    if local.is_file():
                        result = _resume_output(
                            target=target,
                            remote_path=snapshot["path"],
                            destination=local,
                            digest=snapshot["snapshot_sha256"],
                            timeout=timeout,
                            method=method,
                            snapshot=snapshot,
                            deadline=file_deadline,
                            process_executor=process_executor,
                            max_bytes=None,
                            reuse_only=True,
                        )
                    if result is None:
                        result = remote_transfer_get(
                            {
                                "target": target,
                                "remote_root": root_path,
                                "remote_path": posixpath.join(root_path, name),
                                "local_path": str(local),
                                "allowed_local_root": str(destination),
                                "method": method,
                                "incremental": True,
                                "create_parents": True,
                                "timeout_seconds": timeout,
                                "_preserve_vasp_runtime_name": True,
                            },
                            process_executor=process_executor,
                            remote_executor=remote_executor,
                            deadline=file_deadline,
                            source_snapshot=snapshot,
                            atomic_only=True,
                            verified_segments=segments,
                            repair_ranges=(
                                repair
                                if range_executor is not None
                                and snapshot["snapshot_size"] >= (4 << 20)
                                and not name.lower().endswith(
                                    (".gz", ".bz2", ".xz", ".zst", ".zip")
                                )
                                else None
                            ),
                        )
                except TimeoutError:
                    result = {
                        "status": "timeout",
                        "failure_class": "timeout",
                        "retryable": True,
                        "next_action": "resume_download",
                    }
                except PermissionError:
                    result = {
                        "status": "blocked",
                        "failure_class": "permission",
                        "retryable": False,
                    }
                except (OSError, ValueError) as exc:
                    result = {
                        "status": "blocked",
                        "failure_class": (
                            "local_storage_exhausted"
                            if getattr(exc, "errno", None) in {errno.ENOSPC, errno.EDQUOT}
                            else "file_io_failed"
                        ),
                        "error": type(exc).__name__,
                    }
            summary["bytes_received"] += result.get("bytes_received") or 0
            summary["range_read_bytes"] += result.get("range_read_bytes") or 0
            summary["transport_attempts"] += result.get("attempts") or 0
            summary["file_source_recheck_attempts"] += result.get("source_recheck_attempts") or 0
            summary["local_hash_reads"] += result.get("local_hash_reads") or 0
            if result["status"] == "completed" and result.get("artifacts"):
                reused = result.get("transfer_status") == "reused"
                summary["reused_files"] += reused
                verified_count += 1
                verified = result["artifacts"][0]
                page_contents.append([name, verified["size"], verified["sha256"]])
                if changes_only and reused:
                    continue
                artifacts.append(
                    {
                        "name": name,
                        **verified,
                        "remote_sha256": result["source_sha256"],
                        "source_change": result.get("source_change", "verified_at_probe"),
                        **{
                            key: result[key]
                            for key in ("snapshot_current", "observed_source_size")
                            if key in result
                        },
                    }
                )
            else:
                failures.append(
                    {
                        "name": name,
                        **{
                            key: result[key]
                            for key in (
                                "status",
                                "failure_class",
                                "blockers",
                                "next_action",
                                "bytes_present",
                                "verified_prefix_bytes",
                                "expected_bytes",
                                "expected_sha256",
                                "observed_sha256",
                                "source_sha256",
                                "local_sha256",
                                "retryable",
                            )
                            if key in result
                        },
                    }
                )
        if deferred:
            if inline and time.monotonic() >= deadline:
                deferred.extend(names[offset + len(group) :])
            break
        offset = end
    summary.update(
        requested_files=len(names),
        verified_files=verified_count,
        **collection_timing(start, time.monotonic()),
    )
    return {
        "status": "partial" if failures or deferred else "completed",
        "artifacts": artifacts,
        "parser_inputs": [
            {
                "logical_name": item["name"],
                "path": item["path"],
                "sha256": item["sha256"],
                "byte_size": item["size"],
                "status": "verified",
            }
            for item in artifacts
        ],
        "failures": failures,
        "deferred": deferred,
        "page_sha256": hashlib.sha256(
            json.dumps(
                [page_contents, failures, deferred],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode()
        ).hexdigest(),
        "transfer_summary": summary,
        "can_promote_to_success": False,
    }
