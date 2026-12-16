"""Budgeted collection of explicit file lists through the verified downloader."""

import hashlib
import json
import posixpath
import re
import time
from pathlib import Path, PurePosixPath

from chem_compute_ops._file_lock import project_file_lock
from chem_mcp_shared import (
    REMOTE_PROJECT_ROOT,
    is_remote_sensitive_content_name,
    remote_project_root_for_target,
    remote_read_path_blocker,
)
from mcp_operation_values import normalize_remote_target, optional_string, quote_linux
from mcp_transfer import remote_transfer_get
from mcp_transfer_paths import (
    guarded_transfer_source_script,
    resolve_remote_transfer_source,
    transfer_source_result,
)
from mcp_transfer_probe import batch_probe_command
from mcp_transfer_retry import attempt_read, read_failure

MAX_FILES = 4096
PROBE_BATCH = 96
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
    replies = []
    start = 0
    for index, frame in enumerate(_FRAME.finditer(output)):
        if index >= len(names) or int(frame[1]) != index:
            break
        section = output[start : frame.start()].strip()
        start = frame.end()
        if frame[2] == "0":
            replies.append(
                transfer_source_result({"status": "completed", "stdout": section}, snapshot=True)
            )
        else:
            replies.append(
                {"status": "blocked", "failure_class": read_failure({"stderr": section})}
            )
    if len(replies) != len(names) or output[start:].strip():
        return None, {**result, "status": "blocked", "failure_class": "invalid_plan_probe"}
    return replies, result


def _probe_batch(target, root, names, remote_executor, remaining, *, segment_size=0, fast=True):
    if fast:
        result = attempt_read(
            lambda timeout: remote_executor(
                target=target,
                remote_command=batch_probe_command(root, names, segment_size),
                timeout_seconds=timeout,
                expected_outputs=[],
                tool_id="remote-transfer-source-guard",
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
                for line in result.get("stdout", "").splitlines():
                    if not line.startswith("chem_transfer "):
                        continue
                    index, row = json.loads(line.removeprefix("chem_transfer "))
                    if index != len(replies) or index >= len(names):
                        raise ValueError
                    if len(row) == 1:
                        replies.append({"status": "blocked", "failure_class": row[0]})
                        continue
                    size, digest, alias, *segments = row
                    if (
                        type(size) is not int
                        or size < 0
                        or not re.fullmatch(r"[a-f0-9]{64}", digest)
                    ):
                        raise ValueError
                    path = posixpath.join(root, alias or names[index])
                    if not _valid_name(alias or names[index]) or remote_read_path_blocker(
                        path, remote_root=root
                    ):
                        raise ValueError
                    if segment_size and (
                        len(segments) != 1
                        or len(segments[0]) != (size + segment_size - 1) // segment_size
                        or not all(re.fullmatch(r"[a-f0-9]{64}", value) for value in segments[0])
                    ):
                        raise ValueError
                    replies.append(
                        {
                            "status": "completed",
                            "path": path,
                            "snapshot_size": size,
                            "snapshot_sha256": digest,
                            **({"segments": segments[0]} if segments else {}),
                        }
                    )
                if len(replies) != len(names):
                    raise ValueError
            except (TypeError, ValueError, IndexError):
                return None, {**result, "status": "blocked", "failure_class": "invalid_plan_probe"}
            return replies, result
        if segment_size:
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


def collect_transfer_plan(arguments, *, process_executor, remote_executor):
    start = time.monotonic()
    timeout = int(arguments.get("timeout_seconds") or 600)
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
    plan_key = hashlib.sha256("\0".join(sorted(names)).encode()).hexdigest()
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
    page_end = min(len(names), file_offset + file_limit)
    lock = project_file_lock(destination / f".chem-plan-{plan_key}", blocking=False)
    try:
        with lock:
            result = _collect(
                names[file_offset:page_end],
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
                changes_only=arguments.get("report") == "changes",
                file_timeout=arguments.get("file_timeout_seconds"),
                pins=pins,
            )
            result["plan_sha256"] = identity
            result["file_page"] = {
                "offset": file_offset,
                "count": page_end - file_offset,
                "total": len(names),
                "next_offset": page_end if page_end < len(names) else None,
            }
            if arguments.get("report") == "changes":
                result.pop("artifacts", None)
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
            "transfer_summary": summary,
        }

    for offset in range(0, len(names), PROBE_BATCH):
        group = names[offset : offset + PROBE_BATCH]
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
        for index, (name, snapshot) in enumerate(zip(group, snapshots, strict=True), start=offset):
            if time.monotonic() >= deadline:
                deferred.extend(names[index:])
                break
            local = destination / name
            if local.resolve() != local:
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

                try:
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
                    )
                except (OSError, ValueError) as exc:
                    result = {
                        "status": "blocked",
                        "failure_class": "file_io_failed",
                        "error": type(exc).__name__,
                    }
            summary["bytes_received"] += result.get("bytes_received") or 0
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
                                "retryable",
                            )
                            if key in result
                        },
                    }
                )
                if result.get("failure_class") == "temporarily_unavailable" and not result.get(
                    "bytes_received"
                ):
                    deferred.extend(names[index + 1 :])
                    break
        if deferred:
            break
    summary.update(
        requested_files=len(names),
        verified_files=verified_count,
        elapsed_seconds=time.monotonic() - start,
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
                [page_contents, [row.get("name") for row in failures], deferred],
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode()
        ).hexdigest(),
        "transfer_summary": summary,
        "can_promote_to_success": False,
    }
