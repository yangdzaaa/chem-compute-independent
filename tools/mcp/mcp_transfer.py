"""File upload download and checksum operations with injected process ports."""

from __future__ import annotations

import errno
import hashlib
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack, suppress
from pathlib import Path

from chem_mcp_shared import (
    REMOTE_PROJECT_ROOT,
    JsonDict,
    is_remote_sensitive_content_name,
    remote_project_root_for_target,
    remote_read_path_blocker,
)
from mcp_operation_values import (
    local_checksum,
    local_command_path,
    normalize_remote_target,
    optional_string,
    quote_linux,
    quote_linux_args,
    remote_path_under,
)
from mcp_paths import PROJECT_ROOT as PROJECT_ROOT
from mcp_remote_admission import (
    admit_remote_mutation,
    canonical_remote_mutation_command,
    remote_policy_block,
)
from mcp_transfer_paths import (
    _RemoteTransferPutReceipt,
    matches_explicit_source,
    msys_path_if_windows,
    remote_transfer_reference_path,
    remote_transfer_reference_paths,
    resolve_remote_transfer_destination,
    resolve_remote_transfer_source,
    rsync_remote_shell_args,
    rsync_remote_target,
    sftp_batch_path,
    sftp_batch_remote_paths,
)
from mcp_transfer_retry import attempt_read, checked_transfer_receipt


def _execute_remote_transfer_put(
    receipt: _RemoteTransferPutReceipt, *, process_executor
) -> JsonDict:
    stdin_text: str | None = None
    if receipt.method == "scp":
        command = [
            local_command_path("scp"),
            "-r",
            receipt.local_path,
            f"{receipt.target}:{receipt.resolved_remote_path}",
        ]
    elif receipt.method == "sftp":
        command = [local_command_path("sftp"), "-b", "-", receipt.target]
        stdin_text = (
            f"put -r {sftp_batch_path(receipt.local_path)} "
            f"{sftp_batch_path(receipt.resolved_remote_path)}\n"
        )
    elif receipt.method == "rsync":
        command = [
            local_command_path("rsync"),
            "-avz",
            *rsync_remote_shell_args(receipt.target),
            msys_path_if_windows(receipt.local_path),
            f"{rsync_remote_target(receipt.target)}:{receipt.resolved_remote_path}",
        ]
    elif receipt.method == "rclone":
        command = [
            local_command_path("rclone"),
            "copy",
            receipt.local_path,
            f"{receipt.target}:{receipt.resolved_remote_path}",
        ]
    else:
        raise ValueError(f"unsupported transfer put method: {receipt.method}")
    result = process_executor(
        command=command,
        workdir=str(PROJECT_ROOT),
        timeout_seconds=receipt.timeout_seconds,
        expected_outputs=[],
        tool_id=receipt.method,
        env_id="remote-transfer",
        side_effect_level="P4_remote_file_write",
        stdin_text=stdin_text,
        qualification_boundary=(
            "remote transfer result only; not artifact promotion or final scientific success"
        ),
    )
    return {
        **checked_transfer_receipt(result),
        "requested_remote_path": receipt.requested_remote_path,
        "resolved_remote_path": receipt.resolved_remote_path,
        "remote_destination_guard": "PASS",
        "expected_remote_artifacts": list(receipt.expected_artifacts),
        "authorization": receipt.authorization,
    }


def _rollback_download(path: Path, created: os.stat_result, *, directory=False):
    """Remove only our own entry, never a replacement or a nonempty directory."""
    with suppress(OSError):
        if os.path.samestat(created, path.lstat()):
            if directory:
                path.rmdir()
            else:
                path.unlink()


def _copy_new_download_file(source: str, destination: str, *, remaining=lambda: None) -> str:
    """Publish exclusive entries and roll back this copy on failure."""
    with ExitStack() as rollback:
        _publish_download(Path(source), Path(destination), remaining, rollback)
        rollback.pop_all()
    return destination


def _copy_download_bytes(reader, writer, remaining):
    while block := reader.read(1024 * 1024):
        writer.write(block)
        remaining()


def _publish_download(source: Path, destination: Path, remaining, rollback: ExitStack):
    remaining()
    if source.is_symlink():
        raise ValueError("download_symlink_forbidden")
    if source.is_dir():
        destination.mkdir(mode=0o700)
        created = destination.lstat()
        rollback.callback(_rollback_download, destination, created, directory=True)
        for child in source.iterdir():
            _publish_download(child, destination / child.name, remaining, rollback)
    elif source.is_file():
        with source.open("rb") as reader, destination.open("xb") as writer:
            created = os.fstat(writer.fileno())
            rollback.callback(_rollback_download, destination, created)
            _copy_download_bytes(reader, writer, remaining)
    else:
        raise ValueError("invalid_download_file")
    remaining()
    if not os.path.samestat(created, destination.lstat()):
        raise ValueError("download_destination_changed")


def _local_vasp_structure_path(path: Path) -> Path:
    if path.name in {"POSCAR", "CONTCAR"}:
        return path.with_name(f"{path.name}.vasp")
    return path


def _download_lock(destination: Path) -> Path:
    key = hashlib.sha256(os.fsencode(destination.name)).hexdigest()
    return destination.parent / f".chem-download-{key}"


def _existing_download(destination, digest, snapshot, readback):
    size, actual, identity = readback(destination, with_identity=True)
    result = {
        "local_sha256": actual,
        "source_sha256": digest,
        "can_promote_to_success": False,
    }
    if digest != actual or (snapshot and size != snapshot["snapshot_size"]):
        return {
            **result,
            "status": "blocked",
            "blockers": ["local_destination_exists"],
            "failure_class": "destination_conflict",
            "artifacts": [],
        }, identity
    return {
        **result,
        "status": "completed",
        "transfer_status": "reused",
        "bytes_received": 0,
        "bytes_present": size,
        "local_path": str(destination),
        "artifacts": [{"path": str(destination), "size": size, "exists": True, "sha256": actual}],
    }, identity


def _publish_verified_file(
    staged,
    destination,
    size,
    digest,
    readback,
    *,
    atomic_only=False,
    expected_file=None,
    remaining=None,
):
    if destination.parent.resolve(strict=True) != destination.parent:
        raise ValueError("local_destination_parent_changed")
    with staged.open("rb") as source:
        os.fsync(source.fileno())
        verified = os.fstat(source.fileno())
    if remaining is not None:
        remaining()
    identity_keys = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if expected_file is not None and any(
        getattr(verified, key) != getattr(expected_file, key) for key in identity_keys
    ):
        raise ValueError("download_changed_after_readback")
    try:
        os.link(staged, destination)
    except OSError as exc:
        if atomic_only and exc.errno in {errno.EXDEV, errno.ENOTSUP, errno.EPERM, errno.ENOSYS}:
            if os.name == "nt":
                os.rename(staged, destination)
                return
            raise ValueError("atomic_download_publication_unavailable") from exc
        if exc.errno not in {errno.EXDEV, errno.ENOTSUP, errno.EPERM, errno.ENOSYS}:
            raise
    else:
        current = destination.lstat()
        if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) == (
            verified.st_dev,
            verified.st_ino,
            size,
            verified.st_mtime_ns,
        ):
            return
        if (current.st_dev, current.st_ino) == (verified.st_dev, verified.st_ino):
            destination.unlink()
        raise ValueError("download_changed_during_publication")

    owned = None
    try:
        with staged.open("rb") as source, destination.open("xb") as output:
            owned = os.fstat(output.fileno())
            _copy_download_bytes(source, output, remaining or (lambda: None))
            output.flush()
            os.fsync(output.fileno())
        if readback(destination) != (size, digest):
            raise ValueError("download_destination_digest_mismatch")
    except (OSError, ValueError):
        if owned is not None:
            try:
                current = destination.lstat()
                if (current.st_dev, current.st_ino) == (owned.st_dev, owned.st_ino):
                    destination.unlink()
            except FileNotFoundError:
                pass
        raise


def _seed_partial(seed: Path, staged: Path, snapshot: JsonDict, check_budget) -> bool:
    """Copy and hash the prefix in one pass without linking a mutable transport to the original."""
    digest = hashlib.sha256()
    remaining = snapshot["seed_size"]
    with seed.open("rb") as source, staged.open("xb") as output:
        while remaining:
            check_budget()
            chunk = source.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            digest.update(chunk)
            output.write(chunk)
            remaining -= len(chunk)
    if remaining or digest.hexdigest() != snapshot["prefix_sha256"]:
        staged.unlink()
        return False
    return True


def _verified_prefix(path, authoritative, remaining):
    if authoritative is None:
        return 0
    block_size, digests = authoritative
    offset = 0
    with path.open("rb") as stream:
        for expected in digests:
            remaining()
            digest = hashlib.sha256()
            count = 0
            while count < block_size:
                data = stream.read(min(1024 * 1024, block_size - count))
                if not data:
                    return offset
                digest.update(data)
                count += len(data)
                remaining()
            if digest.hexdigest() != expected:
                break
            offset += block_size
    return offset


def _resume_output(
    *,
    target,
    remote_path,
    destination,
    digest,
    timeout,
    process_executor,
    max_bytes,
    method="scp",
    seed=None,
    snapshot=None,
    recheck=None,
    deadline=None,
    atomic_only=False,
    verified_segments=None,
    require_current=False,
    repair_ranges=None,
    reuse_only=False,
):
    """Serialize transfers to this destination and never resume across source revisions."""
    from chem_compute_ops._file_lock import project_file_lock
    from mcp_collection_files import _local_file_identity, _project_facade_readback_file_facts

    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("invalid_output_download_identity")
    key = hashlib.sha256(f"{target}\0{remote_path}\0{destination.name}".encode()).hexdigest()
    directory = destination.parent / f".chem-xml-{key}-{digest}"
    staged = directory / destination.name

    def remaining():
        seconds = timeout if deadline is None else deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("transfer_deadline_exceeded")
        return seconds

    local_hash_reads = 0

    def readback(path, *, with_identity=False):
        nonlocal local_hash_reads
        remaining()
        local_hash_reads += 1
        return _project_facade_readback_file_facts(
            path, remaining=remaining, with_identity=with_identity
        )

    with ExitStack() as locks:
        try:
            locks.enter_context(project_file_lock(_download_lock(destination), blocking=False, transient=True))
        except BlockingIOError:
            progress = None
            with suppress(FileNotFoundError):
                if not directory.is_symlink() and not staged.is_symlink() and staged.is_file():
                    progress = staged.stat().st_size
            return {
                "status": "in_progress",
                "reason": "destination_file_busy",
                "bytes_present": progress,
                "expected_bytes": snapshot["snapshot_size"] if snapshot else None,
                "source_sha256": digest,
                "next_action": "wait",
                "artifacts": [],
                "can_promote_to_success": False,
            }
        if destination.is_symlink():
            raise ValueError("download_symlink_forbidden")
        if destination.exists():
            result, destination_stat = _existing_download(destination, digest, snapshot, readback)
            if (
                result["status"] == "completed"
                and not directory.is_symlink()
                and not staged.is_symlink()
            ):
                with suppress(OSError):
                    stage_stat = staged.lstat()
                    if (stage_stat.st_dev, stage_stat.st_ino) == (
                        destination_stat.st_dev,
                        destination_stat.st_ino,
                    ):
                        staged.unlink()
                        directory.rmdir()
            return {**result, "local_hash_reads": local_hash_reads}
        if reuse_only:
            return None
        older = next(
            (
                path
                for folder in destination.parent.glob(f".chem-xml-{key}-*")
                if re.fullmatch(r"[a-f0-9]{64}", folder.name.removeprefix(f".chem-xml-{key}-"))
                for path in (folder / destination.name,)
                if path.parent != directory
                and not path.parent.is_symlink()
                and not path.is_symlink()
                and path.is_file()
                and path.stat().st_nlink == 1
            ),
            None,
        )
        changed = older is not None
        directory.mkdir(mode=0o700, exist_ok=True)
        if (
            directory.is_symlink()
            or staged.is_symlink()
            or (staged.exists() and (not staged.is_file() or staged.stat().st_nlink != 1))
        ):
            raise ValueError("unsafe_download_checkpoint")
        recovered_prefix = 0
        identity = None
        repaired_bytes = 0
        range_unavailable = False
        if (
            verified_segments
            and older
            and not staged.exists()
            and older.stat().st_size >= 4 * 1024 * 1024
        ):
            advertised = verified_segments()
            keep_suffix = repair_ranges is not None and advertised is not None
            if not keep_suffix:
                recovered_prefix = _verified_prefix(older, advertised, remaining)
            if keep_suffix or recovered_prefix:
                # The range path verifies every retained block of the old revision.
                older.rename(staged)
                if recovered_prefix:
                    with staged.open("r+b") as stream:
                        stream.truncate(recovered_prefix)
                with suppress(OSError):
                    older.parent.rmdir()
        if seed is not None and not staged.exists():
            if not _seed_partial(seed, staged, snapshot, remaining):
                return {
                    "status": "blocked",
                    "blockers": ["snapshot_prefix_mismatch"],
                    "can_promote_to_success": False,
                    "artifacts": [],
                }
            offset, existing = snapshot["seed_size"], snapshot["prefix_sha256"]
        elif snapshot and staged.is_file() and staged.stat().st_size < snapshot["snapshot_size"]:
            # Full verification follows assembly. A shorter file cannot already
            # match the snapshot, so avoid hashing the same prefix twice.
            offset, existing = staged.stat().st_size, None
        else:
            if staged.exists():
                offset, existing, identity = readback(staged, with_identity=True)
            else:
                offset, existing = 0, None
        if repair_ranges is not None and staged.exists() and offset and existing != digest:
            repaired_bytes = repair_ranges(staged)
            if repaired_bytes is not None:
                offset, existing, identity = readback(staged, with_identity=True)
            else:
                range_unavailable = True
        if max_bytes is not None and offset > max_bytes:
            raise ValueError("download_file_too_large")

        reconnecting = False

        def fetch(seconds):
            nonlocal reconnecting
            position = staged.stat().st_size if staged.is_file() else 0
            if reconnecting and position and require_current and recheck is not None:
                # The source may have changed during retry backoff. Never append
                # a new revision to a project's previous snapshot checkpoint.
                current = recheck(snapshot["snapshot_size"])
                if current.get("status") != "completed":
                    return current
                if (
                    current.get("path") != remote_path
                    or current.get("snapshot_size") != snapshot["snapshot_size"]
                    or current.get("prefix_sha256") != digest
                ):
                    return {
                        "status": "blocked",
                        "failure_class": "source_changed",
                        "blockers": ["snapshot_digest_changed"],
                    }
                seconds = remaining()
            reconnecting = True
            command = [local_command_path("scp"), "-C", f"{target}:{remote_path}", str(staged)]
            stdin = None
            if method == "sftp" or position:
                command = [local_command_path("sftp"), "-C", "-b", "-", target]
                action = "reget" if position else "get"
                stdin = f"{action} {sftp_batch_path(remote_path)} {sftp_batch_path(str(staged))}\n"
            return process_executor(
                command=command,
                workdir=str(PROJECT_ROOT),
                timeout_seconds=seconds,
                expected_outputs=[str(staged)],
                tool_id="sftp" if stdin else "scp",
                env_id="remote-transfer",
                side_effect_level="P3_transfer_or_remote",
                stdin_text=stdin,
                qualification_boundary="Transfer only. Requires source checksum verification.",
            )

        started = time.monotonic()
        result = (
            {"status": "completed", "attempts": 0}
            if existing == digest
            else attempt_read(fetch, remaining)
        )
        elapsed = time.monotonic() - started
        if staged.is_symlink() or (staged.is_file() and staged.stat().st_nlink != 1):
            raise ValueError("download_symlink_forbidden")
        size = staged.stat().st_size if staged.is_file() else None
        result.update(
            artifacts=[],
            resume_offset=offset,
            bytes_present=size,
            transfer_seconds=elapsed,
            bytes_received=size - offset if size is not None and size >= offset else None,
            expected_bytes=snapshot["snapshot_size"] if snapshot else None,
            source_sha256=digest,
            other_source_partial=changed,
            staging_path=str(staged),
            can_promote_to_success=False,
        )
        if repaired_bytes:
            result["bytes_received"] = (result.get("bytes_received") or 0) + repaired_bytes
            result["range_read_bytes"] = repaired_bytes
        if recovered_prefix:
            result["verified_prefix_bytes"] = recovered_prefix
        if result.get("status") != "completed":
            if (
                result.get("failure_class") == "transport_failed"
                and size is not None
                and size > offset
            ):
                result.update(
                    status="interrupted", failure_class="incomplete_download", retryable=True
                )
            if result.get("retryable"):
                result["next_action"] = "resume_download"
            return result
        if size is None or (max_bytes is not None and size > max_bytes):
            return {**result, "status": "blocked", "blockers": ["invalid_download_size"]}
        if snapshot and size < snapshot["snapshot_size"]:
            return {
                **result,
                "status": "interrupted",
                "failure_class": "incomplete_download",
                "retryable": True,
                "next_action": "resume_download",
            }
        if snapshot and size > snapshot["snapshot_size"]:
            # SFTP may have crossed the original EOF. Publish at most the
            # observed boundary. Truncate only our private staging inode.
            with staged.open("r+b") as output:
                output.truncate(snapshot["snapshot_size"])
            result["bytes_present"] = snapshot["snapshot_size"]
        started = time.monotonic()
        try:
            if existing == digest and identity is not None:
                actual, verified_file = existing, identity
            else:
                size, actual, verified_file = readback(staged, with_identity=True)
        except TimeoutError:
            return {
                **result,
                "status": "timeout",
                "failure_class": "timeout",
                "retryable": True,
                "next_action": "retry_verification",
            }
        result["local_hash_reads"] = local_hash_reads
        result["checksum_seconds"] = time.monotonic() - started
        if recheck is not None:
            # A reget never sees remotely rewritten bytes below the offset.
            # Recheck that prefix too before publishing the assembled snapshot.
            if deadline is not None and time.monotonic() >= deadline:
                return {
                    **result,
                    "status": "timeout",
                    "failure_class": "timeout",
                    "retryable": True,
                    "next_action": "retry_snapshot_recheck",
                }
            final = recheck(snapshot["snapshot_size"])
            result["source_recheck_attempts"] = final.get("attempts", 0)
            if final.get("status") != "completed" or final.get("path") != remote_path:
                retryable = final.get("retryable", False)
                return {
                    **result,
                    "status": final.get("status") if retryable else "blocked",
                    "failure_class": final.get("failure_class", "source_changed"),
                    "blockers": ["snapshot_recheck_failed"],
                    "retryable": retryable,
                    "next_action": "retry_snapshot_recheck" if retryable else None,
                    "resolve_result": final,
                }
            if (
                final["snapshot_size"] < snapshot["snapshot_size"]
                or final["prefix_sha256"] != digest
            ):
                if actual != digest and repair_ranges is None:
                    staged.unlink()
                    result["staging_path"] = None
                return {
                    **result,
                    "status": "blocked",
                    "blockers": ["snapshot_source_rewritten"],
                    "failure_class": "source_changed",
                    "source_change": "rewritten_or_truncated",
                }
            current = final["snapshot_size"] == snapshot["snapshot_size"]
            if require_current and not current:
                return {
                    **result,
                    "status": "interrupted",
                    "failure_class": "source_changed",
                    "source_change": "appended_during_transfer",
                    "observed_source_size": final["snapshot_size"],
                    "retryable": True,
                    "next_action": "retry_snapshot_probe",
                }
            result.update(
                snapshot_current=current,
                observed_source_size=final["snapshot_size"],
                transfer_status="incremental" if offset else "downloaded",
                source_change="unchanged" if current else "appended_during_transfer",
            )
        if actual != digest or (snapshot and size != snapshot["snapshot_size"]):
            if repair_ranges is not None and not range_unavailable:
                return {
                    **result,
                    "status": "blocked",
                    "failure_class": "checksum_mismatch",
                    "blockers": ["download_digest_changed"],
                    "next_action": "retry_range_repair",
                    "retryable": True,
                }
            prefix = 0
            if verified_segments and size >= 4 * 1024 * 1024:
                prefix = _verified_prefix(staged, verified_segments(), remaining)
            if prefix:
                with staged.open("r+b") as stream:
                    stream.truncate(prefix)
            else:
                staged.unlink()
            return {
                **result,
                "status": "blocked",
                "failure_class": "checksum_mismatch",
                "blockers": ["download_digest_changed"],
                "staging_path": str(staged) if prefix else None,
                "verified_prefix_bytes": prefix,
            }
        if deadline is not None and time.monotonic() >= deadline:
            return {
                **result,
                "status": "timeout",
                "failure_class": "timeout",
                "retryable": True,
                "next_action": "retry_publication",
            }
        try:
            _publish_verified_file(
                staged,
                destination,
                size,
                digest,
                readback,
                atomic_only=atomic_only,
                expected_file=verified_file,
                remaining=remaining,
            )
        except TimeoutError:
            return {
                **result,
                "status": "timeout",
                "failure_class": "timeout",
                "retryable": True,
                "next_action": "retry_publication",
            }
        except FileExistsError:
            return {**result, "status": "blocked", "blockers": ["local_destination_exists"]}
        except (OSError, ValueError) as exc:
            return {
                **result,
                "status": "blocked",
                "failure_class": (
                    "local_storage_exhausted"
                    if getattr(exc, "errno", None) in {errno.ENOSPC, errno.EDQUOT}
                    else "local_publication"
                ),
                "blockers": ["download_publish_failed"],
                "publication_error": type(exc).__name__,
            }
        staged.unlink(missing_ok=atomic_only and os.name == "nt")
        if not any(directory.iterdir()):
            directory.rmdir()
        published = _local_file_identity(destination.lstat())
        if published[:4] != _local_file_identity(verified_file)[:4]:
            published = None
        return {
            **result,
            "local_path": str(destination),
            "staging_path": None,
            "local_sha256": actual,
            **({"destination_identity": published} if published is not None else {}),
            "transfer_status": result.get(
                "transfer_status", "incremental" if offset else "downloaded"
            ),
            "artifacts": [
                {"path": str(destination), "size": size, "exists": True, "sha256": actual}
            ],
        }


def remote_transfer_get(
    arguments: JsonDict,
    *,
    process_executor,
    remote_executor,
    deadline=None,
    source_snapshot=None,
    atomic_only=False,
    verified_segments=None,
    repair_ranges=None,
) -> JsonDict:
    target = normalize_remote_target(optional_string(arguments.get("target")))
    requested_remote_path = str(arguments["remote_path"])
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    if deadline is None:
        deadline = time.monotonic() + timeout_seconds
    # Resolve the namespace from the selected SSH target.  The legacy single
    # root remains an explicit fallback, but a configured target mapping wins.
    configured_root, root_error = remote_project_root_for_target(
        target, fallback_root=REMOTE_PROJECT_ROOT
    )
    transfer_root = optional_string(arguments.get("remote_root")) or configured_root
    if not transfer_root:
        return {
            "status": "BLOCK",
            "failure_class": "remote_read_policy",
            "blockers": [root_error or "remote_root_not_configured"],
            "target": target,
            "requested_remote_path": requested_remote_path,
            "configuration_hint": "Set CHEM_REMOTE_PROJECT_ROOTS for this target or pass remote_root.",
            "can_promote_to_success": False,
        }
    blocker = remote_read_path_blocker(requested_remote_path, remote_root=transfer_root)
    if not blocker and is_remote_sensitive_content_name(requested_remote_path):
        blocker = "remote_sensitive_content_forbidden"
    if blocker:
        return {
            "status": "BLOCK",
            "failure_class": "remote_read_policy",
            "blockers": [blocker],
            "requested_remote_path": requested_remote_path,
            "can_promote_to_success": False,
        }
    allowed_root_value = optional_string(arguments.get("allowed_local_root"))
    if not allowed_root_value:
        return {
            "status": "BLOCK",
            "failure_class": "local_write_policy",
            "blockers": ["allowed_local_root_required"],
            "can_promote_to_success": False,
        }
    try:
        allowed_local_root = Path(allowed_root_value).expanduser().resolve(strict=True)
    except OSError:
        return {
            "status": "BLOCK",
            "failure_class": "local_write_policy",
            "blockers": ["allowed_local_root_invalid"],
            "allowed_local_root": allowed_root_value,
            "can_promote_to_success": False,
        }
    if not allowed_local_root.is_dir():
        return {
            "status": "BLOCK",
            "failure_class": "local_write_policy",
            "blockers": ["allowed_local_root_invalid"],
            "allowed_local_root": str(allowed_local_root),
            "can_promote_to_success": False,
        }
    requested_local_path = Path(str(arguments["local_path"])).expanduser()
    remote_name = posixpath.basename(requested_remote_path.rstrip("/"))
    # Project collection keeps native filenames for engine parsers and recovery.
    # Standalone structure downloads retain their existing viewer extension.
    if (
        remote_name in {"POSCAR", "CONTCAR"}
        and arguments.get("_preserve_vasp_runtime_name") is not True
    ):
        requested_local_path = requested_local_path.with_name(f"{remote_name}.vasp")
    if not requested_local_path.is_absolute():
        requested_local_path = allowed_local_root / requested_local_path
    resume_digest = arguments.get("expected_sha256")
    incremental = arguments.get("incremental") is True or "previous_local_path" in arguments
    if requested_local_path.is_symlink() or (
        requested_local_path.exists()
        and (not (resume_digest or incremental) or not requested_local_path.is_file())
    ):
        return {
            "status": "BLOCK",
            "failure_class": "local_write_policy",
            "blockers": ["local_destination_exists"],
            "can_promote_to_success": False,
        }
    local_path_object = requested_local_path.resolve(strict=False)
    local_parent = local_path_object.parent.resolve(strict=False)
    try:
        local_path_object.relative_to(allowed_local_root)
        local_parent.relative_to(allowed_local_root)
    except ValueError:
        return {
            "status": "BLOCK",
            "failure_class": "local_write_policy",
            "blockers": ["local_destination_outside_allowed_root"],
            "local_path": str(local_path_object),
            "allowed_local_root": str(allowed_local_root),
            "can_promote_to_success": False,
        }
    seed = None
    seed_size = 0
    if "previous_local_path" in arguments:
        seed = allowed_local_root / Path(arguments["previous_local_path"]).expanduser()
        candidate = seed.resolve()
        if (
            seed.is_symlink()
            or not candidate.is_relative_to(allowed_local_root)
            or not candidate.is_file()
            or candidate == local_path_object
        ):
            return {"status": "blocked", "blockers": ["invalid_previous_snapshot"]}
        seed = candidate
        seed_size = seed.stat().st_size

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("transfer_deadline_exceeded")
        return seconds

    def resolve(prefix_bytes=None, *, prefix_only=False):
        return resolve_remote_transfer_source(
            target,
            requested_remote_path,
            timeout_seconds=timeout_seconds,
            remote_root=transfer_root,
            process_executor=process_executor,
            remote_executor=remote_executor,
            remaining=remaining,
            snapshot_prefix_only=prefix_only,
            require_canonical_root=source_snapshot is not None,
            **({"max_file_bytes": arguments["max_bytes"]} if "max_bytes" in arguments else {}),
            **({"snapshot_prefix_bytes": prefix_bytes} if prefix_bytes is not None else {}),
        )

    resolve_result = (source_snapshot or resolve(seed_size if incremental else None)).copy()
    if resolve_result.get("status") != "completed" or not resolve_result.get("path"):
        can_retry = resolve_result.get("retryable", False)
        return {
            "status": resolve_result["status"] if can_retry else "BLOCK",
            "failure_class": resolve_result.get("failure_class", "remote_read_policy"),
            "blockers": ["remote_source_resolution_failed"],
            "requested_remote_path": requested_remote_path,
            "resolve_result": resolve_result,
            "retryable": can_retry,
            "next_action": "retry_snapshot_probe" if can_retry else None,
            "artifacts": [],
            "can_promote_to_success": False,
        }
    remote_path = str(resolve_result["path"])
    blocker = remote_read_path_blocker(remote_path, remote_root=transfer_root)
    if not blocker and is_remote_sensitive_content_name(remote_path):
        blocker = "remote_sensitive_content_forbidden"
    if blocker:
        return {
            "status": "BLOCK",
            "failure_class": "remote_read_policy",
            "blockers": [blocker],
            "requested_remote_path": requested_remote_path,
            "resolved_remote_path": remote_path,
            "can_promote_to_success": False,
        }
    if incremental:
        if seed_size > resolve_result["snapshot_size"]:
            return {
                "status": "blocked",
                "failure_class": "source_changed",
                "source_change": "truncated",
                "blockers": ["snapshot_source_truncated"],
            }
        if resume_digest and resume_digest != resolve_result["snapshot_sha256"]:
            return {
                "status": "blocked",
                "failure_class": "source_changed",
                "blockers": ["snapshot_digest_changed"],
            }
        resume_digest = resolve_result["snapshot_sha256"]
        resolve_result["seed_size"] = seed_size
    method = str(arguments.get("method") or "scp").lower()
    if method not in {"scp", "sftp", "rsync", "rclone"}:
        raise ValueError(f"unsupported transfer get method: {method}")
    if bool(arguments.get("create_parents")):
        local_parent.mkdir(parents=True, exist_ok=True)
    if resume_digest:
        if method not in {"scp", "sftp"}:
            return {"status": "BLOCK", "blockers": ["resume_requires_scp_or_sftp"]}
        try:
            return _resume_output(
                target=target,
                remote_path=remote_path,
                destination=local_path_object,
                digest=resume_digest,
                timeout=timeout_seconds,
                method=method,
                seed=seed,
                snapshot=resolve_result if incremental else None,
                recheck=(lambda size: resolve(size, prefix_only=True)) if incremental else None,
                deadline=deadline,
                max_bytes=arguments.get("max_bytes"),
                process_executor=process_executor,
                atomic_only=atomic_only,
                verified_segments=verified_segments,
                repair_ranges=repair_ranges,
                require_current=arguments.get("_require_current_snapshot") is True,
            )
        except TimeoutError:
            return {
                "status": "timeout",
                "failure_class": "timeout",
                "retryable": True,
                "next_action": "resume_download",
                "artifacts": [],
                "can_promote_to_success": False,
            }
    from chem_compute_ops._file_lock import project_file_lock

    with ExitStack() as locks:
        try:
            locks.enter_context(
                project_file_lock(_download_lock(local_path_object), blocking=False, transient=True)
            )
        except BlockingIOError:
            return {
                "status": "in_progress",
                "reason": "destination_file_busy",
                "next_action": "wait",
                "artifacts": [],
                "can_promote_to_success": False,
            }
        if local_path_object.exists() or local_path_object.is_symlink():
            return {
                "status": "BLOCK",
                "blockers": ["local_destination_exists"],
                "failure_class": "local_write_policy",
                "can_promote_to_success": False,
            }
        return _get_unverified(
            arguments,
            target,
            requested_remote_path,
            remote_path,
            local_path_object,
            allowed_local_root,
            method,
            remaining,
            process_executor,
            timeout_seconds,
        )


def _get_unverified(
    arguments,
    target,
    requested_remote_path,
    remote_path,
    local_path_object,
    allowed_local_root,
    method,
    remaining,
    process_executor,
    timeout_seconds,
):
    local_parent = local_path_object.parent
    final_path = str(local_path_object)
    staging_root = Path(tempfile.mkdtemp(prefix=".chem-download-", dir=local_parent))
    staged_path = staging_root / local_path_object.name
    local_path = str(staged_path)
    stdin_text: str | None = None
    if method == "scp":
        command = [local_command_path("scp"), "-r"]
        if arguments.get("_scp_compress") is True:
            command.append("-C")
        command.extend([f"{target}:{remote_path}", local_path])
    elif method == "sftp":
        command = [local_command_path("sftp"), "-b", "-", target]
        stdin_text = f"get -r {sftp_batch_path(remote_path)} {sftp_batch_path(local_path)}\n"
    elif method == "rsync":
        command = [
            local_command_path("rsync"),
            "-avz",
            *rsync_remote_shell_args(target),
            f"{rsync_remote_target(target)}:{remote_path}",
            msys_path_if_windows(local_path),
        ]
    elif method == "rclone":
        command = [local_command_path("rclone"), "copy", f"{target}:{remote_path}", local_path]
    else:
        raise ValueError(f"unsupported transfer get method: {method}")
    try:
        result = process_executor(
            command=command,
            workdir=str(PROJECT_ROOT),
            timeout_seconds=remaining(),
            expected_outputs=[
                local_path,
                *[str(path) for path in arguments.get("expected_outputs") or []],
            ],
            tool_id=method,
            env_id="remote-transfer",
            side_effect_level="P3_transfer_or_remote",
            stdin_text=stdin_text,
            qualification_boundary="remote transfer result only; not artifact promotion or final scientific success",
        )
    except (subprocess.TimeoutExpired, TimeoutError):
        result = {
            "status": "timeout",
            "blockers": ["download_timeout"],
            "staging_path": str(staged_path),
            "bytes_present": staged_path.stat().st_size if staged_path.is_file() else None,
            "timeout_seconds": timeout_seconds,
            "artifacts": [],
            "can_promote_to_success": False,
        }
    except ConnectionError:
        result = {"status": "interrupted", "failure_class": "temporarily_unavailable",
                  "artifacts": [], "can_promote_to_success": False}
    except OSError as exc:
        result = {"status": "failed", "failure_class": (
            "local_storage_exhausted" if exc.errno in {errno.ENOSPC, errno.EDQUOT} else "transfer_client_error"
        )}
    result = checked_transfer_receipt(result)
    # Process receipts may describe a partial staging path. Only publish the
    # final destination as an artifact after the local copy also succeeds.
    result = {**result, "artifacts": [], "can_promote_to_success": False}
    if result.get("status") == "completed":
        try:
            if "max_bytes" in arguments and (
                not staged_path.is_file() or staged_path.stat().st_size > arguments["max_bytes"]
            ):
                raise ValueError("download_file_too_large")
            if local_path_object.parent.resolve() != local_parent:
                raise ValueError("local_destination_parent_changed")
            _copy_new_download_file(str(staged_path), final_path, remaining=remaining)
        except (OSError, ValueError) as exc:
            failure = "download_publish_failed"
            if isinstance(exc, TimeoutError):
                failure = "timeout"
            elif isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                failure = "local_storage_exhausted"
            return {
                **result,
                "status": "timeout" if failure == "timeout" else "BLOCK",
                "failure_class": failure,
                "blockers": [
                    "local_destination_exists"
                    if isinstance(exc, FileExistsError)
                    else "download_publish_failed"
                ],
                "local_path": final_path,
                "staging_path": str(staging_root),
                "publication_error": type(exc).__name__,
                "can_promote_to_success": False,
            }

        def cleanup_missing_entry(_function, path, error):
            # On ExFAT, deleting a file can also remove its AppleDouble entry
            # after Python 3.12's rmtree has enumerated the directory. Only an
            # already-missing child is harmless; retain other cleanup errors.
            if not isinstance(error, FileNotFoundError) or Path(path) == staging_root:
                raise error

        shutil.rmtree(staging_root, onexc=cleanup_missing_entry)
        result["artifacts"] = [
            {
                "path": final_path,
                "exists": True,
                "size": local_path_object.stat().st_size if local_path_object.is_file() else None,
            }
        ]
    return {
        **result,
        "requested_remote_path": requested_remote_path,
        "resolved_remote_path": remote_path,
        "local_path": final_path,
        "staging_path": str(staging_root) if result.get("status") != "completed" else None,
        "allowed_local_root": str(allowed_local_root),
        "remote_source_guard": "PASS",
        "local_destination_guard": "PASS",
    }


def remote_transfer_put(arguments: JsonDict, *, process_executor, remote_executor) -> JsonDict:
    target = normalize_remote_target(optional_string(arguments.get("target")))
    requested_local_path = Path(str(arguments["local_path"])).expanduser()
    if not requested_local_path.is_absolute():
        requested_local_path = PROJECT_ROOT / requested_local_path
    local_path = str(requested_local_path.resolve())
    requested_remote_path = str(arguments["remote_path"])
    local_name = Path(local_path).name
    remote_name = posixpath.basename(requested_remote_path.rstrip("/"))
    if local_name in {"POSCAR.vasp", "CONTCAR.vasp"}:
        canonical_name = local_name.removesuffix(".vasp")
        if requested_remote_path.endswith("/"):
            requested_remote_path = posixpath.join(requested_remote_path, canonical_name)
        elif remote_name in {local_name, canonical_name}:
            requested_remote_path = posixpath.join(
                posixpath.dirname(requested_remote_path), canonical_name
            )
    method = str(arguments.get("method") or "scp").lower()
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    expected_artifacts = [str(path) for path in arguments.get("expected_outputs") or []]
    resources = dict(arguments.get("resources") or {})
    configured_root, root_error = remote_project_root_for_target(
        target, fallback_root=REMOTE_PROJECT_ROOT
    )
    transfer_root = optional_string(arguments.get("remote_root")) or configured_root
    if not transfer_root:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=root_error or "remote_root_not_configured",
            requested_remote_path=requested_remote_path,
        )
    path_blocker = remote_read_path_blocker(requested_remote_path, remote_root=transfer_root)
    if path_blocker:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=path_blocker,
            requested_remote_path=requested_remote_path,
        )
    candidate = canonical_remote_mutation_command(
        "remote_transfer_put",
        target=target,
        method=method,
        local_path=local_path,
        remote_path=requested_remote_path,
        timeout_seconds=timeout_seconds,
        resources=resources,
        expected_artifacts=expected_artifacts,
    )
    block, _authorization = admit_remote_mutation(
        arguments,
        action="remote_transfer_put",
        command_candidate=candidate,
        target=target,
        remote_paths=[requested_remote_path],
        timeout_seconds=timeout_seconds,
        expected_artifacts=expected_artifacts,
        side_effect_level="P4_remote_file_write",
    )
    if block:
        return block
    resolve_result = resolve_remote_transfer_destination(
        target,
        requested_remote_path,
        timeout_seconds=timeout_seconds,
        remote_root=transfer_root,
        process_executor=process_executor,
        remote_executor=remote_executor,
    )
    if resolve_result.get("status") != "completed" or not resolve_result.get("path"):
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker="remote_destination_resolution_failed",
            requested_remote_path=requested_remote_path,
            resolve_result=resolve_result,
        )
    remote_path = str(resolve_result["path"])
    path_blocker = remote_read_path_blocker(remote_path, remote_root=transfer_root)
    if path_blocker:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=path_blocker,
            requested_remote_path=requested_remote_path,
            resolved_remote_path=remote_path,
        )
    resolved_block, _resolved_authorization = admit_remote_mutation(
        arguments,
        action="remote_transfer_put",
        command_candidate=candidate,
        target=target,
        remote_paths=[remote_path],
        timeout_seconds=timeout_seconds,
        expected_artifacts=expected_artifacts,
        side_effect_level="P4_remote_file_write",
    )
    if resolved_block:
        return resolved_block
    return _execute_remote_transfer_put(
        _RemoteTransferPutReceipt(
            target=target,
            local_path=local_path,
            requested_remote_path=requested_remote_path,
            resolved_remote_path=remote_path,
            method=method,
            timeout_seconds=timeout_seconds,
            expected_artifacts=tuple(expected_artifacts),
            authorization=_resolved_authorization,
        ),
        process_executor=process_executor,
    )


def _upload_workdir(raw_workdir: str | None, source: str | None) -> str | None:
    """Bind the client cwd to the exact command instead of assuming the server cwd."""
    if raw_workdir:
        return str(Path(raw_workdir).expanduser().resolve())
    if source and (path := Path(source).expanduser()).is_absolute():
        return str(path.parent.resolve())
    return None


def _upload_operand(value: str, target: str, workdir: str, remote_root: str | None) -> str:
    remote_path, _ = remote_transfer_reference_path(value, target=target, remote_root=remote_root)
    if remote_path:
        return value
    return str((Path(workdir) / Path(value).expanduser()).resolve())


def remote_rsync(arguments: JsonDict, *, process_executor) -> JsonDict:
    target = normalize_remote_target(optional_string(arguments.get("target")))
    args = [str(arg) for arg in arguments.get("args") or ["-avz"]]
    raw_workdir = optional_string(arguments.get("workdir"))
    raw_source = str(arguments["source"])
    raw_destination = str(arguments["destination"])
    root = optional_string(arguments.get("remote_root"))
    remote_paths, path_blocker = remote_transfer_reference_paths(
        [raw_source, raw_destination], target=target, remote_root=root
    )
    if path_blocker:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=path_blocker,
            source=raw_source,
            destination=raw_destination,
        )
    remote_source_path, _source_blocker = remote_transfer_reference_path(raw_source, target=target, remote_root=root)
    if remote_source_path and is_remote_sensitive_content_name(remote_source_path):
        return remote_policy_block(
            failure_class="remote_read_policy",
            blocker="remote_sensitive_content_forbidden",
            remote_source_path=remote_source_path,
        )
    if remote_source_path:
        return remote_policy_block(
            failure_class="remote_read_policy",
            blocker="generic_remote_read_requires_remote_transfer_get",
            remote_source_path=remote_source_path,
        )

    workdir = _upload_workdir(raw_workdir, raw_source)
    if workdir is None:
        return remote_policy_block(failure_class="local_path_policy", blocker="local_workdir_required")

    source = _upload_operand(raw_source, target, workdir, root)
    destination = _upload_operand(raw_destination, target, workdir, root)
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    expected_artifacts = [str(path) for path in arguments.get("expected_outputs") or []]
    resources = dict(arguments.get("resources") or {})
    candidate = canonical_remote_mutation_command(
        "remote_rsync",
        target=target,
        source=source,
        destination=destination,
        args=args,
        workdir=workdir,
        timeout_seconds=timeout_seconds,
        resources=resources,
        expected_artifacts=expected_artifacts,
    )
    block, _authorization = admit_remote_mutation(
        arguments,
        action="remote_rsync",
        command_candidate=candidate,
        target=target,
        remote_paths=remote_paths,
        timeout_seconds=timeout_seconds,
        expected_artifacts=expected_artifacts,
        side_effect_level="P4_remote_file_write",
    )
    if block:
        return block
    command = [
        local_command_path("rsync"),
        *args,
        msys_path_if_windows(source),
        msys_path_if_windows(destination),
    ]
    return process_executor(
        command=command,
        workdir=workdir,
        timeout_seconds=timeout_seconds,
        expected_outputs=expected_artifacts,
        tool_id="rsync",
        env_id="remote-transfer",
        side_effect_level="P4_remote_file_write",
        qualification_boundary="rsync transfer result only; not artifact promotion or final scientific success",
    )


def remote_sftp_batch(arguments: JsonDict, *, process_executor) -> JsonDict:
    batch_lines = [str(line) for line in arguments["batch_lines"]]
    if not batch_lines:
        raise ValueError("batch_lines must not be empty")
    if any("\n" in line or "\r" in line for line in batch_lines):
        raise ValueError("sftp batch lines must not contain embedded newlines")
    target = normalize_remote_target(optional_string(arguments.get("target")))
    configured_root, root_error = remote_project_root_for_target(
        target,
        fallback_root=REMOTE_PROJECT_ROOT,
    )
    remote_root = optional_string(arguments.get("remote_root")) or configured_root
    if not remote_root:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=root_error or "remote_root_not_configured",
        )
    remote_paths, path_blocker = sftp_batch_remote_paths(batch_lines, remote_root=remote_root)
    if path_blocker:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=path_blocker,
            batch_lines=batch_lines,
        )
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    expected_artifacts = [str(path) for path in arguments.get("expected_outputs") or []]
    resources = dict(arguments.get("resources") or {})
    candidate = canonical_remote_mutation_command(
        "remote_sftp_batch",
        target=target,
        batch_lines=batch_lines,
        timeout_seconds=timeout_seconds,
        resources=resources,
        expected_artifacts=expected_artifacts,
    )
    block, _authorization = admit_remote_mutation(
        arguments,
        action="remote_sftp_batch",
        command_candidate=candidate,
        target=target,
        remote_paths=remote_paths,
        timeout_seconds=timeout_seconds,
        expected_artifacts=expected_artifacts,
        side_effect_level="P4_remote_file_write",
    )
    if block:
        return block
    return process_executor(
        command=[local_command_path("sftp"), "-b", "-", target],
        workdir=str(PROJECT_ROOT),
        timeout_seconds=timeout_seconds,
        expected_outputs=expected_artifacts,
        tool_id="sftp",
        env_id="remote-transfer",
        side_effect_level="P4_remote_file_write",
        stdin_text="\n".join(batch_lines) + "\n",
        qualification_boundary="sftp batch result only; not artifact promotion or final scientific success",
    )


def remote_rclone(arguments: JsonDict, *, process_executor) -> JsonDict:
    target = normalize_remote_target(optional_string(arguments.get("target")))
    subcommand = str(arguments["subcommand"]).lower()
    one_path_commands = {"ls", "lsd", "lsf", "size", "mkdir"}
    two_path_commands = {"copy", "copyto", "sync", "move", "moveto", "check"}
    allowed = one_path_commands | two_path_commands
    if subcommand not in allowed:
        raise ValueError(f"unsupported rclone subcommand: {subcommand}")
    args = [str(arg) for arg in arguments.get("args") or []]
    raw_source = optional_string(arguments.get("source"))
    raw_destination = optional_string(arguments.get("destination"))
    raw_workdir = optional_string(arguments.get("workdir"))
    if subcommand in one_path_commands:
        if not raw_source:
            raise ValueError(f"rclone {subcommand} requires source")
    else:
        if not raw_source or not raw_destination:
            raise ValueError(f"rclone {subcommand} requires source and destination")
    root = optional_string(arguments.get("remote_root"))
    remote_paths, path_blocker = remote_transfer_reference_paths(
        [value for value in [raw_source, raw_destination] if value],
        target=target,
        remote_root=root,
    )
    if path_blocker:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=path_blocker,
            source=raw_source,
            destination=raw_destination,
        )
    if raw_source:
        remote_source_path, _source_blocker = remote_transfer_reference_path(
            raw_source, target=target, remote_root=root
        )
        if remote_source_path and is_remote_sensitive_content_name(remote_source_path):
            return remote_policy_block(
                failure_class="remote_read_policy",
                blocker="remote_sensitive_content_forbidden",
                remote_source_path=remote_source_path,
            )
        if remote_source_path:
            return remote_policy_block(
                failure_class="remote_read_policy",
                blocker="generic_remote_read_requires_remote_transfer_get",
                remote_source_path=remote_source_path,
            )
    workdir = _upload_workdir(raw_workdir, raw_source)
    if workdir is None:
        return remote_policy_block(failure_class="local_path_policy", blocker="local_workdir_required")

    source = _upload_operand(raw_source, target, workdir, root)
    destination = _upload_operand(raw_destination, target, workdir, root) if raw_destination else None
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    expected_artifacts = [str(path) for path in arguments.get("expected_outputs") or []]
    resources = dict(arguments.get("resources") or {})
    candidate = canonical_remote_mutation_command(
        "remote_rclone",
        target=target,
        subcommand=subcommand,
        source=source,
        destination=destination,
        args=args,
        workdir=workdir,
        timeout_seconds=timeout_seconds,
        resources=resources,
        expected_artifacts=expected_artifacts,
    )
    block, _authorization = admit_remote_mutation(
        arguments,
        action="remote_rclone",
        command_candidate=candidate,
        target=target,
        remote_paths=remote_paths,
        timeout_seconds=timeout_seconds,
        expected_artifacts=expected_artifacts,
        side_effect_level="P4_remote_file_write",
    )
    if block:
        return block
    if subcommand in one_path_commands:
        command = [local_command_path("rclone"), subcommand, str(source), *args]
    else:
        command = [local_command_path("rclone"), subcommand, source, destination, *args]
    return process_executor(
        command=command,
        workdir=workdir,
        timeout_seconds=timeout_seconds,
        expected_outputs=expected_artifacts,
        tool_id="rclone",
        env_id="remote-transfer",
        side_effect_level="P4_remote_file_write",
        qualification_boundary="rclone result only; not artifact promotion or final scientific success",
    )


def remote_checksum(arguments: JsonDict, *, process_executor, remote_executor) -> JsonDict:
    location = str(arguments["location"]).lower()
    requested_path = str(arguments["path"])
    algorithm = str(arguments.get("algorithm") or "sha256").lower()
    if algorithm not in {"sha256", "md5"}:
        raise ValueError(f"unsupported checksum algorithm: {algorithm}")
    if location == "local":
        return local_checksum(path=Path(requested_path), algorithm=algorithm)
    if location == "remote":
        target = normalize_remote_target(optional_string(arguments.get("target")))
        configured_root, root_error = remote_project_root_for_target(
            target, fallback_root=REMOTE_PROJECT_ROOT
        )
        checksum_root = optional_string(arguments.get("remote_root")) or configured_root
        if not checksum_root:
            return remote_policy_block(
                failure_class="remote_read_policy",
                blocker=root_error or "remote_root_not_configured",
                requested_remote_path=requested_path,
            )
        blocker = remote_read_path_blocker(requested_path, remote_root=checksum_root)
        if not blocker and is_remote_sensitive_content_name(requested_path):
            blocker = "remote_sensitive_content_forbidden"
        if blocker:
            return remote_policy_block(
                failure_class="remote_read_policy",
                blocker=blocker,
                requested_remote_path=requested_path,
            )
        timeout_seconds = int(arguments.get("timeout_seconds") or 120)
        deadline = arguments.get("_deadline")

        def remaining():
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise TimeoutError("checksum_deadline_exceeded")
            return budget

        resolve_result = resolve_remote_transfer_source(
            target,
            requested_path,
            timeout_seconds=timeout_seconds,
            remote_root=checksum_root,
            process_executor=process_executor,
            remote_executor=remote_executor,
            remaining=remaining if deadline is not None else None,
        )
        if resolve_result.get("status") != "completed" or not resolve_result.get("path"):
            return remote_policy_block(
                failure_class="remote_read_policy",
                blocker="remote_source_resolution_failed",
                requested_remote_path=requested_path,
                resolve_result=resolve_result,
            )
        path = str(resolve_result["path"])
        blocker = remote_read_path_blocker(path, remote_root=checksum_root)
        if not blocker and not matches_explicit_source(requested_path, path, checksum_root):
            blocker = "remote_checksum_path_mismatch"
        if not blocker and is_remote_sensitive_content_name(path):
            blocker = "remote_sensitive_content_forbidden"
        if blocker:
            return remote_policy_block(
                failure_class="remote_read_policy",
                blocker=blocker,
                requested_remote_path=requested_path,
                resolved_remote_path=path,
            )
        command = "sha256sum" if algorithm == "sha256" else "md5sum"

        def checksum(budget):
            return remote_executor(
                target=target,
                remote_command=quote_linux_args([command, path]),
                timeout_seconds=budget,
                expected_outputs=[],
                tool_id=command,
                side_effect_level="P3_remote_read",
            )

        result = checked_transfer_receipt(
            attempt_read(checksum, remaining) if deadline is not None else checksum(timeout_seconds),
            require_full_output=True,
        )
        if result["status"] == "completed":
            length = 64 if algorithm == "sha256" else 32
            row = str(result.get("stdout") or "").removesuffix("\n")
            if not re.fullmatch(rf"[a-fA-F0-9]{{{length}}}[ \t]+\*?{re.escape(path)}", row):
                result = {**result, "status": "failed", "failure_class": "invalid_checksum_output",
                          "blockers": ["remote_checksum_unverified"], "can_promote_to_success": False}
        return {
            **result,
            "requested_remote_path": requested_path,
            "resolved_remote_path": path,
            "remote_source_guard": "PASS",
        }
    raise ValueError("location must be local or remote")


def remote_pack(arguments: JsonDict, *, process_executor, remote_executor) -> JsonDict:
    paths = [str(path) for path in arguments["paths"]]
    if not paths:
        raise ValueError("paths must not be empty")
    target = normalize_remote_target(optional_string(arguments.get("target")))
    configured_root, root_error = remote_project_root_for_target(
        target,
        fallback_root=REMOTE_PROJECT_ROOT,
    )
    remote_root = optional_string(arguments.get("remote_root")) or configured_root
    if not remote_root:
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker=root_error or "remote_root_not_configured",
        )
    archive_path = str(arguments["archive_path"])
    workdir = optional_string(arguments.get("workdir"))
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    resources = dict(arguments.get("resources") or {})
    expected_artifacts = [str(path) for path in arguments.get("expected_outputs") or []]
    if not expected_artifacts:
        expected_artifacts = [posixpath.basename(archive_path)]

    def requested_absolute_path(path: str) -> str:
        if path.startswith("/"):
            return posixpath.normpath(path)
        if not workdir:
            raise ValueError("remote_pack relative paths require workdir")
        return posixpath.normpath(posixpath.join(workdir, path))

    requested_workdir = posixpath.normpath(workdir) if workdir else None
    requested_archive_path = requested_absolute_path(archive_path)
    requested_source_paths = [requested_absolute_path(path) for path in paths]
    sensitive_source = next(
        (path for path in requested_source_paths if is_remote_sensitive_content_name(path)),
        None,
    )
    if sensitive_source:
        return remote_policy_block(
            failure_class="remote_read_policy",
            blocker="remote_sensitive_content_forbidden",
            requested_remote_path=sensitive_source,
        )
    requested_remote_paths = [
        path
        for path in [requested_workdir, requested_archive_path, *requested_source_paths]
        if path
    ]
    for remote_path in requested_remote_paths:
        if blocker := remote_read_path_blocker(remote_path, remote_root=remote_root):
            return remote_policy_block(
                failure_class="remote_path_policy",
                blocker=blocker,
                requested_remote_path=remote_path,
            )
    candidate = canonical_remote_mutation_command(
        "remote_pack",
        target=target,
        archive_path=archive_path,
        paths=paths,
        workdir=workdir,
        timeout_seconds=timeout_seconds,
        resources=resources,
        expected_artifacts=expected_artifacts,
    )
    block, _authorization = admit_remote_mutation(
        arguments,
        action="remote_pack",
        command_candidate=candidate,
        target=target,
        remote_paths=requested_remote_paths,
        timeout_seconds=timeout_seconds,
        expected_artifacts=expected_artifacts,
        side_effect_level="P4_remote_file_write",
    )
    if block:
        return block
    resolved_workdir: str | None = None
    if requested_workdir:
        workdir_result = resolve_remote_transfer_source(
            target,
            requested_workdir,
            timeout_seconds=timeout_seconds,
            remote_root=remote_root,
            scan_descendants=False,
            process_executor=process_executor,
            remote_executor=remote_executor,
        )
        if workdir_result.get("status") != "completed" or not workdir_result.get("path"):
            return remote_policy_block(
                failure_class="remote_path_policy",
                blocker="remote_workdir_resolution_failed",
                requested_remote_path=requested_workdir,
                resolve_result=workdir_result,
            )
        resolved_workdir = str(workdir_result["path"])
    archive_result = resolve_remote_transfer_destination(
        target,
        requested_archive_path,
        timeout_seconds=timeout_seconds,
        remote_root=remote_root,
        process_executor=process_executor,
        remote_executor=remote_executor,
    )
    if archive_result.get("status") != "completed" or not archive_result.get("path"):
        return remote_policy_block(
            failure_class="remote_path_policy",
            blocker="remote_destination_resolution_failed",
            requested_remote_path=requested_archive_path,
            resolve_result=archive_result,
        )
    resolved_archive_path = str(archive_result["path"])
    resolved_source_paths: list[str] = []
    for requested_source_path in requested_source_paths:
        source_result = resolve_remote_transfer_source(
            target,
            requested_source_path,
            timeout_seconds=timeout_seconds,
            remote_root=remote_root,
            process_executor=process_executor,
            remote_executor=remote_executor,
        )
        if source_result.get("status") != "completed" or not source_result.get("path"):
            return remote_policy_block(
                failure_class="remote_path_policy",
                blocker="remote_source_resolution_failed",
                requested_remote_path=requested_source_path,
                resolve_result=source_result,
            )
        resolved_source_paths.append(str(source_result["path"]))
    resolved_remote_paths = [
        path for path in [resolved_workdir, resolved_archive_path, *resolved_source_paths] if path
    ]
    for remote_path in resolved_remote_paths:
        if blocker := remote_read_path_blocker(remote_path, remote_root=remote_root):
            return remote_policy_block(
                failure_class="remote_path_policy",
                blocker=blocker,
                requested_archive_path=requested_archive_path,
                resolved_archive_path=resolved_archive_path,
                resolved_remote_path=remote_path,
            )
    resolved_block, _resolved_authorization = admit_remote_mutation(
        arguments,
        action="remote_pack",
        command_candidate=candidate,
        target=target,
        remote_paths=resolved_remote_paths,
        timeout_seconds=timeout_seconds,
        expected_artifacts=expected_artifacts,
        side_effect_level="P4_remote_file_write",
    )
    if resolved_block:
        return resolved_block
    if any(
        not matches_explicit_source(requested, resolved, arguments.get("remote_root"))
        for requested, resolved in zip(requested_remote_paths, resolved_remote_paths, strict=True)
    ):
        return remote_policy_block(
            failure_class="remote_path_policy", blocker="remote_pack_path_mismatch",
            resolved_paths=resolved_remote_paths,
        )
    lines = ["set -euo pipefail", "umask 077", "set -C"]
    command_paths = resolved_source_paths
    if resolved_workdir:
        if any(not remote_path_under(path, resolved_workdir) for path in resolved_source_paths):
            return remote_policy_block(
                failure_class="remote_path_policy",
                blocker="remote_pack_source_outside_workdir",
                resolved_workdir=resolved_workdir,
                resolved_source_paths=resolved_source_paths,
            )
        command_paths = [
            posixpath.relpath(path, resolved_workdir) for path in resolved_source_paths
        ]
        lines.append(f"cd {quote_linux(resolved_workdir)}")
    # Reuse a byte-identical archive after a lost download. Never truncate an
    # existing output, even if another collector created it after resolution.
    stream = quote_linux_args(["tar", "-czf", "-", "--", *command_paths])
    lines.extend([
        f"archive={quote_linux(resolved_archive_path)}",
        'test ! -L "$archive" || exit 73',
        'if [ -e "$archive" ]; then',
        '  test -f "$archive" || exit 73',
        f'  {stream} | cmp -s - "$archive" || exit 73',
        "else",
        f'  {stream} > "$archive"',
        "fi",
        'test -f "$archive" && test ! -L "$archive"',
    ])
    result = remote_executor(
        target=target,
        remote_command="bash -lc " + quote_linux("\n".join(lines)),
        timeout_seconds=timeout_seconds,
        expected_outputs=[],
        tool_id="tar",
        side_effect_level="P4_remote_file_write",
    )
    result = checked_transfer_receipt(result, require_full_output=True)
    if result.get("exit_code") == 73:
        result = {**result, "blockers": ["remote_archive_conflict"]}
    return {
        **result,
        "requested_archive_path": archive_path,
        "resolved_archive_path": resolved_archive_path,
        "resolved_source_paths": resolved_source_paths,
        "remote_destination_guard": "PASS",
        **({"authorization": _authorization} if _authorization else {}),
    }
