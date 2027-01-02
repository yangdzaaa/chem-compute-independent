"""Collect VASP artifacts through existing transfer ports and verify original byte identities."""

from __future__ import annotations

import posixpath
import re
import time
from pathlib import Path

from chem_compute_core.collection_source_attestation import RemoteCollectionObservationV1
from chem_compute_ops.output_identity import verify_collection_file_claims
from chem_compute_ops.project_authorization import assert_no_reparse_path
from chem_mcp_shared import JsonDict, is_remote_sensitive_content_name, remote_read_path_blocker
from mcp_collection_files import (
    _project_collection_transfer_summary,
    _project_facade_readback_file_facts,
    _project_reuse_collected_file,
    _verified_download_for_collection,
)
from mcp_operation_values import invalid_remote_artifact_pattern as invalid_remote_artifact_pattern
from mcp_operation_values import normalize_remote_target as normalize_remote_target
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import remote_path_under as remote_path_under
from mcp_project_context import _project_facade_result_payload as _project_facade_result_payload
from mcp_transfer_timing import collection_timing
from pydantic import ValidationError


def _project_facade_preflight_vasp_submission_collection(
    submission_output: object,
    *,
    project_root: Path,
    task_id: str,
    workdir: Path,
    requested_target: str | None,
    requested_remote_workdir: str | None,
    project_task_record: JsonDict | None,
) -> tuple[str, str]:
    """Bind a facade-selected original collection to the signed submission source."""

    from servers.vasp_submission_outputs import SubmissionOutputsRequest
    from vasp_submission_factory import build_vasp_submission_output_source

    request = SubmissionOutputsRequest.model_validate(submission_output)
    if request.operation != "collect" or request.parse_source != "remote":
        raise ValueError("project collection requires the original remote collect operation")
    source = build_vasp_submission_output_source(request.submission)
    source_project = source.project_root
    if source_project is None or source_project.resolve(strict=True) != project_root.resolve(
        strict=True
    ):
        raise ValueError("original VASP submission belongs to a different project")
    source_workdir = Path(request.submission.submission_locator).resolve(strict=True)
    if source_workdir != workdir.resolve(strict=True):
        raise ValueError("original VASP submission belongs to a different project task directory")
    native = source.submission.runner_result
    if native is None or native.run_handle is None:
        raise ValueError("original VASP submission run identity is unavailable")
    handle = native.run_handle
    if (
        not handle.task_id
        or source.submission.saga.task_key != handle.task_id
        or handle.remote_execution_binding is None
        or not handle.external_id
    ):
        raise ValueError("original VASP submission run identity is inconsistent")
    binding = handle.remote_execution_binding
    target = normalize_remote_target(binding.transport_target)
    remote_workdir = binding.remote_workdir
    if requested_target is not None and normalize_remote_target(requested_target) != target:
        raise ValueError("requested target does not match the original VASP submission")
    if requested_remote_workdir is not None and requested_remote_workdir != remote_workdir:
        raise ValueError("requested remote workdir does not match the original VASP submission")
    if not isinstance(project_task_record, dict):
        raise ValueError("current project task record is unavailable")
    if project_task_record.get("submission_uncertain") is True:
        raise ValueError("current project submission result is uncertain")
    task_context = project_task_record.get("context")
    task_workdir = task_context.get("workdir") if isinstance(task_context, dict) else None
    task_target = task_context.get("target") if isinstance(task_context, dict) else None
    task_remote_workdir = (
        task_context.get("remote_workdir") if isinstance(task_context, dict) else None
    )
    task_job_ids = project_task_record.get("job_ids")
    if not isinstance(task_context, dict):
        raise ValueError("current project task context is unavailable")
    if (
        project_task_record.get("project_root") != str(project_root.resolve(strict=True))
        or project_task_record.get("task_id") != task_id
        or task_context.get("engine") != "vasp"
    ):
        raise ValueError("current project task identity does not match the original submission")
    if (
        not isinstance(task_workdir, str)
        or not isinstance(task_target, str)
        or Path(task_workdir).resolve(strict=True) != source_workdir
        or normalize_remote_target(task_target) != target
        or task_remote_workdir != remote_workdir
        or not isinstance(task_job_ids, list)
        or handle.external_id not in task_job_ids
    ):
        raise ValueError("current project task record does not bind the original VASP run")
    return target, remote_workdir


def _project_facade_collect_vasp_outputs(
    delegated: JsonDict,
    *,
    project_root: Path,
    local_dir: Path,
    remote_workdir: str,
    expected_artifacts: list[str],
    target: str | None = None,
    create_observation: bool = False,
    expected_partial_sha256: JsonDict | None = None,
) -> tuple[JsonDict, list[str]]:
    result = _project_facade_result_payload(delegated)
    blockers: list[str] = []
    delegated_blockers = delegated.get("blockers")
    if isinstance(delegated_blockers, list):
        blockers.extend(str(item) for item in delegated_blockers)
    result_blockers = result.get("blockers")
    if isinstance(result_blockers, list):
        blockers.extend(str(item) for item in result_blockers)
    if delegated.get("call_status") not in {None, "ok"}:
        blockers.append("vasp_output_collection_failed")
    result_status = str(result.get("status") or delegated.get("result_status") or "").lower()
    if result_status in {"block", "blocked", "error", "failed"}:
        blockers.append("vasp_output_collection_failed")
    artifacts = result.get("artifacts")
    if not isinstance(artifacts, list):
        manifest = result.get("artifact_manifest")
        artifacts = manifest.get("present") if isinstance(manifest, dict) else []
    collected: list[JsonDict] = []
    expected = set(expected_artifacts)
    if set(expected_partial_sha256 or {}) - expected:
        blockers.append("collection_partial_scope_mismatch")
    seen: set[str] = set()
    for item in artifacts if isinstance(artifacts, list) else []:
        if not isinstance(item, dict):
            blockers.append("vasp_artifact_manifest_invalid")
            continue
        name = optional_string(item.get("name"))
        if not name or name not in expected or invalid_remote_artifact_pattern(name):
            blockers.append("vasp_artifact_not_declared")
            continue
        if name in seen:
            blockers.append("output_manifest_name_invalid")
            continue
        seen.add(name)
        raw_path = optional_string(item.get("local_path")) or optional_string(item.get("path"))
        if not raw_path:
            blockers.append("output_manifest_path_missing")
            continue
        try:
            assert_no_reparse_path(project_root, Path(raw_path))
            path = Path(raw_path).resolve(strict=False)
        except (ValueError, OSError, RuntimeError):
            blockers.append("vasp_artifact_readback_failed")
            continue
        if not path.is_relative_to(local_dir) or not path.is_relative_to(project_root):
            blockers.append("vasp_artifact_outside_project")
            continue
        if not path.exists():
            continue
        try:
            byte_size, local_sha256 = _project_facade_readback_file_facts(path)
        except (OSError, ValueError):
            blockers.append("vasp_artifact_readback_failed")
            continue
        try:
            verify_collection_file_claims(
                item, project_root=project_root, local_dir=local_dir, remote_workdir=remote_workdir,
                sha256=local_sha256, size=byte_size,
            )
        except ValueError as exc:
            blockers.append(str(exc))
            if str(exc) == "output_manifest_hash_mismatch":
                blockers.append("vasp_artifact_hash_mismatch")
            elif str(exc) == "output_manifest_size_mismatch":
                blockers.append("vasp_artifact_size_mismatch")
            continue
        if expected_partial_sha256 and name in expected_partial_sha256 and expected_partial_sha256[name] != local_sha256:
            blockers.append("collection_partial_changed:" + name)
            continue
        remote_sha256 = optional_string(item.get("remote_sha256"))
        collected.append(
            {
                "name": name,
                "local_path": str(path),
                "remote_path": posixpath.join(remote_workdir, name),
                "local_sha256": local_sha256,
                "remote_sha256": remote_sha256,
                "size": byte_size,
            }
        )
    if not collected and not blockers:
        blockers.append("vasp_outputs_missing_after_collection")
    observation: JsonDict | None = None
    collected_names = [item["name"] for item in collected]
    if create_observation and not blockers:
        if (
            len(collected_names) != len(expected_artifacts)
            or len(set(collected_names)) != len(collected_names)
            or set(collected_names) != set(expected_artifacts)
        ):
            blockers.append("vasp_collection_artifact_set_mismatch")
        elif any(
            not item["remote_sha256"]
            or re.fullmatch(r"[0-9a-f]{64}", str(item["remote_sha256"])) is None
            for item in collected
        ):
            blockers.append("vasp_collection_remote_hash_missing")
        else:
            try:
                observation = RemoteCollectionObservationV1.issue(
                    engine="vasp",
                    target=normalize_remote_target(target),
                    resolved_remote_workdir=optional_string(result.get("remote_workdir"))
                    or remote_workdir,
                    requested_artifacts=[
                        {"name": name, "role": "raw_output"} for name in expected_artifacts
                    ],
                    artifacts=[
                        {
                            "name": item["name"],
                            "role": "raw_output",
                            "byte_size": item["size"],
                            "local_sha256": item["local_sha256"],
                            "remote_sha256": item["remote_sha256"],
                        }
                        for item in collected
                    ],
                ).model_dump(mode="json")
            except (TypeError, ValueError, ValidationError):
                blockers.append("vasp_collection_observation_invalid")
    summary = result.get("transfer_summary")
    written = (
        bool(summary.get("transferred_files"))
        if isinstance(summary, dict) and "transferred_files" in summary
        else bool(collected and delegated.get("side_effects_executed"))
    )
    collection = {
        "collection_status": "completed" if not blockers else "failed",
        "files_written": written,
        "expected": expected_artifacts,
        "missing": sorted(expected - set(collected_names)),
        "artifacts": collected,
        "local_dir": str(local_dir),
        "remote_workdir": remote_workdir,
        "hash_verification": "sha256",
    }
    if create_observation:
        # Failure to collect is not an observation of remote absence. Keep
        # incomplete readback and even unattempted files out of "missing".
        unseen = expected.difference(collected_names)
        missing = unseen.intersection(result.get("confirmed_missing") or [])
        collection.update(missing=sorted(missing), unverified=sorted(unseen - missing))
        # A reused non-empty file also receives zero bytes. Only verified
        # readback size distinguishes an empty source from a transfer issue.
        empty = sorted(item["name"] for item in collected if item["size"] == 0)
        if empty:
            collection["empty"] = empty
    if create_observation and result.get("collection_strategy") == "per_file_remote_transfer":
        # The combined collect+parse path drops delegated command details.
        # Keep transfer progress separately from the verified artifact set.
        attempts = {item["name"]: item for item in result["transfers"]}
        files = {item["name"]: item for item in artifacts}
        verified = {item["name"] for item in collected}
        progress = []
        for name in expected_artifacts:
            item = files.get(name, {})
            if name in attempts:
                transfer = attempts[name]
                row = {key: transfer[key] for key in (
                    "status", "transfer_status", "failure_class", "retryable", "next_action",
                    "bytes_received", "bytes_present", "resume_offset", "expected_bytes",
                    "other_source_partial", "source_sha256", "attempts", "transfer_seconds",
                ) if key in transfer}
            elif item.get("transfer_status") == "reused":
                row = {"status": "reused", "bytes_present": item["size"], "bytes_received": 0,
                       "source_sha256": item["remote_sha256"]}
            else:
                row = {"status": "deferred" if name in result["deferred"] else "blocked", "bytes_received": 0}
            if name in empty:
                row.update(empty=True, next_action="check_remote_output")
            elif name in missing:
                row.update(status="missing", next_action="check_remote_output")
            elif f"remote_artifact_resolution_timeout:{name}" in blockers:
                row.update(status="timeout", retryable=True, next_action="retry_collection")
            progress.append({"name": name, "verified": name in verified, **row})
        collection.update(transfers=progress, transfer_summary={
            **summary, "verified_bytes": sum(item["size"] for item in collected),
        })
    if observation is not None and not blockers:
        collection["collection_observation"] = observation
    return collection, sorted(set(blockers))


def _project_facade_collect_vasp_read_only_outputs(
    *,
    arguments: JsonDict,
    project_root: Path,
    local_dir: Path,
    remote_workdir: str,
    expected_artifacts: list[str],
    checksum_tool,
    download,
    resolve_source,
) -> JsonDict:
    """Read declared VASP outputs one file at a time without remote writes."""

    target = optional_string(arguments.get("target"))
    timeout_seconds = int(arguments.get("timeout_seconds") or 600)
    started = time.monotonic()
    deadline = started + timeout_seconds

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("vasp_collection_deadline_exceeded")
        return left

    remote_root = optional_string(arguments.get("remote_root"))
    try:
        for name in expected_artifacts:
            assert_no_reparse_path(project_root, local_dir / name)
    except (ValueError, OSError, RuntimeError):
        return {
            "status": "blocked",
            "result": {"status": "blocked", "blockers": ["collection_existing_file_unsafe:" + name]},
            "side_effects_executed": False,
            "mutating_side_effects_executed": False,
        }
    if remote_root and (
        blocker := remote_read_path_blocker(remote_workdir, remote_root=remote_root)
    ):
        return {
            "status": "blocked",
            "result": {"status": "blocked", "blockers": [blocker]},
            "side_effects_executed": False,
            "mutating_side_effects_executed": False,
        }
    resolved_workdir_result = resolve_source(
        target,
        remote_workdir,
        timeout_seconds=timeout_seconds,
        remote_root=remote_root,
        scan_descendants=False,
        remaining=remaining,
    )
    if resolved_workdir_result.get("status") != "completed" or not resolved_workdir_result.get(
        "path"
    ):
        return {
            "status": "blocked",
            "result": {
                "status": "blocked",
                "blockers": ["remote_workdir_resolution_failed"],
                "resolve_result": resolved_workdir_result,
            },
            "side_effects_executed": False,
            "mutating_side_effects_executed": False,
        }
    resolved_workdir = str(resolved_workdir_result["path"])
    local_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[JsonDict] = []
    blockers: list[str] = []
    transfer_results: list[JsonDict] = []
    deferred = []
    confirmed_missing = []

    for index, name in enumerate(expected_artifacts):
        if time.monotonic() >= deadline:
            deferred = expected_artifacts[index:]
            blockers.append("vasp_collection_deadline_exceeded")
            break
        remote_path = posixpath.join(remote_workdir, name)
        try:
            resolved_result = resolve_source(
                target,
                remote_path,
                timeout_seconds=timeout_seconds,
                remote_root=remote_root,
                remaining=remaining,
            )
        except TimeoutError:
            blockers.append(f"remote_artifact_resolution_timeout:{name}")
            deferred = expected_artifacts[index:]
            break
        if resolved_result.get("status") != "completed" or not resolved_result.get("path"):
            if (resolved_result.get("status") == "timeout" or resolved_result.get("timed_out")
                    or resolved_result.get("failure_class") == "timeout"):
                blockers.append(f"remote_artifact_resolution_timeout:{name}")
            elif (resolved_result.get("status") == "failed"
                  and resolved_result.get("failure_class") in (None, "source_missing")
                  and type(resolved_result.get("exit_code")) is int and resolved_result["exit_code"] == 65
                  and not resolved_result.get("stderr_truncated") and not resolved_result.get("stdout_truncated")
                  and str(resolved_result.get("stderr") or "").strip() == "remote_transfer_read_block|source_missing"):
                confirmed_missing.append(name)
                blockers.append(f"remote_artifact_missing:{name}")
            else:
                blockers.append(f"remote_artifact_resolution_failed:{name}")
            continue
        resolved_remote_path = str(resolved_result["path"])
        if not remote_path_under(resolved_remote_path, resolved_workdir):
            blockers.append(f"remote_artifact_outside_workdir:{name}")
            continue
        if is_remote_sensitive_content_name(resolved_remote_path):
            blockers.append(f"remote_sensitive_content_forbidden:{name}")
            continue

        try:
            assert_no_reparse_path(project_root, local_dir / name)
            local_path = (local_dir / name).resolve(strict=False)
        except (ValueError, OSError, RuntimeError):
            blockers.append("collection_existing_file_unsafe:" + name)
            continue
        if not local_path.is_relative_to(local_dir) or not local_path.is_relative_to(project_root):
            blockers.append(f"vasp_local_artifact_outside_project:{name}")
            continue
        prior = (arguments.get("expected_partial_sha256") or {}).get(name)
        if local_path.exists() or local_path.is_symlink():
            try:
                artifact = _project_reuse_collected_file(
                    {**arguments, "_deadline": deadline},
                    local_path,
                    resolved_remote_path,
                    name,
                    checksum_tool=checksum_tool,
                    remaining=remaining,
                )
                if prior and prior != artifact["local_sha256"]:
                    raise ValueError("collection_partial_changed:" + name)
                artifacts.append(artifact)
            except (OSError, ValueError) as exc:
                blockers.append(str(exc))
                if name in (arguments.get("expected_partial_sha256") or {}):
                    deferred = expected_artifacts[index + 1:]
                    break
            except TimeoutError:
                blockers.append(f"vasp_artifact_reuse_timeout:{name}")
                deferred = expected_artifacts[index:]
                break
            continue

        resume = {}
        if prior or name in {"vasprun.xml", "OUTCAR"}:
            try:
                before = checksum_tool(
                    {
                        "location": "remote",
                        "remote_root": remote_root,
                        "target": target,
                        "path": resolved_remote_path,
                        "algorithm": "sha256",
                        "timeout_seconds": timeout_seconds,
                        "_deadline": deadline,
                    }
                )
            except TimeoutError:
                blockers.append(f"vasp_artifact_hash_timeout:{name}")
                deferred = expected_artifacts[index:]
                break
            digest = str(before.get("stdout") or "").split()
            if (
                before.get("status") not in {"completed", "ok"}
                or not digest
                or not re.fullmatch(r"[a-f0-9]{64}", digest[0])
            ):
                blockers.append(f"vasp_artifact_hash_read_failed:{name}")
                continue
            # A moved local copy must not let a newer remote file fill the
            # original slot. Keep the same pin through the transfer race check.
            if prior and digest[0] != prior:
                blockers.append("collection_partial_changed:" + name)
                deferred = expected_artifacts[index + 1:]
                break
            resume["expected_sha256"] = digest[0]
        transfer_start = time.monotonic()
        try:
            transfer_arguments = {
                **resume,
                "target": target,
                "remote_root": remote_root,
                "remote_path": resolved_remote_path,
                "local_path": str(local_path),
                "allowed_local_root": str(local_dir),
                "method": "scp",
                "incremental": True,
                "_require_current_snapshot": True,
                "_scp_compress": name == "vasprun.xml",
                "_preserve_vasp_runtime_name": True,
                "create_parents": True,
                "timeout_seconds": timeout_seconds,
                "_deadline": deadline,
                **(
                    {"max_bytes": arguments["_observation_max_bytes"]}
                    if "_observation_max_bytes" in arguments
                    else {}
                ),
                "expected_outputs": [str(local_path)],
            }
            if arguments.get("collection_identity") is not None:
                transfer_arguments["collection_identity"] = arguments["collection_identity"]
            transfer = download(transfer_arguments)
        except TimeoutError:
            transfer = {
                "status": "timeout",
                "failure_class": "timeout",
                "retryable": True,
                "next_action": "resume_download",
            }
        transfer_results.append(transfer)
        transfer["name"] = name
        transfer.setdefault("timeout_seconds", timeout_seconds)
        transfer.setdefault("transfer_seconds", time.monotonic() - transfer_start)
        transfer_status = str(transfer.get("status") or "").lower()
        if transfer_status == "in_progress":
            blockers.append(f"vasp_artifact_transfer_in_progress:{name}")
            continue
        if transfer_status == "timeout":
            blockers.append(f"vasp_artifact_transfer_timeout:{name}")
            continue
        if transfer_status not in {"completed", "ok"} or not local_path.is_file():
            blockers.append(f"vasp_artifact_transfer_failed:{name}")
            blockers.extend(transfer.get("blockers") or [])
            continue

        verified = _verified_download_for_collection(transfer, local_path)
        if verified is not None:
            byte_size, digest = verified
            artifacts.append(
                {
                    "name": name,
                    "path": str(local_path),
                    "local_sha256": digest,
                    "remote_sha256": digest,
                    "size": byte_size,
                    "transfer_status": transfer.get("transfer_status", transfer_status),
                }
            )
            continue

        try:
            checksum = checksum_tool(
                {
                    "location": "remote",
                    "remote_root": remote_root,
                    "target": target,
                    "path": resolved_remote_path,
                    "algorithm": "sha256",
                    "timeout_seconds": timeout_seconds,
                    "_deadline": deadline,
                }
            )
        except TimeoutError:
            blockers.append(f"vasp_artifact_hash_timeout:{name}")
            deferred = expected_artifacts[index:]
            break
        checksum_parts = str(checksum.get("stdout") or "").strip().split()
        remote_sha256 = checksum_parts[0].lower() if checksum_parts else None
        if (
            checksum.get("status") not in {"completed", "ok"}
            or remote_sha256 is None
            or re.fullmatch(r"[0-9a-f]{64}", remote_sha256) is None
        ):
            blockers.append(f"vasp_artifact_hash_read_failed:{name}")
            continue
        if resume and remote_sha256 != resume["expected_sha256"]:
            blockers.append(f"vasp_artifact_source_changed:{name}")
            continue
        try:
            # The guarded readback checks file identity around the stream and
            # computes both facts. A second plain hash would reread the same bytes.
            byte_size, readback_sha256 = _project_facade_readback_file_facts(
                local_path, remaining=remaining
            )
        except (OSError, ValueError):
            blockers.append(f"vasp_artifact_readback_failed:{name}")
            continue
        except TimeoutError:
            blockers.append(f"vasp_artifact_readback_timeout:{name}")
            deferred = expected_artifacts[index:]
            break
        if readback_sha256 != remote_sha256:
            blockers.append(f"vasp_artifact_hash_mismatch:{name}")
            continue
        transfer_artifacts = transfer.get("artifacts")
        transfer_size = (
            transfer_artifacts[0].get("size")
            if isinstance(transfer_artifacts, list)
            and transfer_artifacts
            and isinstance(transfer_artifacts[0], dict)
            else None
        )
        if transfer_size is not None and (
            type(transfer_size) is not int or transfer_size != byte_size
        ):
            blockers.append(f"vasp_artifact_size_mismatch:{name}")
            continue
        artifacts.append(
            {
                "name": name,
                "path": str(local_path),
                "local_sha256": readback_sha256,
                "remote_sha256": remote_sha256,
                "size": byte_size,
                "transfer_status": transfer.get("transfer_status", transfer_status),
            }
        )

    # File size counts old prefixes again on a resume and excludes interrupted
    # staging bytes. Use this call's measured payload, not estimated wire traffic.
    received = [transfer.get("bytes_received") for transfer in transfer_results]
    measured = all(type(value) is int and value >= 0 for value in received)
    status = (
        "collected" if not blockers and len(artifacts) == len(expected_artifacts) else "blocked"
    )
    return {
        "status": "ok" if status == "collected" else "blocked",
        "result": {
            "status": status,
            "backend": str(arguments.get("backend") or "remote").lower(),
            "remote_workdir": resolved_workdir,
            "local_dir": str(local_dir),
            "artifacts": artifacts,
            "blockers": sorted(set(blockers)),
            "transfers": transfer_results,
            "deferred": deferred,
            "confirmed_missing": confirmed_missing,
            "collection_strategy": "per_file_remote_transfer",
            "remote_archive_strategy": None,
            "transfer_summary": {
                **_project_collection_transfer_summary(artifacts),
                "scope": "received_payload_this_call",
                "transferred_bytes": sum(received) if measured else None,
                "verified_bytes": sum(item["size"] for item in artifacts),
                **collection_timing(started, time.monotonic()),
                "transfer_seconds": sum(t["transfer_seconds"] for t in transfer_results),
            },
        },
        "side_effects_executed": bool(transfer_results),
        "mutating_side_effects_executed": False,
    }
