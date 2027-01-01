"""VASP parser source snapshots and local or remote identity validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import zlib
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

from chem_compute_core.contracts import ArtifactReceipt
from chem_compute_core.transport_observation import (
    TransportExecutionLocation,
    TransportKind,
    TransportMissingPolicy,
    TransportObservationError,
    TransportOperation,
    TransportPathDomain,
    TransportPathObservation,
    TransportPathStatus,
)
from chem_compute_vasp.dos import parse_vasp_dos
from chem_compute_vasp.live_log import (
    OszicarLocations,
    OszicarSteps,
    current_outcar_version,
    observe_log,
)
from chem_compute_vasp.oszicar_electronic import (
    OSZICAR_ELECTRONIC_CONTRACT,
    parse_oszicar_electronic_history,
    scan_oszicar_history,
)
from chem_mcp_shared import (
    MAX_REMOTE_SNAPSHOT_FILE_BYTES,
    PROJECT_ROOT,
    JsonDict,
    normalize_remote_target,
    optional_string,
    project_transport_receipt,
)

from servers.vasp_values import WINDOWS_PATHS


def _remote_parser_snapshot(
    arguments: JsonDict,
    *,
    logical_name: str,
) -> tuple[Path | None, JsonDict | None, JsonDict | None]:
    """Materialize one remote parser input before invoking the local parser."""
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_values import is_remote_backend

    if not is_remote_backend(arguments.get("backend")):
        return None, None, None
    raw_path = str(arguments["path"])
    remote_path = PurePosixPath(raw_path)
    if (
        "\\" in raw_path
        or not remote_path.is_absolute()
        or ".." in remote_path.parts
        or remote_path.name != logical_name
    ):
        return (
            None,
            None,
            {
                "status": "BLOCK",
                "failure_class": "remote_path_invalid",
                "blockers": ["remote_path_invalid"],
                "path": raw_path,
                "can_promote_to_success": False,
            },
        )
    try:
        target = normalize_remote_target(optional_string(arguments.get("target")))
    except (TypeError, ValueError) as exc:
        return (
            None,
            None,
            {
                "status": "BLOCK",
                "failure_class": "remote_target_invalid",
                "blockers": ["remote_target_invalid"],
                "reason": str(exc),
                "path": raw_path,
                "can_promote_to_success": False,
            },
        )
    try:
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=str(remote_path.parent),
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(
                arguments.get("remote_max_file_bytes") or MAX_REMOTE_SNAPSHOT_FILE_BYTES
            ),
            prefix="chem_compute_vasp_remote_parser_",
            remote_root=optional_string(arguments.get("remote_root")),
            selected_files=(logical_name,),
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return (
            None,
            None,
            {
                "status": "BLOCK",
                "failure_class": "remote_snapshot_failed",
                "blockers": ["remote_snapshot_failed"],
                "reason": str(exc),
                "path": raw_path,
                "target": target,
                "can_promote_to_success": False,
            },
        )
    snapshot_public = json.loads(json.dumps(snapshot, default=str))
    local_workdir_value = snapshot_public.get("local_workdir")
    local_workdir = Path(str(local_workdir_value)) if local_workdir_value else None
    local_path = local_workdir / logical_name if local_workdir is not None else None
    snapshot_status = str(snapshot_public.get("status") or "failed")
    files = snapshot_public.get("files") if isinstance(snapshot_public.get("files"), list) else []
    file_metadata = next(
        (item for item in files if isinstance(item, dict) and item.get("name") == logical_name),
        {},
    )
    read_status = file_metadata.get("read_status")
    complete = read_status == "complete" or (read_status is None and file_metadata.get("fetched") is True)
    if snapshot_status != "ok" or not complete or local_path is None or not local_path.is_file():
        missing = snapshot_status == "ok" and read_status == "missing" and file_metadata.get("exists") is False
        if snapshot_status != "ok":
            failure_class = "remote_snapshot_failed"
        elif missing:
            failure_class = "remote_parser_file_missing"
        else:
            failure_class = "remote_parser_file_incomplete"
        observation = TransportPathObservation(
            logical_name=logical_name,
            path_domain=TransportPathDomain.REMOTE_POSIX,
            requested_path=raw_path,
            resolved_path=None,
            local_materialization_path=None,
            missing_policy=TransportMissingPolicy.REQUIRED,
            status=TransportPathStatus.MISSING if missing else TransportPathStatus.FAILED,
            exists=file_metadata.get("exists") if snapshot_status == "ok" else None,
            error=None if missing else TransportObservationError(
                failure_class=failure_class,
                message="remote parser input was not materialized",
                retryable=failure_class == "remote_snapshot_failed" or read_status == "timeout",
            ),
        )
        return (
            None,
            None,
            project_transport_receipt(
                {
                    "status": "BLOCK",
                    "failure_class": failure_class,
                    "blockers": [failure_class],
                    "path": raw_path,
                    "target": target,
                    "remote": snapshot_public,
                    "can_promote_to_success": False,
                },
                operation=TransportOperation.PARSER_INPUT,
                execution_location=TransportExecutionLocation.REMOTE_TARGET,
                transport=TransportKind.SSH_COMMAND,
                target=target,
                client_workdir=str(PROJECT_ROOT),
                observations=(observation,),
                limitations=("remote_parser_input_not_materialized",),
            ),
        )
    observation = TransportPathObservation(
        logical_name=logical_name,
        path_domain=TransportPathDomain.REMOTE_POSIX,
        requested_path=raw_path,
        resolved_path=raw_path,
        local_materialization_path=str(local_path.resolve()),
        missing_policy=TransportMissingPolicy.REQUIRED,
        status=TransportPathStatus.OBSERVED,
        exists=True,
        byte_size=local_path.stat().st_size,
        content_sha256=file_metadata.get("sha256") if isinstance(file_metadata, dict) else None,
    )
    transport_payload = project_transport_receipt(
        {
            "status": "ok",
            "path": raw_path,
            "source_path": raw_path,
            "snapshot_workdir": str(local_workdir.resolve()),
            "remote": snapshot_public,
        },
        operation=TransportOperation.PARSER_INPUT,
        execution_location=TransportExecutionLocation.LOCAL_SNAPSHOT,
        transport=TransportKind.SNAPSHOT_REPLAY,
        target=target,
        client_workdir=str(PROJECT_ROOT),
        observations=(observation,),
        limitations=("remote_path_materialized_before_parse",),
    )
    return local_path, transport_payload, None


def _remote_parser_result(
    local_payload: JsonDict,
    *,
    raw_path: str,
    transport_payload: JsonDict,
) -> JsonDict:
    result = dict(local_payload)
    result.update(
        {
            "backend": "remote",
            "path": raw_path,
            "source_path": raw_path,
            "snapshot_workdir": transport_payload.get("snapshot_workdir"),
            "remote": transport_payload.get("remote"),
            "execution_location": transport_payload.get("execution_location"),
            "transport": transport_payload.get("transport"),
            "target": transport_payload.get("target"),
            "client_workdir": transport_payload.get("client_workdir"),
            "transport_receipt": transport_payload.get("transport_receipt"),
        }
    )
    return result


def live_parser_result(arguments: JsonDict, logical_name: str, *, project_receipt: bool = True) -> JsonDict:
    if str(arguments.get("backend", "local")).strip().lower() != "local":
        return {
            "status": "BLOCK", "blockers": ["incremental_requires_local_file"],
            "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False,
        }
    raw_path = str(arguments["path"])
    try:
        path, blocker = local_vasp_parser_input(raw_path, logical_name=logical_name)
        if blocker is not None:
            return blocker
        assert path is not None
        data = observe_log(
            path, logical_name, int(arguments.get("max_bytes") or 262_144),
            if_observation_version=arguments.get("if_observation_version"),
            persistent_cursor=arguments.get("persistent_cursor", False),
            parse_timeout_seconds=arguments.get("parse_timeout_seconds"),
            requested_path=Path(raw_path),
            prefix_verification=arguments.get("prefix_verification", "sampled"),
            repeat_problem_observations=not project_receipt,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, TimeoutError):
            reason = "incremental_parser_timeout"
        elif isinstance(exc, FileNotFoundError):
            reason = "incremental_source_missing"
        else:
            reason = "incremental_source_unreadable" if isinstance(exc, (OSError, RuntimeError)) else str(exc)
        return {
            "status": "BLOCK", "blockers": [reason], "path": raw_path,
            "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False,
        }
    if not project_receipt:
        return dict(data, path=str(path))
    if arguments.get("changes_only") and data.get("not_modified") and data["status"] == "ok":
        return {"status": "ok", "not_modified": True, "observation_version": data["observation_version"],
                "can_promote_to_success": False}
    return project_local_vasp_parser_result(
        dict(data, path=str(path)), raw_path=raw_path, path=path, logical_name=logical_name
    )


_PAGE_LIMIT_BYTES = 4 * 1024 * 1024


def _page_file(reference: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", reference):
        raise ValueError("observation_page_invalid_ref")
    evidence_root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not evidence_root:
        raise ValueError("observation_page_evidence_root_required")
    if not hasattr(os, "getuid") or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("observation_page_private_posix_storage_required")
    directory = Path(evidence_root).resolve() / "vasp-outcar-pages-v1"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("observation_page_requires_private_directory")
    return directory / reference


def _read_page(reference: str) -> tuple[JsonDict, int]:
    path = _page_file(reference)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("observation_page_unreadable_ref")
        raw = stream.read(_PAGE_LIMIT_BYTES + 1)
    if len(raw) > _PAGE_LIMIT_BYTES or hashlib.sha256(raw).hexdigest() != reference:
        raise ValueError("observation_page_corrupt_ref")
    decoder = zlib.decompressobj()
    data = decoder.decompress(raw, _PAGE_LIMIT_BYTES + 1)
    if len(data) > _PAGE_LIMIT_BYTES or not decoder.eof or decoder.unused_data:
        raise ValueError("observation_page_corrupt_ref")
    return json.loads(data), len(raw)


def _save_page(page: JsonDict) -> tuple[str, int]:
    data = json.dumps(page, separators=(",", ":"), sort_keys=True).encode()
    if len(data) > _PAGE_LIMIT_BYTES:
        raise ValueError("observation_page_ref_too_large")
    raw = zlib.compress(data, level=1)
    reference = hashlib.sha256(raw).hexdigest()
    path = _page_file(reference)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return reference, len(raw)


def _edit_page_entries(entries, clean_ids, patch):
    edits = patch.get("upsert_entries", [])
    removed = set(patch.get("remove_ids", []))
    by_id = {item["id"]: item for item in edits}
    existing = {item["id"] for item in entries}
    if len(by_id) != len(edits) or removed & by_id.keys() or not removed <= existing:
        raise ValueError("observation_page_invalid_edits")
    changed_entries = []
    for item in entries:
        item_id = item["id"]
        if item_id in removed:
            continue
        replacement = by_id.pop(item_id, None)
        if replacement is not None and replacement["path"] != item["path"]:
            clean_ids.discard(item_id)
            changed_entries.append(replacement)
        else:
            changed_entries.append(item)
    changed_entries.extend(by_id.values())
    if not changed_entries:
        raise ValueError("observation_page_cannot_remove_all_entries")
    return changed_entries


def live_observation_page(arguments: JsonDict) -> JsonDict:
    from mcp_operation_values import ordered_local_reads

    page = arguments["observation_page"]
    offset = page.get("offset", 0)
    limit = page.get("limit", 100)
    workers = page.get("workers", 1)
    common = {k: v for k, v in arguments.items() if k not in {"observation_page", "if_observation_version"}}
    old_ref = page.get("page_ref")
    retain = bool(page.get("retain") or old_ref)
    prior_clean = set()
    ref_bytes = 0
    if not arguments.get("incremental") or arguments.get("backend", "local") != "local":
        return {"status": "BLOCK", "blockers": ["observation_page_requires_local_incremental"],
                "can_promote_to_success": False}
    try:
        if retain and (not arguments.get("persistent_cursor") or offset or "page_token" in page):
            raise ValueError("observation_page_ref_requires_single_persistent_page")
        if old_ref:
            saved, ref_bytes = _read_page(old_ref)
            if saved["settings"] != common:
                raise ValueError("observation_page_ref_settings_changed")
            entries, prior_clean = saved["entries"], set(saved["clean_ids"])
        else:
            entries = page["entries"]
        if edit := page.get("edit_entries"):
            if not old_ref:
                raise ValueError("observation_page_edits_require_page_ref")
            entries = _edit_page_entries(entries, prior_clean, edit)
        if retain and len(entries) > limit:
            raise ValueError("observation_page_ref_requires_single_persistent_page")
        if len({entry["id"] for entry in entries}) != len(entries):
            raise ValueError("observation_page_duplicate_ids")
        token = None if retain else hashlib.sha256(
            json.dumps([entries, common], sort_keys=True, separators=(",", ":")).encode(),
        ).hexdigest()
        if offset >= len(entries) or (offset and page.get("page_token") != token):
            raise ValueError("observation_page_expired_or_invalid_offset")
    except (KeyError, OSError, ValueError, zlib.error) as exc:
        reason = str(exc) if isinstance(exc, ValueError) and str(exc).startswith("observation_page_") else (
            "observation_page_ref_unavailable"
        )
        return {"status": "BLOCK", "blockers": [reason], "can_promote_to_success": False}

    def read(entry):
        previous = entry.get("if_observation_version")
        if previous is not None and entry["id"] in prior_clean:
            try:
                path, blocker = local_vasp_parser_input(entry["path"], logical_name="OUTCAR")
                policy = common.get("prefix_verification", "sampled")
                if blocker is None and path is not None and current_outcar_version(path, policy) == previous:
                    return entry, {"status": "ok", "not_modified": True, "observation_version": previous}
            except (OSError, ValueError, RuntimeError):
                pass
        result = live_parser_result({
            **common, "path": entry["path"], "if_observation_version": entry.get("if_observation_version"),
        }, "OUTCAR", project_receipt=False)
        return entry, result

    rows, failed, updated, clean_ids = [], [], [], []
    unchanged = source_bytes = cache_bytes = 0
    for entry, result in ordered_local_reads(read, entries[offset:offset + limit], workers):
        item_id = entry["id"]
        source_bytes += result.get("bytes_read", 0)
        cache_bytes += result.get("checkpoint_bytes_read", 0)
        clean = result.get("status") == "ok" and not result.get("error_markers")
        if retain:
            next_entry = {"id": item_id, "path": entry["path"]}
            if version := result.get("observation_version"):
                next_entry["if_observation_version"] = version
                if clean:
                    clean_ids.append(item_id)
            updated.append(next_entry)
        if clean and result.get("not_modified"):
            unchanged += 1
            continue
        if result.get("status") != "ok":
            failed.append(item_id)
        fields = (
            "status", "path", "observation_version", "source_modified_at_unix_ns", "incar_modified_at_unix_ns",
            "complete_force_blocks", "max_force_ev_per_ang", "active_max_force_ev_per_ang",
            "last_electronic_iteration", "electronic_cycles",
            "last_ionic_iteration", "executed_optimization_settings", "completed", "warnings", "error_markers",
            "total_energy_ev", "blockers", "pending_bytes", "read_strategy", "source_unchanged",
        )
        rows.append({"id": item_id, **{name: result[name] for name in fields if name in result}})
    stop = min(offset + limit, len(entries))
    replay = {}
    if retain:
        current = {"settings": common, "entries": updated, "clean_ids": clean_ids}
        try:
            reference, written = (old_ref, 0) if old_ref and saved == current else _save_page(current)
            replay = {"page_ref": reference, "page_ref_bytes_read": ref_bytes, "page_ref_bytes_written": written}
        except (OSError, ValueError) as exc:
            replay = {"page_ref": None, "page_ref_error": str(exc), "page_ref_bytes_read": ref_bytes}
    return {
        "status": "partial" if failed else "ok", "changes": rows, "incomplete_ids": failed,
        "unchanged_count": unchanged, "total": len(entries), "offset": offset,
        "next_offset": stop if stop < len(entries) else None, "page_token": token,
        "source_bytes_read": source_bytes, "checkpoint_bytes_read": cache_bytes,
        "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False,
        **replay,
    }


def vasp_parse_oszicar(
    arguments: JsonDict, *, cycle_ends_only: bool = False, locations: OszicarLocations | None = None,
) -> JsonDict:
    if arguments.get("incremental"):
        return live_parser_result(arguments, "OSZICAR")
    raw_path = str(arguments["path"])
    remote_path, transport_payload, remote_blocker = _remote_parser_snapshot(
        arguments, logical_name="OSZICAR"
    )
    if remote_blocker is not None:
        return remote_blocker
    if remote_path is not None and transport_payload is not None:
        local_payload = vasp_parse_oszicar({"path": str(remote_path)})
        return _remote_parser_result(
            local_payload,
            raw_path=raw_path,
            transport_payload=transport_payload,
        )
    path, blocker = local_vasp_parser_input(raw_path, logical_name="OSZICAR")
    if blocker is not None:
        return blocker
    assert path is not None
    history = OszicarSteps()

    def consume(text: str) -> None:
        history.consume(text.splitlines(keepends=locations is not None), locations=locations)

    try:
        electronic_history = scan_oszicar_history(
            path, consume, cycle_ends_only=cycle_ends_only,
            source_info=locations.source if locations else None,
        )
    except ValueError as exc:
        if str(exc) != "log_line_exceeds_buffer_limit":
            raise
        # Discard all partial observations before the legacy long-line fallback.
        history = OszicarSteps()
        source_bytes = path.read_bytes()
        history.consume(source_bytes.decode("utf-8", errors="replace").splitlines())
        try:
            electronic_history = parse_oszicar_electronic_history(
                ArtifactReceipt(
                    artifact_id="vasp.oszicar.electronic",
                    uri=str(path),
                    sha256=hashlib.sha256(source_bytes).hexdigest(),
                    byte_size=len(source_bytes),
                    media_type="text/plain",
                    role="output",
                )
            )
        except (ValueError, OSError) as exc:
            electronic_history = {"reason": str(exc)}
        cycle_ends_only = False
    if not cycle_ends_only and "reason" in electronic_history:
        electronic_history.update(
            schema_version=OSZICAR_ELECTRONIC_CONTRACT, status="unavailable", cycles=[],
        )
    return project_local_vasp_parser_result(
        {
            "status": "ok",
            "path": str(path),
            "electronic_history": electronic_history,
            **history.result(),
        },
        raw_path=raw_path,
        path=path,
        logical_name="OSZICAR",
    )


def vasp_parse_dos_curves(arguments: JsonDict) -> JsonDict:
    raw_path = str(arguments["path"])
    path, blocked = local_vasp_parser_input(raw_path, logical_name="vasprun.xml")
    if blocked is not None:
        return blocked
    try:
        if path is None or Path(raw_path).is_symlink() or not path.is_file():
            raise ValueError("vasp_dos_xml_missing")
        if "adsorption" in arguments or arguments.get("projection") == "adsorption":
            from servers.vasp_site_dos import adsorption_dos

            result = adsorption_dos(path, arguments)
            return project_local_vasp_parser_result(
                result, raw_path=raw_path, path=path, logical_name="vasprun.xml",
            )
        artifact = ArtifactReceipt(
            artifact_id="vasp.dos.xml",
            uri=str(path),
            sha256=str(arguments["source_sha256"]),
            byte_size=path.stat().st_size,
            media_type="application/xml",
            role="output",
        )
        plot = parse_vasp_dos(
            artifact,
            projection=arguments.get("projection", "total"),
            elements=arguments.get("elements", []),
        )
    except (ValueError, OSError, TypeError) as exc:
        return {
            "status": "blocked",
            "blockers": ["vasp_dos_unavailable"],
            "reason": str(exc),
            "can_promote_to_success": False,
        }
    return project_local_vasp_parser_result(
        {"status": "ok", "plot_data": plot, "can_promote_to_success": False},
        raw_path=raw_path,
        path=path,
        logical_name="vasprun.xml",
    )


def local_vasp_parser_input(
    raw_path: str, *, logical_name: str
) -> tuple[Path | None, JsonDict | None]:
    from servers.vasp_values import is_absolute_remote_path

    if (
        "\\" not in raw_path
        and PurePosixPath(raw_path).is_absolute()
        and (WINDOWS_PATHS or is_absolute_remote_path(raw_path))
    ):
        observation = TransportPathObservation(
            logical_name=logical_name,
            path_domain=TransportPathDomain.REMOTE_POSIX,
            requested_path=raw_path,
            resolved_path=None,
            missing_policy=TransportMissingPolicy.REQUIRED,
            status=TransportPathStatus.FAILED,
            exists=None,
            error=TransportObservationError(
                failure_class="remote_path_requires_snapshot",
                message="remote POSIX parser input requires a local snapshot",
                retryable=False,
            ),
        )
        return None, project_transport_receipt(
            {
                "status": "BLOCK",
                "failure_class": "remote_path_requires_snapshot",
                "blockers": ["remote_path_requires_snapshot"],
                "path": raw_path,
                "can_promote_to_success": False,
            },
            operation=TransportOperation.PARSER_INPUT,
            execution_location=TransportExecutionLocation.LOCAL_PROCESS,
            transport=TransportKind.LOCAL_FILESYSTEM,
            target=None,
            client_workdir=str(PROJECT_ROOT),
            observations=(observation,),
            limitations=("remote_posix_input_not_accessed",),
        )
    return Path(raw_path).resolve(), None


def project_local_vasp_parser_result(
    payload: JsonDict, *, raw_path: str, path: Path, logical_name: str
) -> JsonDict:
    observation = TransportPathObservation(
        logical_name=logical_name,
        path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
        requested_path=raw_path,
        resolved_path=str(path),
        missing_policy=TransportMissingPolicy.REQUIRED,
        status=TransportPathStatus.OBSERVED,
        exists=True,
        byte_size=payload["source_bytes"] if "source_bytes" in payload else path.stat().st_size,
    )
    return project_transport_receipt(
        payload,
        operation=TransportOperation.PARSER_INPUT,
        execution_location=TransportExecutionLocation.LOCAL_PROCESS,
        transport=TransportKind.LOCAL_FILESYSTEM,
        target=None,
        client_workdir=str(PROJECT_ROOT),
        observations=(observation,),
    )
