"""Collection file identity, same-content reuse, manifest publication and transfer accounting."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable
from pathlib import Path

import jsonschema
from chem_compute_core.collection_source_attestation import RemoteCollectionSourceAttestationV1
from chem_mcp_shared import JsonDict
from mcp_schemas import (
    remote_collection_source_attestation_schema as remote_collection_source_attestation_schema,
)
from mcp_transfer import _copy_new_download_file as _copy_new_download_file
from mcp_transfer import _local_vasp_structure_path as _local_vasp_structure_path
from pydantic import ValidationError
from servers.authorization import assert_no_reparse_path


def _validate_remote_collection_source_attestation_argument(
    value: object,
) -> tuple[RemoteCollectionSourceAttestationV1 | None, JsonDict | None]:
    """Validate an optional envelope without granting source trust."""

    if value is None:
        return None, None
    if not isinstance(value, dict):
        return None, {
            "status": "BLOCK",
            "blockers": ["source_attestation_invalid"],
            "source_issuance_authenticated": False,
        }
    try:
        schema = remote_collection_source_attestation_schema()
        jsonschema.Draft202012Validator(schema).validate(value)
        checked = RemoteCollectionSourceAttestationV1.model_validate(value)
    except (ValidationError, jsonschema.ValidationError):
        return None, {
            "status": "BLOCK",
            "blockers": ["source_attestation_invalid"],
            "source_issuance_authenticated": False,
        }
    return checked, None


def _nested_collection_source_attestations(value: object) -> list[object]:
    if isinstance(value, dict):
        found: list[object] = []
        for key, nested_value in value.items():
            if key == "source_attestation":
                found.append(nested_value)
            else:
                found.extend(_nested_collection_source_attestations(nested_value))
        return found
    if isinstance(value, list):
        return [
            item
            for nested_value in value
            for item in _nested_collection_source_attestations(nested_value)
        ]
    return []


def _check_new_collection_manifest(path: Path, artifact_paths: Iterable[Path]) -> None:
    assert_no_reparse_path(Path(path.anchor), path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"cannot replace existing collection manifest: {path}")
    if any(
        path.is_relative_to(artifact) or artifact.is_relative_to(path)
        for artifact in artifact_paths
    ):
        raise ValueError("collection manifest conflicts with an artifact path")


def _copy_local_collection_entries(
    entries: Iterable[tuple[Path, Path]],
    *,
    source_root: Path,
    destination_root: Path,
    reserved_paths: tuple[Path, ...] = (),
    rename_vasp_structures: bool = False,
) -> None:
    targets: dict[Path, Path] = {}
    directories: set[Path] = set()
    for source, destination in entries:
        source.relative_to(source_root)
        destination.relative_to(destination_root)
        assert_no_reparse_path(source_root, source)
        if source.is_dir() and destination.is_relative_to(source):
            raise ValueError("collection destination is inside its source directory")
        candidates = [source, *source.rglob("*")] if source.is_dir() else [source]
        for item in candidates:
            assert_no_reparse_path(source_root, item)
            if not item.is_file() and not item.is_dir():
                raise ValueError("collection source must be a regular file or directory")
            target = destination if item == source else destination / item.relative_to(source)
            if rename_vasp_structures and item.is_file():
                target = _local_vasp_structure_path(target)
            if target == item:
                raise ValueError("collection source and destination are the same")
            if target in targets and targets[target] != item:
                raise ValueError("different collection sources map to one destination")
            targets[target] = item
            if item.is_dir():
                directories.add(target)
            directories.update(
                parent
                for parent in target.parents
                if parent != destination_root and parent.is_relative_to(destination_root)
            )
    if any(path in targets and not targets[path].is_dir() for path in directories):
        raise ValueError("collection file conflicts with a directory path")
    for path in reserved_paths:
        _check_new_collection_manifest(path, targets)
    reused = set()
    for target, source in targets.items():
        assert_no_reparse_path(destination_root, target)
        if target.exists() or target.is_symlink():
            if (
                source.is_file()
                and target.is_file()
                and not target.is_symlink()
                and not target.samefile(source)
                and target.stat().st_size == source.stat().st_size
                and _project_facade_readback_file_facts(source)
                == _project_facade_readback_file_facts(target)
            ):
                reused.add(target)
                continue
            raise FileExistsError(f"cannot replace existing collection destination: {target}")
    for path in directories:
        assert_no_reparse_path(destination_root, path)
        if path.exists() and not path.is_dir():
            raise FileExistsError(f"collection parent is not a directory: {path}")
    destination_root.mkdir(parents=True, exist_ok=True)
    for path in sorted(directories, key=lambda item: (len(item.parts), item.parts)):
        assert_no_reparse_path(destination_root, path)
        path.mkdir(exist_ok=True)
    for target, source in targets.items():
        if target in reused or source.is_dir():
            continue
        assert_no_reparse_path(source_root, source)
        assert_no_reparse_path(destination_root, target)
        _copy_new_download_file(str(source), str(target))


def _project_reuse_collected_file(
    arguments, path, remote_path, name, *, checksum_tool, remaining=None
):
    """Reuse exact bytes; a conflicting observation never replaces a final file."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("collection_existing_file_unsafe:" + name)
    size, digest = _project_facade_readback_file_facts(path, remaining=remaining)
    checksum = checksum_tool(
        {
            "location": "remote",
            "remote_root": arguments.get("remote_root"),
            "target": arguments.get("target"),
            "path": remote_path,
            "algorithm": "sha256",
            "timeout_seconds": arguments.get("timeout_seconds") or 600,
            **({"_deadline": arguments["_deadline"]} if "_deadline" in arguments else {}),
        }
    )
    fields = str(checksum.get("stdout") or "").split()
    if checksum.get("status") not in {"ok", "completed"} or not fields:
        raise ValueError("collection_remote_hash_unavailable:" + name)
    if fields[0].lower() != digest:
        raise ValueError("collection_existing_content_conflict:" + name)
    return {
        "name": name,
        "path": str(path),
        "local_path": str(path),
        "size": size,
        "local_sha256": digest,
        "remote_sha256": digest,
        "transfer_status": "reused",
    }


def _project_collection_transfer_summary(artifacts):
    return {
        "files": len(artifacts),
        "transferred_files": sum(item.get("transfer_status") != "reused" for item in artifacts),
        "reused_files": sum(item.get("transfer_status") == "reused" for item in artifacts),
        "transferred_bytes": sum(
            int(item.get("size") or item.get("bytes") or 0)
            for item in artifacts
            if item.get("transfer_status") != "reused"
        ),
        "temporary_cleanup": "not_needed",
    }


def _local_file_identity(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _verified_download_for_collection(result, path):
    """Reuse the current call's verified receipt while its local identity still matches."""
    if result.get("snapshot_current") is not True:
        return None
    digest = result.get("local_sha256")
    if not isinstance(digest, str) or digest != result.get("source_sha256"):
        return None
    try:
        info = path.lstat()
    except OSError:
        return None
    if stat.S_ISREG(info.st_mode) and result.get("destination_identity") == _local_file_identity(
        info
    ):
        return info.st_size, digest
    return None


def _project_facade_readback_file_facts(path: Path, *, remaining=None, with_identity=False):
    """Hash one regular file and refuse replacement or mutation during readback."""

    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("collection readback requires a regular file")
    identities = (
        "st_dev",
        "st_ino",
        "st_mode",
        "st_size",
        "st_mtime_ns",
        "st_ctime_ns",
    )
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        opened_before = os.fstat(handle.fileno())
        if any(getattr(before, key) != getattr(opened_before, key) for key in identities):
            raise ValueError("collection file changed before readback")
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if remaining is not None:
                remaining()
            digest.update(chunk)
        opened_after = os.fstat(handle.fileno())
    after = path.lstat()
    if any(getattr(opened_before, key) != getattr(opened_after, key) for key in identities) or any(
        getattr(opened_after, key) != getattr(after, key) for key in identities
    ):
        raise ValueError("collection file changed during readback")
    facts = opened_after.st_size, digest.hexdigest()
    return (*facts, opened_after) if with_identity else facts
