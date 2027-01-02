"""Narrow byte-binding adapter for existing project collectors and parsers.

No storage authority or scientific qualification is created here. Parsers read a
private snapshot; directory discovery can never extend a remote collection.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from chem_compute_core.file_output import PinnedOutputDirectory

_NAME = re.compile(
    r"(?:[A-Za-z0-9_.-]{1,128}|[0-9]{2,3}/(?:POSCAR|CONTCAR|OUTCAR|OSZICAR|vasprun\.xml|vasp\.err))"
)
_DIGEST = re.compile(r"[a-fA-F0-9]{64}")
_MAX_BYTES = 128_000_000


def safe_output_name(name: object) -> bool:
    """Flat artifact names or a single numbered VASP image and a known leaf."""
    return isinstance(name, str) and name not in {".", ".."} and bool(_NAME.fullmatch(name))


def safe_file_identity(value: object) -> dict[str, dict[str, Any]]:
    """Keep only portable names and content facts, never paths or arbitrary text."""
    safe: dict[str, dict[str, Any]] = {}
    if not isinstance(value, Mapping):
        return safe
    for name, item in value.items():
        if not safe_output_name(name):
            continue
        if not isinstance(item, Mapping) or item.get("name", name) != name:
            continue
        if not isinstance(item.get("sha256"), str):
            continue
        try:
            digest, size = _declared_facts(item)
        except ValueError:
            continue
        # Do not add missing bytes to a historical identity during projection.
        safe[name] = {"sha256": digest, "bytes": size if item.get("bytes") is not None else None}
    return safe


def _version(path: Path, *, collecting: bool = False) -> os.stat_result:
    missing = "output_missing_or_symlink" if collecting else "output_missing_or_too_large"
    if any(parent.is_symlink() or parent.is_junction() for parent in path.parents):
        raise ValueError(missing if collecting else "output_symlink_forbidden")
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(missing) from exc
    if stat.S_ISLNK(info.st_mode) or path.is_junction():
        raise ValueError(missing if collecting else "output_symlink_forbidden")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(missing)
    return info


def _versions(paths: Mapping[str, Path], *, collecting: bool = False) -> dict[str, os.stat_result]:
    versions = {}
    aliases = set()
    for name, path in paths.items():
        info = _version(path, collecting=collecting)
        # Case differences are meaningful on some filesystems. Reject them
        # only when both spellings actually resolve to the same file.
        key = (name.casefold(), info.st_dev, info.st_ino)
        if key in aliases:
            raise ValueError("output_manifest_name_invalid")
        aliases.add(key)
        versions[name] = info
    return versions


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open_source(path: Path, before: os.stat_result) -> Iterator[BufferedReader]:
    # Bind both the name and the opened object. A replacement between lstat
    # and open must neither redirect the read nor block it on a FIFO.
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
             | getattr(os, "O_BINARY", 0))
    parent = PinnedOutputDirectory(path.absolute().parent) if os.name == "posix" else None
    with parent if parent else nullcontext():
        fd = os.open(path.name, flags, dir_fd=parent.fd) if parent else os.open(path, flags)
        with os.fdopen(fd, "rb") as stream:
            if _stamp(os.fstat(fd)) != _stamp(before):
                raise ValueError("output_changed_during_capture")
            yield stream
            if _stamp(os.fstat(fd)) != _stamp(before) or _stamp(_version(path)) != _stamp(before):
                raise ValueError("output_changed_during_capture")
            if parent:
                parent.verify()


def _read(path: Path, *, max_bytes: int = _MAX_BYTES) -> bytes:
    before = _version(path)
    if before.st_size > max_bytes:
        code = (
            "output_bytes_budget_exceeded" if max_bytes < _MAX_BYTES
            else "output_missing_or_too_large"
        )
        raise ValueError(code)
    with _open_source(path, before) as handle:
        data = handle.read(before.st_size + 1)
    if len(data) != before.st_size:
        raise ValueError("output_changed_during_capture")
    return data


def _declared_facts(item: Mapping[str, Any]) -> tuple[str, int | None]:
    digest = item.get("local_sha256") or item.get("sha256")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ValueError("output_manifest_hash_mismatch")
    digest = digest.lower()
    for key in ("sha256", "local_sha256", "remote_sha256"):
        value = item.get(key)
        if value is not None and (not isinstance(value, str) or value.lower() != digest):
            raise ValueError("output_manifest_hash_mismatch")
    size = None
    for key in ("size", "bytes", "byte_size", "size_bytes", "local_size", "remote_size",
                "local_bytes", "remote_bytes"):
        value = item.get(key)
        if value is None:
            continue
        if type(value) is not int or value < 0 or (size is not None and value != size):
            raise ValueError("output_manifest_size_mismatch")
        size = value
    return digest, size


def matches_input_identity(expected: object, measured: object) -> bool:
    """Compare the entire pin without dropping malformed entries as a display projection would."""
    if not isinstance(expected, Mapping) or not expected or not isinstance(measured, Mapping):
        return False
    if expected.keys() != measured.keys():
        return False
    for name, pin in expected.items():
        fact = measured[name]
        if not isinstance(name, str) or not name or not isinstance(pin, Mapping) or not isinstance(fact, Mapping):
            return False
        if any(item.get("name", name) != name or not item.get("sha256") for item in (pin, fact)):
            return False
        try:
            digest, size = _declared_facts(pin)
            actual_digest, actual_size = _declared_facts(fact)
        except ValueError:
            return False
        if digest != actual_digest or (size is not None and size != actual_size):
            return False
    return True


def _path(value: object) -> Path:
    if not isinstance(value, (str, Path)) or not str(value) or "\x00" in str(value):
        raise ValueError("output_manifest_path_mismatch")
    path = Path(value)
    if ".." in path.parts:
        raise ValueError("output_manifest_path_mismatch")
    return path


def _artifact_path(
    item: Mapping[str, Any], name: str, directory: Path | None, project: Path | None,
) -> Path:
    """A bare name is collection-relative; other relative paths are project-relative."""
    bound = directory / name if directory is not None else None
    if item.get("local_path") is None and item.get("path") is None:
        raise ValueError("output_manifest_path_missing")
    for key in ("local_path", "path", "relative_path"):
        if item.get(key) is None:
            continue
        path = _path(item[key])
        if not path.is_absolute():
            if directory is not None and path == Path(name):
                path = directory / path
            elif project is not None:
                path = project / path
            else:
                path = path.absolute()
        if (bound is not None and path != bound) or (
            project is not None and not path.is_relative_to(project)
        ) or path.parts[-len(Path(name).parts):] != Path(name).parts:
            raise ValueError("output_manifest_path_mismatch")
        bound = path
    if bound is None:
        raise ValueError("output_manifest_path_missing")
    return bound


@dataclass(frozen=True)
class _Artifact:
    path: Path
    digest: str
    size: int | None

    def verify(self, digest: str, size: int) -> None:
        if digest != self.digest:
            raise ValueError("output_manifest_hash_mismatch")
        if self.size is not None and self.size != size:
            raise ValueError("output_manifest_size_mismatch")


def _manifest(
    collection: Mapping[str, Any], *, project: Path | None = None,
    candidates: Mapping[str, Path] | None = None,
) -> dict[str, _Artifact]:
    items = collection.get("artifacts")
    if not isinstance(items, list):
        raise ValueError("output_manifest_invalid")
    algorithm = collection.get("hash_verification")
    if algorithm is not None and str(algorithm).lower() != "sha256":
        raise ValueError("output_manifest_hash_mismatch")
    directory = None
    if collection.get("local_dir") is not None:
        directory = _path(collection["local_dir"])
        if not directory.is_absolute():
            if project is None and candidates is not None:
                # A parser has exact input paths but no project root. Infer the
                # prefix from a selected path, never from the process cwd.
                for row in items:
                    key = row.get("name") if isinstance(row, dict) else None
                    if isinstance(key, str) and key in candidates:
                        project = candidates[key].absolute()
                        for _ in (directory / key).parts:
                            project = project.parent
                        break
            if project is None:
                raise ValueError("output_parser_source_missing")
            directory = project / directory
        if project is not None and not directory.is_relative_to(project):
            raise ValueError("output_manifest_path_mismatch")
    seen: set[str] = set()
    manifest = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("output_manifest_invalid")
        name = item.get("name")
        if (not isinstance(name, str) or not _NAME.fullmatch(name)
                or name in {".", ".."} or name in seen):
            raise ValueError("output_manifest_name_invalid")
        seen.add(name)
        selected = candidates is None or name in candidates
        if not selected and directory is None:
            continue
        path = _artifact_path(item, name, directory, project)
        remote = collection.get("remote_workdir")
        if remote is not None and item.get("remote_path") is not None and (
            not isinstance(remote, str) or not remote.startswith("/")
            or ".." in PurePosixPath(remote).parts
            or item["remote_path"] != str(PurePosixPath(remote) / name)
        ):
            raise ValueError("output_manifest_path_mismatch")
        if not selected:
            continue
        if candidates is not None and path != candidates[name].absolute():
            raise ValueError("output_manifest_path_mismatch")
        manifest[name] = _Artifact(path, *_declared_facts(item))
    if collection.get("collection_status") == "completed":
        expected = collection.get("expected")
        if collection.get("missing") or (expected is not None and (
            not isinstance(expected, list) or not all(isinstance(n, str) for n in expected)
            or len(expected) != len(seen) or set(expected) != seen
        )):
            raise ValueError("output_collection_incomplete")
    return manifest


def verify_collection_file_claims(
    item: Mapping[str, Any], *, project_root: Path, local_dir: Path, remote_workdir: str,
    sha256: str, size: int,
) -> None:
    """Check the original transfer row against a collector's measured facts.

    Use before projecting a row down to canonical fields. This checks claims
    only, and never substitutes for reading the file or rechecking a receipt.
    """
    if type(size) is not int or size < 0:
        raise ValueError("output_manifest_size_mismatch")
    row = {"sha256": sha256, **item}
    manifest = _manifest(
        {"local_dir": local_dir, "remote_workdir": remote_workdir, "artifacts": [row]},
        project=project_root.resolve(),
    )
    manifest[row["name"]].verify(sha256.lower(), size)


def collected_file_identity(collection: dict[str, Any], *, project_root: Path) -> dict[str, dict[str, Any]]:
    """Verify existing collection receipts by streaming, including large trajectories."""
    manifest = _manifest(collection, project=project_root.resolve())
    versions = _versions({name: entry.path for name, entry in manifest.items()}, collecting=True)
    identity = {}
    for name, entry in manifest.items():
        before = versions[name]
        with _open_source(entry.path, before) as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        entry.verify(digest, before.st_size)
        identity[name] = {"sha256": digest, "bytes": before.st_size}
    # A later file can take minutes to stream. Recheck all earlier bindings
    # before returning the set as one receipt.
    for name, entry in manifest.items():
        if _stamp(_version(entry.path)) != _stamp(versions[name]):
            raise ValueError("output_changed_during_capture")
    return identity


@dataclass(frozen=True)
class OutputSnapshot:
    directory: Path
    identity: dict[str, dict[str, Any]]
    origin: str


@contextmanager
def _parser_view(
    directory: Path, identity: dict[str, dict[str, Any]], origin: str,
) -> Iterator[OutputSnapshot]:
    """Keep the measured receipt separate from the parser's working objects."""
    paths = {name: directory / name for name in identity}
    versions = _versions(paths)
    exposed = {name: facts.copy() for name, facts in identity.items()}
    yield OutputSnapshot(directory, exposed, origin)
    try:
        if exposed != identity or any(
            type(exposed[name]["bytes"]) is not int
            or _stamp(_version(path)) != _stamp(versions[name])
            for name, path in paths.items()
        ):
            raise ValueError("output_changed_during_parse")
    except (OSError, ValueError) as exc:
        raise ValueError("output_changed_during_parse") from exc


@contextmanager
def verified_output_bytes_snapshot(
    contents: Mapping[str, bytes],
    *,
    identity: Mapping[str, dict[str, Any]],
    max_bytes: int,
    max_total_bytes: int,
    temporary_root: Path | None = None,
) -> Iterator[OutputSnapshot]:
    """Expose only exact, bounded memory bytes in a private temporary directory.

    Every source and budget is checked before creating the directory. This
    does not authenticate the supplied identity or grant persistent storage
    authority; callers retain and revalidate their original source receipts.
    Callers may select their verified external temporary root explicitly.
    """
    if (
        type(max_bytes) is not int
        or not 0 <= max_bytes <= _MAX_BYTES
        or type(max_total_bytes) is not int
        or max_total_bytes < 0
    ):
        raise ValueError("output_bytes_budget_invalid")
    if not isinstance(contents, Mapping) or not isinstance(identity, Mapping):
        raise ValueError("output_bytes_mapping_invalid")
    payloads = dict(contents)
    declared = dict(identity)
    if not payloads or payloads.keys() != declared.keys():
        raise ValueError("output_bytes_identity_keys_mismatch")
    checked = {}
    total_bytes = 0
    for name, data in payloads.items():
        if type(name) is not str or not _NAME.fullmatch(name) or name in {".", ".."}:
            raise ValueError("output_name_invalid")
        if type(data) is not bytes:
            raise ValueError("output_bytes_content_invalid")
        item = declared[name]
        if not isinstance(item, Mapping) or set(item) != {"sha256", "bytes"}:
            raise ValueError("output_bytes_identity_invalid")
        expected_digest, size = item["sha256"], item["bytes"]
        if (
            type(expected_digest) is not str
            or not _DIGEST.fullmatch(expected_digest)
            or type(size) is not int
            or size < 0
            or size != len(data)
        ):
            raise ValueError("output_bytes_identity_invalid")
        total_bytes += len(data)
        if len(data) > max_bytes or total_bytes > max_total_bytes:
            raise ValueError("output_bytes_budget_exceeded")
        actual_digest = hashlib.sha256(data).hexdigest()
        if actual_digest != expected_digest.lower():
            raise ValueError("output_bytes_hash_mismatch")
        checked[name] = {"sha256": actual_digest, "bytes": len(data)}
    with TemporaryDirectory(prefix="chem-output-parse-", dir=temporary_root) as temporary:
        directory = Path(temporary).resolve(strict=True)
        for name, data in payloads.items():
            destination = directory / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Distinct receipt keys can alias on the snapshot filesystem.
            if destination.exists() or destination.is_symlink():
                raise ValueError("output_manifest_name_invalid")
            if destination.write_bytes(data) != len(data):
                raise OSError("output_bytes_snapshot_write_incomplete")
        with _parser_view(directory, checked, "collected_bytes") as snapshot:
            yield snapshot


@contextmanager
def verified_output_snapshot(
    paths: Sequence[Path],
    *,
    collection: dict[str, Any] | None = None,
    relative_root: Path | None = None,
    max_total_bytes: int | None = None,
) -> Iterator[OutputSnapshot]:
    if max_total_bytes is not None and (type(max_total_bytes) is not int or max_total_bytes < 0):
        raise ValueError("output_bytes_budget_invalid")
    candidates: dict[str, Path] = {}
    for path in paths:
        name = path.relative_to(relative_root).as_posix() if relative_root is not None else path.name
        if name in candidates and candidates[name].absolute() != path.absolute():
            raise ValueError("output_manifest_name_invalid")
        candidates[name] = path
    if collection is not None:
        if collection.get("collection_status") != "completed":
            raise ValueError("output_collection_incomplete")
        if not collection.get("artifacts"):
            raise ValueError("output_collection_empty")
        manifest = _manifest(collection, candidates=candidates)
        selected = {name: entry.path for name, entry in manifest.items()}
        if not selected:
            raise ValueError("output_parser_source_missing")
    else:
        manifest = {}
        selected = {name: path for name, path in candidates.items()
                    if path.exists() or path.is_symlink()}
    if any(not _NAME.fullmatch(name) or name in {".", ".."} for name in selected):
        raise ValueError("output_name_invalid")
    versions = _versions(selected)
    identity: dict[str, dict[str, Any]] = {}
    remaining = max_total_bytes
    with TemporaryDirectory(prefix="chem-output-parse-") as temporary:
        directory = Path(temporary).resolve(strict=True)
        for name, path in selected.items():
            max_bytes = _MAX_BYTES if remaining is None else min(remaining, _MAX_BYTES)
            data = _read(path, max_bytes=max_bytes)
            if remaining is not None:
                remaining -= len(data)
            digest = hashlib.sha256(data).hexdigest()
            if name in manifest:
                manifest[name].verify(digest, len(data))
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            try:
                with (directory / name).open("xb") as output:
                    if output.write(data) != len(data):
                        raise OSError("output_bytes_snapshot_write_incomplete")
            except FileExistsError as exc:
                raise ValueError("output_manifest_name_invalid") from exc
            identity[name] = {"sha256": digest, "bytes": len(data)}
            del data
        if any(_stamp(_version(path)) != _stamp(versions[name]) for name, path in selected.items()):
            raise ValueError("output_changed_during_capture")
        origin = "collected" if collection is not None else "local_import"
        with _parser_view(directory, identity, origin) as snapshot:
            yield snapshot
        try:
            for name, path in selected.items():
                before = versions[name]
                # A writable mmap can change bytes without updating ctime.
                # Stream the final check rather than allocating another copy.
                with _open_source(path, before) as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if digest != identity[name]["sha256"]:
                    raise ValueError("output_changed_during_parse")
            if any(_stamp(_version(path)) != _stamp(versions[name]) for name, path in selected.items()):
                raise ValueError("output_changed_during_parse")
        except (ValueError, OSError) as exc:
            raise ValueError("output_changed_during_parse") from exc
