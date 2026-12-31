"""Resumable project reorganization using existing project-task persistence.

Only explicitly mapped material moves. Inventory and unknown-purpose material
remain visible until resolved; a partial migration is never reported complete.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import uuid
from copy import deepcopy
from pathlib import Path, PurePosixPath

from project_layout import (
    LOCAL_DIRECTORIES,
    directory_path,
    ensure_project,
    layout_state,
    replace_text,
    save_layout_state,
    update_overview,
)


def mapped_path(value, mappings):
    """Rewrite exact paths and descendants, longest prefix first."""
    if not isinstance(value, str):
        return value
    for old, new in sorted(mappings.items(), key=lambda x: len(x[0]), reverse=True):
        if value == old or value.startswith(old.rstrip("/") + "/"):
            return new + value[len(old):]
    return value


def mapped_document(value, mappings):
    if isinstance(value, dict):
        return {k: mapped_document(v, mappings) for k, v in value.items()}
    if isinstance(value, list):
        return [mapped_document(v, mappings) for v in value]
    return mapped_path(value, mappings)


def inventory(root, *, retained_root_files=(), retained_directories=()):
    root = Path(root).resolve()
    retained_files = {str(name) for name in retained_root_files}
    retained_dirs = {str(name) for name in retained_directories}
    if any(not name or name in {".", ".."} or "/" in name or "\\" in name for name in retained_files | retained_dirs):
        raise ValueError("layout_retained_exception_name_invalid")
    files = size = 0
    deep, misplaced = [], []
    for parent, dirs, names in os.walk(root, followlinks=False):
        rel = Path(parent).relative_to(root)
        # The recycle bin is retained, never rediscovered as project input.
        dirs[:] = [d for d in dirs if d not in {"回收站", ".git", ".serena"} and not d.startswith("._")]
        if len(rel.parts) > 3 and (not rel.parts or rel.parts[0] not in retained_dirs):
            deep.append(str(rel))
        for name in names:
            if name.startswith("._"):
                continue
            path = Path(parent) / name
            if not path.is_symlink():
                files += 1
                size += path.stat().st_size
    for path in root.iterdir():
        if path.name not in {*LOCAL_DIRECTORIES, "00_项目概览.md", "AGENTS.md", ".git", ".serena"} \
                and path.name not in retained_files and path.name not in retained_dirs \
                and not path.name.startswith("._"):
            misplaced.append(path.name)
    root_names = {item.name for item in root.iterdir()}
    retained = sorted((retained_files | retained_dirs) & root_names)
    return {"files": files, "bytes": size, "deep_directories": deep,
            "unassigned": sorted(misplaced),
            "missing_directories": [d for d in LOCAL_DIRECTORIES if not (root / d).is_dir()],
            "retained_exceptions": retained,
            "data_access_status": "complete",
            "layout_policy_status": "exception_recorded" if retained and not misplaced and not deep else "compliant" if not misplaced and not deep else "pending"}


def tree_identity(path):
    """Hash bytes and links without following directory links."""
    path = Path(path)
    entries = {}
    paths = [path] if not path.is_dir() or path.is_symlink() else [path, *path.rglob("*")]
    for child in sorted(paths):
        name = "." if child == path else child.relative_to(path).as_posix()
        if child.is_symlink():
            entries[name] = {"link": os.readlink(child)}
        elif child.is_file():
            with child.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            entries[name] = {"sha256": digest, "bytes": child.stat().st_size}
        elif child.is_dir():
            entries[name] = {"directory": True}
        else:
            raise ValueError("migration_unsupported_file_type")
    return entries


def _unique_destination(destination, reserved):
    candidate = destination
    n = 2
    suffix = ".tar.gz" if destination.name.endswith(".tar.gz") else destination.suffix
    stem = destination.name[:-len(suffix)] if suffix else destination.name
    sequence = re.fullmatch(r"(.*_)(\d{2,})", destination.name)
    while candidate.exists() or candidate.is_symlink() or str(candidate) in reserved:
        candidate = destination.with_name(f"{sequence[1]}{int(sequence[2]) + n - 1:02d}" if sequence else stem + f"_{n:02d}" + suffix)
        n += 1
    return candidate


def _source(root, value):
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if ".." in path.parts or not path.is_relative_to(root) or path == root:
        raise ValueError("migration_source_outside_project")
    if path.relative_to(root).parts[0] == "回收站":
        raise ValueError("recycle_bin_is_not_a_migration_source")
    # A leaf symlink can be moved; directory aliases may not redirect traversal.
    for parent in path.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("migration_source_parent_symlink")
    return path


def _active_paths(arguments):
    from project_tasks import read_task_authority_scope

    paths = set()
    for row in read_task_authority_scope(arguments, limit=10000):
        record = row["payload"].get("record") or {}
        if record.get("submission_uncertain") or (record.get("job_ids") and not record.get("scheduler_terminal_confirmed")):
            ctx = record.get("context") or {}
            paths.update(str(ctx[k]) for k in ("workdir", "local_bundle_dir", "remote_workdir") if ctx.get(k))
    import monitor_storage
    from project_background import _worker_is_alive
    from servers.authorization import configured_authorization_context

    evidence = Path(configured_authorization_context(arguments)["evidence_root"])
    for directory in monitor_storage.registered_directories(evidence):
        state = monitor_storage.read(directory, "state.json") or {}
        if _worker_is_alive(directory) is not False:
            settings = state.get("settings") or {}
            paths.update(str(p) for p in settings.get("workdirs") or [])
            if settings.get("workdir"):
                paths.add(str(settings["workdir"]))
    return paths


def _touches_active(source, active):
    return any(str(source) == path or path.startswith(str(source) + "/")
               or str(source).startswith(path + "/") for path in active)


# A relative directory such as "relax" is also a common task ID, family
# or label. Only project-relative path slots can use relative mappings.
_LOCAL_PATH_FIELDS = {
    "workdir", "local_bundle_dir", "source_directory", "input_path", "input_paths",
    "manifest_path", "project_lease_path", "tpr_path",
}


def _source_file_maps(record):
    # Native preparation stores project-relative paths as dictionary keys.
    for section in (record, record.get("preparation_plan") or {}):
        for key in ("source_input_identity", "source_input_observations"):
            if isinstance(section.get(key), dict):
                yield section, key


def _local_paths(record):
    for section in ("context", "preparation_plan"):
        values = record.get(section) or {}
        for field in _LOCAL_PATH_FIELDS.intersection(values):
            yield values, field
        # A bare input_file names a member of the sealed bundle, not a
        # relative source at the project root.
        if "/" in str(values.get("input_file") or ""):
            yield values, "input_file"


def _current_references(arguments):
    from project_tasks import read_task_authority_scope

    root = Path(arguments["project_root"]).resolve()
    paths = set()

    def visit(value):
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str) and value.startswith(str(root) + "/"):
            paths.add(value)

    for row in read_task_authority_scope(arguments, limit=10000):
        record = row["payload"].get("record") or {}
        for key in ("context", "preparation_plan", "input_identity", "output_identity", "analysis_input_identity"):
            visit(record.get(key))
        for values, field in _local_paths(record):
            value = values[field]
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, str) and item:
                    paths.add(str(root / item))
        for values, field in _source_file_maps(record):
            paths.update(str(root / path) for path in values[field])
        retained = record.get("retained_vasp_collection") or {}
        if retained.get("directory_relative"):
            paths.add(str(root / retained["directory_relative"]))
    return paths


def _plan(arguments):
    root = Path(arguments["project_root"]).resolve()
    planned, reserved = [], set()
    active = _active_paths(arguments)
    referenced = None
    requested = list(arguments.get("layout_moves") or [])
    sources = {str(_source(root, item["source"])) for item in requested}
    for path in sorted(root.glob("*.md")):
        if "台账" in path.name and str(path) not in sources:
            requested.append({"source": str(path), "destination": "01_资料/方法依据/" + path.name,
                              "reason": "人工内容整合到项目概览, 原文保留为资料"})
    for item in requested:
        source = _source(root, item["source"])
        dest = Path(item["destination"])
        if not dest.is_absolute():
            dest = root / dest
        if item.get("archive"):
            if not dest.name.endswith(".tar.gz") or dest.relative_to(root).parts[0] != "回收站":
                raise ValueError("historical_archive_requires_recycle_destination")
            directory_path(root, dest.parent)
        elif source.is_dir() and not source.is_symlink():
            directory_path(root, dest)
            for child in source.rglob("*"):
                if child.is_dir() and not child.is_symlink():
                    directory_path(root, dest / child.relative_to(source))
        else:
            directory_path(root, dest.parent)
        if dest == source or dest.is_relative_to(source):
            raise ValueError("migration_destination_inside_source")
        dest = _unique_destination(dest, reserved)
        reserved.add(str(dest))
        state = "pending_active" if _touches_active(source, active) else "planned"
        if dest.relative_to(root).parts[0] == "回收站":
            if referenced is None:
                referenced = _current_references(arguments)
            if _touches_active(source, referenced):
                state = "pending_reference"
        planned.append({"source": str(source), "destination": str(dest),
                        "reason": item["reason"], "archive": bool(item.get("archive")), "state": state})
    # Parent/child moves make interruption order ambiguous. Flatten leaves first.
    for index, item in enumerate(planned):
        if any(Path(other["source"]).is_relative_to(item["source"])
               or Path(item["source"]).is_relative_to(other["source"])
               for other in planned[index + 1:]):
            raise ValueError("migration_overlapping_sources")
    return planned


def _archive_source_identity(path):
    # A byte-identical replacement is still a different deletion target.
    # lstat also binds a leaf symlink without following its target.
    info = path.lstat()
    return [info.st_dev, info.st_ino, getattr(info, "st_birthtime_ns", info.st_ctime_ns)]


def _archive(source, destination, expected, *, moved=False, source_identity=None):
    if destination.is_symlink():
        raise ValueError("migration_destination_conflict")
    if not destination.exists():
        if moved:
            raise ValueError("migration_archive_missing")
        # A predictable .partial may predate this operation. Publish only
        # complete private bytes and never replace a concurrent writer.
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".chem-archive-") as staging:
            temporary = Path(staging) / "data"
            with tarfile.open(temporary, "x:gz", dereference=False) as archive:
                archive.add(source, arcname=source.name)
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise ValueError("migration_destination_conflict") from exc
            except OSError as exc:
                if exc.errno not in {errno.ENOTSUP, errno.EPERM, errno.ENOSYS, errno.EXDEV}:
                    raise
                # On filesystems without hard links use exclusive creation.
                # A short copy still cannot pass verification or retire source.
                with destination.open("xb") as output, temporary.open("rb") as data:
                    shutil.copyfileobj(data, output)
    observed = {}
    with tarfile.open(destination, "r:gz") as archive:
        for member in archive:
            relative = Path(member.name).relative_to(source.name).as_posix()
            if relative in observed:
                raise ValueError("migration_archive_member_invalid")
            if member.isfile():
                with archive.extractfile(member) as handle:
                    observed[relative] = {"sha256": hashlib.file_digest(handle, "sha256").hexdigest(), "bytes": member.size}
            elif member.issym():
                observed[relative] = {"link": member.linkname}
            elif member.isdir():
                observed[relative] = {"directory": True}
            else:
                raise ValueError("migration_archive_member_invalid")
    if observed != expected:
        raise ValueError("migration_archive_verification_failed")
    if not moved and (source.exists() or source.is_symlink()):
        if tree_identity(source) != expected or _archive_source_identity(source) != source_identity:
            raise ValueError("migration_source_changed")
        if source.is_dir() and not source.is_symlink():
            shutil.rmtree(source)
        else:
            source.unlink()


def _verify_relocated_tree(move, state):
    """Allow only checkpointed reference rewrites when resuming a moved tree."""
    destination = Path(move["destination"])
    observed = tree_identity(destination)
    expected = move["identity"]
    if observed == expected:
        return
    if move["state"] == "moved" and observed.keys() == expected.keys():
        mappings = {m["source"]: m["destination"] for m in state["moves"]
                    if m["state"] in {"moved", "done"} and not m["archive"]}
        links = {mapped_path(path, mappings): mapped_path(target, mappings)
                 for path, target in state["links"]}
        for name, item in observed.items():
            if item == expected[name]:
                continue
            path = destination / name
            if ("sha256" in expected[name] and "sha256" in item
                    and item["sha256"] == state.get("reference_hashes", {}).get(str(path))):
                continue
            if ("link" in expected[name] and str(path) in links
                    and item.get("link") == os.path.relpath(links[str(path)], path.parent)):
                continue
            break
        else:
            return
    raise ValueError("migration_destination_verification_failed")


def _update_references(root, mappings, links, *, reference_files=(), before_update=None):
    for original, target in links:
        path = Path(mapped_path(original, mappings))
        updated_target = mapped_path(target, mappings)
        if str(path) == original and updated_target == target:
            continue
        target = updated_target
        if path.is_symlink():
            desired = os.path.relpath(target, path.parent)
            if os.readlink(path) != desired:
                with tempfile.TemporaryDirectory(dir=path.parent, prefix=".chem-link-") as staging:
                    temporary = Path(staging) / "link"
                    temporary.symlink_to(desired)
                    os.replace(temporary, path)
    # Preserve original JSON/JSONL evidence. Current task state is rebound below.
    for parent, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in {"回收站", ".git", ".serena"}]
        for name in names:
            path = Path(parent) / name
            relative = path.relative_to(root)
            explicit = str(path) in reference_files
            current = relative.parts[0] in {"04_分析", "06_脚本"} or name == "00_项目概览.md" or explicit
            if not current or path.is_symlink() or (not explicit and path.suffix.lower() not in {".py", ".sh", ".md", ".mjs", ".txt"}) or path.stat().st_size > 4_000_000:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeError:
                continue
            changed = text
            original_path = Path(mapped_path(str(path), {new: old for old, new in mappings.items()}))
            for old, new in sorted(mappings.items(), key=lambda x: len(x[0]), reverse=True):
                alternatives = {old: new, Path(old).relative_to(root).as_posix(): Path(new).relative_to(root).as_posix()}
                relative_old = os.path.relpath(old, original_path.parent)
                if relative_old not in {".", ".."}:
                    alternatives[relative_old] = os.path.relpath(new, path.parent)
                for old_text, new_text in alternatives.items():
                    replacement = new_text
                    changed = re.sub(r"(?<![\w./-])" + re.escape(old_text) + r"(?=$|[/\s'\"#?)\]>,])",
                                     lambda _, replacement=replacement: replacement, changed)
            if changed != text:
                if before_update:
                    before_update(path, text, changed)
                replace_text(path, changed)


def _at_site(data, target):
    from chem_compute_core.runtime_support import normalize_remote_target

    origins = [data, data.get("settings") or {}, data.get("context") or {}]
    sites = {normalize_remote_target(origin[key]) for origin in origins
             for key in ("target", "remote_target") if origin.get(key)}
    return sites == {normalize_remote_target(target)}


def _rebind_site_layout(payload, mappings, target):
    from project_layout import analysis_request_key

    updated = deepcopy(payload)
    for item in updated.get("runs", {}).values():
        if _at_site(item, target) and item.get("remote_workdir"):
            path = mapped_path(item["remote_workdir"], mappings)
            if path != item["remote_workdir"]:
                item.update(remote_workdir=path, remote_name=PurePosixPath(path).name)
    analyses = {}
    for key, item in updated.get("analyses", {}).items():
        if _at_site(item, target):
            if item.get("remote"):
                item["remote"] = mapped_path(item["remote"], mappings)
            sources = item.get("sources") or {}
            if sources.get("remote_workdir"):
                new = mapped_path(sources["remote_workdir"], mappings)
                if new != sources["remote_workdir"]:
                    sources["remote_workdir"] = new
                    key = analysis_request_key(sources, item["parameters"])
        if key in analyses:
            raise ValueError("migration_binding_conflict")
        analyses[key] = item
    if "analyses" in updated:
        updated["analyses"] = analyses
    return updated


def _rebind_task_paths(record, mappings, relative):
    for key in ("context", "preparation_plan", "input_identity", "output_identity",
                "analysis_input_identity", "retained_vasp_collection", "prepared_local_bundle_dir"):
        if key in record:
            record[key] = mapped_document(record[key], mappings)
    if not relative:
        return
    for values, field in _local_paths(record):
        values[field] = mapped_document(values[field], relative)
    for values, field in _source_file_maps(record):
        indexed = values[field]
        updated = {mapped_path(path, relative): identity for path, identity in indexed.items()}
        if len(updated) != len(indexed):
            raise ValueError("migration_binding_conflict")
        values[field] = updated
    retained = record.get("retained_vasp_collection") or {}
    if "directory_relative" in retained:
        retained["directory_relative"] = mapped_path(retained["directory_relative"], relative)
    for item in retained.get("artifacts") or []:
        if "relative_path" in item:
            item["relative_path"] = mapped_path(item["relative_path"], relative)


def rebind_records(arguments, mappings, *, remote_target=None):
    from chem_compute_ops._file_lock import project_file_lock
    from project_tasks import (
        _calculation_id,
        _persist_task_authority,
        latest_task,
        read_task_authority_scope,
        task_directory,
    )
    from task_record_storage import task_event

    root = Path(arguments["project_root"]).resolve()
    relative = {str(Path(old).relative_to(root)): str(Path(new).relative_to(root))
                for old, new in mappings.items() if Path(old).is_relative_to(root) and Path(new).is_relative_to(root)}
    if remote_target:
        relative = {}
    for row in read_task_authority_scope(arguments, limit=10000):
        old = row["payload"].get("record")
        if not old:
            continue
        args = {**arguments, "task_id": old["task_id"]}
        directory, _ = task_directory(args)
        # A cold legacy import has an authority row but no per-task lock directory yet.
        directory.mkdir(parents=True, exist_ok=True)
        with project_file_lock(directory / "events"):
            old = latest_task(args)
            if remote_target and not _at_site(old, remote_target):
                continue
            record = deepcopy(old)
            _rebind_task_paths(record, mappings, relative)
            if record == old:
                continue
            record.setdefault("calculation_origin", {
                "directory": old["context"].get("remote_workdir") or old["context"].get("workdir"),
                "context_paths": {},
            })
            origin = record["calculation_origin"].setdefault("context_paths", {})
            for field, value in old.get("context", {}).items():
                if record["context"].get(field) != value:
                    origin.setdefault(field, deepcopy(value))
            record.update(event_id=uuid.uuid4().hex, recorded_at_ns=max(time.time_ns(), old["recorded_at_ns"] + 1), action="path_migration")
            record["path_migrations"] = [*old.get("path_migrations", []), mappings]
            if _calculation_id(record) != _calculation_id(old):
                raise ValueError("migration_changed_calculation_identity")
            _persist_task_authority(args, record, history_payload=task_event(record, old))
    # Monitor directories and storage keys stay stable outside the project. Only
    # current settings are rebound; event/snapshot/delivery/ack identities survive.
    import monitor_storage
    from project_background import _worker_is_alive
    from servers.authorization import configured_authorization_context

    evidence = Path(configured_authorization_context(arguments)["evidence_root"])
    for directory in monitor_storage.registered_directories(evidence):
        state = monitor_storage.read(directory, "state.json")
        if not state or (remote_target and not _at_site(state, remote_target)):
            continue
        updated = mapped_document(state, mappings)
        if updated != state:
            if monitor_storage.legacy_worker_storage(directory) or _worker_is_alive(directory) is not False:
                raise ValueError("active_monitor_path_migration_pending")
            monitor_storage.write(directory, "state.json", updated)
    backend, key, current = layout_state(arguments)
    if remote_target:
        if current:
            payload = _rebind_site_layout(current.payload, mappings, remote_target)
            if payload != current.payload and not save_layout_state(backend, key, current, payload):
                raise ValueError("migration_binding_conflict")
        return  # Imported local file paths never belong to a remote migration.
    if current:
        payload = mapped_document(current.payload, mappings)
        from project_layout import analysis_request_key

        payload["analyses"] = {
            analysis_request_key(item["sources"], item["parameters"]): item
            for item in payload.get("analyses", {}).values()
        }
        if payload != current.payload and not save_layout_state(backend, key, current, payload):
            raise ValueError("migration_binding_conflict")
    from project_tasks import _task_authority_store
    from task_record_migration import FILE_SCOPE, _put

    backend = _task_authority_store(arguments)
    prefix = hashlib.sha256(str(root).encode()).hexdigest() + ":"
    for row in backend.read_scope(FILE_SCOPE, entity_prefix=prefix, limit=10_000):
        original = row.payload.get("current_path") or row.payload["path"]
        updated = mapped_path(original, mappings)
        if updated != original:
            _put(backend, row.key, {**row.payload, "current_path": updated})


def _remote_document(execution):
    """Accept only complete transport receipts containing one JSON object."""
    if not (
        isinstance(execution, dict) and execution.get("status") == "completed"
        and type(execution.get("exit_code")) is int and execution["exit_code"] == 0
        and not any(execution.get(key) for key in (
            "timed_out", "stdout_truncated", "stderr_truncated", "failure_class", "blockers",
        ))
    ):
        return None
    try:
        body = json.loads(execution.get("stdout"))
    except (TypeError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _remote_tree_identity(value):
    if not isinstance(value, dict) or value.get(".") != {"directory": True}:
        return False
    for name, entry in value.items():
        if not name or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
            return False
        if entry == {"directory": True}:
            continue
        if not (
            isinstance(entry, dict) and set(entry) == {"sha256", "bytes"}
            and type(entry["bytes"]) is int and entry["bytes"] >= 0
            and re.fullmatch("[0-9a-f]{64}", str(entry["sha256"]))
        ):
            return False
    return True


def _authorize_remote_layout(arguments, root, moves):
    from chem_compute_ops.project_authorization import validate_project_lease_scope

    lease = validate_project_lease_scope(
        arguments, target=arguments["target"], engine=arguments.get("engine") or "vasp",
        operation="prepare", remote_paths=[root, *(m[k] for m in moves for k in ("source", "destination"))],
    )
    if lease.get("status") != "authorized":
        return {**lease, "status": "blocked", "takeover_complete": False, "moves": moves}
    return None


def organize_remote_project(arguments, executor, *, inventory_pass=False):
    """Move own, inactive directories within the already bound remote root."""
    from chem_mcp_shared import quote_linux
    from project_remote_inputs import mutation, scoped_paths

    root = str(arguments.get("remote_root") or "").rstrip("/")
    moves = []
    reserved = set()
    for item in arguments.get("remote_layout_moves") or []:
        source = str(PurePosixPath(root) / item["source"])
        scoped_paths(arguments, source)
        destination = str(directory_path(root, item["destination"], remote=True))
        scoped_paths(arguments, destination)
        if PurePosixPath(destination).parent == PurePosixPath(root):
            raise ValueError("remote_migration_run_directory_required")
        if source == destination or PurePosixPath(destination).is_relative_to(source):
            raise ValueError("migration_destination_inside_source")
        if (PurePosixPath(source).is_relative_to(destination)
                or _touches_active(source, reserved) or _touches_active(destination, reserved)):
            raise ValueError("remote_migration_overlapping_paths")
        reserved.update((source, destination))
        moves.append({"source": source, "destination": destination, "reason": item["reason"]})
    if arguments.get("execute") is not True:
        return {"status": "planned", "moves": moves}
    if executor is None:
        raise ValueError("remote_migration_executor_required")
    if not (arguments.get("project_lease_path") or arguments.get("lease_id")):
        raise ValueError("remote_migration_project_lease_required")
    if denied := _authorize_remote_layout(arguments, root, moves):
        return denied
    digest = hashlib.sha256(json.dumps([arguments["target"], root, moves], sort_keys=True).encode()).hexdigest()
    backend, key, current = layout_state(arguments, "remote-migration:" + digest)
    state = deepcopy(current.payload) if current else {"moves": moves}
    if not current and not save_layout_state(backend, key, current, state):
        raise ValueError("migration_state_conflict")
    for item in state["moves"]:
        if item.get("state") == "done":
            continue
        source, destination = item["source"], item["destination"]
        active = _active_paths(arguments)
        if _touches_active(source, active) or _touches_active(destination, active):
            item["state"] = "pending_active"
            current = backend.read(key)
            if not save_layout_state(backend, key, current, state):
                raise ValueError("migration_state_conflict")
            continue
        # The manifest stays in the existing DB. It permits an interrupted mv to
        # be recognized by content, without a parallel remote receipt file.
        config = {"root": root, "source": source, "destination": destination,
                  "expected": item.get("identity")}
        script = f"""set -euo pipefail
umask 077
python3 - {quote_linux(json.dumps(config))} <<'PY'
import hashlib,json,os,pwd,stat,subprocess,sys
from pathlib import Path
c=json.loads(sys.argv[1])
root,source,dest=(Path(c[k]) for k in ('root','source','destination'))
uid=os.geteuid()

def own(path):
    st=path.lstat()
    if st.st_uid!=uid or stat.S_ISLNK(st.st_mode):
        raise ValueError('remote_migration_owner_or_link_invalid')
    return st

def checked_dir(path):
    if not stat.S_ISDIR(own(path).st_mode) or path.resolve()!=path:
        raise ValueError('remote_migration_directory_invalid')

def idle():
    user=pwd.getpwuid(uid).pw_name
    queue=subprocess.check_output(['squeue','-h','-u',user,'-o','%Z'],universal_newlines=True)
    for line in queue.splitlines():
        if not line.strip(): continue
        active=Path(line.strip())
        if not active.is_absolute() or any(p==active or p in active.parents or active in p.parents for p in (source,dest)):
            sys.exit('MIGRATION_PENDING_ACTIVE')

def identity(base):
    checked_dir(base)
    if root not in base.parents: raise ValueError('remote_migration_source_invalid')
    result={{}}
    def visit(p):
        name=str(p.relative_to(base))
        st=own(p)
        if stat.S_ISDIR(st.st_mode):
            result[name]={{'directory':True}}
            for child in sorted(p.iterdir()): visit(child)
        elif stat.S_ISREG(st.st_mode):
            h=hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1048576),b''): h.update(block)
            result[name]={{'sha256':h.hexdigest(),'bytes':st.st_size}}
        else:
            raise ValueError('remote_migration_regular_file_required')
    visit(base)
    return result

checked_dir(root)
idle()
if source.is_symlink() or dest.is_symlink(): raise ValueError('remote_migration_symlink_requires_mapping')
expected=c['expected']
if source.exists():
    if dest.exists(): raise ValueError('remote_migration_destination_conflict')
    observed=identity(source)
    if expected is None:
        print(json.dumps({{'status':'inventoried','identity':observed}}))
        sys.exit(0)
    if observed!=expected: raise ValueError('remote_migration_identity_conflict')
    if any(len((dest/name).relative_to(root).parts)>3 for name,item in expected.items() if item.get('directory')):
        raise ValueError('layout_directory_depth_exceeded')
    for role in ('calculations','analyses','exports'):
        p=root/role
        p.mkdir(exist_ok=True)
        checked_dir(p)
    dest.parent.mkdir(exist_ok=True)
    checked_dir(dest.parent)
    idle()
    subprocess.run(['mv','-nT','--',str(source),str(dest)],check=True)
    if source.exists() or source.is_symlink(): raise ValueError('remote_migration_destination_conflict')
elif expected is None:
    raise ValueError('remote_migration_source_missing')
if identity(dest)!=expected: raise ValueError('remote_migration_readback_failed')
print(json.dumps({{'status':'moved','identity':expected}}))
PY"""
        execution = mutation(arguments, executor, script, paths=[root, source, destination],
                             engine=arguments.get("engine") or "vasp", action="project_layout_migration")
        item["execution"] = {k: execution.get(k) for k in ("status", "exit_code", "stderr")}
        observed = _remote_document(execution)
        expected = item.get("identity")
        if execution.get("status") != "completed":
            item["state"] = "pending_active" if "MIGRATION_PENDING_ACTIVE" in str(execution.get("stderr")) else "blocked"
        elif (
            not observed or observed.get("status") != ("moved" if expected is not None else "inventoried")
            or not _remote_tree_identity(observed.get("identity"))
            or (expected is not None and observed["identity"] != expected)
        ):
            item["state"] = "blocked"
            item["execution"]["blockers"] = ["remote_migration_receipt_invalid"]
        else:
            item["identity"] = observed["identity"]
            item["state"] = observed["status"]
        current = backend.read(key)
        if not save_layout_state(backend, key, current, state):
            raise ValueError("migration_state_conflict")
        if item["state"] == "moved":
            rebind_records(arguments, {source: destination}, remote_target=arguments["target"])
            item["state"] = "done"
            current = backend.read(key)
            if not save_layout_state(backend, key, current, state):
                raise ValueError("migration_state_conflict")
    if not inventory_pass and any(item.get("state") == "inventoried" for item in state["moves"]):
        return organize_remote_project(arguments, executor, inventory_pass=True)
    if denied := _authorize_remote_layout(arguments, root, moves):
        return denied
    retained = json.dumps({
        "root_files": list(arguments.get("retained_root_files") or []),
        "directories": list(arguments.get("retained_directories") or []),
    }, ensure_ascii=True, separators=(",", ":"))
    scan = "\n".join([
        "python3 - " + quote_linux(root) + " " + quote_linux(retained) + " <<'PY'",
        "import json,os,sys",
        "from pathlib import Path",
        "root=Path(sys.argv[1]); policy=json.loads(sys.argv[2]); retained=set(policy['root_files'])|set(policy['directories']); keep=set(policy['directories']); deep=[]; files=0; size=0",
        "if root.resolve()!=root or root.stat().st_uid!=os.geteuid(): raise ValueError('remote_migration_root_invalid')",
        "def fail(error): raise error",
        "for parent,dirs,names in os.walk(root,followlinks=False,onerror=fail):",
        " if any(p.is_symlink() or p.lstat().st_uid!=os.geteuid() for p in (Path(parent)/n for n in dirs+names)): raise ValueError('remote_migration_owner_or_link_invalid')",
        " rel=Path(parent).relative_to(root)",
        " if len(rel.parts)>3 and (not rel.parts or rel.parts[0] not in keep): deep.append(str(rel))",
        " for name in names:",
        "  p=Path(parent)/name",
        "  if not p.is_symlink(): files+=1; size+=p.stat().st_size",
        "required={'calculations','analyses','exports'}; allowed=required|retained",
        "unassigned=sorted(p.name for p in root.iterdir() if p.name not in allowed)",
        "print(json.dumps({'unassigned':unassigned,",
        " 'deep_directories':deep,'files':files,'bytes':size,'missing_directories':sorted(n for n in required if not (root/n).is_dir()),",
        " 'retained_exceptions':sorted(retained & {p.name for p in root.iterdir()}),'data_access_status':'complete',",
        " 'layout_policy_status':'exception_recorded' if retained and not deep and not unassigned else 'compliant' if not deep and not unassigned else 'pending'}))",
        "PY",
    ])
    scanned = executor(target=arguments["target"], remote_command="bash -lc " + quote_linux(scan),
                       timeout_seconds=120, expected_outputs=[], tool_id="project-layout-inventory",
                       side_effect_level="P3_remote_read")
    observed = _remote_document(scanned)
    if not observed or observed.get("data_access_status") != "complete" or not all(
        isinstance(observed.get(field), list) for field in ("unassigned", "deep_directories", "missing_directories")
    ) or not all(type(observed.get(field)) is int and observed[field] >= 0 for field in ("files", "bytes")):
        observed = None
    complete = (
        all(item.get("state") == "done" for item in state["moves"])
        and observed is not None and observed.get("layout_policy_status") in ("compliant", "exception_recorded")
        and not any(observed[field] for field in ("unassigned", "deep_directories", "missing_directories"))
    )
    return {"status": "organized" if complete else "migration_pending", "moves": state["moves"],
            "inventory": observed, "inventory_status": "completed" if observed else "unavailable",
            "data_access_status": observed.get("data_access_status") if observed else "unavailable",
            "layout_policy_status": observed.get("layout_policy_status") if observed else "unavailable",
            "takeover_complete": complete, "migration_ref": "chem-layout://" + key.entity_id}


def _legacy_selection(arguments, root):
    from task_record_migration import preflight_legacy_documents

    documents = []
    for value in arguments.get("legacy_record_paths") or []:
        path = _source(root, value)
        candidates = sorted(path.rglob("*.json")) + sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
        documents.extend(doc for doc in candidates if not doc.is_symlink() and doc.suffix in {".json", ".jsonl"})
    return preflight_legacy_documents(arguments, documents) if documents else []


def organize_project(arguments, executor=None):
    from chem_compute_ops._file_lock import project_file_lock
    from servers.authorization import configured_authorization_context

    root = Path(arguments["project_root"]).resolve()
    if arguments.get("remote_layout_moves"):
        if arguments.get("execute") is not True:
            return organize_remote_project(arguments, executor)
        context = configured_authorization_context(arguments)
        with project_file_lock(Path(context["evidence_root"]) / "layout-migration"):
            return organize_remote_project(arguments, executor)
    retained_files = arguments.get("retained_root_files") or []
    retained_dirs = arguments.get("retained_directories") or []
    if arguments.get("execute") is not True:
        _legacy_selection(arguments, root)
        return {"status": "planned", "inventory": inventory(root, retained_root_files=retained_files, retained_directories=retained_dirs), "moves": _plan(arguments)}
    context = configured_authorization_context(arguments)
    lock = Path(context["evidence_root"]) / "layout-migration"
    with project_file_lock(lock):
        ensure_project(root)
        # A move retry must work even once the original paths are gone.
        # Without moves, however, [] is not the identity of an import batch.
        selection = None
        scope = arguments.get("layout_moves") or []
        if not scope and arguments.get("legacy_record_paths"):
            selection = _legacy_selection(arguments, root)
            scope = {"documents": [(item.path.relative_to(root).as_posix(), item.sha256)
                                   for item in selection]}
        digest = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
        backend, key, current = layout_state(arguments, "migration:" + digest)
        state = deepcopy(current.payload) if current else {"moves": _plan(arguments), "links": []}
        if not current:
            state["overview_sources"] = []
            for move in state["moves"]:
                path = Path(move["source"])
                if path.parent == root and "台账" in path.name and path.suffix == ".md":
                    state["overview_sources"].append({"path": str(path), "text": path.read_text(encoding="utf-8")})
            for parent, dirs, names in os.walk(root, followlinks=False):
                dirs[:] = [d for d in dirs if d not in {"回收站", ".git", ".serena"}]
                for name in [*dirs, *names]:
                    path = Path(parent) / name
                    if path.is_symlink():
                        state["links"].append([str(path), str(path.resolve())])
            from task_record_migration import import_document, import_task_events

            imported = []
            if selection is None:
                selection = _legacy_selection(arguments, root)
            for item in selection:
                if item.document_only:
                    imported.append(import_document(arguments, item.path, expected_sha256=item.sha256,
                                                    task_ids=[item.task_id] if item.task_id else []))
                else:
                    receipt = import_task_events({**arguments, "task_id": item.task_id}, [item.path],
                                                 expected_sha256=item.sha256)
                    imported.extend(receipt["documents"])
            state["imported_records"] = imported

        def checkpoint():
            nonlocal current
            if not save_layout_state(backend, key, current, state):
                raise ValueError("migration_state_conflict")
            current = backend.read(key)

        checkpoint()
        overview = root / "00_项目概览.md"
        text = overview.read_text(encoding="utf-8")
        for item in state.get("overview_sources", []):
            marker = "<!-- original-ledger:" + hashlib.sha256(item["path"].encode()).hexdigest() + " -->"
            if marker not in text:
                text += "\n\n" + marker + "\n\n" + item["text"]
        replace_text(overview, text)
        active = _active_paths(arguments)
        referenced = _current_references(arguments)
        for move in state["moves"]:
            if move["state"] == "done":
                continue
            source = _source(root, move["source"])
            destination = Path(move["destination"])
            directory_path(root, destination.parent if destination.parent != root else destination)
            # The checkpoint owns the destination now. A new file at the old
            # path is independent, even if its bytes happen to be identical.
            if move["state"] == "moved":
                if move["archive"]:
                    _archive(source, destination, move["identity"], moved=True)
                else:
                    _verify_relocated_tree(move, state)
                continue
            recycling = destination.relative_to(root).parts[0] == "回收站"
            if recycling:
                if _touches_active(source, referenced):
                    move["state"] = "pending_reference"
                    checkpoint()
                    continue
                for link, target in state["links"]:
                    if (target == str(source) or target.startswith(str(source) + "/")) and not Path(link).is_relative_to(source):
                        raise ValueError("recycled_material_still_referenced:" + link)
            if _touches_active(source, active):
                move["state"] = "pending_active"
                checkpoint()
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if "identity" not in move:
                if move["archive"]:
                    state.setdefault("archive_sources", {})[str(source)] = _archive_source_identity(source)
                move["identity"] = tree_identity(source)
                checkpoint()
            if move["archive"]:
                _archive(source, destination, move["identity"],
                         source_identity=state.get("archive_sources", {}).get(str(source)))
            elif source.exists() or source.is_symlink():
                if tree_identity(source) != move["identity"]:
                    raise ValueError("migration_source_changed")
                if destination.exists() or destination.is_symlink():
                    raise ValueError("migration_destination_conflict")
                os.rename(source, destination)
            if not move["archive"]:
                _verify_relocated_tree(move, state)
            move["state"] = "moved"
            checkpoint()
        # A completed move no longer owns its source path. It may be in use
        # again when a different, previously active move becomes eligible.
        completed = {m["source"]: m["destination"] for m in state["moves"]
                     if m["state"] == "done" and not m["archive"]}
        mappings = {m["source"]: m["destination"] for m in state["moves"]
                    if m["state"] == "moved" and not m["archive"]}

        def retain_reference(path, original, changed):
            state.setdefault("reference_originals", {}).setdefault(str(path), original)
            state.setdefault("reference_hashes", {})[str(path)] = hashlib.sha256(changed.encode()).hexdigest()
            checkpoint()

        if mappings:
            reference_files = [mapped_path(str(_source(root, p)), {**completed, **mappings})
                               for p in arguments.get("reference_files") or []]
            links = [(mapped_path(path, completed), mapped_path(target, completed))
                     for path, target in state["links"]]
            _update_references(root, mappings, links, reference_files=reference_files,
                               before_update=retain_reference)
        if any(move["state"] == "moved" for move in state["moves"]):
            rebind_records(arguments, mappings)
        for move in state["moves"]:
            if move["state"] == "moved":
                move["state"] = "done"
        checkpoint()
        update_overview(arguments)
        after = inventory(root, retained_root_files=retained_files, retained_directories=retained_dirs)
        complete = not (after["deep_directories"] or after["unassigned"] or any(m["state"] != "done" for m in state["moves"]))
        return {"status": "organized" if complete else "migration_pending", "moves": state["moves"],
                "imported_records": state.get("imported_records", []),
                "inventory": after, "migration_ref": "chem-layout://" + key.entity_id,
                "takeover_complete": complete, "data_access_status": after["data_access_status"],
                "layout_policy_status": after["layout_policy_status"], "side_effects_executed": True}
