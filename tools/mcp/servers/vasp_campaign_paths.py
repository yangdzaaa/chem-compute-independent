"""Campaign task discovery, manifest paths and scheduler binding."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from itertools import chain
from pathlib import Path

from chem_compute_core.slurm_queue import normalize_scheduler_workdir
from chem_mcp_shared import JsonDict, optional_string, quote_linux, run_remote_process

from servers import vasp_remote_audit
from servers.vasp_remote_audit import remote_path_name, safe_snapshot_dir_name


def _check_inventory_request(arguments: JsonDict) -> None:
    for name in ("manifest_path", "project_root"):
        if arguments.get(name) is not None and not optional_string(arguments[name]):
            raise ValueError("empty_campaign_source")
    for path in arguments.get("task_dirs") or []:
        if not isinstance(path, str) or not path.strip() or any(c in path for c in "\n\r\x00"):
            raise ValueError("invalid_campaign_task_dir")


def _discover_local_task_dirs(root: Path) -> list[Path]:
    """Use the same file depth and inventory bound as the remote query."""
    def fail(error: OSError) -> None:
        raise error

    result = []
    for current, subdirs, names in os.walk(root, onerror=fail, followlinks=False):
        workdir = Path(current)
        if len(workdir.relative_to(root).parts) >= 5:
            subdirs.clear()
        if any(
            not (workdir / name).is_symlink() and (workdir / name).is_file()
            for name in {"INCAR", "POSCAR", "OUTCAR", "OSZICAR", "POTCAR"}.intersection(names)
        ):
            result.append(workdir)
            if len(result) > 500:
                raise ValueError("campaign_discovery_limit_use_manifest")
    return sorted(result)


def resolve_campaign_task_dirs(
    arguments: JsonDict, *, errors: list[JsonDict] | None = None
) -> list[Path]:
    _check_inventory_request(arguments)
    manifest_path = optional_string(arguments.get("manifest_path"))
    base = optional_string(arguments.get("project_root")) or (
        str(Path(manifest_path).resolve().parent) if manifest_path else str(Path.cwd())
    )
    task_dirs = [
        Path(normalize_vasp_workdir_reference(base, path)).resolve()
        for path in arguments.get("task_dirs") or []
    ]
    if manifest_path:
        task_dirs.extend(read_campaign_manifest_task_dirs(Path(manifest_path).resolve(), errors=errors))
    if "task_dirs" not in arguments and not manifest_path and arguments.get("project_root"):
        task_dirs = _discover_local_task_dirs(Path(base).resolve())
    return list(dict.fromkeys(task_dirs))


def resolve_remote_campaign_task_dirs(
    arguments: JsonDict, snapshot_parent: Path | None, target: str, *, errors: list[JsonDict] | None = None
) -> list[str]:
    from servers.vasp_values import path_parent

    _check_inventory_request(arguments)
    manifest_path = optional_string(arguments.get("manifest_path"))
    root = optional_string(arguments.get("remote_root"))
    if root:
        if not normalize_scheduler_workdir(root) or normalize_scheduler_workdir(root) == "/":
            raise ValueError("remote_root_invalid")
        for source in (root, manifest_path, optional_string(arguments.get("project_root"))):
            if source and (issue := vasp_remote_audit.remote_read_path_blocker(source, remote_root=root)):
                raise ValueError(issue)
    base = optional_string(arguments.get("project_root")) or (
        path_parent(manifest_path) if manifest_path else ""
    )
    task_dirs = [
        normalize_vasp_workdir_reference(base, str(path)) if base else str(path)
        for path in arguments.get("task_dirs") or []
    ]
    if manifest_path:
        manifest_text = read_campaign_manifest_text(arguments, snapshot_parent, target)
        task_dirs.extend(read_campaign_manifest_task_dirs_from_text(manifest_text, manifest_path, errors=errors))
    if "task_dirs" not in arguments and not manifest_path and arguments.get("project_root"):
        task_dirs.extend(discover_remote_vasp_task_dirs(arguments, target))
    if root:
        for path in task_dirs:
            if issue := vasp_remote_audit.remote_read_path_blocker(path, remote_root=root):
                raise ValueError(issue)
    return list(dict.fromkeys(task_dirs))


def snapshot_remote_single_vasp_workdir(
    *,
    source_workdir: str,
    target: str,
    fixture_mode: str | None,
    max_file_bytes: int,
    prefix: str,
    remote_root: str | None = None,
    inputs_only: bool = False,
    bound_input_names: tuple[str, ...] = (),
    structure_name: str | None = None,
    selected_files: tuple[str, ...] = (),
) -> JsonDict:
    from servers.vasp_compute_audit import collect_task_dependencies, read_vasp_metadata

    options: JsonDict = {}
    if structure_name is not None:
        options["selected_structure"] = structure_name
    elif selected_files:
        options["selected_files"] = selected_files
    elif bound_input_names:
        options["bound_input_names"] = bound_input_names
    # Resolve so macOS /var -> /private/var matches paths resolved elsewhere.
    snapshot_parent = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
    return vasp_remote_audit.snapshot_remote_vasp_workdir(
        source_workdir=source_workdir,
        snapshot_root=snapshot_parent / safe_snapshot_dir_name(remote_path_name(source_workdir)),
        target=target,
        fixture_mode=fixture_mode,
        max_file_bytes=max_file_bytes,
        read_metadata=read_vasp_metadata,
        collect_dependencies=collect_task_dependencies,
        arguments=options,
        remote_root=remote_root,
        inputs_only=inputs_only or structure_name is not None or bool(selected_files),
    )


def read_campaign_manifest_text(arguments: JsonDict, snapshot_parent: Path | None, target: str) -> str:
    from servers.vasp_values import path_name, path_parent

    manifest_path = str(arguments["manifest_path"])
    if optional_string(arguments.get("remote_fixture_mode")) == "local_snapshot":
        return Path(manifest_path).read_text(encoding="utf-8-sig")
    if snapshot_parent is None:
        with tempfile.TemporaryDirectory(prefix="chem_compute_vasp_manifest_") as scratch:
            return read_campaign_manifest_text(arguments, Path(scratch), target)
    manifest_dir = path_parent(manifest_path)
    manifest_name = path_name(manifest_path)
    from chem_mcp_shared import fetch_remote_file_snapshot

    result = fetch_remote_file_snapshot(
        source_workdir=manifest_dir,
        filenames=[manifest_name],
        target=target,
        destination=snapshot_parent / "manifest",
        max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
        timeout_seconds=60,
        tool_id="remote-vasp-campaign-manifest",
        remote_root=optional_string(arguments.get("remote_root")),
    )
    local_manifest = snapshot_parent / "manifest" / manifest_name
    if result.get("status") != "completed" or not local_manifest.is_file():
        raise RuntimeError(f"cannot read remote campaign manifest: {manifest_path}")
    return local_manifest.read_text(encoding="utf-8-sig")


_DIRECTORY_COLUMNS = {
    "workdir", "work_dir", "path", "dir", "directory", "output", "output_dir",
    "output_path", "workdir_path",
}


def _unique_fields(pairs: list[tuple[str, object]]) -> JsonDict:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate_campaign_manifest_key")
    return record


def read_campaign_manifest_task_dirs_from_text(
    text: str, manifest_path: str, *, errors: list[JsonDict] | None = None
) -> list[str]:
    from servers.vasp_values import path_parent

    base = path_parent(manifest_path)
    text = text.removeprefix("\ufeff")
    if text.lstrip().startswith(("{", "[")):
        data = json.loads(text, object_pairs_hook=_unique_fields)
        if isinstance(data, dict):
            choices = data.keys() & {"tasks", "task_dirs"}
            if len(choices) != 1:
                raise ValueError("campaign_manifest_requires_one_task_list")
            data = data[choices.pop()]
        return manifest_task_dirs_from_records(data, base, errors=errors)
    return read_delimited_campaign_manifest_task_dirs(text, base, errors=errors)


def read_campaign_manifest_task_dirs(
    path: Path, *, errors: list[JsonDict] | None = None
) -> list[Path]:
    records = read_campaign_manifest_task_dirs_from_text(
        path.read_text(encoding="utf-8-sig"), str(path), errors=errors
    )
    return [Path(value).resolve() for value in records]


def _record_directory(
    values: list[object], base: str, row: int, errors: list[JsonDict] | None,
) -> str | None:
    paths = set()
    for value in values:
        if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n\x00"):
            break
        paths.add(normalize_vasp_workdir_reference(base, value.strip()))
    else:
        if len(paths) == 1:
            return paths.pop()
    code = "conflicting_campaign_directories" if len(paths) > 1 else "invalid_campaign_directory"
    if errors is None:
        raise ValueError(f"{code}:row_{row}")
    errors.append({"row": row, "reason": code})
    return None


def manifest_task_dirs_from_records(
    raw_tasks: object, base: str, *, errors: list[JsonDict] | None = None
) -> list[str]:
    if not isinstance(raw_tasks, list):
        raise ValueError("invalid_campaign_task_list")
    task_dirs = []
    for row, raw in enumerate(raw_tasks, start=1):
        values = [
            v for k, v in raw.items() if k.strip().lower() in _DIRECTORY_COLUMNS
        ] if isinstance(raw, dict) else [raw]
        if directory := _record_directory(values, base, row, errors):
            task_dirs.append(directory)
    return task_dirs


def read_delimited_campaign_manifest_task_dirs(
    text: str, base: str, *, errors: list[JsonDict] | None = None
) -> list[str]:
    stream = io.StringIO(text, newline="")
    offset = 0
    for first in stream:
        if first.strip() and not first.lstrip().startswith("#"):
            break
        offset += 1
    else:
        raise ValueError("empty_campaign_manifest")
    reader = csv.reader(chain((first,), stream), delimiter="\t" if "\t" in first else ",", strict=True)
    try:
        headers = [value.strip().lower() for value in next(reader)]
        columns = [index for index, name in enumerate(headers) if name in _DIRECTORY_COLUMNS]
        if not columns or len({headers[i] for i in columns}) != len(columns):
            raise ValueError("missing_or_duplicate_campaign_directory_column")
        directories = []
        for parts in reader:
            if not parts or (len(parts) == 1 and not parts[0].strip()) or parts[0].lstrip().startswith("#"):
                continue
            values = [parts[i] for i in columns] if len(parts) == len(headers) else []
            if directory := _record_directory(values, base, offset + reader.line_num, errors):
                directories.append(directory)
        return directories
    except csv.Error as exc:
        raise ValueError(f"invalid_delimited_campaign_manifest:row_{offset + reader.line_num}") from exc


def summarize_vasp_campaign_tasks(tasks: list[JsonDict]) -> JsonDict:
    summary = {
        state: 0
        for state in [
            "finished",
            "running",
            "pending",
            "running_pending",
            "continuable",
            "not_started",
            "blocked",
        ]
    }
    for task in tasks:
        summary[str(task["state"])] = summary.get(str(task["state"]), 0) + 1
    return summary


def remote_squeue_jobs_for_campaign(arguments: JsonDict, target: str) -> list[JsonDict]:
    fixture_stdout = arguments.get("fixture_squeue_stdout")
    if fixture_stdout is not None:
        from servers import remote_cluster

        return remote_cluster.parse_squeue_rows(str(fixture_stdout))
    if not arguments.get("include_scheduler_state"):
        return []
    from servers import remote_cluster

    payload = remote_cluster.remote_slurm_queue(
        {
            "target": target,
            "workdir_prefix": optional_string(arguments.get("project_root")) or "",
            "project_filter": "" if arguments.get("project_root") else optional_string(arguments.get("manifest_path")) or "",
            "timeout_seconds": int(arguments.get("scheduler_timeout_seconds") or 30),
        }
    )
    if payload.get("status") != "ok":
        return []
    return list(payload.get("jobs") or [])


def apply_scheduler_state_to_campaign_tasks(
    tasks: list[JsonDict], jobs: list[JsonDict], *, add_scheduler_only_tasks: bool = False
) -> None:
    from servers.vasp_campaign_classification import (
        infer_campaign_task_family_from_path,
        next_vasp_stage_action,
    )
    from servers.vasp_values import path_name

    jobs_by_path = _scheduler_jobs_by_path(jobs)
    known_workdirs = {
        normalize_scheduler_workdir(str(task.get("source_workdir") or task.get("workdir") or ""))
        for task in tasks
    }
    for task in tasks:
        match = _indexed_match(task, jobs_by_path)
        if not match:
            continue
        state = str(match.get("state") or "").upper()
        task["scheduler_state"] = state
        task["scheduler_job_id"] = match.get("job_id")
        task["scheduler_job_name"] = match.get("name")
        task_workdir = normalize_scheduler_workdir(
            str(task.get("source_workdir") or task.get("workdir") or "")
        )
        if task_workdir:
            known_workdirs.add(task_workdir)
        if task.get("state") == "blocked" and (
            task.get("remote_error")
            or {"remote_summary_failed", "campaign_family_input_failed"}.intersection(
                task.get("stderr_markers") or []
            )
        ):
            continue
        if state in {"RUNNING", "R"}:
            task["state"] = "running"
        elif state in {"PENDING", "PD", "CONFIGURING", "COMPLETING"}:
            task["state"] = "pending"
    if not add_scheduler_only_tasks:
        return
    targets = {task["target"] for task in tasks if task.get("target")}
    for job_workdir, rows in jobs_by_path.items():
        if len(rows) != 1:
            continue
        job = rows[0]
        if len(targets) > 1 or (job.get("target") and targets and job["target"] not in targets):
            continue
        if not job_workdir or job_workdir in known_workdirs:
            continue
        if not scheduler_job_belongs_to_campaign(job_workdir, known_workdirs):
            continue
        state = str(job.get("state") or "").upper()
        if state not in {"RUNNING", "R", "PENDING", "PD", "CONFIGURING", "COMPLETING"}:
            continue
        task_state = "running" if state in {"RUNNING", "R"} else "pending"
        task_family = infer_campaign_task_family_from_path(job_workdir)
        tasks.append(
            {
                "name": path_name(job_workdir),
                "workdir": job_workdir,
                "source_workdir": job_workdir,
                "task_family": task_family,
                "state": task_state,
                "action": next_vasp_stage_action(task_state),
                "files": {},
                "warnings": ["scheduler_only_campaign_task"],
                "scheduler_state": state,
                "scheduler_job_id": job.get("job_id"),
                "scheduler_job_name": job.get("name"),
            }
        )


def scheduler_job_belongs_to_campaign(job_workdir: str, known_workdirs: set[str]) -> bool:
    # A scheduled child can add a stage. Its ancestors must never widen the selection.
    return any(
        job_workdir == known
        or job_workdir.startswith(known.rstrip("/") + "/")
        for known in known_workdirs
        if known and known != "/"
    )


def _scheduler_jobs_by_path(jobs: list[JsonDict]) -> dict[str, list[JsonDict]]:
    """Index a single queue observation. Never resolve a repeated ID by row order."""
    unique: dict[tuple[str, str], JsonDict | None] = {}
    for job in jobs:
        key = (str(job.get("target") or ""), str(job.get("job_id") or ""))
        if key[1]:
            unique[key] = None if key in unique else job
    indexed: dict[str, list[JsonDict]] = {}
    for row in unique.values():
        if row is not None:
            path = normalize_scheduler_workdir(str(row.get("workdir") or ""))
            if path:
                indexed.setdefault(path, []).append(row)
    return indexed


def _indexed_match(task: JsonDict, indexed: dict[str, list[JsonDict]]) -> JsonDict | None:
    path = normalize_scheduler_workdir(str(task.get("source_workdir") or task.get("workdir") or ""))
    expected = task.get("scheduler_job_id") or task.get("job_id")
    target = task.get("target")
    matches = [
        row for row in indexed.get(path, ())
        if (not target or not row.get("target") or target == row["target"])
        and (not expected or str(expected) == str(row["job_id"]))
    ]
    return matches[0] if len(matches) == 1 else None


def matching_scheduler_job(task: JsonDict, jobs: list[JsonDict]) -> JsonDict | None:
    return _indexed_match(task, _scheduler_jobs_by_path(jobs))


def merge_remote_file_metadata_into_task(task: JsonDict, remote_files: list[JsonDict]) -> None:
    by_name = {str(item.get("name")): item for item in remote_files}
    for name, file_info in (task.get("files") or {}).items():
        metadata = by_name.get(str(name))
        if not metadata:
            continue
        if metadata.get("exists"):
            file_info["exists"] = True
            if file_info.get("size") is None:
                file_info["size"] = metadata.get("size")
            file_info["remote_reason"] = metadata.get("remote_reason")
            file_info["fetched"] = metadata.get("fetched")


def join_remote_or_local_path(base: str, raw_path: str) -> str:
    from servers.vasp_values import is_absolute_remote_path

    if is_absolute_remote_path(raw_path) or Path(raw_path).is_absolute():
        return raw_path
    if is_absolute_remote_path(base):
        return base.rstrip("/") + "/" + raw_path
    return str(Path(base) / raw_path)


VASP_TASK_FILE_NAMES = {
    "INCAR",
    "POSCAR",
    "POTCAR",
    "KPOINTS",
    "OUTCAR",
    "OSZICAR",
    "CONTCAR",
    "DOSCAR",
    "EIGENVAL",
    "CHGCAR",
    "WAVECAR",
    "vasp.err",
    "vasprun.xml",
}


def normalize_vasp_workdir_reference(base: str, raw_path: str) -> str:
    from servers.vasp_values import path_name, path_parent

    path = join_remote_or_local_path(base, raw_path)
    if path_name(path) in VASP_TASK_FILE_NAMES:
        return path_parent(path)
    return path


def discover_remote_vasp_task_dirs(arguments: JsonDict, target: str) -> list[str]:
    from chem_compute_ops.remote_observation import complete_remote_receipt, run_observation

    project_root = str(arguments["project_root"])
    command = (
        # Real campaigns commonly group task directories under wave/recovery
        # folders, so the task file is often five levels below project_root.
        # Keep discovery bounded while covering that layout.
        f"set -o pipefail; test -d {quote_linux(project_root)} || exit 64; "
        f"find {quote_linux(project_root)} -maxdepth 6 -type f "
        "\\( -name INCAR -o -name POSCAR -o -name OUTCAR -o -name OSZICAR -o -name POTCAR \\) "
        "-printf '%h\\n' | sort -u | head -n 501"
    )
    if optional_string(arguments.get("remote_fixture_mode")) == "local_snapshot":
        return [str(path) for path in _discover_local_task_dirs(Path(project_root))]
    if root := optional_string(arguments.get("remote_root")):
        command = (
            f"root=$(readlink -f -- {quote_linux(root)}) || exit 64; "
            f"path=$(readlink -f -- {quote_linux(project_root)}) || exit 64; "
            'case "$path" in "$root"|"$root"/*) ;; *) exit 64 ;; esac; '
        ) + command
    result = run_observation(
        run_remote_process,
        target=target,
        remote_command="bash -lc " + quote_linux(command),
        timeout_seconds=60,
        tool_id="remote-vasp-campaign-discover",
        side_effect_level="P3_remote_read",
    )
    if (not complete_remote_receipt(result) or result.get("truncated")
            or not isinstance(result.get("stdout"), str)):
        raise RuntimeError("campaign_discovery_incomplete")
    rows = result["stdout"].splitlines()
    if len(rows) > 500:
        raise RuntimeError("campaign_discovery_limit_use_manifest")
    parent = normalize_scheduler_workdir(project_root)
    for row in rows:
        path = normalize_scheduler_workdir(row)
        if not path or not parent or (path != parent and not path.startswith(parent + "/")):
            raise RuntimeError("campaign_discovery_path_mismatch")
    return rows


def looks_like_vasp_task_dir(path: Path) -> bool:
    return any(
        (path / name).exists() for name in ["INCAR", "POSCAR", "POTCAR", "OUTCAR", "OSZICAR"]
    )
