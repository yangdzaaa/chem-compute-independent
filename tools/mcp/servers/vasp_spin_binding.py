"""Read-only, task-owned evidence for a fixed-geometry collinear comparison."""

from __future__ import annotations

import re
from pathlib import Path

from chem_compute_ops.project_authorization import project_authorization_scope
from chem_compute_ops.project_execution import source_observations_current
from chem_compute_ops.retained_collection import _trusted_task, load_retained_vasp_collection
from chem_compute_ops.task_record_storage import incomplete_collection_names
from chem_compute_vasp.magnetic_seeds import _compare_spin_seeds
from chem_mcp_shared import JsonDict

from servers.vasp_submission import _json_digest

_INPUTS = {"INCAR", "POSCAR", "KPOINTS", "POTCAR"}
_OUTPUTS = {"OUTCAR", "OSZICAR", "vasprun.xml"}
_FIELDS = {"task_id", "job_id", "calculation_id", "input_revision"}


def _canonical(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError("project_spin_directory_invalid")
    return path


def _snapshot(directory: Path) -> dict[str, tuple[int, int, int, int, int]]:
    snapshot = {}
    for name in _INPUTS | _OUTPUTS | {"CONTCAR"}:
        path = directory / name
        if path.is_symlink():
            raise ValueError("project_spin_file_invalid")
        if name in {"POTCAR", "CONTCAR"} and not path.exists():
            continue
        if not path.is_file():
            raise ValueError("project_spin_file_missing")
        info = path.stat()
        snapshot[name] = (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)
    return snapshot


def _prepared_inputs(project: Path, directory: Path, task: JsonDict, record: JsonDict) -> dict[str, str]:
    context = record["context"]
    plan = record.get("preparation_plan") or {}
    if (
        record.get("task_id") != task["task_id"]
        or record.get("calculation_id") != task["calculation_id"]
        or record.get("input_revision") != task["input_revision"]
        or record.get("job_ids") != [task["job_id"]]
        or record.get("submission_uncertain") is not False
        or record.get("scheduler_terminal_confirmed") is not True
        or context.get("backend") != "remote"
        or context.get("engine") != "vasp"
        or context.get("task_family") not in (None, "static")
        or context.get("target") != plan.get("target")
        or context.get("remote_workdir") != plan.get("workdir")
        or context.get("workdir") != str(directory)
        or any(p and p != str(directory) for p in (
            context.get("local_bundle_dir"), record.get("prepared_local_bundle_dir"),
            plan.get("local_bundle_dir"),
        ))
    ):
        raise ValueError("project_spin_task_mismatch")
    observations = plan.get("source_input_observations")
    if observations and not source_observations_current(project, observations):
        raise ValueError("project_spin_preparation_stale")
    hashes = plan.get("local_hashes") or {}
    if set(hashes) != _INPUTS or plan.get("input_sha256") != _json_digest(hashes):
        raise ValueError("project_spin_preparation_incomplete")
    for name, digest in hashes.items():
        entry = record["input_identity"].get(name) or {}
        size = entry.get("bytes")
        if (
            not re.fullmatch("[0-9a-f]{64}", digest) or entry.get("sha256") != digest
            or type(size) is not int or size <= 0
            or ((directory / name).exists() and (directory / name).stat().st_size != size)
        ):
            raise ValueError("project_spin_input_mismatch")
    return hashes


def _collected_outputs(query: JsonDict, directory: Path, record: JsonDict) -> dict[str, str]:
    loaded = load_retained_vasp_collection(query)
    if not loaded or loaded[0] != directory or loaded[2] != record.get("retained_vasp_collection"):
        raise ValueError("project_spin_collection_missing_or_changed")
    manifest = {item["name"]: item for item in loaded[2]["artifacts"]}
    required = _OUTPUTS | ({"CONTCAR"} if (directory / "CONTCAR").exists() else set())
    if not required.issubset(manifest):
        raise ValueError("project_spin_collection_incomplete")
    # A failed retry or a later local analysis can supersede the active output
    # version even when the previous collection is retained for recovery.
    latest = record.get("output_identity") or {}
    if (
        record.get("output_origin") != "collected" or incomplete_collection_names(record)
        or any(latest.get(name, {}).get(key) != manifest[name][key]
               for name in required for key in ("sha256", "bytes"))
    ):
        raise ValueError("project_spin_output_version_mismatch")
    return {name: manifest[name]["sha256"] for name in required}


def _compare(project: Path, directories: list[Path], tasks: list[JsonDict], spin: JsonDict) -> JsonDict:
    retained = {}
    events = []
    remote_runs = set()
    outcars = set()
    for directory, task in zip(directories, tasks, strict=True):
        query = dict(project_root=str(project), local_dir=str(directory), task_id=task["task_id"])
        record = _trusted_task(query)
        if not record:
            raise ValueError("project_spin_authority_missing")
        snapshot = _snapshot(directory)
        inputs = _prepared_inputs(project, directory, task, record)
        outputs = _collected_outputs(query, directory, record)
        binding = record["retained_vasp_collection"]
        remote = (binding["target"], binding["remote_workdir"])
        if remote in remote_runs or outputs["OUTCAR"] in outcars:
            raise ValueError("project_spin_duplicate_run")
        remote_runs.add(remote)
        outcars.add(outputs["OUTCAR"])
        retained[directory] = {**inputs, **outputs}
        events.append((query, record["event_id"], record["recorded_at_ns"], snapshot))

    result = _compare_spin_seeds(
        directories, spin["fragment_indices_1based"], spin["near_degeneracy_ev"], retained=retained,
    )
    for directory, task, event, row in zip(directories, tasks, events, result["runs"], strict=True):
        query, event_id, timestamp, before = event
        current = _trusted_task(query)
        if (
            not current or current["event_id"] != event_id or current["recorded_at_ns"] != timestamp
            or _canonical(str(directory)) != directory or _snapshot(directory) != before
        ):
            raise ValueError("project_spin_evidence_changed")
        row["project_task"] = {
            **task, "event_id": event_id, "recorded_at_ns": timestamp,
            "incar_sha256": retained[directory]["INCAR"],
        }
    return result


def compare_project_spin_seeds(arguments: JsonDict) -> JsonDict:
    """Never downgrade a missing or stale project binding to local comparison."""
    spin = arguments["spin_comparison"]
    try:
        binding = spin["project_binding"]
        project = _canonical(binding["project_root"])
        directories = [_canonical(p) for p in [arguments["workdir"], *spin["other_workdirs"]]]
        tasks = binding["tasks"]
        if (
            set(binding) != {"project_root", "tasks"}
            or not 2 <= len(tasks) <= 100 or len(tasks) != len(directories)
            or len(set(directories)) != len(tasks)
            or any(not p.is_relative_to(project) for p in directories)
            or any(set(task) != _FIELDS or type(task["input_revision"]) is not int
                   or task["input_revision"] < 1 for task in tasks)
            or any(len({t[key] for t in tasks}) != len(tasks) for key in ("task_id", "job_id"))
        ):
            raise ValueError("project_spin_binding_invalid")
        with project_authorization_scope(str(project), read_only=True):
            return _compare(project, directories, tasks, spin)
    except (KeyError, ValueError, TypeError, AttributeError, OSError, RuntimeError) as error:
        reason = str(error)
        if not re.fullmatch(r"(project_spin|retained_vasp_collection|output)_[a-z0-9_]+", reason):
            reason = "project_spin_binding_unavailable"
        return {"status": "not_evaluated", "blockers": [reason], "runs": [],
                "wavefunction_stability": "not_evaluated"}
