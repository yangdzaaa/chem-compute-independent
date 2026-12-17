"""Prepare independent molecular jobs from a selected IRC or TS output."""

from __future__ import annotations

import re
from pathlib import Path

from chem_compute_core.molecular_analysis import identity


def prepare_irc_jobs(service, request):
    settings = request["parameters"]["prepare"]
    engine = request["engine"]
    version, reader = service.readers[engine]
    phase = settings["phase"]
    if phase == "paths":
        role = "transition_state"
        directions = settings.get("directions", ["forward", "reverse"])
        if (not isinstance(directions, list) or not directions or len(directions) > 2
            or any(direction not in ("forward", "reverse") for direction in directions)
            or len(set(directions)) != len(directions)):
            raise ValueError("distinct_irc_directions_required")
        if type(settings["max_steps"]) is not int or settings["max_steps"] < 2:
            raise ValueError("irc_max_steps_must_be_at_least_two")
    elif phase == "endpoint":
        role = settings["direction"]
        if role not in ("forward", "reverse"):
            raise ValueError("irc_endpoint_direction_required")
        directions = [role]
    else:
        raise ValueError("unknown_irc_preparation_phase")
    stem = request["output_stem"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,89}", stem):
        raise ValueError("irc_input_stem_must_be_a_basename")
    path = request["source_path"]
    source_bytes, digest = service._source(path)
    expected = settings.get("expected_sha256")
    if expected is not None and expected != digest:
        raise ValueError("irc_preparation_source_revision_mismatch")
    source = {"path": path, "sha256": digest, "reader": version, "role": role}
    if task_id := request.get("task_id"):
        source.update(_task_source(service, engine, task_id, path, digest, len(source_bytes)))
    names = {
        direction: f"{stem}-{direction}" + ("-minimum" if phase == "endpoint" else "")
        for direction in directions
    }
    selected = request.get("segment_index")
    # A receipt embedded in the input ties it to the exact parent revision before project preparation.
    title = "IRC-origin-" + identity([
        engine, role, digest, selected, source.get("task_id"), source.get("calculation_id"),
    ])
    record = reader(
        path, source_bytes, segment_index=selected, irc_role=role,
        irc_prepare={**settings, "stems": names, "title": title},
    )
    source["segment"] = record["segment"]
    suffix = {"gaussian": ".gjf", "orca": ".inp"}[engine]
    jobs = []
    for direction, text in record["inputs"].items():
        artifact = service._binary(names[direction] + suffix, text.encode("utf-8"))
        jobs.append({
            "task_id": names[direction], "direction": direction, "input": artifact,
            "task_family": "irc" if phase == "paths" else "opt_freq",
        })
    return {"status": "ok", "result": {
        "status": "inputs_ready", "engine": engine, "phase": phase, "source": source,
        "input_origin_marker": title, "jobs": jobs, "scientifically_qualified": False,
    }}


def _task_source(service, engine, task_id, path, digest, size):
    record = service.read_task(task_id) if service.read_task else None
    if not record or record.get("output_origin") not in {"collected", "local_import"}:
        raise ValueError("irc_preparation_collected_parent_task_required")
    context = record.get("context") or {}
    workdir = (record.get("preparation_plan") or {}).get("local_bundle_dir") or context.get("workdir")
    expected = (record.get("output_identity") or {}).get(Path(path).name)
    if (
        context.get("engine") != engine or not workdir
        or Path(workdir) / Path(path).name != (service.files.root / path).resolve()
        or expected != {"sha256": digest, "bytes": size}
    ):
        raise ValueError("irc_preparation_parent_output_identity_mismatch")
    return {
        "task_id": task_id, "calculation_id": record.get("calculation_id"),
        "parent_event_id": record.get("event_id"), "output_origin": record["output_origin"],
    }
