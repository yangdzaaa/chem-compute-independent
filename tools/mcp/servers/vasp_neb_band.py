"""Use the same read-only band reader on a local collection or a recorded remote task."""
from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path

from chem_compute_core.runtime_support import remote_read_path_blocker
from chem_compute_ops.project_task_store import latest_task
from chem_compute_ops.remote_observation import complete_remote_receipt
from chem_compute_vasp.incar_annotations import normalize_incar_tags
from chem_compute_vasp.neb_band import diagnose_band, restart_path
from chem_mcp_shared import quote_linux, run_remote_snapshot_process
from mcp_project_context import _project_facade_resolve_local_path, resolve_project_root
from project_host import bind_mcp_task_integrations

from chem_compute_vasp import neb_band_reader
from servers.authorization import assert_no_reparse_path


def _remote_band(record, restart, history, inherit):
    context = record["context"]
    remote = context["remote_workdir"]
    if (context.get("engine") != "vasp" or context.get("task_family") != "neb"
            or context.get("backend") != "remote" or record.get("submission_uncertain")
            or len(record.get("job_ids") or []) != 1
            or remote_read_path_blocker(remote, remote_root=context["remote_root"])):
        raise ValueError("recorded_remote_neb_required")
    command = "python3 -I -c {} {} {} {}".format(
        quote_linux(inspect.getsource(neb_band_reader)), quote_linux(remote),
        "inherit" if inherit else "restart" if restart else "diagnose", int(history))
    result = run_remote_snapshot_process(
        target=context["target"], remote_command=command, timeout_seconds=60,
        tool_id="vasp_neb_band_snapshot", side_effect_level="P3_remote_probe",
    )
    if not isinstance(result, dict) or not complete_remote_receipt(result):
        failure = result.get("failure_class") if isinstance(result, dict) else None
        raise ValueError("neb_snapshot_failed:" + str(failure or "incomplete_remote_receipt"))
    try:
        snapshot = json.loads(result.get("stdout"))
    except (TypeError, ValueError) as exc:
        raise ValueError("neb_snapshot_invalid") from exc
    if not isinstance(snapshot, dict):
        raise ValueError("neb_snapshot_invalid")
    if "error" in snapshot:
        raise ValueError(snapshot["error"])
    incar, images = snapshot.get("incar"), snapshot.get("images")
    if not isinstance(incar, str) or not isinstance(images, dict):
        raise ValueError("neb_snapshot_invalid")
    count = neb_band_reader.declared_image_count(incar)
    if count is None or set(images) != {f"{i:02d}" for i in range(count + 2)}:
        raise ValueError("neb_snapshot_invalid:image_sequence")
    inputs = {"INCAR": incar}
    if inherit:
        inputs["KPOINTS"] = snapshot.get("kpoints")
    for image, row in images.items():
        if not isinstance(row, dict):
            raise ValueError("neb_snapshot_invalid:" + image)
        inputs[image + "/POSCAR"] = row.get("poscar")
    identity = record.get("input_identity") or {}
    for name, text in inputs.items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError("neb_snapshot_invalid:" + name)
        expected = identity.get(name) if isinstance(identity, dict) else None
        if not isinstance(expected, dict) or hashlib.sha256(text.encode()).hexdigest() != expected.get("sha256"):
            raise ValueError("neb_parent_input_changed:"+name)
    return snapshot


def _source(project, source, *, restart=False, history=3):
    inherit = restart and source.get("inherit_settings") is True
    directory = source.get("source_dir")
    task = source.get("parent_task_id")
    if bool(directory) == bool(task):
        raise ValueError("exactly_one_neb_source_required")
    if task:
        record = latest_task({"project_root": str(project), "task_id": task})
        if not record or Path(record["project_root"]).resolve() != project:
            raise ValueError("neb_parent_task_missing")
        snapshot = _remote_band(record, restart, history, inherit)
        return snapshot, {"parent_task_id": task, "job_id": record["job_ids"][0],
                          "remote_workdir": record["context"]["remote_workdir"]}
    path, error = _project_facade_resolve_local_path(directory, project_root=project, field="source_dir")
    if error or path is None:
        raise ValueError("neb_source_outside_project")
    assert_no_reparse_path(project, project / directory)
    snapshot = neb_band_reader.read_band(str(path), restart, history, inherit, allow_missing_images=not restart)
    return snapshot, {"source_dir": str(path)}


def _collected_band(project, arguments):
    """Snapshot only the files pinned by the selected, still-current NEB event."""
    from chem_compute_ops.output_identity import verified_output_snapshot
    from chem_compute_ops.project_task_store import _matches_retained_collection, task_recovery_card
    from chem_compute_ops.retained_collection import _canonical_collection, _trusted_task
    from chem_compute_ops.task_record_storage import (
        incomplete_collection_names,
        parse_task_record_ref,
    )

    if "source_dir" in arguments or "parent_task_id" in arguments:
        raise ValueError("exactly_one_neb_source_required")
    reference = arguments["collection_record_ref"]
    task, event = parse_task_record_ref(reference, str(project))
    key = {"project_root": str(project), "task_id": task}
    record = _trusted_task(key)
    if (not record or not event or record.get("event_id") != event
            or record["context"].get("task_family") != "neb" or not record.get("job_ids")
            or not _matches_retained_collection(record) or incomplete_collection_names(record)
            or task_recovery_card(record)["next_action"] in {"monitor", "reconcile"}):
        raise ValueError("current_retained_neb_event_required")
    manifest = record["retained_vasp_collection"]
    directory, collection = _canonical_collection(project, manifest)
    with verified_output_snapshot(
        [directory / name for name in manifest["expected"]], relative_root=directory,
        collection=collection, max_total_bytes=128_000_000,
    ) as checked:
        snapshot = neb_band_reader.read_band(
            str(checked.directory), history_steps=arguments.get("history_steps", 3), allow_missing_images=True,
        )
    if (latest_task(key) or {}).get("event_id") != event:
        raise ValueError("retained_vasp_collection_event_changed")
    return snapshot, {"collection_record_ref": reference, "directory_relative": manifest["directory_relative"],
                      "output_identity": checked.identity}


@bind_mcp_task_integrations
def vasp_neb_band_diagnostics(arguments):
    try:
        project = resolve_project_root(arguments["project_root"])
        if "collection_record_ref" in arguments:
            snapshot, source = _collected_band(project, arguments)
        else:
            snapshot, source = _source(project, arguments, history=arguments.get("history_steps", 3))
        result = diagnose_band(snapshot, arguments.get("top_atoms", 3), arguments.get("moment_atoms_1based"))
        if "collection_record_ref" in source:
            for image, issue in result["collection_issues_by_image"].items():
                if issue.get("error") == "latest_complete_neb_frame_unverified":
                    issue["check_files"] = [image + "/OUTCAR", image + "/OSZICAR"]
        return {**result, "source": source}
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        return {"status": "blocked", "blockers": [str(exc)], "can_promote_to_success": False}


def _inherit_settings(snapshot, bundle, receipt):
    from chem_compute_vasp.calculation_analysis import incar_values

    from servers.vasp_incar_profiles import INCAR_PROFILE_DEFAULTS
    from servers.vasp_input_compiler import observed_kpoints_mesh

    tags = incar_values(snapshot["incar"])
    entries = [item for line in snapshot["incar"].splitlines()
               for item in re.split(r"[#!]", line, maxsplit=1)[0].split(";") if item.strip()]
    if len(tags) != len(entries) or any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", k) for k in tags):
        raise ValueError("neb_parent_incar_ambiguous")
    overrides = normalize_incar_tags(bundle.get("incar_overrides", {}))
    merged = {**tags, **overrides}
    missing = sorted(set(INCAR_PROFILE_DEFAULTS["neb"]) - merged.keys())
    if missing:
        raise ValueError("neb_inheritance_requires_explicit_profile_values:"+",".join(missing))
    if str(merged.get("ISTART", 0)) != "0" or str(merged.get("ICHARG", 2)) != "2":
        raise ValueError("neb_geometry_restart_requires_clean_electronic_start")
    grid = observed_kpoints_mesh(snapshot["kpoints"])
    if not grid["mesh"] or any(k in bundle for k in ("kpoints", "shift", "kpoints_strategy", "vaspkit_kspacing")):
        raise ValueError("neb_inherit_requires_regular_parent_mesh_without_overrides")
    receipt["parent_grid"] = grid
    receipt["incar_overrides"] = {k: {"before": tags.get(k), "after": v} for k, v in overrides.items()}
    receipt["input_policy"] = "parent_incar_and_mesh_with_explicit_overrides"
    reasons = {
        name: f"按本次续算要求保留父路径的 {name} 设置以保证该项在精度调整前后一致。"
        for name in tags.keys() - overrides.keys()
    }
    for line in snapshot["incar"].splitlines():
        assignment, marker, comment = line.partition("#")
        name = assignment.partition("=")[0].strip().upper()
        if marker and ";" not in assignment and name in reasons and re.search(r"[一-鿿]", comment):
            reasons[name] = comment.strip()
    reasons.update(normalize_incar_tags(bundle.get("parameter_reasons", {}), reasons=True))
    return {**bundle, "incar_overrides": merged, "parameter_reasons": reasons, "kpoints": grid["mesh"],
            "kpoints_strategy": grid["centering"], "shift": grid["shift"], "expected_kpoints": grid}


@bind_mcp_task_integrations
def prepare_restart(arguments):
    source = arguments["neb_restart"]
    if (arguments.get("engine") != "vasp" or arguments.get("task_family") != "neb"
            or any(arguments.get(k) is not None for k in ("neb_path", "source_directory", "input_path"))
            or not isinstance(source, dict) or type(source.get("expected_step")) is not int
            or source["expected_step"] < 1 or not arguments.get("task_id")
            or arguments["task_id"] == source.get("parent_task_id")
            or set(source) - {"source_dir", "parent_task_id", "expected_step", "inherit_settings"}):
        raise ValueError("neb_restart_requires_distinct_task_and_step")
    bundle = arguments.get("input_bundle_arguments", {})
    if not isinstance(bundle, dict) or any(not isinstance(bundle.get(k, {}), dict)
                                            for k in ("parameter_reasons", "incar_overrides")):
        raise ValueError("neb_restart_input_bundle_invalid")
    project = resolve_project_root(arguments["project_root"])
    snapshot, receipt = _source(project, source, restart=True, history=1)
    if receipt.get("remote_workdir") and arguments.get("remote_workdir") == receipt["remote_workdir"]:
        raise ValueError("neb_restart_destination_is_source")
    if receipt.get("source_dir"):
        for field in ("local_bundle_dir", "workdir"):
            if arguments.get(field) and (project / arguments[field]).resolve() == Path(receipt["source_dir"]):
                raise ValueError("neb_restart_destination_is_source")
    path = restart_path(snapshot, source["expected_step"])
    values = {k: v for k, v in arguments.items() if k != "neb_restart"}
    values["neb_path"] = path.model_dump(mode="json")
    if source.get("inherit_settings") is True:
        values["input_bundle_arguments"] = _inherit_settings(snapshot, bundle, receipt)
    receipt.setdefault("input_policy", "recompile_from_input_bundle_arguments")
    return values, dict(receipt, ionic_step=source["expected_step"], path_sha256=path.content_sha256,
                        contcar_sha256={c.metadata["image_id"]: c.metadata["contcar_sha256"] for c in path.candidates})
