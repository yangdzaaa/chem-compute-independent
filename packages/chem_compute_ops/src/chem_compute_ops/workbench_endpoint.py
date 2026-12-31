"""Small read-only endpoint projections for the local workbench."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from chem_compute_core.durable_state import DurableStateStorePort

from chem_compute_ops.output_identity import safe_file_identity
from chem_compute_ops.project_task_store import (
    _assessment_matches_record,
    _assessment_summary,
    _checked_task_payload,
    _safe_input_identity,
)
from chem_compute_ops.project_task_tracking import _project_endpoint_eligible
from chem_compute_ops.task_record_storage import TASK_SCOPE
from chem_compute_ops.workbench_vasp_sources import source_problem

Row = dict[str, Any]


def _mapping(value: Any) -> Row:
    return value if isinstance(value, dict) else {}


def _unverified() -> Row:
    return {"classification": "not_evaluated", "evidence_gaps": ["evidence_mismatch"],
            "original_species_metric_eligible": False}


def _project(record: Row, op: Row) -> Row:
    """Recheck the persisted event. A readable sigma→0 value is not a species metric."""
    from .workbench_force import finite
    from .workbench_monitor import _force_fields

    assessment = _mapping(record.get("assessment"))
    change = _mapping(record.get("species_change"))
    current = record.get("action") == "assess"
    pinned = _assessment_matches_record(record, assessment)
    local = current and not record.get("output_identity") and not record.get("output_origin")
    calculation = record.get("calculation_id")
    snapshot_only = local and calculation is None
    if ((not current and not pinned and not _assessment_matches_record(record, change))
            or (not calculation and not snapshot_only) or op.get("calculation_id", calculation) != calculation):
        return _unverified()
    inputs = _safe_input_identity(record)
    outputs = safe_file_identity(record.get("output_identity"))
    summary = _mapping(op.get("summary"))
    source = summary.get("source_sha256")
    if (not re.fullmatch(r"[a-f0-9]{64}", str(source))
            or (not local and source != outputs.get("OUTCAR", {}).get("sha256"))
            or summary.get("source_unchanged") is False):
        return _unverified()
    stage = op.get("stage")
    endpoint = _mapping(op.get("endpoint_structure"))
    identity = _mapping(op.get("endpoint_identity"))
    name, files = ("CONTCAR", outputs) if stage == "relax" else ("POSCAR", inputs)
    digest = files.get(name, {}).get("sha256")
    poscar = inputs.get("POSCAR", {}).get("sha256")
    if local:
        # A direct source_dir assessment stores its source fingerprint and paths
        # inside the operation only. It cannot qualify a collected project metric.
        folder = Path(op.get("source_dir", ""))
        hashes = _mapping(op.get("input_sha256"))
        if snapshot_only:
            # A first action on a local archive has no prepared inputs or job.
            # Only the current event can bind its recorded snapshot.
            root = record["project_root"]
            poscar = hashes.get(str(folder / "POSCAR"))
            incar = hashes.get(str(folder / "INCAR"))
            if (not record.get("task_id") or not record.get("event_id")
                    or not isinstance(root, str) or not Path(root).is_absolute()
                    or hashlib.sha256(root.encode()).hexdigest() != record.get("project_root_sha256")
                    or record.get("input_identity") or record.get("job_ids") or record.get("analysis_id")
                    or type(summary.get("source_bytes")) is not int or summary["source_bytes"] <= 0
                    or not all(isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h) for h in (poscar, incar))):
                return _unverified()
        if (not folder.is_absolute() or ".." in folder.parts or not folder.is_relative_to(record["project_root"])
                or op.get("input_dir") != str(folder) or hashes.get(str(folder / "POSCAR")) != poscar
                or summary.get("source_unchanged") is not True):
            return _unverified()
        digest = hashes.get(str(folder / name))
    bound = bool(
        stage in ("relax", "static", "frequency") and poscar and re.fullmatch(r"[a-f0-9]{64}", str(digest))
        and endpoint.get("name") == name and endpoint.get("sha256") == digest
        and endpoint.get("matches_output_frame") is True
        and identity.get("source_poscar_sha256") == digest
        and (stage != "relax" or identity.get("reference_sha256") == poscar)
    )
    if snapshot_only and not bound:
        return _unverified()
    convergence = _mapping(op.get("numerical_convergence"))
    row = _unverified()
    row["stage"] = stage
    row["source_sha256"] = source
    row["source_scope"] = "local_snapshot" if local else "recorded_output"
    for key in ("electronic", "ionic"):
        if type(convergence.get(key)) is bool:
            row[key] = convergence[key]
    energy = _mapping(op.get("electronic")).get("energy_sigma0_ev")
    if op.get("result_readable") is True and finite(energy):
        row["energy_sigma0_ev"] = energy
    if not bound or not isinstance(identity.get("classification"), str):
        return row
    for key in ("changes", "evidence_gaps"):
        items = identity.get(key)
        if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
            return _unverified()
        row[key] = items
    row.update(classification=identity["classification"],
               reusable_as_new_structure=endpoint.get("reusable_as_new_structure") is True)
    if stage == "relax" and summary.get("force_scope") == "final_complete_block":
        # The assessment threshold can be stricter than the run's EDIFFG.
        force = _force_fields({**summary, "active_force_available": summary.get("active_force_available"),
                               "force_threshold_ev_per_ang": op.get("force_threshold_ev_per_ang"),
                               "force_criterion_status": None})
        if "max_force_ev_per_ang" in force:
            row["assessment_force"] = force
    if (
        not local and pinned and (not current or assessment == _assessment_summary(record))
        and assessment.get("action") == "assess" and assessment.get("status") == "accepted"
        and not assessment.get("blockers") and assessment.get("qualification_ceiling") == "engineering_validation"
        and assessment.get("scientific_qualification_passed") is True
        and record.get("scientific_qualification_passed") is True
        and not change and row["classification"] == "intact" and not row["changes"] and not row["evidence_gaps"]
        and identity.get("retain_original_label") is True and identity.get("original_species_status") == "declared_checks_passed"
        and row.get("electronic") is True and (stage == "static" or row.get("ionic") is True)
        and "energy_sigma0_ev" in row and finite(op.get("original_species_energy_ev"))
        and op["original_species_energy_ev"] == energy
        and op.get("project_original_species_metric_eligible") is True and _project_endpoint_eligible(op, assessment)
    ):
        row.update(original_species_metric_eligible=True, original_species_energy_ev=energy)
    return row


def endpoint_fields(record: Row) -> Row:
    op = _mapping(_mapping(record.get("operation_results")).get("assess"))
    engine = _mapping(record.get("context")).get("engine") or record.get("engine")
    if "endpoint_identity" not in op or engine not in ("vasp", None):
        return {}
    try:
        return {"endpoint_review": _project(record, op)}
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return {"endpoint_review": _unverified()}


def review_fields(task: Row, record: Row) -> Row:
    """Check compact comparisons and replay frames against the same stored parse."""
    review = _mapping(task.get("review"))
    # Legacy receipts may have only warning flags, with no numeric observations.
    # They still need the same source check before presenting a conclusion.
    if task.get("engine") != "vasp" or not review.get("analysis_id"):
        return {}
    op = _mapping(_mapping(record.get("operation_results")).get("analyze"))
    analysis = _mapping(op.get("analysis_result"))
    issue: str | None
    if (not analysis or review["analysis_id"] != record.get("analysis_id")
            or op.get("output_identity") != record.get("output_identity")):
        issue = "分析来源未核实。"
    else:
        issue = source_problem(op, "OUTCAR")
    if issue:
        # Keep manual labels and independent assessments. Suppress the unverified
        # OUTCAR observations, including prior replay frames and derived flags.
        safe_review = {k: v for k, v in review.items() if k in ("labels", "task_family", "source_rechecked")}
        return {"review": {**safe_review, "source_issue": issue}}
    updated = dict(review)
    if problem := source_problem(op, "OSZICAR"):
        updated["source_issue"] = problem
    observations = _mapping(review.get("observations"))
    contacts = _mapping(analysis.get("diagnostic_summary")).get("nelm_limit_contacts")
    total = observations.get("complete_steps")
    if type(total) is int and total > 0 and type(contacts) is int and 0 <= contacts <= total:
        updated["observations"] = {**observations, "nelm_limit_contacts": contacts}
    return {"review": updated}


def with_endpoints(root: Path, store: DurableStateStorePort, rows: list[Row]) -> list[Row]:
    """The listing strips operation_results. Recheck assessed and analyzed rows in one page."""
    pending = {r["task_id"]: r for r in rows if r.get("task_id")
               and (_mapping(r.get("context")).get("engine") or r.get("engine")) in ("vasp", None)
               and (r.get("action") == "assess" or r.get("assessment") or r.get("species_change")
                    or (r.get("engine") == "vasp" and _mapping(r.get("review")).get("analysis_id")))}
    if not pending:
        return rows
    fields = {task_id: review_fields(row, {}) for task_id, row in pending.items()}
    for task_id, row in pending.items():
        if row.get("action") == "assess" or row.get("assessment") or row.get("species_change"):
            fields[task_id]["endpoint_review"] = _unverified()
    prefix = hashlib.sha256(str(root).encode()).hexdigest() + ":"
    reader = getattr(store, "read_scope_recent_page", None)
    try:
        entries, _ = reader(
            TASK_SCOPE, entity_prefix=prefix, entity_ids=[prefix + key for key in pending],
            limit=len(pending), include_total=False,
        ) if reader else ([], None)
    except Exception:
        # This supplementary read must not hide task controls or enable an old assessment.
        entries = []
    for entry in entries:
        try:
            record = _mapping(_checked_task_payload(entry.key, entry.payload).get("record"))
        except ValueError:
            continue
        task = pending.get(record.get("task_id"))
        if (not task or not entry.key.entity_id.startswith(prefix)
                or record.get("project_root") != str(root) or not record.get("event_id")
                or any(record.get(k) != task.get(k) for k in (
                    "event_id", "project_root", "analysis_id", "calculation_id", "input_identity", "output_identity"
                ))):
            continue
        fields[task["task_id"]] = {**endpoint_fields(record), **review_fields(task, record)}
    return [{**r, **fields.get(r.get("task_id"), {})} for r in rows]
