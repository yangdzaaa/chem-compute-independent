"""Coordinate bounded VASP observations on the existing snapshot transport."""

from __future__ import annotations

import time
from collections import Counter
from threading import Lock

from chem_compute_core.monitor_snapshot import VaspRunInspection

DEFAULT_DETAIL_TASKS = 8


class DetailBudget:
    """One call-wide allowance, shared across project batches and sites."""

    def __init__(self, options, total):
        self.remaining = options.get("max_detail_tasks", DEFAULT_DETAIL_TASKS)
        self.total = total
        self.lock = Lock()

    def reserve(self, count):
        with self.lock:
            selected = min(count, self.remaining)
            self.remaining -= selected
            return selected


def trajectory_bonds_schema():
    return {
        "type": "array", "maxItems": 128,
        "description": "One-based atom pairs with user-provided inclusive distance intervals in angstrom. Track periodic distances on complete frames with a valid OUTCAR lattice.",
        "items": {
            "type": "object", "additionalProperties": False,
            "required": ["i_1based", "j_1based", "min_ang", "max_ang"],
            "properties": {
                "i_1based": {"type": "integer", "minimum": 1},
                "j_1based": {"type": "integer", "minimum": 1},
                "min_ang": {"type": "number", "minimum": 0},
                "max_ang": {"type": "number", "minimum": 0},
            },
        },
    }


def inspection_options():
    def rules(*fields):
        return {
            "type": "array",
            "maxItems": 128,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": list(fields),
                "properties": {
                    key: (
                        {"type": "integer", "minimum": 1}
                        if key.endswith("_1based")
                        else {"type": "number", "minimum": 0}
                    )
                    for key in fields
                },
            },
        }

    return {
        "inspection_level": {
            "type": "string",
            "enum": ["auto", "summary", "detailed"],
            "default": "auto",
            "description": "VASP. Auto inspects small batches and escalates anomalies in larger batches. Summary never requests deep reads.",
        },
        "max_detail_tasks": {
            "type": "integer",
            "minimum": 1,
            "maximum": 32,
            "default": DEFAULT_DETAIL_TASKS,
        },
        "detail_job_ids": {
            "type": "array",
            "items": {"type": "string"},
            "uniqueItems": True,
            "description": "Prioritize these requested allocations within the detail budget.",
        },
        "stale_seconds": {"type": "integer", "minimum": 1, "default": 1800},
        "structure_checks": {
            "type": "object",
            "maxProperties": 32,
            "description": "Per job ID, explicit one-based bond distances or H ownership on CONTCAR. Prioritized for deep checks. No assumed adsorbate identity.",
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "minProperties": 1,
                "properties": {
                    "bonds": trajectory_bonds_schema(),
                    "hydrogen_owners": rules("h_1based", "owner_1based", "max_ang"),
                },
            },
        },
    }


def compact(row):
    ionic, scf = row["ionic"], row["scf"]
    return dict(
        job_id=row["job_id"],
        workdir=row["workdir"],
        inspection_status=row["inspection_status"],
        evidence_level=row["evidence_level"],
        scheduler_state=row["scheduler"]["state"],
        ionic_step=ionic["ionic_step"],
        last_electronic_step=scf["last_electronic_step"],
        energy_ev=ionic["energy_ev"],
        active_fmax=ionic["active_fmax_ev_per_angstrom"],
        ediffg=ionic["ediffg"],
        scf_status=scf["status"],
        output_freshness=row["execution"]["output_freshness"],
        classification_state=row["classification"]["state"],
        blockers=row["classification"]["blockers"],
    )


def inspect_batch(snapshot, summaries, options, fetch=None, *, budget=None):
    from chem_compute_vasp.run_inspection import inspect_job

    level = options.get("inspection_level", "auto")
    limit = options.get("max_detail_tasks", DEFAULT_DETAIL_TASKS)
    if (
        type(limit) is not int
        or not 1 <= limit <= 32
        or level not in ("auto", "summary", "detailed")
    ):
        raise ValueError("invalid_inspection_options")
    total = budget.total if budget else len(summaries)
    detail = level == "detailed" or (level == "auto" and total <= limit)
    checks = options.get("structure_checks", {})
    pinned = set(options.get("detail_job_ids", [])) | set(checks)
    jobs = (snapshot.get("jobs") or {}).get("lookup_by_job") or {}
    tasks = {r["workdir"]: r for r in snapshot.get("progress", []) if r.get("workdir")}
    paths = Counter(s["workdir"] for s in summaries)

    def project(summary, evidence=None):
        path = summary["workdir"]
        task = tasks.get(path, {}) if paths[path] == 1 else {}
        job = jobs.get(summary["job_id"]) or {}
        try:
            rules = checks.get(summary["job_id"], {})
            return inspect_job(
                summary,
                task,
                job,
                evidence,
                stale_seconds=options.get("stale_seconds", 1800),
                structure_rules={
                    key: rules[key] for key in ("bonds", "hydrogen_owners") if key in rules
                },
            )
        except (
            KeyError,
            ValueError,
            ArithmeticError,
            TypeError,
            IndexError,
            OSError,
            RuntimeError,
            StopIteration,
        ):
            row = project(summary) if evidence is not None else inspect_job(summary, {}, job)
            row["classification"]["blockers"].append("inspection_evidence_invalid")
            row["inspection_status"] = "partial"
            return row

    rows = [project(s) for s in summaries]
    selected = []
    if level != "summary":
        for i, row in enumerate(rows):
            path = row["workdir"]
            if (
                row["scheduler"]["identity"] != "matched"
                or row["classification"]["state"] in {"unknown", "pending"}
                or not row["execution"]["outcar_exists"]
                or row["execution"]["outcar_mtime"] is None
                or not row["execution"]["outcar_size_bytes"]
                or paths[path] != 1
            ):
                continue
            if (
                detail
                or row["job_id"] in pinned
                or (level == "auto" and row["classification"]["blockers"])
            ):
                selected.append(i)
    selected.sort(
        key=lambda i: (rows[i]["job_id"] not in pinned, not rows[i]["classification"]["blockers"])
    )
    cap = limit if budget is None else budget.reserve(len(selected))
    deferred = [rows[i]["job_id"] for i in selected[cap:]]
    selected = selected[:cap]
    extra = snapshot.get("convergence_evidence") or {}
    incomplete = False
    if selected and fetch:
        paths_to_read = [rows[i]["workdir"] for i in selected]
        finals = [
            rows[i]["workdir"]
            for i in selected
            if summaries[i].get("status") == "completed"
            and summaries[i].get("scheduler_terminal_confirmed")
        ]
        try:
            reply = fetch(paths_to_read, finals) or {}
        except (TimeoutError, ConnectionError, OSError, ValueError):
            reply = {}
        extra = reply.get("convergence_evidence") or {}
        incomplete = reply.get("status") not in {"completed", "ok", "fixture"} or bool(
            reply.get("deadline_exceeded")
        )
    for i in selected:
        path = rows[i]["workdir"]
        if path not in extra:
            incomplete = True
        rows[i] = project(summaries[i], extra.get(path) or {})
    transport = (snapshot.get("transport_receipt") or {}).get("status") or snapshot.get("status")
    unavailable = sum(row["inspection_status"] == "unknown" for row in rows)
    failed = not snapshot or (
        transport in {"blocked", "failed", "timeout", "BLOCK"} and unavailable == len(rows)
    )
    partial = (
        incomplete
        or unavailable
        or transport == "partial"
        or snapshot.get("status") == "partial"
        or snapshot.get("deadline_exceeded")
    )
    return VaspRunInspection(
        inspection_level="detailed" if detail else "summary",
        transport_status="failed" if failed else "partial" if partial else "completed",
        task_count=len(rows),
        counts=dict(Counter(r["classification"]["state"] for r in rows)),
        escalated_task_ids=[rows[i]["job_id"] for i in selected],
        deferred_detail_job_ids=deferred,
        tasks=[
            r if (detail and total <= limit) or i in selected else compact(r)
            for i, r in enumerate(rows)
        ],
    ).model_dump()


def attach_inspections(snapshot, summaries, options, fetch, budget):
    """Use the same evidence and classification for paginated project observations."""
    batch = inspect_batch(snapshot, summaries, options, fetch, budget=budget)
    for row, view in zip(summaries, batch["tasks"], strict=True):
        short = compact(view) if "classification" in view else view
        for key in (
            "inspection_status",
            "classification_state",
            "evidence_level",
            "scf_status",
            "output_freshness",
            "active_fmax",
            "ediffg",
        ):
            row[key] = short[key]
        if short["blockers"]:
            row["inspection_blockers"] = short["blockers"]
        if "classification" in view:
            row["inspection"] = view
            evidence = row.get("numerical_evidence")
            if evidence and view["evidence_level"] == "detailed":
                ionic = view["ionic"]
                force = ionic["active_fmax_ev_per_angstrom"]
                ratio = ionic["force_to_threshold_ratio"]
                if force is not None:
                    evidence.update(
                        active_max_force_ev_per_ang=force,
                        force_source=ionic["force_source"],
                        newer_force_block_incomplete=ionic["newer_force_block_incomplete"],
                    )
                    evidence["missing"].pop("active_force", None)
                if ratio is not None:
                    evidence.update(
                        force_threshold_ev_per_ang=-ionic["ediffg"],
                        threshold_source="INCAR.EDIFFG",
                        force_to_threshold_ratio=ratio,
                        force_criterion_status="last_complete_step_only"
                        if ionic["newer_force_block_incomplete"]
                        else "below_threshold"
                        if ratio < 1
                        else "above_or_at_threshold_at_observation",
                    )
                    evidence["missing"].pop("force_threshold", None)
                if final := view.get("final_evidence"):
                    evidence["outcar_sha256"] = final["outcar_sha256"]
                    if ratio is not None and ratio >= 1 and final["normal_termination"]:
                        evidence["force_criterion_status"] = "criterion_not_met_at_terminal_output"
                    if final["all_electronic_cycles_converged"] is not None:
                        evidence.update(
                            electronic_status="converged"
                            if final["all_electronic_cycles_converged"]
                            else "criterion_not_confirmed",
                            electronic_source="complete_outcar_observation",
                        )
                        evidence["missing"].pop("electronic_convergence", None)
        if row["job_id"] in batch["deferred_detail_job_ids"]:
            row["detail_deferred"] = True


def inspect_snapshot(call, job_ids, workdirs, options, request, deadline, delegate):
    from mcp_lifecycle_status import job_progress_summary
    from project_status_overview_evidence import SnapshotRows

    snapshot = call.get("result") or {}
    index = SnapshotRows(snapshot)
    summaries = [
        index.summary(job_progress_summary, j, p) for j, p in zip(job_ids, workdirs, strict=True)
    ]

    def fetch(paths, finals):
        remaining = int(deadline - time.monotonic())
        if remaining < 1 or snapshot.get("deadline_exceeded"):
            return {}
        args = {k: request[k] for k in ("target", "remote_root") if k in request}
        args.update(
            workdirs=paths, inspection_terminal_workdirs=finals, timeout_seconds=min(300, remaining)
        )
        result = delegate(
            server="remote-cluster", tool="remote_vasp_monitor_snapshot", arguments=args
        )
        if result.get("call_status") != "ok":
            return {}
        response = result.get("result") or {}
        if response.get("target") != snapshot.get("target"):
            return {}
        return response

    return inspect_batch(
        snapshot, summaries, options, None if request.get("fixture_stdout") is not None else fetch
    )
