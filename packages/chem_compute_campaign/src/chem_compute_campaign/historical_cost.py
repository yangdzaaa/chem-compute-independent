"""Join historical manifests and allocation receipts without live scheduler claims."""

import hashlib
import json
import re
from collections import Counter
from itertools import batched
from pathlib import PurePosixPath

from .result_cost import DIMENSIONS, FAILED_STATES, _number, _outcomes, _stats, observed_attempt

_PATH = re.compile(r"([A-Z][a-z]?)_([a-zA-Z0-9]+)/[0-9]+_([^/]+)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GROUP_BY = ("metal", "facet", "adsorbate")
_TERMINAL = FAILED_STATES | {"COMPLETED"}
_CURSOR_VERSION = "historical-group.v1"


def _index(rows, key):
    indexed = {}
    for row in rows:
        identity = row[key]
        if type(identity) not in (str, int) or not str(identity).strip():
            raise ValueError("missing_record_identity")
        name = str(identity)
        if type(identity) is int:
            row = {**row, key: name}
        if indexed.setdefault(name, row) != row:
            raise ValueError(f"conflicting_receipts: {name}")
    return indexed


def _input_manifest(inputs, group_by):
    base_labels = {key: i for i, key in enumerate(_GROUP_BY)}
    strata = {}
    identities = Counter()
    references = set()
    for rel, row in inputs.items():
        match = _PATH.fullmatch(rel)
        if not match:
            raise ValueError("invalid_historical_input_path")
        labels = match.groups()
        if any(row.get(k, v) != v for k, v in zip(_GROUP_BY, labels, strict=True)):
            raise ValueError("historical_input_label_mismatch")
        if rel.endswith("/00_clean"):
            references.add(rel)
        hashes = row.get("hashes", {})
        observed = row.get("observed_hashes", {})
        if (
            not isinstance(hashes, dict)
            or not isinstance(observed, dict)
            or any(
                not isinstance(value, str) or not _SHA256.fullmatch(value)
                for entries in (hashes, observed)
                for value in entries.values()
            )
        ):
            raise ValueError("invalid_historical_input_hash")
        if any(hashes.get(k) != v for k, v in observed.items()):
            raise ValueError("historical_input_hash_mismatch")
        identities[
            "full_hash_match"
            if hashes and hashes == observed
            else "partial_hash_match"
            if observed
            else "no_local_hash_check"
        ] += 1
        strata[rel] = (
            labels
            if group_by == _GROUP_BY
            else tuple(
                labels[base_labels[k]] if k in base_labels else str(row.get(k) or "unknown")
                for k in group_by
            )
        )
    return strata, identities, references


def _remote_path(path):
    posix = PurePosixPath(path)
    if (
        not posix.is_absolute()
        or ".." in posix.parts
        or path.startswith("//")
        or path != posix.as_posix()
    ):
        raise ValueError("invalid_historical_remote_path")
    return path


def _historical_review(review, workdir, hashes, allocation_state):
    if review is None:
        return "missing_review"
    if (
        workdir is None
        or review["workdir"] != workdir
        or not hashes.get("POSCAR")
        or hashes["POSCAR"] != review["poscar_sha256"]
        or not isinstance(review.get("source_ref"), str)
        or not review["source_ref"].strip()
    ):
        raise ValueError("historical_review_identity_mismatch")
    decision = review["status"]
    if decision not in {"accepted", "rejected", "pending_review"}:
        raise ValueError("invalid_historical_review_status")
    if decision != "pending_review" and not _SHA256.fullmatch(review.get("artifact_sha256") or ""):
        raise ValueError("historical_review_needs_artifact_hash")
    if decision == "accepted" and allocation_state in FAILED_STATES:
        raise ValueError("historical_review_allocation_conflict")
    return decision


def _summary(rows):
    decisions = Counter(r["scientific_evidence"] for r in rows)
    terminal = [r for r in rows if r.get("allocation_state") in _TERMINAL]
    dft = _stats(terminal, "dft_core_hours")
    gpu = _stats(terminal, "gpu_hours")
    for stats in (dft, gpu):
        stats["unknown"] += len(rows) - len(terminal)
    partial = [
        r
        for r in rows
        if r.get("allocation_state") not in _TERMINAL
        and (r.get("dft_core_hours") is not None or r.get("gpu_hours") is not None)
    ]
    return dict(
        matched_arm_pairs=None,
        unassigned_arm_receipts=len(rows),
        receipts=len(rows),
        mapped_inputs=len({r["rel"] for r in rows}),
        historical_states=dict(Counter(r["historical_state"] for r in rows)),
        allocation_states=dict(Counter(r.get("allocation_state") or "missing" for r in rows)),
        scientific_evidence=dict(decisions),
        dft_core_hours=dft,
        gpu_hours=gpu,
        dft_core_hours_bounds=[
            (dft["sum"] or 0) + (_stats(partial, "dft_core_hours")["sum"] or 0),
            None if dft["unknown"] else dft["sum"],
        ],
        gpu_hours_bounds=[
            (gpu["sum"] or 0) + (_stats(partial, "gpu_hours")["sum"] or 0),
            None if gpu["unknown"] else gpu["sum"],
        ],
    )


def _group_page(keys, limit, cursor, selection, indices):
    if limit is None:
        if cursor is not None:
            raise ValueError("historical_cursor_requires_group_limit")
        return keys, None
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid_historical_group_limit")
    if cursor is None and len(keys) <= limit:
        return keys, None
    revision = hashlib.sha256()
    revision.update(json.dumps((_CURSOR_VERSION, selection), allow_nan=False).encode())
    encoder = json.JSONEncoder(sort_keys=True, allow_nan=False, separators=(",", ":"))
    for records in indices:
        revision.update(b"\n")
        records_in_order = (records[key] for key in sorted(records))
        for batch in batched(records_in_order, 256):
            revision.update(encoder.encode(batch).encode())
    digest = revision.hexdigest()
    start = 0
    if cursor is not None:
        if not isinstance(cursor, str) or not re.fullmatch(r"[a-f0-9]{64}:[0-9]{1,12}", cursor):
            raise ValueError("invalid_historical_group_cursor")
        marker, offset = cursor.split(":")
        if marker != digest:
            raise ValueError("historical_group_cursor_changed")
        start = int(offset)
        if start >= len(keys):
            raise ValueError("invalid_historical_group_cursor")
    stop = start + limit
    return keys[start:stop], f"{digest}:{stop}" if stop < len(keys) else None


def history(spec):
    inputs = _index(spec["inputs"], "rel")
    receipts = _index(spec["receipts"], "job_id")
    snapshots = _index(spec.get("snapshot", []), "job_id")
    allocations = _index(spec.get("allocations", []), "JobId")
    reviews = _index(spec.get("reviews", []), "job_id")
    if not inputs or (snapshots.keys() | allocations.keys() | reviews.keys()) - receipts.keys():
        raise ValueError("unmatched_history_receipt")
    group_by = spec.get("group_by", _GROUP_BY)
    if (
        not isinstance(group_by, (list, tuple))
        or any(k not in DIMENSIONS for k in group_by)
        or len(set(group_by)) != len(group_by)
    ):
        raise ValueError("invalid_historical_group_by")
    group_by = tuple(group_by)
    labels, identities, references = _input_manifest(inputs, group_by)
    hardware_pos = group_by.index("hardware") if "hardware" in group_by else None
    remote_root = spec.get("remote_root")
    if remote_root is not None:
        remote_root = _remote_path(remote_root).rstrip("/")
    for jid, snapshot in snapshots.items():
        rel = receipts[jid]["workdir"]
        path = _remote_path(snapshot["workdir"])
        if rel not in inputs or not path.endswith("/" + rel):
            raise ValueError("historical_job_directory_mismatch")
        prefix = path[: -(len(rel) + 1)]
        if remote_root is None:
            remote_root = prefix
        elif remote_root != prefix:
            raise ValueError("historical_job_directory_mismatch")
    snapshot_observed = spec.get("snapshot_observed_s")
    if snapshot_observed is not None and (not _number(snapshot_observed) or snapshot_observed < 0):
        raise ValueError("invalid_historical_snapshot_time")
    snapshot_error = spec.get("snapshot_error")
    if snapshot_error is not None and not isinstance(snapshot_error, str):
        raise ValueError("invalid_historical_snapshot_error")
    jobs = []
    details = {}
    excluded = 0
    detail_ids = spec.get("detail_ids", [])
    if not isinstance(detail_ids, list) or any(type(jid) not in (str, int) for jid in detail_ids):
        raise ValueError("invalid_historical_detail_ids")
    requested = {str(jid) for jid in detail_ids}
    if not requested <= receipts.keys():
        raise ValueError("unknown_historical_job")
    for jid, r in receipts.items():
        rel = r["workdir"]
        if rel not in inputs:
            raise ValueError("unmatched_history_path")
        manifest = inputs[rel]
        allocation = allocations.get(jid)
        review = reviews.get(jid)
        snapshot = snapshots.get(jid)
        if jid in requested:
            details[jid] = dict(
                receipt=r,
                snapshot=snapshot,
                manifest=manifest,
                allocation=allocation,
                review=review,
                excluded_reference=rel in references,
            )
        if rel in references:
            excluded += 1
            continue
        workdir = f"{remote_root}/{rel}" if remote_root is not None else None
        row = {}
        if allocation is not None:
            if workdir is None:
                raise ValueError("allocation_needs_snapshot_path")
            row = observed_attempt(
                dict(
                    engine="vasp",
                    job_id=jid,
                    remote_workdir=workdir,
                    scheduler_receipt=allocation,
                )
            )
        allocation_state = row.get("scheduler_state")
        key = labels[rel]
        if hardware_pos is not None and allocation and allocation.get("hardware"):
            key = (*key[:hardware_pos], str(allocation["hardware"]), *key[hardware_pos + 1 :])
        job = dict(
            rel=rel,
            group=key,
            historical_state=(snapshot.get("state") or "unknown") if snapshot else "unknown",
            scientific_evidence=_historical_review(
                review, workdir, manifest.get("hashes", {}), allocation_state
            ),
        )
        if allocation_state is not None:
            job.update(
                allocation_state=allocation_state,
                dft_core_hours=row.get("dft_core_hours"),
                gpu_hours=row.get("gpu_hours"),
            )
        jobs.append(job)

    keys = sorted({row["group"] for row in jobs}) if group_by else []
    selected, next_cursor = _group_page(
        keys,
        spec.get("group_limit"),
        spec.get("group_cursor"),
        (group_by, remote_root, snapshot_observed, snapshot_error),
        (inputs, receipts, snapshots, allocations, reviews),
    )
    groups = {key: [] for key in selected}
    for row in jobs:
        if row["group"] in groups:
            groups[row["group"]].append(row)
    summary = _summary(jobs)
    decisions = summary["scientific_evidence"]
    science = None
    if decisions.get("accepted") or decisions.get("rejected"):
        science = _outcomes(
            ({"accepted": True, "rejected": False}.get(r["scientific_evidence"]) for r in jobs),
            False,
        )
    return dict(
        **summary,
        manifest_inputs=len(inputs),
        unmapped_inputs=len(inputs) - summary["mapped_inputs"],
        reference_inputs=len(references),
        excluded_reference_receipts=excluded,
        adsorption_inputs_without_receipts=len(inputs) - len(references) - summary["mapped_inputs"],
        additional_submission_receipts=len(jobs) - summary["mapped_inputs"],
        input_identity=dict(identities),
        current_status=None,
        snapshot_observed_s=snapshot_observed,
        snapshot_error=snapshot_error,
        scientific_acceptance=science,
        causal_savings=None,
        unit="CPU h",
        comparison_coverage="no_matched_arms_in_submission_receipts",
        details=details,
        group_count=len(keys),
        next_group_cursor=next_cursor,
        groups=[
            dict(zip(group_by, key, strict=True), **_summary(rows)) for key, rows in groups.items()
        ],
    )


def recoveries(rows):
    """Check parent/child identity before counting continuation costs."""
    index = {(r["system_id"], r["attempt"]): r for r in rows}
    results = []
    for child in rows:
        lin = child.get("lineage") or {}
        report = lin.get("recovery_report")
        if not report:
            continue
        parent = index.get((child["system_id"], child["attempt"] - 1))
        source = lin["source_artifact"]
        if (
            not parent
            or not parent.get("task_id")
            or not child.get("task_id")
            or child["task_id"] == parent["task_id"]
            or lin["parent_task_id"] != parent["task_id"]
            or report["parent_task_id"] != parent["task_id"]
            or lin["recovery_mode"] != "final_geometry"
            or source["name"] != "CONTCAR"
            or source["sha256"] != report["source_contcar_sha256"]
            or not re.fullmatch("[0-9a-f]{64}", source["sha256"])
            or report["geometry_checked"] is not True
            or report["submission_performed"] is not False
            or child.get("recovery_report", report) != report
        ):
            raise ValueError("recovery_lineage_mismatch")
        for side, task in (("parent", parent), ("child", child)):
            hashes = {k: v["sha256"] for k, v in lin[side + "_input_identity"].items()}
            if (
                "POSCAR" not in hashes
                or hashes != report[side + "_sha256"]
                or any(not re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())
                or any(
                    task.get("input_identity", {}).get(k, {}).get("sha256", v) != v
                    for k, v in hashes.items()
                )
            ):
                raise ValueError("recovery_input_mismatch")
        if report["child_sha256"]["POSCAR"] != source["sha256"]:
            raise ValueError("recovery_geometry_mismatch")
        results.append(
            dict(
                parent_task_id=parent["task_id"],
                task_id=child["task_id"],
                geometry_readback=report["readback_verified"] is True,
                source_contcar_sha256=source["sha256"],
                incar_changes=report["incar_changes"],
                retry_core_hours=child.get("dft_core_hours"),
                checkpoint_reuse=None,
                avoided_core_hours=None,
            )
        )
    return results
