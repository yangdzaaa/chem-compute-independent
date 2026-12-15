"""Join historical manifests and allocation receipts without live scheduler claims."""

import re
from collections import Counter, defaultdict

from .result_cost import _stats, _unique, observed_attempt


def _index(rows, key):
    return {
        str(r[key]): r
        for r in _unique(
            [dict(r, **{key: str(r[key]) if r[key] is not None else ""}) for r in rows], (key,)
        )
    }


def history(spec):
    inputs = _index(spec["inputs"], "rel")
    receipts = _index(spec["receipts"], "job_id")
    snapshots = _index(spec.get("snapshot", []), "job_id")
    allocations = _index(spec.get("allocations", []), "JobId")
    if not inputs or (snapshots.keys() | allocations.keys()) - receipts.keys():
        raise ValueError("unmatched_history_receipt")
    groups = defaultdict(list)
    jobs = []
    mapped = set()
    details = {}
    requested = set(spec.get("detail_ids", []))
    if not requested <= receipts.keys():
        raise ValueError("unknown_historical_job")
    for jid, r in receipts.items():
        rel = r["workdir"]
        match = re.fullmatch(r"([A-Za-z]+)_([A-Za-z0-9]+)/[0-9]+_([^/]+)", rel)
        if rel not in inputs or not match:
            raise ValueError("unmatched_history_path")
        snapshot = snapshots.get(jid)
        observed = {"historical_state": snapshot["state"] if snapshot else None, "rel": rel}
        if snapshot and not snapshot["workdir"].endswith("/" + rel):
            raise ValueError("historical_job_directory_mismatch")
        if jid in allocations:
            if not snapshot:
                raise ValueError("allocation_needs_snapshot_path")
            row = observed_attempt(
                dict(
                    engine="vasp",
                    job_id=jid,
                    remote_workdir=snapshot["workdir"],
                    scheduler_receipt=allocations[jid],
                )
            )
            if row["scheduler_state"] in {
                "COMPLETED",
                "FAILED",
                "CANCELLED",
                "TIMEOUT",
                "OUT_OF_MEMORY",
            }:
                observed["dft_core_hours"] = row.get("dft_core_hours")
        if jid in requested:
            details[jid] = dict(
                receipt=r, snapshot=snapshot, manifest=inputs[rel], allocation=allocations.get(jid)
            )
        groups[match.groups()].append(observed)
        mapped.add(rel)
        jobs.append(observed)

    def summary(rows):
        return dict(
            matched_arm_pairs=None,
            unassigned_arm_receipts=len(rows),
            receipts=len(rows),
            mapped_inputs=len({r["rel"] for r in rows}),
            historical_states=dict(Counter(r["historical_state"] or "unknown" for r in rows)),
            dft_core_hours=_stats(rows, "dft_core_hours"),
        )

    return dict(
        **summary(jobs),
        manifest_inputs=len(inputs),
        unmapped_inputs=len(inputs) - len(mapped),
        current_status=None,
        scientific_acceptance=None,
        causal_savings=None,
        unit="CPU h",
        comparison_coverage="no_matched_arms_in_submission_receipts",
        details=details,
        groups=[
            dict(metal=m, facet=f, adsorbate=a, **summary(rows))
            for (m, f, a), rows in sorted(groups.items())
        ],
    )
