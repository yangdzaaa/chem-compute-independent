"""Read-only snapshot acquisition and existing engine scientific monitoring ports."""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from chem_compute_vasp.scientific_monitor import PROFILE_ID as ADSORBATE_IDENTITY_PROFILE_ID
from chem_compute_vasp.scientific_monitor import (
    PROFILE_VERSION as ADSORBATE_IDENTITY_PROFILE_VERSION,
)
from chem_compute_vasp.scientific_monitor import (
    IntactAdsorbateMonitorProfile,
    observe_intact_adsorbate,
)
from chem_mcp_shared import JsonDict
from project_monitor_values import _json_bytes, _state_name
from quantum_job_status import _PENDING, allocation_job_id
from servers.remote_slurm_monitor import cancelled_before_start


def _numeric_array_member(key: str, row: JsonDict) -> str | None:
    """Only an exact Slurm allocation number may name an array element."""
    parent = str(row.get("ArrayJobId") or "")
    member = str(allocation_job_id(row))
    if (parent == key or not re.fullmatch(r"[0-9]+_[0-9]+", member)
            or str(row.get("ArrayTaskId")) in {"4294967294", "4294967295"}
            or row.get("JobId") != key or row.get("SchedulerJobId") != key
            or row.get("JobIdRaw", key) != key):
        return None
    return member


def reconcile_monitor_jobs(
    settings: JsonDict, snapshot: JsonDict, *, array_members: dict[str, str] | None = None,
) -> JsonDict:
    """Separate conflicting replies before status, notifications and terminal caching."""
    jobs = snapshot.get("jobs") or {}
    lookup = jobs.get("lookup_by_job") or {}
    errors = dict(jobs.get("errors_by_job") or {})
    target = settings.get("target")
    paths = set(settings.get("workdirs") or ()) if settings.get("monitor_kind", "vasp") == "vasp" else set()
    rejected = {}
    for key in settings["job_ids"]:
        row = lookup.get(key)
        if not isinstance(row, dict):
            continue
        parent = str(row.get("ArrayJobId") or "")
        numeric_alias = (settings.get("monitor_kind") == "slurm" and key.isdecimal()
                         and parent.isdecimal() and parent not in {"4294967294", "4294967295"})
        alias = _numeric_array_member(key, row) if numeric_alias else None
        if target and snapshot.get("target") and snapshot["target"] != target:
            reason = "monitor_target_mismatch"
        elif ((numeric_alias and not alias)
              or (array_members and key in array_members and array_members[key] != alias)
              or ((row.get("JobId") or row.get("JobID")) and allocation_job_id(row) != key and not alias)):
            reason = "scheduler_job_identity_mismatch"
        elif paths and row.get("WorkDir") and row["WorkDir"] not in paths:
            reason = "monitor_job_directory_mismatch"
        elif errors.get(key):
            reason = "scheduler_conflicting_observations"
        else:
            # Keep the binding through transport loss and controller eviction.
            if alias and array_members is not None:
                array_members[key] = alias
            continue
        rejected[key] = row
        previous = errors.get(key)
        errors[key] = {"failure_class": reason, "original_error": previous}
    if not rejected:
        return snapshot
    matched = {job: row for job, row in lookup.items() if job not in rejected}
    return dict(snapshot, status="partial" if snapshot.get("status") in {"ok", "completed"} else snapshot.get("status"),
                jobs=dict(jobs, lookup_by_job=matched, errors_by_job=errors),
                unmatched_job_observations=rejected)


def _apply_convergence_evidence(state: JsonDict, snapshot: JsonDict) -> None:
    from chem_compute_vasp.monitor_convergence import assess_monitor_convergence
    from project_status_overview_evidence import _native_evidence, _original_inputs

    settings = state["settings"]
    scheduler = snapshot.get("jobs") or {}
    jobs = scheduler.get("lookup_by_job") or {}
    owners = Counter(job.get("WorkDir") for job in jobs.values() if isinstance(job, dict))
    progress = defaultdict(list)
    for item in snapshot.get("progress") or ():
        if isinstance(item, dict):
            progress[item.get("workdir")].append(item)
    results = {}
    for job_id in settings["job_ids"]:
        job = jobs.get(job_id) or {}
        if _state_name(job) in _PENDING or cancelled_before_start(job):
            reason = "pending_allocation" if _state_name(job) in _PENDING else "cancelled_before_start"
            results[job_id] = {"status": "unknown", "blockers": [reason], "allocation_epoch": None}
            continue
        workdir = job.get("WorkDir")
        evidence = (snapshot.get("convergence_evidence") or {}).get(workdir) or {}
        result = {"status": "unknown", "blockers": ["exact_allocation_evidence_unavailable"]}
        rows = progress.get(workdir) or []
        if (
            workdir in settings.get("workdirs", []) and owners[workdir] == 1 and len(rows) <= 1
            and job_id not in (scheduler.get("errors_by_job") or {})
            and (not (job.get("JobId") or job.get("JobID")) or allocation_job_id(job) == job_id)
            and _native_evidence(evidence, workdir, job, rows[0] if rows else {})
            and _original_inputs(evidence, job)
        ):
            result = assess_monitor_convergence(
                evidence, identity=snapshot.get("scientific_classification"),
                require_identity=bool(settings.get("scientific_profile")),
            )
        result["allocation_epoch"] = job.get("allocation_epoch") or job.get("StartTime")
        results[job_id] = result
    snapshot["scientific_convergence"] = results
    state["scientific_convergence"] = results


def _snapshot_provider(arguments: JsonDict) -> JsonDict:
    if arguments.get("monitor_kind", "vasp") == "slurm":
        from servers.remote_cluster import _JobDetailBatch
        from servers.remote_slurm_monitor import remote_slurm_monitor_snapshot

        return remote_slurm_monitor_snapshot(arguments, controller_batch=_JobDetailBatch)
    from servers.remote_monitor_snapshot import remote_vasp_monitor_snapshot

    return remote_vasp_monitor_snapshot(arguments)


def _structure_evidence(
    snapshot: JsonDict,
    *,
    workdir: str,
    filename: str,
) -> tuple[str | None, bool, str | None]:
    expected_path = str(PurePosixPath(workdir) / filename)
    for item in snapshot.get("logs") or []:
        if not isinstance(item, dict) or item.get("logical_name") != filename:
            continue
        observation = item.get("path_observation")
        if not isinstance(observation, dict):
            continue
        requested = str(observation.get("requested_path") or "")
        if requested != expected_path:
            continue
        if observation.get("status") != "observed":
            return None, False, str(
                (observation.get("error") or {}).get("failure_class")
                or f"science_{filename.lower()}_not_observed"
            )
        return str(item.get("tail") or ""), bool(item.get("truncated")), None
    return None, False, f"science_{filename.lower()}_not_in_snapshot"


def _apply_scientific_profile(state: JsonDict, snapshot: JsonDict) -> None:
    raw_profile = (state.get("settings") or {}).get("scientific_profile")
    if not isinstance(raw_profile, dict):
        return
    try:
        profile = IntactAdsorbateMonitorProfile.model_validate(raw_profile)
    except Exception as exc:
        snapshot["scientific_classification"] = {
            "profile_id": ADSORBATE_IDENTITY_PROFILE_ID,
            "profile_version": ADSORBATE_IDENTITY_PROFILE_VERSION,
            "status": "unknown",
            "blocker": f"science_profile_invalid:{type(exc).__name__}",
            "can_promote_to_success": False,
        }
        return

    lookup = (snapshot.get("jobs") or {}).get("lookup_by_job") or {}
    matches = [(key, job) for key, job in lookup.items()
               if isinstance(job, dict) and job.get("WorkDir") == profile.workdir]
    if (len(matches) != 1 or matches[0][0] not in state["settings"]["job_ids"]
            or _state_name(matches[0][1]) in _PENDING or cancelled_before_start(matches[0][1])):
        state.pop("scientific_monitoring", None)
        snapshot["scientific_classification"] = {
            "profile_id": ADSORBATE_IDENTITY_PROFILE_ID,
            "profile_version": ADSORBATE_IDENTITY_PROFILE_VERSION,
            "status": "unknown",
            "blocker": "no_execution_allocation",
            "can_promote_to_success": False,
        }
        return
    poscar_text, poscar_truncated, poscar_error = _structure_evidence(
        snapshot, workdir=profile.workdir, filename="POSCAR"
    )
    contcar_text, contcar_truncated, contcar_error = _structure_evidence(
        snapshot, workdir=profile.workdir, filename="CONTCAR"
    )
    profile_payload = profile.model_dump(mode="json")
    profile_sha256 = hashlib.sha256(_json_bytes(profile_payload)).hexdigest()
    state_profile = state.setdefault("scientific_monitoring", {})
    job_id, job = matches[0]
    allocation = [job_id, job.get("allocation_epoch") or job.get("StartTime"), job.get("SubmitTime")]
    if state_profile.get("profile_sha256") != profile_sha256 or state_profile.get("allocation") != allocation:
        state_profile.clear()
        state_profile.update(
            allocation=allocation,
            profile_sha256=profile_sha256,
            input_poscar_sha256=None,
            last_contcar_sha256=None,
            violation_consecutive_observations=0,
            active_episode_id=None,
            active_violation_bonds=None,
            confirmed_episode_id=None,
        )

    if poscar_error or contcar_error:
        classification = {
            "profile_id": profile.profile_id,
            "profile_version": profile.profile_version,
            "profile_sha256": profile_sha256,
            "workdir": profile.workdir,
            "status": "unknown",
            "blocker": poscar_error or contcar_error,
            "automatic_remote_action": "none",
            "evidence_refs": [item.model_dump(mode="json") for item in profile.evidence_refs],
            "can_promote_to_success": False,
        }
        if (poscar_error and poscar_error != "science_poscar_not_observed") or (
            contcar_error and contcar_error != "science_contcar_not_observed"
        ):
            classification["trigger"] = "evidence_unavailable"
        snapshot["scientific_classification"] = classification
        return

    classification = observe_intact_adsorbate(
        poscar_text=poscar_text,
        contcar_text=contcar_text,
        profile=profile,
        bound_poscar_sha256=state_profile.get("input_poscar_sha256"),
        poscar_truncated=poscar_truncated,
        contcar_truncated=contcar_truncated,
    )
    classification["profile_sha256"] = profile_sha256
    classification["confirm_observations"] = profile.confirm_observations
    classification["automatic_remote_action"] = "none"
    geometry_sha256 = classification.get("contcar_sha256")
    if classification.get("status") in {
        "intact_observed",
        "criterion_violated",
        "species_graph_changed",
    }:
        observed_poscar_sha256 = classification.get("poscar_sha256")
        if not state_profile.get("input_poscar_sha256"):
            state_profile["input_poscar_sha256"] = observed_poscar_sha256
        classification["bound_poscar_sha256"] = state_profile.get("input_poscar_sha256")
    if not geometry_sha256 or classification.get("status") not in {
        "intact_observed",
        "criterion_violated",
        "species_graph_changed",
    }:
        if classification.get("blocker") != "science_current_contcar_missing":
            classification["trigger"] = "evidence_unavailable"
        snapshot["scientific_classification"] = classification
        return

    unique_geometry = geometry_sha256 != state_profile.get("last_contcar_sha256")
    classification["unique_geometry_observation"] = unique_geometry
    if not unique_geometry:
        classification["violation_consecutive_observations"] = state_profile.get(
            "violation_consecutive_observations", 0
        )
        classification["episode_id"] = state_profile.get("active_episode_id")
        snapshot["scientific_classification"] = classification
        return
    state_profile["last_contcar_sha256"] = geometry_sha256

    if classification["status"] == "intact_observed":
        state_profile["violation_consecutive_observations"] = 0
        state_profile["active_episode_id"] = None
        state_profile["active_violation_bonds"] = None
        state_profile["confirmed_episode_id"] = None
        classification["violation_consecutive_observations"] = 0
        snapshot["scientific_classification"] = classification
        return

    violating_bonds = classification.get("violated_bonds") or []
    bond_key = [
        [int(item["atom_i"]), int(item["atom_j"])]
        for item in violating_bonds
        if isinstance(item, dict)
    ]
    graph = classification.get("species_graph")
    if classification.get("status") == "species_graph_changed" and isinstance(graph, dict):
        bond_key = [
            "graph",
            graph.get("initial_components"),
            graph.get("current_components"),
        ]
    if (
        state_profile.get("active_episode_id") is None
        or state_profile.get("active_violation_bonds") != bond_key
    ):
        episode_id = hashlib.sha256(
            f"{profile_sha256}|{geometry_sha256}|{bond_key}".encode()
        ).hexdigest()
        state_profile["active_episode_id"] = episode_id
        state_profile["active_violation_bonds"] = bond_key
        state_profile["violation_consecutive_observations"] = 0
        state_profile["confirmed_episode_id"] = None
        classification["trigger"] = "suspect"
    consecutive = int(state_profile.get("violation_consecutive_observations") or 0) + 1
    state_profile["violation_consecutive_observations"] = consecutive
    episode_id = str(state_profile.get("active_episode_id"))
    classification.update(
        episode_id=episode_id,
        violation_consecutive_observations=consecutive,
    )
    if (
        consecutive >= profile.confirm_observations
        and state_profile.get("confirmed_episode_id") != episode_id
    ):
        classification["trigger"] = "persistent_criterion_violation"
        state_profile["confirmed_episode_id"] = episode_id
    snapshot["scientific_classification"] = classification
