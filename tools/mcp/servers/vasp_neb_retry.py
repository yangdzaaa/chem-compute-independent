"""Bounded, project-scoped NEB runtime recovery through the normal project handlers."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from chem_compute_ops.project_task_store import latest_task, task_directory


def vasp_neb_runtime_recovery(arguments):
    from project_host import bind_mcp_task_integrations

    try:
        return bind_mcp_task_integrations(_recover)(arguments)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return {"status": "blocked", "blockers": [str(exc) if isinstance(exc, RetryBlocked)
                else "neb_recovery_evidence_invalid:" + type(exc).__name__],
                "can_promote_to_success": False}


class RetryBlocked(ValueError):
    pass


def _recover(args):
    key = {"project_root": str(Path(args["project_root"]).resolve()), "task_id": args["task_id"]}
    record = latest_task(key)
    if not record:
        raise RetryBlocked("task_record_missing")
    return _evaluate(args, key, record)


def _one_job(record):
    jobs = record.get("job_ids") or []
    if (isinstance(jobs, (list, tuple)) and len(jobs) == 1 and re.fullmatch(r"[1-9][0-9]*", str(jobs[0]))
            and not record.get("submission_uncertain")):
        return str(jobs[0])
    return None


def _launch(record):
    from chem_compute_ops.remote_log_tail import (
        build_remote_log_tail_command,
        decode_remote_log_tails,
    )
    from chem_compute_vasp.input_validation import launch_fingerprint
    from chem_compute_vasp.neb_runtime import job_log_progress
    from chem_mcp_shared import run_remote_process

    ctx = record["context"]
    names = [f"slurm-{_one_job(record)}.out"]
    try:
        command = build_remote_log_tail_command(workdir=ctx["remote_workdir"], names=names,
                                                remote_root=ctx["remote_root"], launch_only=True)
        result = run_remote_process(target=ctx["target"], remote_command=command, tool_id="vasp-failure-logs",
                                    timeout_seconds=15, expected_outputs=[], side_effect_level="P3_remote_probe")
        if result["status"] == "completed":
            row, = decode_remote_log_tails(result["stdout"], names=names)
            if row.get("status") == "observed":
                head = row.get("head", "")
                clipped = row["truncated"]
                text = head + "\n" + row["text"] if clipped else row["text"]
                return {**launch_fingerprint(head), **job_log_progress(text, truncated=clipped)}
    except (OSError, ValueError, KeyError):
        pass
    return {}


def _timing(record, count):
    from chem_compute_vasp.neb_runtime import closed_image_timings

    folder = Path(record["context"]["workdir"])
    if folder.is_symlink() or not folder.resolve().is_relative_to(Path(record["project_root"]).resolve()):
        return None

    def read(name: str, limit: int) -> str:
        file = folder / name
        expected = (record.get("output_identity") or {}).get(name, {}).get("sha256")
        if (not expected or file.is_symlink() or file.parent.is_symlink() or not file.is_file()
                or file.stat().st_size > limit):
            raise ValueError("neb_timing_source_invalid")
        with file.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("neb_timing_digest_invalid")
        return raw.decode(errors="replace")

    maxima: list[float] = []
    try:
        for i in range(1, count + 1):
            samples = closed_image_timings(read(f"{i:02d}/OUTCAR", 16_000_000),
                                           read(f"{i:02d}/OSZICAR", 1_000_000))
            maxima = [max(a, b) for a, b in zip(maxima, samples, strict=True)] if maxima else samples
    except (OSError, ValueError):
        return None
    return sum(maxima) / len(maxima) if maxima else None


def _history(key, record, current, count):
    from chem_compute_vasp.neb_runtime import launch_comparison, measured_layout
    from project_status_overview import _project_records

    ctx = record["context"]
    history = []
    seen_jobs = {_one_job(record)}
    seen_dirs = {ctx["remote_workdir"].rstrip("/")}
    for item in _project_records({"project_root": key["project_root"], "engine": "vasp"}):
        other = item["context"]
        job = _one_job(item)
        directory = (other.get("remote_workdir") or "").rstrip("/")
        if (item["task_id"] == key["task_id"] or not job or job in seen_jobs
                or not directory or directory in seen_dirs or item.get("project_root") != key["project_root"]
                or item.get("scheduler_terminal_confirmed") is not True
                or (item.get("last_observation") or {}).get("status") != "completed"
                or any(ctx.get(k) != other.get(k) for k in ("target", "remote_root", "task_family"))
                or (other.get("neb_path") or {}).get("content_sha256") != ctx["neb_path"]["content_sha256"]):
            continue
        seen_jobs.add(job)
        seen_dirs.add(directory)
        fingerprint = _launch(item)
        previous = item.get("input_identity") or {}
        same = previous.keys() == record["input_identity"].keys() and all(
            previous[k].get("sha256") == v["sha256"] for k, v in record["input_identity"].items())
        ranks = str(fingerprint.get("ranks", ""))
        history.append(dict(task_id=item["task_id"], job_id=job, same_inputs=same,
                            ntasks=int(ranks) if re.fullmatch(r"[1-9][0-9]{0,8}", ranks) else None,
                            seconds_per_ionic_step=_timing(item, count) if same and not fingerprint.get(
                                "multiple_launches") else None,
                            fingerprint=fingerprint, differences=launch_comparison(current, fingerprint)))
        if len(history) == 3:
            break
    budget = ctx["resources"].get("ntasks", 0)
    return history, measured_layout(history, count, budget)


def _restart(folder, count):
    from servers.vasp_recovery import inspect_checkpoints, valid_contcar

    result = {}
    for i in range(1, count + 1):
        path = folder / f"{i:02d}"
        files = {n: path / n for n in ("WAVECAR", "CHGCAR") if not (path / n).is_symlink()}
        valid = (not path.is_symlink() and not (path / "CONTCAR").is_symlink()
                 and (path / "CONTCAR").is_file() and valid_contcar(path))
        result[path.name] = dict(local_contcar_valid=valid, checkpoints=inspect_checkpoints(
            path, files if valid else {}, valid, incar_path=folder / "INCAR"))
    return result


def _checked_progress(
    band: dict[str, object], summary: dict[str, object], count: int, job: str
) -> list[dict[str, object]]:
    """The scheduler job and every indexed progress row must refer to the same attempt."""
    images = band.get("images")
    if (band.get("image_sequence_verified") is not True or not isinstance(images, list)
            or len(images) != count or band.get("intermediate_count", count) != count):
        return []
    epoch = summary.get("allocation_epoch")
    for item in [band, *images]:
        if (not isinstance(item, dict) or str(item.get("job_id", job)) != job
                or ("allocation_epoch" in item and (not epoch or item["allocation_epoch"] != epoch))):
            return []
    for index, row in enumerate(images, 1):
        # A legacy single-image projection has no ambiguity in its only slot.
        if row.get("image_id", "01" if count == 1 else None) != f"{index:02d}":
            return []
    return images


def _evaluate(args, key, record):
    from chem_compute_vasp.neb_runtime import retry_inputs
    from mcp_project_observation import chem_compute_project_status

    from servers.authorization import assert_no_reparse_path

    ctx = record["context"]
    job = _one_job(record)
    if (not job or record.get("task_id") != key["task_id"]
            or ctx.get("engine") != "vasp" or ctx.get("task_family") != "neb"
            or ctx.get("backend") != "remote" or not ctx.get("neb_path")
            or not ctx.get("target") or record.get("project_root") != key["project_root"]):
        raise RetryBlocked("single_recorded_remote_neb_required")
    if args.get("expected_job_id", job) != job:
        raise RetryBlocked("neb_recovery_job_identity_changed")
    directory = Path(ctx.get("local_bundle_dir") or ctx["workdir"])
    project = Path(key["project_root"])
    assert_no_reparse_path(project, directory)
    if not directory.resolve().is_relative_to(project):
        raise RetryBlocked("recovery_source_outside_project")
    strategy = args.get("strategy", "combined")
    payload, changes, count = retry_inputs(directory, record, strategy)
    observed = chem_compute_project_status({**key, "include_progress": True})
    summary = observed.get("job_summary") or {}
    diagnosis = observed.get("failure_diagnosis") or (observed.get("details") or {}).get("failure_diagnosis") or {}
    if (summary.get("identity") != "matched" or str(summary.get("job_id")) != job
            or summary.get("workdir") != ctx["remote_workdir"]):
        raise RetryBlocked("reconcile_scheduler_identity_first")
    band = summary.get("neb_progress") or {}
    # The diagnosis can also contain generic stdout from a reused directory.
    # Only the job-specific log can establish what the current attempt printed.
    launch = _launch(record)
    job_scf = launch.get("job_log_scf_max")
    history, layout = _history(key, record, launch, count)
    blocked = []
    if (observed.get("scheduler_terminal_confirmed") is not True or summary.get("status") != "failed"
            or summary.get("scheduler_state") != "FAILED"):
        blocked.append("confirmed_failed_allocation_required")
    if (diagnosis.get("first_observed_signal") != 11 or diagnosis.get("phase") not in {"startup", "electronic"}
            or diagnosis.get("failure_domain") in {"resource", "cluster_environment"}
            or diagnosis.get("failure_class") not in (None, "vasp_segmentation_fault")
            or diagnosis.get("signal_source", f"slurm-{job}.out") != f"slurm-{job}.out"
            or launch.get("multiple_launches") or launch.get("job_log_truncated")
            or (diagnosis.get("signal_source") and not launch)
            or diagnosis.get("signal_scan_complete") is not True or str(diagnosis.get("job_id")) != job):
        blocked.append("early_primary_sigsegv_not_verified")
    images = _checked_progress(band, summary, count, job)
    steps = [n for row in images if type(n := row.get("completed_ionic_steps")) is int and n >= 0]
    if len(steps) != count or any(steps):
        blocked.append("zero_completed_steps_not_verified_review_continuation")
    advanced = []
    for i, row in enumerate(images, 1):
        counters = [row.get(k) for k in ("electronic_step", "observed_scf_max", "ionic_step")]
        if any(type(n) is int and n > 1 for n in counters[:2]):
            advanced.append(f"{i:02d}")
        errors = row.get("errors", [])
        if (row.get("oszicar_truncated") or row.get("started") is False
                or any(n is not None and (type(n) is not int or n < 1) for n in counters)
                or (not row.get("completed_ionic_steps") and counters[2] not in (None, 1))
                or not isinstance(errors, list) or any(code != "segmentation_fault" for code in errors)):
            blocked.append(f"image_progress_unverified:{i:02d}")
    if launch.get("job_log_ionic_footer_seen"):
        blocked.append("job_log_ionic_progress_review_continuation")
    if advanced or (job_scf is not None and job_scf > 1):
        blocked.append("scf_progress_review_continuation")
    if not changes or key["task_id"].startswith("neb-retry-") or ctx.get("jobsub") or ctx.get(
            "reviewed_slurm_script_sha256") or ctx.get("scheduler_dependency"):
        blocked.append("no_safe_new_runtime_attempt")
    child = "neb-retry-" + hashlib.sha256(
        (ctx["target"] + "|" + ctx["remote_workdir"] + "|" + job).encode()
    ).hexdigest()[:16]
    child_key = {**key, "task_id": child}
    if latest_task(child_key) or (task_directory(child_key)[0] / "runtime-retry").exists():
        blocked.append("existing_retry_reconcile_first")
    restart = _restart(directory, count)
    if any(item["local_contcar_valid"] for item in restart.values()):
        blocked.append("existing_contcar_review_continuation")
    receipt = dict(status="blocked" if blocked else "planned", blockers=blocked, job_id=job,
                   strategy=strategy, changes=changes, child_task_id=child, launch=launch,
                   comparable_runs=history, resource_advice=layout, source_progress=band,
                   local_restart=restart, submission_performed=False, recovery_verified=False,
                   advanced_scf_images=advanced, job_log_scf_max=job_scf,
                   root_cause_confirmed=False, scientific_qualification_passed=False,
                   can_promote_to_success=False)
    if payload:
        # The parent's potential is an identity reference only until staging
        # returns the hashes read back at the new destination.
        unchanged = ["POTCAR", *(name for name, data in payload.items() if name != "INCAR"
                                 and hashlib.sha256(data).hexdigest() == record["input_identity"][name]["sha256"])]
        receipt["planned_input_comparison"] = {
            "unchanged_file_count": len(unchanged), "unchanged_files_excluding_incar": sorted(unchanged),
            "changed_incar_tags": sorted(changes.keys() - {"stack_limit"}),
            "potential_source": "recorded_parent_digest", "remote_readback_verified": False,
        }
    if summary.get("status") == "completed":
        receipt["observed_seconds_per_ionic_step"] = _timing(record, count)
        if len(steps) == count:
            receipt["all_images_completed_first_step"] = all(steps)
    if blocked or args.get("execute") is not True:
        return receipt
    if not all(args.get(k) for k in ("project_lease_path", "strategy", "expected_job_id")):
        raise RetryBlocked("explicit_strategy_job_and_lease_required")
    return _submit(args, key, record, payload, receipt)


def _submit(args, key, record, payload, receipt):
    from chem_compute_core.execution_mode import (
        ExecutionMode,
        active_execution_mode,
        configured_execution_mode,
    )
    from chem_compute_ops.project_layout import recovery_paths
    from mcp_project_context import _project_facade_remote_lease_block
    from mcp_project_preparation import chem_compute_project_prepare
    from mcp_project_submission import chem_compute_project_submit
    from project_neb import write_neb_candidate_inputs

    from servers.authorization import assert_no_reparse_path

    if (active_execution_mode() or configured_execution_mode()) is ExecutionMode.CONTROLLED:
        raise RetryBlocked("controlled_retry_requires_reviewed_workflow")
    source = record["context"]
    project = Path(key["project_root"])
    child = receipt["child_task_id"]
    original = source["remote_workdir"]
    paths = recovery_paths({**source, **key}, {"new_task_id": child, "execute": False})
    destination = Path(paths["workdir"])
    remote = paths["remote_workdir"]
    assert_no_reparse_path(project, destination)
    if (destination.exists() or destination.is_symlink() or not destination.resolve().is_relative_to(project)
            or remote == original or not remote.startswith(source["remote_root"].rstrip("/") + "/")):
        raise RetryBlocked("fresh_retry_directory_required")
    request = {k: source[k] for k in (
        "engine", "backend", "task_family", "target", "remote_root", "resources", "authorized_nodes",
        "module", "executable", "launcher", "mpi_type", "mpi_library", "stack_limit", "scientific_spec",
    ) if k in source}
    request.update(project_root=str(project), task_id=child, workdir=str(destination), remote_workdir=remote,
                   logical_task_id=source.get("logical_task_id") or key["task_id"],
                   project_lease_path=args["project_lease_path"], execute=True)
    if "stack_limit" in receipt["changes"]:
        request["stack_limit"] = "unlimited"
    for op, targets in (("prepare", [remote, original]), ("submit", [remote])):
        if denied := _project_facade_remote_lease_block(request, project_root=project, engine="vasp",
                                                      operation=op, remote_paths=targets):
            return {**receipt, "status": "blocked", "blockers": denied.get("blockers") or ["lease_denied"]}
    current = latest_task(key)
    if (not current or _one_job(current) != receipt["job_id"]
            or current.get("scheduler_terminal_confirmed") is not True
            or current.get("input_identity") != record["input_identity"]
            or any(current.get("context", {}).get(k) != source.get(k) for k in (
                "remote_workdir", "target", "remote_root", "neb_path", "workdir", "local_bundle_dir",
                "resources", "stack_limit", "authorized_nodes", "jobsub", "scheduler_dependency",
                "reviewed_slurm_script_sha256", "module", "executable", "launcher", "mpi_type", "mpi_library"))):
        raise RetryBlocked("parent_changed_reconcile_first")
    # The task evidence directory is independent of the chosen layout slot.
    permit, _ = task_directory(request)
    permit.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with (permit / "runtime-retry").open("xb") as stream:
            stream.write(receipt["job_id"].encode("ascii"))
    except FileExistsError:
        raise RetryBlocked("existing_retry_reconcile_first") from None
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_neb_candidate_inputs(destination, payload)
    potential = record["input_identity"]["POTCAR"]["sha256"]
    expected = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
    expected["POTCAR"] = potential
    prepared = chem_compute_project_prepare({
        **request, "local_bundle_dir": str(destination), "neb_path": source["neb_path"],
        "_verified_neb_retry": True, "remote_input_sources": {"POTCAR": original + "/POTCAR"},
        "expected_remote_hashes": {"POTCAR": potential},
    })
    receipt.update(workdir=str(destination), remote_workdir=remote)
    stored = latest_task({"project_root": str(project), "task_id": child}) or {}
    hashes = {name: item.get("sha256") for name, item in (stored.get("input_identity") or {}).items()}
    # Older adapters returned the preflight status even after preparing.
    # Both contracts still need the saved plan and the exact image hashes.
    if (prepared.get("blockers") or prepared.get("status") not in {"planned", "prepared"}
            or prepared.get("can_submit") is False or prepared.get("readback_verified") is False
            or prepared.get("dry_run") or hashes != expected
            or stored.get("task_id") != child or stored.get("project_root") != str(project)
            or any(stored.get("context", {}).get(k) != request[k]
                   for k in ("target", "workdir", "remote_workdir", "remote_root"))
            or not stored.get("preparation_plan") or stored.get("job_ids") or stored.get("submission_uncertain")):
        return {**receipt, "status": "blocked", "blockers": prepared.get("blockers") or ["retry_readback_unverified"]}
    receipt["verified_input_hashes"] = expected
    receipt["planned_input_comparison"]["remote_readback_verified"] = True
    try:
        submitted = chem_compute_project_submit({**request, "background_monitor": True})
    except Exception as exc:
        return {**receipt, "status": "uncertain", "submission_performed": None, "retry_permitted": False,
                "next_action": "reconcile", "blockers": ["submit_receipt_unavailable:" + type(exc).__name__]}
    return _submission_receipt(receipt, submitted)


def _submission_receipt(receipt, submitted):
    if not isinstance(submitted, dict):
        submitted = {}
    accepted = submitted.get("status") == "submitted"
    child = str(submitted.get("job_id"))
    jobs = submitted.get("job_ids")
    if (submitted.get("submission_uncertain")
            or submitted.get("task_id", receipt.get("child_task_id")) != receipt.get("child_task_id")
            or (accepted and (not re.fullmatch(r"[1-9][0-9]*", child) or child == receipt["job_id"]
                              or (jobs is not None and jobs != [submitted["job_id"]])
                              or submitted.get("dry_run") or submitted.get("blockers")
                              or submitted.get("submission_performed", True) is not True
                              or submitted.get("execution_performed", True) is not True))
            or (not accepted and (submitted.get("job_id") or jobs or submitted.get("submission_performed")))):
        return {**receipt, "status": "uncertain", "submission_performed": None, "retry_permitted": False,
                "next_action": "reconcile", "blockers": ["retry_job_identity_unverified"],
                "recovery_verified": False}
    return {**receipt, "status": submitted.get("status", "uncertain"),
            "submission_performed": True if accepted else False if submitted.get("status") == "blocked" else None,
            "retry_permitted": False, "child_job_id": submitted.get("job_id"),
            "background_monitor": submitted.get("background_monitor"), "blockers": submitted.get("blockers", []),
            "next_action": "verify_image_advancement" if accepted else "reconcile",
            "recovery_verified": False}
