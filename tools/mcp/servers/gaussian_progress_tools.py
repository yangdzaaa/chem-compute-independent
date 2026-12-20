"""Read Gaussian progress and index existing workfiles without submission."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

from chem_mcp_shared import (
    JsonDict,
    normalize_remote_target,
    optional_string,
    quote_linux,
    run_remote_snapshot_process,
)

from servers.gaussian_toolkit_runtime import toolkit


def remote_gaussian_progress(arguments: JsonDict) -> JsonDict:
    job_ids = [str(job_id) for job_id in arguments.get("job_ids") or []]
    from servers import remote_cluster

    scheduler_jobs = []
    if arguments.get("include_scheduler", True):
        if arguments.get("fixture_squeue_stdout") is not None:
            scheduler_jobs = remote_cluster.parse_squeue_rows(
                str(arguments.get("fixture_squeue_stdout") or "")
            )
        else:
            queue = remote_cluster.remote_slurm_queue({"target": arguments.get("target")})
            scheduler_jobs = list(queue.get("jobs") or [])
    by_job_id = {str(job.get("job_id")): job for job in scheduler_jobs}
    fixture_logs = dict(arguments.get("fixture_log_text_by_job_id") or {})
    fixture_stderr = dict(arguments.get("fixture_stderr_by_job_id") or {})
    jobs = []
    for job_id in job_ids:
        scheduler = by_job_id.get(job_id, {})
        log_text = str(fixture_logs.get(job_id) or "")
        stderr_text = str(fixture_stderr.get(job_id) or "")
        workdir = optional_string(scheduler.get("workdir"))
        log_path = optional_string(dict(arguments.get("log_paths_by_job_id") or {}).get(job_id))
        stderr_path = None
        if not log_text and log_path:
            path = Path(log_path)
            if path.is_file():
                log_text = read_tail_text(path, max_chars=200_000)
        if (not log_text or job_id not in fixture_stderr) and workdir:
            discovered = read_gaussian_progress_artifacts(
                target=optional_string(arguments.get("target")),
                workdir=workdir,
                job_id=job_id,
                timeout_seconds=int(arguments.get("timeout_seconds") or 60),
            )
            if not log_text:
                log_text = str(discovered.get("log_text") or "")
                log_path = optional_string(discovered.get("log_path")) or log_path
            if job_id not in fixture_stderr:
                stderr_text = str(discovered.get("stderr_text") or "")
                stderr_path = optional_string(discovered.get("stderr_path"))
        jobs.append(
            {
                "job_id": job_id,
                "scheduler_state": scheduler.get("state"),
                "scheduler": scheduler,
                "workdir": workdir,
                "log_path": log_path,
                "stderr_path": stderr_path,
                "log_stage": parse_gaussian_progress_log_stage(log_text)
                if arguments.get("include_log_stage", True)
                else {},
                "stderr_empty": (
                    not stderr_text.strip() if stderr_path or job_id in fixture_stderr else None
                ),
                "stderr_tail": stderr_text,
            }
        )
    return toolkit.boundary_payload(
        {"target": arguments.get("target"), "jobs": jobs, "blockers": []},
        status="ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P3_remote_read",
    )


def read_gaussian_progress_artifacts(
    *, target: str | None, workdir: str, job_id: str, timeout_seconds: int
) -> JsonDict:
    local = Path(workdir)
    if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", job_id):
        return {"log_text": "", "stderr_text": ""}
    if local.exists():
        stderr_path = latest_file(local.glob(f"*.{job_id}.err"))
        log_path = None
        if stderr_path:
            name = stderr_path.name.removesuffix(f".{job_id}.err") + ".log"
            log_path = latest_file([local / name])
        if log_path is None:
            logs = list(local.glob("*.log"))
            log_path = latest_file(logs) if len(logs) == 1 else None
        return {
            "log_path": str(log_path) if log_path else None,
            "log_text": read_tail_text(log_path, max_chars=200_000) if log_path else "",
            "stderr_path": str(stderr_path) if stderr_path else None,
            "stderr_text": read_tail_text(stderr_path, max_chars=20_000) if stderr_path else "",
        }
    if workdir.startswith("/"):
        script = "\n".join(
            [
                f"cd -- {quote_linux(workdir)} || exit 1",
                "shopt -s nullglob",
                "err= log=",
                f"for candidate in *.{job_id}.err; do",
                '  if [[ -f "$candidate" && ! -L "$candidate" && "$candidate" -nt "$err" ]]; then err=$candidate; fi',
                "done",
                f'if [[ -n "$err" ]]; then log="${{err%.{job_id}.err}}.log"; fi',
                'if [[ ! -f "$log" || -L "$log" ]]; then',
                '  logs=(*.log); log=',
                '  if [[ ${#logs[@]} == 1 && -f "${logs[0]}" && ! -L "${logs[0]}" ]]; then log=${logs[0]}; fi',
                "fi",
                'echo "__CHEM_LOG_PATH__=${log}"',
                'if [ -n "$log" ]; then tail -c 200000 -- "$log"; fi',
                'echo "__CHEM_STDERR_PATH__=${err}"',
                'if [ -n "$err" ]; then tail -c 20000 -- "$err"; fi',
            ]
        )
        result = run_remote_snapshot_process(
            target=normalize_remote_target(target or "default"),
            remote_command="bash -lc " + quote_linux(script),
            stdout_limit_bytes=256 * 1024,
            timeout_seconds=timeout_seconds,
            tool_id="remote-gaussian-progress-artifacts",
            side_effect_level="P3_remote_read",
        )
        stdout = str(result.get("stdout") or "") if result.get("status") == "completed" else ""
        log_match = re.search(r"__CHEM_LOG_PATH__=(.*)", stdout)
        stderr_match = re.search(r"__CHEM_STDERR_PATH__=(.*)", stdout)
        log_text = stdout
        stderr_text = ""
        if stderr_match:
            log_text = stdout[: stderr_match.start()]
            stderr_text = stdout[stderr_match.end() :]
        if log_match:
            log_text = log_text[log_match.end() :]
        return {
            "log_path": f"{workdir.rstrip('/')}/{log_match.group(1).strip()}"
            if log_match and log_match.group(1).strip()
            else None,
            "log_text": log_text,
            "stderr_path": f"{workdir.rstrip('/')}/{stderr_match.group(1).strip()}"
            if stderr_match and stderr_match.group(1).strip()
            else None,
            "stderr_text": stderr_text,
            "execution": result,
        }
    return {"log_text": "", "stderr_text": ""}


def latest_file(paths: Iterable[Path]) -> Path | None:
    candidates = [path for path in paths if path.is_file() and not path.is_symlink()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def read_tail_text(path: Path | None, *, max_chars: int) -> str:
    if path is None or max_chars < 1:
        return ""
    # At most four bytes per UTF-8 character, even for multi-gigabyte logs.
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(size - 4 * max_chars, 0))
        return stream.read(4 * max_chars).decode("utf-8", errors="replace")[-max_chars:]


def parse_gaussian_progress_log_stage(text: str) -> JsonDict:
    from chem_compute_gaussian.log_segments import current_gaussian_segment_text

    text = current_gaussian_segment_text(text)
    link_matches = re.findall(
        r"(?im)^[ \t]*(?:Entering Link\s+\d+\s*=\s*|\(Enter\s+)"
        r"(?:[^\r\n]*[/\\])?(l\d+\.exe)\b",
        text,
    )
    scf_matches = re.findall(r"(?im)^[ \t]*Cycle\s+(\d+)\b", text)
    opt_matches = re.findall(r"(?im)^[ \t]*Step number\s+(\d+)\b", text)
    route = " ".join(re.findall(r"(?im)^[ \t]*#([^\r\n]*)", text))
    frequency = bool(
        re.search(r"(?im)^[ \t]*(?:Harmonic frequencies\b|Frequencies[ \t]+--)", text)
        or (re.search(r"\bfreq\b", route, re.I) and not re.search(r"\bopt\b", route, re.I))
    )
    lower = text.lower()
    markers = []
    for marker in [
        "error termination",
        "wanted a floating point number",
        "requested invalid number of cpus",
    ]:
        if marker in lower:
            markers.append(marker)
    return {
        "current_link": link_matches[-1] if link_matches else None,
        "scf_cycle": int(scf_matches[-1]) if scf_matches else None,
        "opt_step": int(opt_matches[-1]) if opt_matches else None,
        "in_frequency": frequency,
        "error_markers": markers,
    }


def _indexed_inputs(root: Path):
    """Scan each directory once. Shared directories require a matching stem."""
    for directory, dirs, names in os.walk(root):
        dirs.sort()
        inputs = sorted(name for name in names if name.lower().endswith((".gjf", ".com")))
        if not inputs:
            continue
        files = [Path(directory) / name for name in sorted(names)]
        files = [path for path in files if not path.is_symlink() and path.is_file()]
        groups: dict[str, list[Path]] = {}
        for path in files:
            suffix = path.suffix.lower()
            if suffix in (".log", ".out", ".err"):
                stem = re.sub(r"\.[0-9]+$", "", path.stem) if suffix != ".log" else path.stem
                groups.setdefault(stem if len(inputs) > 1 else "", []).append(path)
        reviews = [p for p in files if p.match("*review*.json")]
        evidence = [p for p in files if p.match("*evidence*.json")]
        for gjf in files:
            if gjf.suffix.lower() in (".gjf", ".com"):
                yield gjf, reviews, evidence, groups.get(gjf.stem if len(inputs) > 1 else "", [])


def gaussian_index_workfiles(arguments: JsonDict) -> JsonDict:
    work_root = Path(str(arguments["work_root"])).resolve()
    if not work_root.is_dir():
        return toolkit.boundary_payload(
            {"blockers": ["missing_work_root"], "work_root": str(work_root)},
            status="BLOCK",
            scientific_gate_status="not_evaluated",
            side_effect_level="P0_readonly",
        )
    campaign_id = optional_string(arguments.get("campaign_id"))
    remote_root = optional_string(arguments.get("remote_root"))
    scheduler_by_workdir: dict[str, list[JsonDict]] = {}
    if arguments.get("include_scheduler_state"):
        from servers import remote_cluster

        if arguments.get("fixture_squeue_stdout") is not None:
            scheduler_jobs = remote_cluster.parse_squeue_rows(
                str(arguments.get("fixture_squeue_stdout") or "")
            )
        else:
            queue = remote_cluster.remote_slurm_queue({"target": arguments.get("target")})
            scheduler_jobs = list(queue.get("jobs") or [])
        for job in scheduler_jobs:
            workdir = optional_string(job.get("workdir"))
            if workdir:
                scheduler_by_workdir.setdefault(workdir.rstrip("/"), []).append(job)
    tasks: list[JsonDict] = []
    for gjf, review_candidates, evidence_candidates, artifacts in _indexed_inputs(work_root):
        task_dir = gjf.parent
        rel_task = task_dir.relative_to(work_root).as_posix()
        logs = [p for p in artifacts if p.suffix.lower() == ".log"]
        outs = [p for p in artifacts if p.suffix.lower() == ".out"]
        errs = [p for p in artifacts if p.suffix.lower() == ".err"]
        remote_dir = (
            f"{remote_root.rstrip('/')}/{rel_task}" if remote_root and rel_task != "." else remote_root
        )
        scheduler_jobs_for_task = scheduler_by_workdir.get(str(remote_dir or "").rstrip("/"), [])
        submitted_job_ids = sorted(
            {m[1] for path in [*outs, *errs] if (m := re.search(r"\.([0-9]+)$", path.stem))}
            | {str(job.get("job_id")) for job in scheduler_jobs_for_task if job.get("job_id")}
        )
        latest_state = infer_gaussian_index_state(logs=logs, outs=outs, errs=errs)
        active_states = {
            str(job.get("state") or "").upper()
            for job in scheduler_jobs_for_task
            if str(job.get("state") or "").upper() in {"RUNNING", "PENDING", "CONFIGURING"}
        }
        if "RUNNING" in active_states:
            latest_state = "RUNNING"
        elif active_states:
            latest_state = "PENDING"
        blockers = []
        if not review_candidates:
            blockers.append("missing_review")
        if active_states and "missing_review" in blockers:
            blockers.remove("missing_review")
        ready_to_submit = latest_state == "STAGED" and not blockers
        tasks.append(
            {
                "task_name": task_dir.name,
                "relative_task_dir": rel_task,
                "local_input": str(gjf),
                "pre_submit_review": str(review_candidates[0]) if review_candidates else None,
                "parent_evidence": str(evidence_candidates[0]) if evidence_candidates else None,
                "remote_dir": remote_dir,
                "submitted_job_ids": submitted_job_ids,
                "scheduler_jobs": scheduler_jobs_for_task,
                "latest_state": latest_state,
                "ready_to_submit": ready_to_submit,
                "blockers": blockers,
                "has_review": bool(review_candidates),
                "logs": [str(path) for path in logs],
                "scheduler_outputs": [str(path) for path in [*outs, *errs]],
            }
        )
    return toolkit.boundary_payload(
        {
            "campaign_id": campaign_id,
            "work_root": str(work_root),
            "remote_root": remote_root,
            "tasks": tasks,
        },
        status="ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def infer_gaussian_index_state(*, logs: list[Path], outs: list[Path], errs: list[Path]) -> str:
    from chem_compute_gaussian.log_segments import RESULT_LINE, current_gaussian_segment_text

    if log := latest_file(logs):
        text = current_gaussian_segment_text(read_tail_text(log, max_chars=20_000))
        if re.search(r"(?im)^[ \t]*error termination\b", text):
            return "FAILED"
        if end := re.search(r"(?im)^[ \t]*normal termination of gaussian\b", text):
            if any(RESULT_LINE.match(line) for line in text[end.end():].splitlines()):
                return "REVIEW"
            return "COMPLETED"
    for err in errs:
        if err.exists() and err.stat().st_size > 0:
            return "REVIEW"
    if outs or logs or errs:
        return "SUBMITTED"
    return "STAGED"
