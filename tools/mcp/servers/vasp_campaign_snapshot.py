"""Bounded remote campaign summaries and measured output completion checks."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import zlib
from pathlib import Path

from chem_compute_vasp.input_validation import last_finite_record_float as last_finite_record_float
from chem_compute_vasp.input_validation import parse_toten_energy as parse_toten_energy
from chem_compute_vasp.input_validation import summarize_outcar_tail as summarize_outcar_tail
from chem_compute_vasp.monitor_convergence import remote_campaign_force_source
from chem_compute_vasp.text_output import (
    NELM_REACHED_PATTERNS,
    OUTCAR_ERROR_PATTERNS,
    STDERR_ERROR_PATTERNS,
    ElectronicCycleTracker,
    collect_outcar_error_markers,
    detect_nelm_reached,
)
from chem_mcp_shared import JsonDict, quote_linux, remote_python_functions, run_remote_process

from servers.vasp_remote_audit import remote_path_name

REMOTE_CAMPAIGN_SUMMARY_BATCH_SIZE = 8
_SUMMARY_BYTES = 19_000


def fetch_remote_campaign_task_summaries(
    target: str,
    remote_task_dirs: list[str],
    timeout_seconds: int,
    finish_policy: JsonDict,
    *,
    remote_root: str | None = None,
) -> list[JsonDict]:
    if not remote_task_dirs:
        return []
    tasks: list[JsonDict] = []
    for batch in chunked(remote_task_dirs, REMOTE_CAMPAIGN_SUMMARY_BATCH_SIZE):
        tasks.extend(
            fetch_remote_campaign_task_summary_batch(
                target, batch, timeout_seconds, finish_policy, remote_root=remote_root
            )
        )
    return tasks


def fetch_remote_campaign_task_summary_batch(
    target: str,
    remote_task_dirs: list[str],
    timeout_seconds: int,
    finish_policy: JsonDict,
    *,
    remote_root: str | None = None,
) -> list[JsonDict]:
    from chem_compute_ops.remote_observation import complete_remote_receipt, run_observation

    requested_dirs = list(dict.fromkeys(remote_task_dirs))
    command = (
        build_remote_campaign_summary_script(requested_dirs, remote_root=remote_root)
        if remote_root else build_remote_campaign_summary_script(requested_dirs)
    )
    result = run_observation(
        run_remote_process,
        target=target,
        remote_command="bash -lc " + quote_linux(command),
        timeout_seconds=max(timeout_seconds, 30),
        tool_id="remote-vasp-campaign-summary",
        side_effect_level="P3_remote_read",
    )
    if (not complete_remote_receipt(result) or result.get("truncated")
            or not isinstance(result.get("stdout"), str)):
        return [
            remote_campaign_summary_error_task(
                path, result.get("stderr") or result.get("error_class")
                or result.get("failure_class") or "remote_summary_transport_incomplete",
            )
            for path in remote_task_dirs
        ]
    rows_by_path: dict[str, list[JsonDict]] = {}
    requested = set(requested_dirs)
    for line in str(result.get("stdout") or "").splitlines():
        if not line.strip().startswith("{"):
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        path = row.get("workdir") if isinstance(row, dict) else None
        if isinstance(path, str) and path in requested:
            rows_by_path.setdefault(path, []).append(row)
    tasks = []
    for path in remote_task_dirs:
        rows = rows_by_path.get(path, [])
        if not rows:
            tasks.append(remote_campaign_summary_error_task(path, "remote_summary_missing_row"))
            continue
        if len(rows) != 1:
            tasks.append(remote_campaign_summary_error_task(path, "remote_summary_duplicate_row"))
            continue
        try:
            if not remote_campaign_summary_row_is_valid(rows[0]):
                raise ValueError("remote_summary_invalid_row")
            task = classify_remote_campaign_summary(rows[0], finish_policy)
        except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
            task = remote_campaign_summary_error_task(path, "remote_summary_invalid_row")
        tasks.append(task)
    return tasks


def remote_campaign_summary_row_is_valid(row: JsonDict) -> bool:
    """Reject malformed consumed fields without coercing them into success evidence."""
    object_fields = ("files", "outcar_summary", "stderr_summary", "metrics", "family_inputs")
    if any(key in row and not isinstance(row[key], dict) for key in object_fields):
        return False
    for key in (
        "name",
        "outcar_tail",
        "oszicar_tail",
        "stderr_tail",
        "outcar_static_events",
        "outcar_events_zlib",
        "outcar_tail_sha256",
        "family_error",
    ):
        if row.get(key) is not None and not isinstance(row[key], str):
            return False
    for info in row.get("files", {}).values():
        if not isinstance(info, dict):
            return False
        if "exists" in info and type(info["exists"]) is not bool:
            return False
        size = info.get("size")
        if size is not None and (type(size) is not int or size < 0):
            return False
    summary = row.get("outcar_summary", {})
    if any(
        key in summary and type(summary[key]) is not bool
        for key in ("completed", "reached_required_accuracy", "nelm_reached")
    ):
        return False
    for mapping, key in ((summary, "error_markers"), (row.get("stderr_summary", {}), "markers")):
        if key in mapping and (
            not isinstance(mapping[key], list)
            or not all(isinstance(marker, str) for marker in mapping[key])
        ):
            return False
    family_inputs = row.get("family_inputs", {})
    if "metadata" in family_inputs and not isinstance(family_inputs["metadata"], dict):
        return False
    if "incar_text" in family_inputs and not isinstance(family_inputs["incar_text"], str):
        return False
    metrics = row.get("metrics", {})
    steps = metrics.get("ionic_steps")
    if steps is not None and (type(steps) is not int or steps < 0):
        return False
    if "latest_force_block_complete" in metrics and type(metrics["latest_force_block_complete"]) is not bool:
        return False
    rows = metrics.get("recent_force_cycles", [])
    if not isinstance(rows, list) or len(rows) > 5:
        return False
    previous_step = None
    for cycle in rows:
        if not isinstance(cycle, list) or len(cycle) != 4:
            return False
        ionic, force, converged, electronic = cycle
        if type(ionic) is not int or ionic < 1 or (previous_step and ionic != previous_step + 1):
            return False
        previous_step = ionic
        if force is not None and (type(force) not in (int, float) or not 0 <= force < math.inf):
            return False
        if converged is not None and type(converged) is not bool:
            return False
        if electronic is not None and (type(electronic) is not int or electronic < 1):
            return False
    limit = metrics.get("cycle_nelm")
    if limit is not None and (type(limit) is not int or limit < 1):
        return False
    if metrics.get("cycle_nelm_source") not in (None, "INCAR", "OUTCAR"):
        return False
    if metrics.get("ionic_stop_conflict") not in (
        None, "active_force_not_converged", "adjacent_ionic_energy_change_missing_or_above_threshold",
        "final_ionic_force_table_missing",
    ):
        return False
    for key in ("max_force_atom_1based", "active_max_force_atom_1based"):
        value = metrics.get(key)
        if value is not None and (type(value) is not int or value < 1):
            return False
    for key in (
        "energy_toten_ev",
        "oszicar_last_free_energy_ev",
        "max_force_ev_per_ang",
        "active_max_force_ev_per_ang",
        "executed_ediffg", "absolute_ionic_energy_change_ev",
        "ediffg",
    ):
        value = metrics.get(key)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            return False
        if value is not None and key.endswith("force_ev_per_ang") and value < 0:
            return False
    return True


def chunked(values: list[str], size: int) -> list[list[str]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def build_remote_campaign_summary_script(
    remote_task_dirs: list[str], *, remote_root: str | None = None,
) -> str:
    from servers.vasp_campaign_classification import (
        read_campaign_family_inputs,
        read_campaign_force_metrics,
        read_campaign_input_text,
    )

    dirs_json = json.dumps(remote_task_dirs)
    event_patterns = [
        (r"^\s*vasp\.\d[^\r\n]*", re.M),
        (r"Iteration\s+\d+\(\s*\d+\)", 0),
        (r"EDIFF is reached|EDIFF was not reached|electronic self-consistency was not achieved", 0),
        (r"reached required accuracy[^\r\n]*", re.I),
        (r"free[ \t]+energy[ \t]+TOTEN[ \t]*=[^\r\n]*", 0),
        (r"general timing and accounting informations|voluntary context switches", re.I),
        (r"electronic self-consistency was not achieved.{0,240}\bNELM\b", re.I | re.S),
        *((pattern.pattern, pattern.flags) for pattern in NELM_REACHED_PATTERNS),
        *((pattern.pattern, pattern.flags) for _, pattern in OUTCAR_ERROR_PATTERNS),
    ]
    event_patterns_json = json.dumps(event_patterns)
    stderr_json = json.dumps([
        (name, pattern.pattern, pattern.flags) for name, pattern in STDERR_ERROR_PATTERNS
    ])
    summary_helpers = remote_python_functions(
        read_campaign_input_text,
        read_campaign_family_inputs,
        read_campaign_force_metrics,
        last_finite_record_float,
    )
    return f"""python3 - <<'PY'
import base64
import hashlib
import json
import math
import os
import re
import stat
import zlib
from pathlib import Path

{remote_campaign_force_source()}
{summary_helpers}

task_dirs = json.loads({dirs_json!r})
project_root = {remote_root!r}
event_patterns = [re.compile(pattern, flags) for pattern, flags in json.loads({event_patterns_json!r})]
stderr_patterns = [(name, re.compile(pattern, flags)) for name, pattern, flags in json.loads({stderr_json!r})]
row_budget = {_SUMMARY_BYTES} // max(1, len(task_dirs))
file_names = ["INCAR", "POSCAR", "POTCAR", "KPOINTS", "OUTCAR", "OSZICAR", "CONTCAR", "vasp.err"]
def static_events(text):
    spans = sorted({{match.span() for pattern in event_patterns for match in pattern.finditer(text)}})
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return "\\n".join(text[start:end].strip() for start, end in merged)

for raw in task_dirs:
    workdir = Path(raw)
    if project_root:
        try:
            root = Path(project_root).resolve(strict=True)
            actual = workdir.resolve(strict=True)
            if (not workdir.is_absolute() or ".." in workdir.parts or not root.is_dir()
                    or not actual.is_dir() or (actual != root and root not in actual.parents)):
                raise ValueError()
            for name in file_names + ["metadata.json", "run_metadata.json"]:
                path = workdir / name
                if path.is_symlink() and root not in path.resolve(strict=True).parents:
                    raise ValueError()
        except (OSError, RuntimeError, ValueError) as error:
            reason = "remote_path_outside_configured_root" if isinstance(error, ValueError) else "remote_campaign_path_unverified"
            encoded = json.dumps({{"workdir": raw, "family_error": reason}}, ensure_ascii=False)
            if len(encoded.encode()) + 1 <= row_budget:
                print(encoded)
            continue
    files = {{}}
    read_errors = []
    for name in file_names:
        path = workdir / name
        try:
            info = path.stat()
            files[name] = {{"exists": True, "size": info.st_size if stat.S_ISREG(info.st_mode) else None}}
            if not stat.S_ISREG(info.st_mode):
                read_errors.append(name)
        except FileNotFoundError:
            files[name] = {{"exists": False, "size": None}}
        except OSError:
            read_errors.append(name)
    def tail_text(name, max_bytes):
        path = workdir / name
        if not files.get(name, {{}}).get("exists") or files[name]["size"] is None:
            return ""
        try:
            with path.open("rb") as handle:
                before = os.fstat(handle.fileno())
                offset = max(0, before.st_size - max_bytes)
                handle.seek(offset)
                raw = handle.read(max_bytes)
                after = os.fstat(handle.fileno())
            current = path.stat()
            identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            if identity(before) != identity(after) or identity(before) != identity(current):
                read_errors.append(name)
                return ""
            if offset:
                raw = raw.partition(b"\\n")[2]
            return raw.decode("utf-8", errors="replace")
        except OSError:
            read_errors.append(name)
            return ""
    outcar_tail = tail_text("OUTCAR", 262144)
    oszicar_tail = tail_text("OSZICAR", 65536)
    stderr_tail = tail_text("vasp.err", 65536)
    outcar_lower = outcar_tail.lower()
    stderr_markers = sorted(name for name, pattern in stderr_patterns if pattern.search(stderr_tail))
    oszicar_steps = sum(1 for line in oszicar_tail.splitlines() if re.match(r"\\s*\\d+\\s+", line))
    try:
        family_inputs = read_campaign_family_inputs(workdir)
        family_error = None
    except ValueError as error:
        family_inputs = {{}}
        family_error = str(error)
    row = {{
        "workdir": raw,
        "name": workdir.name,
        "files": files,
        "family_inputs": family_inputs,
        "family_error": family_error or ("remote_campaign_files_unverified:" + ",".join(read_errors) if read_errors else None),
        "outcar_static_events": static_events(outcar_tail),
        "outcar_tail_sha256": hashlib.sha256(outcar_tail.encode()).hexdigest(),
        "outcar_summary": {{
            "completed": "general timing and accounting informations" in outcar_lower or "voluntary context switches" in outcar_lower,
            "reached_required_accuracy": "reached required accuracy" in outcar_lower,
            "nelm_reached": "reached NELM" in outcar_tail or "ZHEGV" in outcar_tail,
            "error_markers": [],
        }},
        "stderr_summary": {{"markers": stderr_markers}},
        "metrics": {{
            "energy_toten_ev": last_finite_record_float(outcar_tail, r"free[ \\t]+energy[ \\t]+TOTEN[ \\t]*="),
            "oszicar_last_free_energy_ev": last_finite_record_float(oszicar_tail, r"\\bF[ \\t]*="),
            "ionic_steps": oszicar_steps,
            **read_campaign_force_metrics(workdir, outcar_tail, family_inputs.get("incar_text", "")),
        }},
    }}
    encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    # A batch shares one bounded response. Preserve the exact ordered events
    # when the full record fits a single call but not its share of a batch.
    size = len(encoded.encode()) + 1
    # The advisory window must never displace existing completion evidence.
    if row_budget < size and "recent_force_cycles" in row["metrics"]:
        for key in ("recent_force_cycles", "cycle_nelm", "cycle_nelm_source"):
            row["metrics"].pop(key, None)
        encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        size = len(encoded.encode()) + 1
    if row_budget < size <= {_SUMMARY_BYTES}:
        events = row.pop("outcar_static_events")
        row["outcar_events_zlib"] = base64.b64encode(zlib.compress(events.encode())).decode("ascii")
        encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode()) + 1 > row_budget:
        row.pop("outcar_events_zlib", None)
        row["outcar_static_events"] = ""
        row["completion_evidence"] = "oversized"
        encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode()) + 1 > row_budget:
        continue
    print(encoded)
PY"""


def remote_campaign_summary_error_task(remote_workdir: str, error: object) -> JsonDict:
    return {
        "name": remote_path_name(remote_workdir),
        "workdir": remote_workdir,
        "source_workdir": remote_workdir,
        "state": "blocked",
        "files": {},
        "metrics": {},
        "stderr_markers": ["remote_summary_failed"],
        "outcar_completed": False,
        "reached_required_accuracy": False,
        "remote_error": str(error or "remote_summary_failed"),
    }


def _completion_events(row: JsonDict, tail: str) -> str:
    if "outcar_events_zlib" not in row:
        return str(row.get("outcar_static_events") or "") if "outcar_static_events" in row else tail
    data = row["outcar_events_zlib"]
    if (not isinstance(data, str) or len(data) > _SUMMARY_BYTES
            or "outcar_static_events" in row or "outcar_tail" in row):
        raise ValueError("ambiguous_campaign_events")
    decoder = zlib.decompressobj()
    events = decoder.decompress(base64.b64decode(data, validate=True), _SUMMARY_BYTES + 1)
    if len(events) > _SUMMARY_BYTES or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("invalid_campaign_events")
    return events.decode()


def classify_remote_campaign_summary(row: JsonDict, finish_policy: JsonDict) -> JsonDict:
    from servers.vasp_campaign_classification import infer_campaign_task_family_from_inputs
    from servers.vasp_failures import current_outcar_attempt
    from servers.vasp_family_checks import parse_incar_text
    from servers.vasp_output_routes import parse_max_force
    from servers.vasp_values import join_path

    if row.get("family_error"):
        return remote_campaign_summary_error_task(
            str(row.get("workdir") or ""), row["family_error"]
        )
    files = dict(row.get("files") or {})
    outcar_tail = str(row.get("outcar_tail") or "")
    oszicar_tail = str(row.get("oszicar_tail") or "")
    stderr_tail = str(row.get("stderr_tail") or "")
    outcar_summary = dict(row.get("outcar_summary") or summarize_outcar_tail(outcar_tail))
    stderr = dict(row.get("stderr_summary") or summarize_vasp_stderr_text(stderr_tail))
    row_metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    metrics = {
        "energy_toten_ev": row_metrics.get("energy_toten_ev")
        if row_metrics
        else parse_toten_energy(outcar_tail),
        "oszicar_last_free_energy_ev": row_metrics.get("oszicar_last_free_energy_ev")
        if row_metrics
        else parse_oszicar_last_free_energy_from_text(oszicar_tail),
        "ionic_steps": row_metrics.get("ionic_steps")
        if row_metrics
        else count_oszicar_ionic_steps(oszicar_tail),
        "max_force_ev_per_ang": row_metrics.get("max_force_ev_per_ang")
        if row_metrics
        else (parse_max_force(outcar_tail) if outcar_tail else None),
        "ediffg": row_metrics.get("ediffg") if row_metrics else None,
        **{key: row_metrics[key] for key in (
            "active_max_force_ev_per_ang", "max_force_atom_1based",
            "active_max_force_atom_1based", "latest_force_block_complete",
            "executed_ediffg", "absolute_ionic_energy_change_ev", "ionic_stop_conflict",
            "recent_force_cycles", "cycle_nelm", "cycle_nelm_source",
        ) if key in row_metrics},
    }
    workdir = str(row.get("workdir") or "")
    family_inputs = dict(row.get("family_inputs") or {})
    family = infer_campaign_task_family_from_inputs(
        workdir,
        dict(family_inputs.get("metadata") or {}),
        parse_incar_text(str(family_inputs.get("incar_text") or "")),
    )
    if row.get("completion_evidence") == "oversized":
        return remote_campaign_summary_error_task(workdir, "campaign_completion_evidence_oversized")
    try:
        completion_text = _completion_events(row, outcar_tail)
    except (ValueError, zlib.error):
        return remote_campaign_summary_error_task(workdir, "remote_summary_invalid_events")
    outcar_summary["error_markers"] = sorted(
        set((row.get("outcar_summary") or {}).get("error_markers", []))
        | set(collect_outcar_error_markers(current_outcar_attempt(completion_text)))
    )
    if family == "static":
        outcar_summary["_static_completion_verified"] = static_campaign_output_is_finished(
            completion_text
        )
    else:
        outcar_summary["_ionic_completion_verified"] = ionic_campaign_output_is_finished(
            completion_text
        )
    state = classify_vasp_task_state_from_file_info(
        files, outcar_summary, stderr, metrics, family, finish_policy
    )
    return {
        "name": str(row.get("name") or remote_path_name(workdir)),
        "workdir": workdir,
        "source_workdir": workdir,
        "task_family": family,
        "state": state,
        "files": files,
        "metrics": metrics,
        "stderr_markers": stderr.get("markers", []),
        "outcar_error_markers": outcar_summary["error_markers"],
        "outcar_completed": bool(outcar_summary.get("completed")),
        "reached_required_accuracy": bool(outcar_summary.get("reached_required_accuracy")),
        "outcar_source": str(join_path(workdir, "OUTCAR"))
        if file_info_exists(files, "OUTCAR")
        else None,
        "remote_summary_mode": "batch_tail",
    }


def static_campaign_output_is_finished(text: str) -> bool:
    """Require ordered final electronic evidence in a continuous OUTCAR tail."""
    cycles = ElectronicCycleTracker()
    energy = None
    completed = False
    headers = 0
    for line in text.splitlines():
        if re.match(r"\s*vasp\.\d", line):
            headers += 1
            cycles = ElectronicCycleTracker()
            energy, completed = None, False
        if re.search(r"Iteration\s+\d+\(\s*\d+\)", line):
            # A new electronic iteration invalidates all previous final values,
            # including unexpected iterations following an old EDIFF marker.
            cycles.converged = False
            energy, completed = None, False
        cycles.consume_line(line)
        record = re.search(r"free\s+energy\s+TOTEN\s*=\s*(\S*)", line)
        if record:
            token = record[1]
            number = (
                float(token)
                if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", token)
                else None
            )
            energy = (
                number
                if number is not None and math.isfinite(number) and cycles.converged
                else None
            )
            completed = False
        lower = line.lower()
        if (
            "general timing and accounting informations" in lower
            or "voluntary context switches" in lower
        ):
            completed = energy is not None and cycles.converged
    return bool(
        completed
        and headers <= 1
        and cycles.result()["cycles"] == 1
        and cycles.result()["last_cycle_converged"]
        and not detect_nelm_reached(text)
        and not collect_outcar_error_markers(text)
    )


def ionic_campaign_output_is_finished(text: str) -> bool:
    """Bind VASP's ionic stop marker to the current ordered, continuous tail."""
    headers = 0
    accuracy = False
    completed = False
    for line in text.splitlines():
        # The ionic optimizer may stop even though the electronic loop
        # explicitly failed. This is independent of the iteration count.
        if ElectronicCycleTracker.failure_marker(line):
            return False
        if re.match(r"\s*vasp\.\d", line):
            headers += 1
            accuracy, completed = False, False
        if re.search(r"Iteration\s+\d+\(\s*\d+\)", line):
            accuracy, completed = False, False
        lower = line.lower()
        if "reached required accuracy" in lower:
            accuracy, completed = True, False
        if (
            "general timing and accounting informations" in lower
            or "voluntary context switches" in lower
        ):
            completed = accuracy
    return bool(
        completed
        and headers <= 1
        and not detect_nelm_reached(text)
        and not collect_outcar_error_markers(text)
    )


def read_campaign_outcar_tail(path: Path, max_bytes: int = 262_144) -> str:
    """Read a stable continuous suffix, dropping an incomplete first line."""
    try:
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            offset = max(0, before.st_size - max_bytes)
            handle.seek(offset)
            raw = handle.read(max_bytes)
            after = os.fstat(handle.fileno())
        current = path.stat()
    except OSError:
        return ""
    identities = [
        (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) for st in (before, after, current)
    ]
    if identities[0] != identities[1] or identities[0] != identities[2]:
        return ""
    if offset:
        raw = raw.partition(b"\n")[2]
    return raw.decode("utf-8", errors="replace")


def summarize_vasp_stderr_text(text: str) -> JsonDict:
    return {"markers": sorted(name for name, pattern in STDERR_ERROR_PATTERNS if pattern.search(text))}


def parse_oszicar_last_free_energy_from_text(text: str) -> float | None:
    return last_finite_record_float(text, r"\bF[ \t]*=")


def count_oszicar_ionic_steps(text: str) -> int:
    return sum(1 for line in text.splitlines() if re.match(r"\s*\d+\s+", line))


def file_info_exists(files: JsonDict, name: str) -> bool:
    info = files.get(name)
    return bool(isinstance(info, dict) and info.get("exists"))


def file_info_size(files: JsonDict, name: str) -> int:
    info = files.get(name)
    if not isinstance(info, dict):
        return 0
    try:
        return int(info.get("size") or 0)
    except (TypeError, ValueError):
        return 0


def classify_vasp_task_state_from_file_info(
    files: JsonDict,
    outcar_summary: JsonDict,
    stderr: JsonDict,
    metrics: JsonDict,
    task_family: str,
    finish_policy: JsonDict,
) -> str:
    from servers.vasp_campaign_classification import (
        campaign_ionic_stop_conflict,
        completed_vasp_task_is_finished,
    )

    _ = finish_policy
    if stderr.get("markers") or outcar_summary.get("error_markers"):
        return "blocked"
    if campaign_ionic_stop_conflict(outcar_summary, metrics, task_family):
        return "blocked"
    if completed_vasp_task_is_finished(outcar_summary, metrics, task_family):
        return "finished"
    if (
        file_info_exists(files, "CONTCAR")
        and file_info_size(files, "CONTCAR") > 0
        and metrics.get("ionic_steps")
    ):
        return "continuable"
    if file_info_exists(files, "OUTCAR") or file_info_exists(files, "OSZICAR"):
        if not file_info_size(files, "OUTCAR") and not file_info_size(files, "OSZICAR"):
            return "not_started"
        return "unverified"
    return "not_started"
