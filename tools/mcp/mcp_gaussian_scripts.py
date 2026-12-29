"""Gaussian scripts over existing execution ports."""
from __future__ import annotations

import math
import re
from pathlib import Path

from chem_compute_core.project_engine import clock_duration_seconds
from chem_compute_ops.job_execution import active_queue_guard, submission_reservation_guard
from chem_mcp_shared import JsonDict
from mcp_gaussian_contracts import gaussian_submission_names_valid
from mcp_gaussian_resources import gaussian_allocated_cpus, gaussian_submit_resource_policy
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import positive_int as positive_int
from mcp_operation_values import quote_linux as quote_linux
from mcp_operation_values import quote_linux_args as quote_linux_args
from servers.slurm_node_memory import node_memory_request


def build_gaussian_submit_runtime(
    arguments: JsonDict, node_strategy: JsonDict, *, family: str
) -> JsonDict:
    resources = dict(arguments.get("resources") or {})
    policy = gaussian_submit_resource_policy(family)
    cpus = positive_int((node_strategy.get("candidates") or [{}])[0].get("cpus"), default=32)
    cpus_per_task = gaussian_allocated_cpus(resources, default=cpus)
    nprocshared = positive_int(resources.get("gaussian_nprocshared"), default=0)
    if nprocshared <= 0:
        nprocshared = positive_int(resources.get("nprocshared"), default=cpus_per_task)
    return {
        "nodes": positive_int(resources.get("nodes"), default=1),
        "ntasks": positive_int(resources.get("ntasks"), default=1),
        "cpus_per_task": cpus_per_task,
        "walltime": str(
            resources.get("walltime") or resources.get("time") or policy["default_walltime"]
        ),
        "nodelist": optional_string(
            resources.get("nodelist") or resources.get("req_node_list") or resources.get("node")
        ),
        "memory": str(resources.get("memory") or resources.get("mem") or ""),
        "mem_per_cpu": str(resources.get("mem_per_cpu") or ""),
        "exclusive": bool(resources.get("exclusive", False)),
        "nprocshared": nprocshared,
        "partition": optional_string(resources.get("partition")),
        "account": optional_string(resources.get("account")),
        "qos": optional_string(resources.get("qos")),
        "constraint": optional_string(resources.get("constraint")),
        "reservation": optional_string(resources.get("reservation")),
        "dependency": optional_string(resources.get("dependency")),
        "gres": optional_string(resources.get("gres")),
        "licenses": optional_string(resources.get("licenses")),
        "mail_user": optional_string(resources.get("mail_user")),
        "mail_type": optional_string(resources.get("mail_type")),
        "export": optional_string(resources.get("export")),
        "nice": resources.get("nice"),
        "comment": optional_string(resources.get("comment")),
        "output": optional_string(resources.get("output")) or "gaussian.%j.out",
        "error": optional_string(resources.get("error")) or "gaussian.%j.err",
        "resource_policy": policy,
    }


def gaussian_scratch_root_shell_expr(scratch_root: str) -> str:
    text = scratch_root.strip()
    if text == "~":
        return '"$HOME"'
    for prefix in ["$HOME/", "${HOME}/", "~/"]:
        if text.startswith(prefix):
            suffix = text[len(prefix) :]
            return '"$HOME/' + suffix.replace('"', '\\"') + '"'
    return quote_linux(text)


def render_gaussian_slurm_script(
    *,
    workdir: str,
    input_file: str,
    log_file: str,
    job_name: str,
    partition: str,
    node: str,
    runtime: JsonDict,
    module: str,
    executable: str,
    scratch_root: str | None,
    checkpoint_output_dir: str | None = None,
    input_sha256: str | None = None,
) -> str:
    memory_line = [f"#SBATCH --mem={runtime['memory']}"] if runtime.get("memory") else []
    mem_per_cpu_line = (
        [f"#SBATCH --mem-per-cpu={runtime['mem_per_cpu']}"] if runtime.get("mem_per_cpu") else []
    )
    exclusive_line = ["#SBATCH --exclusive"] if runtime.get("exclusive") else []
    optional_lines = []
    for key, directive in [
        ("account", "account"),
        ("qos", "qos"),
        ("constraint", "constraint"),
        ("reservation", "reservation"),
        ("dependency", "dependency"),
        ("gres", "gres"),
        ("licenses", "licenses"),
        ("mail_user", "mail-user"),
        ("mail_type", "mail-type"),
        ("export", "export"),
        ("comment", "comment"),
    ]:
        if runtime.get(key):
            optional_lines.append(f"#SBATCH --{directive}={runtime[key]}")
    if runtime.get("nice") is not None:
        optional_lines.append(f"#SBATCH --nice={runtime['nice']}")
    finalize_lines = (
        [
            f"mkdir -p {quote_linux(checkpoint_output_dir)}",
            "finalize_gaussian() {",
            "  status=$?",
            (
                "  checkpoint_name=$(sed -n "
                "'/^[[:space:]]*%[cC][hH][kK][[:space:]]*=/{"
                "s/^[^=]*=[[:space:]]*//;p;q;}' "
                f"{quote_linux(input_file)})"
            ),
            '  case "$checkpoint_name" in',
            '    ""|/*|*/*|*..*) ;;',
            "    *)",
            '      checkpoint_path="$checkpoint_name"',
            (
                '      if [ -f "$checkpoint_path" ]; then mv -f -- "$checkpoint_path" '
                f"{quote_linux(checkpoint_output_dir.rstrip('/') + '/')}; fi"
            ),
            "      ;;",
            "  esac",
            '  rm -rf -- "$GAUSS_SCRDIR"',
            '  exit "$status"',
            "}",
            "trap finalize_gaussian EXIT",
        ]
        if checkpoint_output_dir
        else ["trap 'rm -rf -- \"$GAUSS_SCRDIR\"' EXIT"]
    )
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --partition={partition}",
            f"#SBATCH --nodes={runtime['nodes']}",
            f"#SBATCH --ntasks={runtime['ntasks']}",
            f"#SBATCH --cpus-per-task={runtime['cpus_per_task']}",
            *([f"#SBATCH --nodelist={node}"] if node else []),
            *([f"#SBATCH --chdir={workdir}"] if workdir != "$SLURM_SUBMIT_DIR" else []),
            f"#SBATCH --time={runtime['walltime']}",
            *memory_line,
            *mem_per_cpu_line,
            *exclusive_line,
            *optional_lines,
            f"#SBATCH --output={runtime['output']}",
            f"#SBATCH --error={runtime['error']}",
            "set -euo pipefail",
            'cd -- "$SLURM_SUBMIT_DIR"' if workdir == "$SLURM_SUBMIT_DIR" else f"cd {quote_linux(workdir)}",
            f"test -s {quote_linux(input_file)}",
            f"test ! -L {quote_linux(input_file)}",
            *([
                f'digest=$(sha256sum -- {quote_linux(input_file)})',
                f'test "${{digest%% *}}" = {quote_linux(input_sha256)} || '
                '{ echo gaussian_input_changed_or_missing >&2; exit 1; }',
            ] if input_sha256 else []),
            f"module load {quote_linux(module)}",
            *([
                'GAUSS_SCRDIR=$(mktemp -d "$PWD/.g16-$SLURM_JOB_ID.XXXXXXXX")',
                "export GAUSS_SCRDIR",
            ] if scratch_root is None else [
                f"export GAUSS_SCRDIR={gaussian_scratch_root_shell_expr(scratch_root)}/$USER/$SLURM_JOB_ID",
                # Register cleanup only after claiming a fresh directory.
                'mkdir -p -- "${GAUSS_SCRDIR%/*}"',
                'mkdir -m 700 -- "$GAUSS_SCRDIR"',
            ]),
            *finalize_lines,
            "set -C",
            f"test ! -L {quote_linux(log_file)}",
            f"{quote_linux(executable)} < {quote_linux(input_file)} > {quote_linux(log_file)}",
            "",
        ]
    )


def build_gaussian_sbatch_command(
    *,
    workdir: str,
    script_path: str,
    node: str,
    partition: str,
    runtime: JsonDict,
    job_name: str,
) -> str:
    args = [
        "sbatch",
        f"--chdir={workdir}",
        *([f"--nodelist={node}"] if node else []),
        "-p",
        partition,
        "-N",
        str(runtime["nodes"]),
        "-n",
        str(runtime["ntasks"]),
        f"--cpus-per-task={runtime['cpus_per_task']}",
    ]
    if runtime.get("memory"):
        args.append(f"--mem={runtime['memory']}")
    if runtime.get("mem_per_cpu"):
        args.append(f"--mem-per-cpu={runtime['mem_per_cpu']}")
    if runtime.get("exclusive"):
        args.append("--exclusive")
    for key, option in [
        ("account", "--account"),
        ("qos", "--qos"),
        ("constraint", "--constraint"),
        ("reservation", "--reservation"),
        ("dependency", "--dependency"),
        ("gres", "--gres"),
        ("licenses", "--licenses"),
        ("mail_user", "--mail-user"),
        ("mail_type", "--mail-type"),
        ("export", "--export"),
        ("comment", "--comment"),
    ]:
        if runtime.get(key):
            args.append(f"{option}={runtime[key]}")
    if runtime.get("nice") is not None:
        args.append(f"--nice={runtime['nice']}")
    args.extend(["-J", job_name, script_path])
    return quote_linux_args(args)


def guarded_gaussian_submission(
    *, scheduler: str, workdir: str, input_file: str, script_name: str, script: str,
    command: str, provenance: tuple[str, str] | None = None, input_sha256: str | None = None,
) -> str:
    """Reserve once across project, canonical and single-file scheduler adapters."""
    files = [(script_name, script)]
    if provenance is not None:
        files.append(provenance)
    log_name = f"{Path(input_file).stem}.log"
    names = [input_file, log_name, *(name for name, _ in files)]
    if not gaussian_submission_names_valid(*names):
        raise ValueError("distinct_gaussian_submission_basenames_required")
    path = workdir.rstrip("/")
    if not path.startswith("/") or ".." in path.split("/") or any(c in path for c in "\n\r\x00"):
        raise ValueError("invalid_gaussian_submission_workdir")
    commands = [
        *submission_reservation_guard(),
        "umask 077",
        f"path={quote_linux(path)}",
        'cd -P -- "$path"',
        'test "$PWD" = "$path"',
        'root="$path"',
        'submission_blocker=remote_submit_lock_failed',
        'acquire_submit_lock "."',
    ]
    if scheduler == "slurm":
        commands.extend((
            "unset queue_conflict_rows",
            *active_queue_guard(path),
            'for name in "${!SBATCH_@}" SLURM_CLUSTERS; do unset "$name"; done',
        ))
    commands.extend((
        "submission_blocker=remote_submit_workdir_invalid",
        'test "$(pwd -P)" = "$path" && test . -ef "$path" || exit 1',
        "submission_blocker=gaussian_input_changed_or_missing",
        f"input={quote_linux(input_file)}",
        'test -f "$input"; test -s "$input"; test ! -L "$input"',
    ))
    if input_sha256:
        commands.extend((
            'digest=$(sha256sum -- "$input")',
            f'test "${{digest%% *}}" = {quote_linux(input_sha256)}',
        ))
    pattern, group = (
        ("^(sbatch:[[:blank:]]+)?Submitted batch job[[:blank:]]+([1-9][0-9]*)$", 2)
        if scheduler == "slurm" else ("^([0-9]+([.][a-zA-Z0-9_-]+)*)$", 1)
    )
    commands.extend((
        "submission_blocker=existing_gaussian_submission_artifact",
        *(f'test ! -e {quote_linux(name)}; test ! -L {quote_linux(name)}' for name in names[1:]),
        "set -C",
        "submission_blocker=submit_script_guard_failed",
        *(f'printf %s {quote_linux(content)} > {quote_linux(name)}' for name, content in files),
        "submission_started=1",
        # Reserve exit 69 for a local guard rejection. A scheduler error may follow acceptance.
        f'reply=$({command}) || {{ printf "%s\\n" "$reply"; exit 70; }}',
        f"pattern={quote_linux(pattern)}",
        'if [[ "$reply" =~ $pattern ]]; then',
        f'    printf "%s\\n" "${{BASH_REMATCH[{group}]}}" > "$submit_lock_name/job-id"',
        'fi',
        'printf "%s\\n" "$reply"',
    ))
    return "\n".join(commands)


def gaussian_pbs_runtime(arguments: JsonDict, runtime: JsonDict, job_name: str) -> JsonDict:
    """Use the same single shared-memory host and duration for qsub and the ticket."""
    resources = arguments.get("resources") or {}
    for key in ("exclusive", "qos", "constraint", "reservation", "dependency", "gres", "licenses",
                "mail_user", "mail_type", "export", "nice", "comment", "output", "error"):
        if resources.get(key):
            raise ValueError("unsupported_gaussian_pbs_resource:" + key)
    for key in ("nodes", "ntasks", "cpus_per_task", "cpus", "slurm_allocated_cpus",
                "nprocshared", "gaussian_nprocshared"):
        if key in resources and (type(resources[key]) is not int or resources[key] < 1):
            raise ValueError("invalid_gaussian_pbs_cpu_count")
    for value in (job_name, runtime["partition"], runtime["account"], runtime["nodelist"]):
        if value is not None and not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
            raise ValueError("invalid_gaussian_pbs_directive")
    # Preserve the old PBS fallback rather than inheriting a Slurm family default.
    durations = [clock_duration_seconds(resources[k]) for k in ("walltime", "time") if k in resources]
    seconds = durations[0] if durations else 600
    if not seconds or any(value != seconds for value in durations):
        raise ValueError("invalid_gaussian_pbs_walltime")
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    total = node_memory_request(resources).total(runtime["cpus_per_task"])
    memory = ""
    if total is not None:
        kb = total * 1024
        if not math.isfinite(kb) or not kb.is_integer():
            raise ValueError("invalid_gaussian_pbs_memory")
        memory = f"{int(total)}mb" if total.is_integer() else f"{int(kb)}kb"
    return {**runtime, "walltime": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
            "resource_policy": {"family": runtime["resource_policy"]["family"], "default_walltime": "00:10:00"},
            "memory": memory, "mem_per_cpu": "", "output": None, "error": None}


def gaussian_scheduler_script(
    *,
    scheduler: str,
    job_name: str,
    module: str,
    input_file: str,
    runtime: JsonDict | None = None,
    partition: str | None = None,
    node: str | None = None,
    executable: str = "g16",
    scratch_root: str | None = None,
) -> str:
    if scheduler == "slurm":
        runtime = runtime or {
            "nodes": 1,
            "ntasks": 1,
            "cpus_per_task": 1,
            "walltime": "00:10:00",
            "memory": "",
            "exclusive": False,
            "output": "gaussian.%j.out",
            "error": "gaussian.%j.err",
        }
        return render_gaussian_slurm_script(
            workdir="$SLURM_SUBMIT_DIR",
            input_file=input_file,
            log_file=f"{Path(input_file).stem}.log",
            job_name=job_name,
            partition=partition or str(runtime.get("partition") or "compute"),
            node=node or "",
            runtime=runtime,
            module=module,
            executable=executable,
            scratch_root=scratch_root,
        )
    if scheduler != "pbs":
        raise ValueError("unknown_gaussian_scheduler")
    runtime = runtime or {"cpus_per_task": 1, "walltime": "00:10:00"}
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            f"#PBS -N {job_name}",
            *([f"#PBS -q {runtime['partition']}"] if runtime.get("partition") else []),
            *([f"#PBS -A {runtime['account']}"] if runtime.get("account") else []),
            f"#PBS -l nodes={runtime.get('nodelist') or 1}:ppn={runtime['cpus_per_task']}",
            f"#PBS -l walltime={runtime['walltime']}",
            *([f"#PBS -l mem={runtime['memory']}"] if runtime.get("memory") else []),
            "set -euo pipefail",
            'cd "$PBS_O_WORKDIR"',
            f"test -s {quote_linux(input_file)}",
            f"test ! -L {quote_linux(input_file)}",
            f"module load {quote_linux(module)}",
            "set -C",
            f"test ! -L {quote_linux(Path(input_file).stem + '.log')}",
            f"{quote_linux(executable)} < {quote_linux(input_file)} > {quote_linux(Path(input_file).stem + '.log')}",
            "",
        ]
    )
