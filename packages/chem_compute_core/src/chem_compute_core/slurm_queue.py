"""Slurm queue admission for a bounded project, including jobs from other clients."""

from __future__ import annotations

import posixpath
import re
import shlex

# Login shell defaults can silently impose a dependency even without -d.
CLEAR_SLURM_DEPENDENCY_ENV = "unset SBATCH_DEPENDENCY SBATCH_KILL_INV_DEP"
# Common subset of Python and Bash extended regular expressions. A project
# lock may also name an array element. sbatch itself returns the parent ID.
SLURM_JOB_NUMBER = r"[1-9][0-9]{0,19}"
SLURM_CLUSTER_SUFFIX = r"(;[A-Za-z0-9_.-]+)?"
SLURM_TERMINAL_STATES = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OOM", "OUT_OF_MEMORY", "TIMEOUT",
})


def idle_cpu_upper_bound(cpu_state: object, nominal: int, capacity: int) -> int | None:
    """Derive a ceiling from Slurm %C. Idle CPUs can include reserved cores."""
    if not isinstance(cpu_state, str) or not re.fullmatch(r"[0-9]{1,9}(?:/[0-9]{1,9}){3}", cpu_state):
        return None
    allocated, idle, other, total = map(int, cpu_state.split("/"))
    if allocated + idle + other != total or total != nominal:
        return None
    return max(0, min(idle, capacity - allocated))


def normalize_scheduler_workdir(value: str) -> str:
    """Lexical Slurm directory key. Never resolve a remote path on the client."""
    if not value or any(char in value for char in "\n\r\0|"):
        return ""
    # A parent component may traverse a symlink. Do not infer identity from it.
    if ".." in value.split("/"):
        return ""
    if value.startswith("/"):
        value = "/" + value.lstrip("/")
    return posixpath.normpath(value)


def workdir_conflict_reason(requested: str, observed: str) -> str | None:
    """Admission is conservative even where attribution is impossible."""
    expected = normalize_scheduler_workdir(requested)
    actual = normalize_scheduler_workdir(observed)
    if not expected:
        return "workdir_ambiguous"
    if actual == expected:
        return "same_workdir"
    if not actual or (expected.startswith("/") and not actual.startswith("/")):
        return "workdir_ambiguous"
    return None


def slurm_ids_may_overlap(requested: str, observed: str) -> bool:
    """Check active array rows without expanding potentially huge index ranges.

    squeue may group pending elements (https://slurm.schedmd.com/job_array.html).
    An unreadable range with the same parent cannot clear a retry. Never use
    this conservative check to attribute results or target a cancellation.
    """
    if requested == observed:
        return True
    parent, _, index = requested.partition("_")
    other, _, elements = observed.partition("_")
    if parent != other or not parent.isdecimal():
        return False
    if not index or not elements:
        return True
    if index.startswith("["):
        elements, index = index, elements
    if not re.fullmatch(r"[0-9]{1,10}", index):
        return True
    if not elements.startswith("["):
        return not elements.isdecimal() or elements.lstrip("0") == index.lstrip("0")
    match = re.fullmatch(r"\[([0-9,:\-]+)(?:%[1-9][0-9]*)?\]", elements)
    if not match:
        return True
    number = int(index)
    for component in match[1].split(","):
        part = re.fullmatch(r"([0-9]{1,10})(?:-([0-9]{1,10})(?::([0-9]{1,10}))?)?", component)
        if not part:
            return True
        start, stop, step = int(part[1]), int(part[2] or part[1]), int(part[3] or "1")
        if step == 0 or start > stop or (start <= number <= stop and (number - start) % step == 0):
            return True
    return False


def active_queue_command(*, count_nodes: bool) -> str:
    """Keep reservations for suspended jobs, requeues and unrecognized states.

    Request all states once. Naming newer flags directly can break squeue on
    old clients. Only discard rows with a complete, unambiguous terminal state.
    PREEMPTED alone cannot rule out a requeue.
    """
    terminal = "|".join(sorted(SLURM_TERMINAL_STATES))
    # Keep the old two/five-column receipts. Refuse an ambiguous delimiter
    # instead of comparing a truncated directory. Preserve spaces and literals.
    select = r"""
BEGIN { OFS="|" }
NF == 0 { next }
NF == 6 || (!capped && NF == 3) {
    if ($NF ~ terminal) next
    NF--
}
(NF != 5 && (capped || NF != 2)) || $2 !~ /^\// || $2 ~ /(^|\/)\.\.(\/|$)/ { exit 1 }
{
    gsub(/\/+/, "/", $2)
    while (sub(/\/\.\//, "/", $2)) {}
    sub(/\/\.$/, "", $2)
    sub(/\/$/, "", $2)
    if (!$2) $2="/"
    if (!capped && NF == 5) print $4, $2
    else print
}"""
    # Compare inode identity on the login host, inside the reservation. Do
    # not stat unrelated queue paths outside the project or spawn per-job ssh.
    physical = r"""while IFS= read -r row; do
    dir=${row#*|}; dir=${dir%%|*}
    if [[ -n "${path:-}" && "$dir" == "${root%/}"/* && "$dir" -ef "$path" ]]; then
        suffix=""
        if [[ "$row" == *"|"*"|"* ]]; then suffix="|${row#*|*|}"; fi
        row="${row%%|*}|$path$suffix"
    fi
    printf "%s\n" "$row"
done"""
    return (
        "set -o pipefail; squeue --noheader --local --array --states=all --format='%i|%Z|%D|%j|%u|%T'"
        f" | awk -F '[|]' -v capped={int(count_nodes)} -v terminal='^({terminal})$' "
        + shlex.quote(select) + " | " + physical
    )


def validate_dependency(value: str) -> str:
    if value and not re.fullmatch(
        r"(?:afterok|afterany):\d+(?:_\d+)?(?::\d+(?:_\d+)?)*(?:,(?:afterok|afterany):\d+(?:_\d+)?(?::\d+(?:_\d+)?)*)*",
        value,
    ):
        raise ValueError("scheduler_dependency_invalid")
    return value


def project_queue_guard(root: str, maximum_nodes: int, requested_nodes: int) -> list[str]:
    """Reserve capacity before sbatch without constraining Slurm's dispatch order.

    Pending independent jobs may all start together. With an explicit project
    cap count those reservations too, but never chain them by job ID.
    Keep the remote program compatible with Python 3.6 login nodes.
    """
    if not 1 <= requested_nodes <= maximum_nodes:
        raise ValueError("project_concurrency_budget_exceeded")
    program = r"""import os, re, sys
root = os.path.realpath(sys.argv[1]).rstrip('/') or '/'
reserved = 0
for line in sys.stdin:
    if not line.strip():
        continue
    fields = line.rstrip('\n').split('|')
    if len(fields) not in (3, 4, 5):
        raise ValueError('scheduler_queue_row_invalid')
    job, path, nodes = (value.strip() for value in fields[:3])
    if len(fields) == 5 and fields[4].strip() != sys.argv[2]:
        continue
    actual = os.path.realpath(path)
    if actual != root and not actual.startswith(root.rstrip('/') + '/'):
        continue
    if not re.fullmatch(r'[0-9]+(?:_[0-9]+)?', job) or not nodes.isdigit() or int(nodes) < 1:
        raise ValueError('scheduler_project_job_invalid')
    reserved += int(nodes)
print(reserved)
"""
    return [
        'test ! -L "$root/.chem-compute-queue.lock"',
        'exec 9>"$root/.chem-compute-queue.lock"',
        "flock -x -w 30 9",
        'queue_owner=$(id -un)',
        f'queue=$({active_queue_command(count_nodes=True)})',
        'queue_conflict_rows=$(while IFS="|" read -r job directory nodes name owner; do '
        'test -z "$job" || printf "%s|%s\\n" "$name" "$directory"; done <<< "$queue")',
        'reserved_nodes=$(printf "%s\\n" "$queue" | python3 -c '
        + shlex.quote(program) + " " + shlex.quote(root) + ' "$queue_owner")',
        f'if (( reserved_nodes > {maximum_nodes - requested_nodes} )); then',
        '    submission_blocker=project_concurrency_limit_reached',
        '    exit 1',
        'fi',
    ]
