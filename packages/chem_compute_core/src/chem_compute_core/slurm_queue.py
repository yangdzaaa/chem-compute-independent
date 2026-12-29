"""Slurm queue admission for a bounded project, including jobs from other clients."""

from __future__ import annotations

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


def active_queue_command(*, count_nodes: bool) -> str:
    """Keep reservations for suspended jobs, requeues and unrecognized states.

    Request all states once. Naming newer flags directly can break squeue on
    old clients. Only discard rows with a complete, unambiguous terminal state.
    PREEMPTED alone cannot rule out a requeue.
    """
    columns = "%i|%Z|%D|%j|%u" if count_nodes else "%j|%Z"
    terminal = "|".join(sorted(SLURM_TERMINAL_STATES))
    select = (
        f"NF == {columns.count('|') + 2} " + "{ "
        f"if ($NF ~ /^({terminal})$/) next; " + 'sub(/[|][^|]*$/, "") } {print}'
    )
    return (
        "set -o pipefail; squeue --noheader " + ("--array " if count_nodes else "")
        + f"--states=all --format='{columns}|%T' | awk -F '[|]' " + shlex.quote(select)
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
