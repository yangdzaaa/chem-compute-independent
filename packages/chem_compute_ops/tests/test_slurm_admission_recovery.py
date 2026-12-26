"""Replay queue receipts through the exact Bash guards without a scheduler."""

import os
import shlex
import subprocess

import pytest
from chem_compute_core.slurm_queue import project_queue_guard
from chem_compute_ops.job_execution import active_queue_guard

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Bash login-node guard")


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("state", [
    "SUSPENDED", "STOPPED", "SPECIAL_EXIT", "REQUEUED", "REQUEUE_HOLD", "STAGE_OUT",
    "SIGNALING", "RUNNING", "CONFIGURING", "COMPLETING", "PENDING", "COMPLETED", "FAILED",
    "CANCELLED", "TIMEOUT", "query_failed",
])
def test_same_workdir_rechecks_suspended_and_requeued_jobs(tmp_path, capped, state):
    root = str(tmp_path.resolve())
    workdir = root + "/water"
    script = "\n".join([
        "set -euo pipefail", f"root={shlex.quote(root)}", f"path={shlex.quote(workdir)}",
        f"state={state}", "flock() { :; }",
        """squeue() {
            echo called >&2
            if [[ $state == query_failed ]]; then return 1; fi
            for arg; do
                if [[ $arg == --states=* && $arg != --states=all ]]; then
                    [[ ,${arg#*=}, == *",$state,"* ]] || return 0
                fi
            done
            row="water|$path"
            if [[ "$*" == *--array* ]]; then row="55|$path|1|water|$(id -un)"; fi
            if [[ "$*" == *'|%T'* ]]; then row="$row|$state"; fi
            echo "$row"
        }""",
        *(project_queue_guard(root, 2, 1) if capped else []), *active_queue_guard(workdir),
        "echo may_submit",
    ])
    outcome = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=5)
    assert outcome.stderr.strip() == "called"
    released = state in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"}
    assert (outcome.returncode == 0) == released
    assert ("may_submit" in outcome.stdout) == released
