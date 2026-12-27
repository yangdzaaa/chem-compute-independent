"""Expose Gaussian environment discovery and the existing authorized smoke operation."""

from __future__ import annotations

import re
import shutil
import sys
from importlib.util import find_spec

from chem_compute_core.slurm_queue import CLEAR_SLURM_DEPENDENCY_ENV
from chem_mcp_shared import (
    REMOTE_DEFAULT_TARGET,
    JsonDict,
    gaussian_module_probe_command,
    normalize_remote_target,
    optional_string,
    parse_gaussian_module_probe,
    quote_linux,
    run_remote_process,
)
from mcp_runtime_inventory import read_cluster_audit

from servers.authorization import validate_authorization_ticket_scope
from servers.gaussian_toolkit_runtime import _gaussian_remote_path_blocker, toolkit


def gaussian_profile(_arguments: JsonDict) -> JsonDict:
    audit_text = read_cluster_audit(REMOTE_DEFAULT_TARGET, include_delta=True)
    utilities = ("g16", "formchk", "unfchk", "cubegen", "chkchk", "newzmat")
    return toolkit.boundary_payload(
        {
            "remote": {
                "target": REMOTE_DEFAULT_TARGET or None,
                "evidence": "historical_audit" if audit_text else "unverified",
                "live_probe_performed": False,
                "module_hints": [
                    item for item in ["Gaussian/16.A03"] if item in audit_text
                ],
                "executables_seen": [
                    item
                    for item in utilities
                    if re.search(rf"\b{item}\b", audit_text)
                ],
            },
            "local": {
                "main_python": sys.executable,
                "cclib_seen": find_spec("cclib") is not None,
                "rdkit_seen": find_spec("rdkit") is not None,
                "executable_paths": {name: shutil.which(name) for name in utilities},
                "live_execution_performed": False,
            },
            "reuse_mode": "chem_compute_gaussian.toolkit with runtime-local dependency discovery",
        },
        status="ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def gaussian_remote_version_smoke(arguments: JsonDict) -> JsonDict:
    target = normalize_remote_target(optional_string(arguments.get("target")))
    module = optional_string(arguments.get("module")) or "Gaussian/16.A03"
    executable = optional_string(arguments.get("executable")) or "g16"
    command = gaussian_module_probe_command(module=module, utilities=[executable])
    result = run_remote_process(
        target=target,
        remote_command="bash -lc " + quote_linux(command),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id=executable,
        side_effect_level="P3_remote_probe",
    )
    probe = parse_gaussian_module_probe(result, utilities=[executable])
    return toolkit.boundary_payload(
        {
            **{key: value for key, value in result.items() if key != "status"},
            "module": module,
            "executable": executable,
            **probe,
            "execution": result,
            "claim_release_performed": False,
        },
        status="ok" if probe["probe_status"] == "probe_ok" else "BLOCK",
        scheduler_completed=None,
        scientific_gate_status="not_evaluated",
        side_effect_level="P3_remote_probe",
    )


def gaussian_remote_slurm_smoke(arguments: JsonDict) -> JsonDict:
    authorization = validate_gaussian_smoke_authorization(arguments)
    if authorization.get("status") != "authorized":
        return toolkit.boundary_payload(
            {
                "blockers": ["authorization_ticket_required"],
                "authorization": authorization,
                "policy": "Gaussian execution smoke must run through Slurm on an explicit compute node.",
            },
            status="BLOCK",
            scheduler_completed=False,
            scientific_gate_status="not_evaluated",
            side_effect_level="P5_remote_scheduler_write",
        )
    target = normalize_remote_target(optional_string(arguments.get("target")))
    module = optional_string(arguments.get("module")) or "Gaussian/16.A03"
    executable = optional_string(arguments.get("executable")) or "g16"
    node = str(arguments["node"]).strip()
    partition = optional_string(arguments.get("partition")) or "compute"
    job_name = optional_string(arguments.get("job_name")) or "g16_mcp_smoke"
    timeout_seconds = int(arguments.get("timeout_seconds") or 180)
    poll_seconds = int(arguments.get("poll_seconds") or min(120, timeout_seconds))
    workdir = optional_string(arguments.get("workdir"))
    workdir_blocker = _gaussian_remote_path_blocker(workdir)
    if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", value)
               for value in (job_name, node, partition, executable)) or not re.fullmatch(
        r"[A-Za-z0-9_./+-]+", module
    ):
        workdir_blocker = "invalid_gaussian_smoke_directive"
    if workdir_blocker:
        return toolkit.boundary_payload(
            {
                "blockers": [
                    workdir_blocker,
                    "legacy_gaussian_smoke_requires_canonical_task_layout",
                ],
                "policy": "Gaussian smoke requires an explicit task workdir below CHEM_REMOTE_PROJECT_ROOT.",
            },
            status="BLOCK",
            scheduler_completed=False,
            scientific_gate_status="not_evaluated",
            side_effect_level="P5_remote_scheduler_write",
        )
    script = "\n".join(
        [
            "set -euo pipefail",
            "umask 077",
            f"workdir={quote_linux(workdir)}",
            'workdir="${workdir/#\\$HOME/$HOME}"',
            'workdir="${workdir/#\\~/$HOME}"',
            'workdir="${workdir//\\$USER/$USER}"',
            'test "$(readlink -f -- "$(dirname -- "$workdir")")" = "$(dirname -- "$workdir")"',
            'mkdir -- "$workdir"',
            'cd -P -- "$workdir"',
            'test "$(pwd -P)" = "$workdir"',
            "cat > smoke.gjf <<'GJF'",
            "%chk=smoke.chk",
            "%mem=256MB",
            "%nprocshared=1",
            "#p hf/sto-3g sp",
            "",
            "Chem Compute Gaussian Slurm smoke",
            "",
            "0 1",
            "H 0.0 0.0 0.0",
            "H 0.0 0.0 0.74",
            "",
            "GJF",
            "cat > gaussian_mcp_smoke.sbatch <<'SBATCH'",
            "#!/usr/bin/env bash",
            f"#SBATCH -J {job_name}",
            f"#SBATCH -p {partition}",
            f"#SBATCH -w {node}",
            "#SBATCH -N 1",
            "#SBATCH -n 1",
            "#SBATCH --mem=512M",
            "#SBATCH -t 00:03:00",
            "#SBATCH -o smoke.%j.out",
            "#SBATCH -e smoke.%j.err",
            "set -euo pipefail",
            "hostname",
            f"module load {module}",
            'command -v ' + executable,
            'export GAUSS_SCRDIR="$PWD/.scratch"',
            'mkdir -- "$GAUSS_SCRDIR"',
            f"{executable} < smoke.gjf > smoke.log",
            "SBATCH",
            CLEAR_SLURM_DEPENDENCY_ENV,
            'jid=$(sbatch --parsable --chdir="$workdir" gaussian_mcp_smoke.sbatch)',
            'jid=${jid%%;*}',
            '[[ "$jid" =~ ^[0-9]+$ ]]',
            'echo "JOB_ID=$jid"',
            f"deadline=$((SECONDS + {poll_seconds}))",
            'while [ "$SECONDS" -lt "$deadline" ]; do',
            '  state=$(squeue -h -j "$jid" -o "%T" || true)',
            '  [ -z "$state" ] && break',
            '  echo "STATE=$state"',
            "  sleep 2",
            "done",
            'sacct -j "$jid" --format=JobID,JobName,State,ExitCode,NodeList -P 2>/dev/null || true',
            'echo "WORKDIR=$workdir"',
            "tail -80 smoke.log 2>/dev/null || true",
        ]
    )
    result = run_remote_process(
        target=target,
        remote_command="bash -lc " + quote_linux(script),
        timeout_seconds=timeout_seconds,
        tool_id="gaussian-slurm-smoke",
        side_effect_level="P5_remote_scheduler_write",
    )
    stdout = str(result.get("stdout") or "")
    receipt, _, log = stdout.partition("WORKDIR=" + str(workdir) + "\n")
    ids = re.findall(r"(?m)^JOB_ID=(\d+)$", receipt)
    job_id = ids[0] if len(ids) == 1 else None
    records = [line.split("|") for line in receipt.splitlines() if line.partition("|")[0] == job_id]
    completed = len(records) == 1 and records[0][2:4] == ["COMPLETED", "0:0"]
    normal = bool(re.search(r"(?im)^[ \t]*Normal termination of Gaussian\b", log)) and not re.search(
        r"(?im)^[ \t]*Error termination", log,
    )
    blockers = []
    if result.get("status") != "completed" or result.get("stdout_truncated"):
        blockers.append("gaussian_smoke_transport_incomplete")
    if not completed:
        blockers.append("gaussian_smoke_allocation_success_unconfirmed")
    if not normal:
        blockers.append("gaussian_smoke_normal_termination_unconfirmed")
    status = "BLOCK" if blockers else "ok"
    return toolkit.boundary_payload(
        {
            "target": target,
            "node": node,
            "partition": partition,
            "job_id": job_id,
            "workdir": workdir,
            "allocation_state": records[0][2] if len(records) == 1 and len(records[0]) >= 4 else None,
            "allocation_exit_code": records[0][3] if len(records) == 1 and len(records[0]) >= 4 else None,
            "execution": result,
            "authorization": authorization,
            "blockers": blockers,
            "policy": "Reconcile the exact workdir and job ID before retrying an unconfirmed smoke.",
        },
        status=status,
        scheduler_completed=completed,
        gaussian_normal_termination=normal,
        scientific_gate_status="not_evaluated",
        side_effect_level="P5_remote_scheduler_write",
    )


def validate_gaussian_smoke_authorization(arguments: JsonDict) -> JsonDict:
    token = optional_string(arguments.get("authorization_ticket"))
    if token:
        return {
            "status": "missing",
            "mode": "inline_rejected",
            "blockers": ["authorization_ticket_path_required"],
        }
    ticket_path = optional_string(arguments.get("authorization_ticket_path"))
    if ticket_path:
        return validate_authorization_ticket_scope(
            ticket_path=ticket_path,
            command_candidates=["gaussian_remote_slurm_smoke", "submit_gaussian", "sbatch"],
            target=normalize_remote_target(optional_string(arguments.get("target"))),
            remote_paths=[str(arguments["workdir"])] if arguments.get("workdir") else [],
            resources=dict(arguments.get("resources") or {}),
            require_remote_namespace=True,
        )
    return {"status": "missing"}
