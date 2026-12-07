from __future__ import annotations

import hashlib

import pytest
from chem_compute_ops.project_authorization_records import _ssh_fallback_receipt_fields


def receipt(command="sbatch --parsable do.pbs"):
    return {
        "command": command, "command_sha256": hashlib.sha256(command.encode()).hexdigest(),
        "target": "own-cluster", "remote_workdir": "/owned/project/run", "task_id": "run",
        "input_hashes": {"POSCAR": "a" * 64}, "dry_run": False,
        "resources": {"nodes": 1, "ntasks": 4, "walltime": "UNLIMITED"},
        "status": "submitted", "job_id": "123", "return_code": 0,
        "job_receipt": {"status": "submitted", "job_id": "123", "return_code": 0},
    }


@pytest.mark.parametrize("command", [
    "sbatch --parsable do.pbs",
    "sbatch --parsable --time=0 do.pbs",
    "sbatch --parsable /owned/project/run/submit.sbatch",
    "ssh own-cluster 'cd /owned/project/run && sbatch --parsable do.pbs'",
])
def test_bound_site_script_submission_accepts_actual_receipt(command):
    fields, blockers = _ssh_fallback_receipt_fields(receipt(command))
    assert blockers == []
    assert fields["job_ids"] == ["123"]
    assert fields["job_receipt"]["status"] == "submitted"


@pytest.mark.parametrize("command", [
    "sbatch --parsable /other/run/do.pbs",
    "sbatch --ntasks=8 --parsable do.pbs",
    "sbatch --time=invalid --parsable do.pbs",
    "sbatch do.pbs; rm -rf /owned/project/run",
])
def test_bound_site_receipt_still_rejects_path_command_or_resource_drift(command):
    assert _ssh_fallback_receipt_fields(receipt(command))[1]


def test_missing_task_binding_does_not_relax_legacy_command_contract():
    arguments = receipt()
    arguments.pop("input_hashes")
    assert _ssh_fallback_receipt_fields(arguments)[1]


def test_submit_failure_cannot_be_recorded_as_success():
    arguments = receipt()
    arguments["job_receipt"]["return_code"] = 1
    fields, blockers = _ssh_fallback_receipt_fields(arguments)
    assert "ssh_fallback_job_receipt_mismatch" in blockers
    assert fields["field_errors"]
