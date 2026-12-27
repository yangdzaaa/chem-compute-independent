from __future__ import annotations

import hashlib
import importlib
import os
import shlex
import subprocess
from pathlib import Path

import pytest
from _mcp_test_helpers import import_vasp_server, write_minimal_vasp_input_set


@pytest.fixture
def submission_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import_vasp_server()
    module = importlib.reload(importlib.import_module("servers.vasp_submission"))
    vasp = module.vasp
    workdir = tmp_path / "remote project" / "task one"
    write_minimal_vasp_input_set(workdir)
    (workdir / "INCAR").write_text("ENCUT = 400\nEDIFF = 1E-5\nIBRION = 2\nNSW = 3\n")
    (workdir / "candidate-source.json").write_text('{"candidate_id":"fixture"}\n')
    snapshot = {
        "status": "ok",
        "snapshot_workdir": str(workdir),
        "remote": {
            "status": "ok",
            "files": [
                {
                    "name": name,
                    "sha256": hashlib.sha256((workdir / name).read_bytes()).hexdigest(),
                    "size": (workdir / name).stat().st_size,
                }
                for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR", "candidate-source.json")
            ],
        },
    }
    monkeypatch.setattr(vasp, "vasp_validate_input_set", lambda _: snapshot)
    monkeypatch.setattr(
        vasp, "validate_vasp_mutation_authorization", lambda *a, **k: {"status": "authorized"}
    )
    monkeypatch.setattr(
        vasp, "build_vasp_submit_structure_preflight_gate", lambda *a, **k: {"status": "PASS"}
    )
    execution = {"node_status": {"status": "completed"}, "queue": {"status": "completed"}}
    monkeypatch.setattr(
        vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a, **k: (
            [
                {
                    "node": "node-a",
                    "cpus": 16,
                    "state": "idle",
                    "eligible_partitions": ["short"],
                }
            ],
            [],
            execution,
        ),
    )
    arguments = {
        "target": "test-cluster",
        "remote_root": str(workdir.parent),
        "workdir": str(workdir),
        "task_family": "relax",
        "logical_task_id": "submission_case-relax",
        "resources": {"nodes": 1, "ntasks": 2, "walltime": "00:05:00", "partition": "short"},
    }
    return module, arguments, workdir, snapshot


def _prepared_input_identity(workdir: Path) -> dict[str, dict[str, str | int]]:
    names = ("INCAR", "POSCAR", "KPOINTS", "POTCAR", "candidate-source.json")
    identity = {}
    for name in names:
        data = (workdir / name).read_bytes()
        identity[name] = {"sha256": hashlib.sha256(data).hexdigest()}
        if name == "POTCAR":
            identity[name]["bytes"] = len(data)
    return identity


def _update_snapshot_identity(snapshot: dict, workdir: Path, name: str) -> None:
    data = (workdir / name).read_bytes()
    next_row = {"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    rows = snapshot["remote"]["files"]
    for index, row in enumerate(rows):
        if row["name"] == name:
            rows[index] = next_row
            return
    rows.append(next_row)


def _write_squeue_fixture(bindir: Path, steps: str = "") -> None:
    squeue = bindir / "squeue"
    squeue.write_text(
        "#!/bin/sh\nset -eu\ntest -d .chem-compute-daily-submit.lock\n"
        "touch squeue-called\n" + steps
    )
    squeue.chmod(0o755)


def test_recovered_checkpoint_is_a_required_hash_bound_input(submission_case):
    from chem_compute_vasp.checkpoint_probe import inspect_file

    module, arguments, workdir, snapshot = submission_case
    with (workdir / "INCAR").open("a") as handle:
        handle.write("ISTART=0\nICHARG=1\n")
    checkpoint = workdir / "CHGCAR"
    checkpoint.write_text((workdir / "POSCAR").read_text() + "\n1 1 1\n0.0\n")
    for name in ("INCAR", "CHGCAR"):
        _update_snapshot_identity(snapshot, workdir, name)
    expected = _prepared_input_identity(workdir)
    identity = inspect_file(str(checkpoint), "CHGCAR")
    identity["target_input_sha256"] = {name: expected[name]["sha256"] for name in module._INPUTS}
    request = dict(
        arguments,
        expected_input_identity=expected,
        restart_identity={"CHGCAR": identity},
        electronic_restart_mode="charge",
    )
    assert "prepared_input_identity_missing:CHGCAR" in module.submit_vasp_job(request)["blockers"]
    expected["CHGCAR"] = {"sha256": identity["sha256"], "bytes": identity["bytes"]}
    result = module.submit_vasp_job(request)
    assert result["status"] == "planned", result
    assert result["input_identity"]["CHGCAR"]["sha256"] == identity["sha256"]
    checkpoint.write_text("changed")
    _update_snapshot_identity(snapshot, workdir, "CHGCAR")
    result = module.submit_vasp_job(request)
    assert "restart_checkpoint_identity_changed:CHGCAR" in result["blockers"]
    assert not result["submission_attempted"]


def test_remote_only_potcar_keeps_identity_without_fictional_snapshot(submission_case):
    module, arguments, workdir, snapshot = submission_case
    expected = _prepared_input_identity(workdir)
    (workdir / "POTCAR.symbols").write_text("TITEL = PAW_PBE H 01Jan2000\nVRHFIN =H: s1\n")
    (workdir / "POTCAR").unlink()
    row = next(row for row in snapshot["remote"]["files"] if row["name"] == "POTCAR")
    row.update(fetched=False, exists=True, dataset_end_count=1)
    result = module.submit_vasp_job({**arguments, "expected_input_identity": expected})
    assert result["status"] == "planned", result
    assert result["input_identity"]["POTCAR"] == expected["POTCAR"]
    assert result["input_identity"]["INCAR"]["snapshot_path"] == str(workdir / "INCAR")


def test_input_only_remote_snapshot_keeps_bound_checkpoint_metadata(tmp_path):
    vasp = import_vasp_server()
    workdir = tmp_path / "restart"
    write_minimal_vasp_input_set(workdir)
    (workdir / "CHGCAR").write_text("density")
    (workdir / "WAVECAR").write_text("unused")
    (workdir / "candidate-source.json").write_text("{}")
    args = {
        "backend": "remote", "workdir": str(workdir), "target": "test-cluster",
        "remote_root": str(tmp_path), "remote_fixture_mode": "local_snapshot",
        "restart_identity": {"CHGCAR": {}},
        "expected_input_identity": {"candidate-source.json": {}, "unauthorized": {}},
    }
    result = vasp.vasp_validate_input_set(args)
    files = {row["name"]: row for row in result["remote"]["files"]}
    assert set(files) == {"INCAR", "POSCAR", "KPOINTS", "POTCAR", "CHGCAR", "candidate-source.json"}
    assert files["CHGCAR"]["sha256"] == hashlib.sha256(b"density").hexdigest()
    assert not files["CHGCAR"]["fetched"]
    assert not (Path(result["snapshot_workdir"]) / "CHGCAR").exists()


def test_project_vasp_preview_needs_no_decision_or_signature_services(submission_case) -> None:
    module, arguments, _, _ = submission_case
    result = module.submit_vasp_job(arguments)
    assert result["status"] == "planned", result
    assert result["selected_partition"] == "short"
    assert result["authorization"]["status"] == "not_required"
    assert not result["publication_ready"]


@pytest.mark.parametrize("condition", ["valid", "active_job", "input_drift", "bad_geometry", "backup_conflict"])
def test_adsorption_submit_centers_rechecks_and_runs_only_the_centered_inputs(
    submission_case, monkeypatch, tmp_path, condition,
):
    from servers.vasp_submit_input_gates import build_vasp_submit_structure_preflight_gate

    module, arguments, workdir, snapshot = submission_case
    poscar = """periodic adsorption
1.0
10 0 0
0 10 0
0 0 20
Pt O
2 2
Selective dynamics
Direct
0.1 0.1 0.3 F F F
0.3 0.1 0.4 F F F
0.98 0.5 0.6 T T T
0.02 0.52 0.6 T T T
"""
    incar = "ENCUT=400\nEDIFF=1E-5\nEDIFFG=-0.03\nIBRION=2\nNSW=10\nISIF=2\nDIPOL=.5 .5 .5 # origin\n"
    for name, content in {
        "POSCAR": poscar, "INCAR": incar,
        "POTCAR": "TITEL = PAW_PBE Pt 06Sep2000\nEnd of Dataset\nTITEL = PAW_PBE O 08Apr2002\nEnd of Dataset\n",
    }.items():
        (workdir / name).write_text(content)
        _update_snapshot_identity(snapshot, workdir, name)
    monkeypatch.setattr(module.vasp, "build_vasp_submit_structure_preflight_gate", build_vasp_submit_structure_preflight_gate)
    arguments = {
        **arguments, "task_family": "adsorption", "adsorbate_indices": [2, 3],
        "slab_indices": [0, 1], "fixed_layer_indices": [0, 1],
        "adsorbate_bond_pairs": [[2, 3]], "require_selective_dynamics": True,
        "min_adsorbate_height": 1.0, "min_adsorbate_slab_distance": 20.0 if condition == "bad_geometry" else 1.0,
        "min_lateral_image_distance": 6.0, "min_vacuum_thickness": 12.0,
        "expected_input_identity": _prepared_input_identity(workdir),
    }
    preview = module.submit_vasp_job(arguments)
    assert (workdir / "POSCAR").read_text() == poscar
    if condition == "bad_geometry":
        assert "structure_preflight_failed" in preview["blockers"]
        assert not preview["can_submit"]
        return
    assert preview["can_submit"], preview
    assert preview["adsorption_centering"]["rechecked"] is True
    assert preview["adsorption_centering"]["published"] is False
    if condition == "backup_conflict":
        backup = "INCAR.before-centering." + hashlib.sha256(incar.encode()).hexdigest()
        (workdir / backup).write_text("existing user file\n")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    active_row = f"printf '%s\\n' {shlex.quote(arguments['logical_task_id'] + '|' + str(workdir))}\n" if condition == "active_job" else ""
    _write_squeue_fixture(bindir, active_row)
    sbatch = bindir / "sbatch"
    sbatch.write_text("#!/bin/sh\ncat > received.sbatch\nprintf '12345;test-cluster\\n'\n")
    sbatch.chmod(0o755)

    def execute(**request):
        if condition == "input_drift":
            (workdir / "POSCAR").write_text(poscar + "\n")
        completed = subprocess.run(
            ["bash", "-c", shlex.split(request["remote_command"])[2]],
            capture_output=True, text=True,
            env={**os.environ, "PATH": str(bindir) + ":" + os.environ["PATH"]},
        )
        return {"status": "completed" if completed.returncode == 0 else "failed",
                "exit_code": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}

    monkeypatch.setattr(module, "run_remote_process", execute)
    result = module.submit_vasp_job({**arguments, "dry_run": False}, expected_plan=preview)
    if condition != "valid":
        assert not result["submission_performed"], result
        if condition != "backup_conflict":
            assert not list(workdir.glob("POSCAR.before-centering.*"))
        else:
            assert (workdir / backup).read_text() == "existing user file\n"
            assert (workdir / "INCAR").read_text() == incar
        assert not (workdir / "received.sbatch").exists()
        assert (workdir / "POSCAR").read_text().strip() == poscar.strip()
        return
    assert result["job_id"] == "12345", result
    normalization = result["adsorption_centering"]
    assert normalization["published"] is True
    for name, original in (("POSCAR", poscar), ("INCAR", incar)):
        change = normalization["files"][name]
        assert (workdir / change["backup_path"]).read_text() == original
        assert (workdir / name).read_text() == change["content"]
        assert result["input_identity"][name]["sha256"] == change["sha256"]
        assert change["sha256"] in (workdir / "received.sbatch").read_text()
        assert result["source_input_identity"][name]["sha256"] == hashlib.sha256(original.encode()).hexdigest()


@pytest.mark.parametrize("dry_run", [True, False])
def test_project_vasp_reuses_one_scheduler_snapshot_for_conflict_and_resources(submission_case, monkeypatch, dry_run):
    module, arguments, _, _ = submission_case
    snapshot = module.vasp.collect_vasp_scheduler_snapshot
    calls = []

    def observed(*args, **kwargs):
        calls.append((args, kwargs))
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", observed)
    monkeypatch.setattr(module, "submit_job_script", lambda **kwargs: {
        "status": "submitted", "submission_performed": True, "job_id": "12345",
    })
    result = module.submit_vasp_job({**arguments, "dry_run": dry_run})

    assert result["status"] == ("planned" if dry_run else "submitted"), result
    assert len(calls) == 1


@pytest.mark.parametrize("memory", ["2G", "2048M"])
@pytest.mark.parametrize("same_owner", [True, False])
def test_project_receipt_precedes_memory_normalization(submission_case, monkeypatch, memory, same_owner):
    module, arguments, _, _ = submission_case
    arguments.update(dry_run=False, engine="vasp", project_lease_path="/tmp/lease.json", run_id="job.one")
    arguments["resources"]["mem"] = memory
    owner = {key: arguments[key] for key in (
        "run_id", "project_lease_path", "target", "engine", "workdir", "resources",
    )}
    if not same_owner:
        owner["resources"] = {**owner["resources"], "ntasks": 1}
    arguments["_submission_receipt_owner"] = owner
    attempts, grants, records = [], [], []

    def grant(*args, **kwargs):
        grants.append(kwargs["resources"]["mem"])
        return {"status": "authorized"}

    def record(values):
        records.append(values["event"])
        return {"status": "denied", "blockers": ["execution_record_run_id_conflict"]}

    monkeypatch.setattr(module, "validate_project_lease_scope", grant)
    monkeypatch.setattr(module, "record_project_execution", record)
    monkeypatch.setattr(module, "submit_job_script", lambda **kw: attempts.append(kw) or {
        "status": "submitted", "submission_performed": True, "job_id": "12345",
    })
    result = module.submit_vasp_job(arguments)
    assert grants == ["2048M", "2048M"]
    if same_owner:
        assert result["status"] == "submitted" and len(attempts) == 1 and not records
        assert result["resources"]["mem"] == "2048M"
    else:
        assert result["blockers"] == ["execution_record_run_id_conflict"]
        assert records == ["started"] and not attempts


def test_submit_vasp_jobted_job_records_completed_execution(submission_case, monkeypatch):
    module, arguments, _, _ = submission_case
    recorded = []
    monkeypatch.setattr(module, "validate_project_lease_scope", lambda *a, **k: {"status": "authorized"})
    monkeypatch.setattr(
        module, "record_project_execution",
        lambda values: recorded.append(values) or {"status": "ok"},
    )
    monkeypatch.setattr(module, "submit_job_script", lambda **k: {
        "status": "submitted", "submission_performed": True, "job_id": "12345",
    })

    result = module.submit_vasp_job({
        **arguments, "dry_run": False, "project_lease_path": "/tmp/lease.json",
    })

    assert result["status"] == "submitted", result
    assert recorded[-1]["event"] == "completed"
    assert recorded[-1]["status"] == "submitted"
    assert recorded[-1]["job_ids"] == ["12345"]


@pytest.mark.parametrize("job_name", [None, "ZRT_PHE_END_R1"])
@pytest.mark.parametrize("candidate_count", [1, 4])
@pytest.mark.parametrize("unlimited", [False, True])
def test_submit_vasp_jobs_reviewed_script_without_rewriting(
    submission_case, monkeypatch, tmp_path, job_name, candidate_count, unlimited
):
    module, arguments, workdir, _ = submission_case
    script = """#!/bin/bash -l
#SBATCH --job-name=submission_case-relax
#SBATCH --partition=short
#SBATCH --nodelist=node-a
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
test "$(lscpu -p=CORE,SOCKET | wc -l)" -gt 1
export I_MPI_FABRICS='shm'
mpirun -np "${SLURM_NTASKS}" vasp_std

"""
    candidates = [f"node-{chr(ord('a') + index)}" for index in range(candidate_count)]
    original_snapshot = module.vasp.collect_vasp_scheduler_snapshot

    def scheduler_snapshot(*args):
        nodes, jobs, execution = original_snapshot(*args)
        return [{**nodes[0], "node": name} for name in candidates], jobs, execution

    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", scheduler_snapshot)
    script = script.replace("--nodelist=node-a", "--nodelist=" + ",".join(candidates))
    arguments["authorized_nodes"] = candidates
    arguments["resources"]["mem"] = "1024M"
    if unlimited:
        script = script.replace("#SBATCH --time=00:05:00\n", "")
        arguments["resources"]["walltime"] = "UNLIMITED"
    if job_name is not None:
        arguments["job_name"] = job_name
        mismatched = module.submit_vasp_job(
            {
                **arguments,
                "reviewed_slurm_script": script,
                "reviewed_slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest(),
            }
        )
        assert mismatched["blockers"] == ["reviewed_slurm_script_resource_mismatch:job-name"]
        script = script.replace("--job-name=submission_case-relax", f"--job-name={job_name}")
    arguments.update(
        dry_run=False,
        reviewed_slurm_script=script,
        reviewed_slurm_script_sha256=hashlib.sha256(script.encode()).hexdigest(),
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _write_squeue_fixture(bindir)
    sbatch = bindir / "sbatch"
    sbatch.write_text(
        '#!/bin/bash\ntest -z "${SBATCH_NTASKS:-}" || exit 1\n'
        'test -z "${SLURM_CLUSTERS:-}" || exit 1\n'
        'printf "%s\\n" "$@" >received.args\n'
        'cat >received.sbatch\nprintf "12345;test-cluster\\n"\n'
    )
    sbatch.chmod(0o755)

    def execute(**request):
        completed = subprocess.run(
            ["bash", "-c", shlex.split(request["remote_command"])[2]],
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "PATH": str(bindir) + ":" + os.environ["PATH"],
                "SBATCH_NTASKS": "99",
                "SLURM_CLUSTERS": "other-cluster",
            },
        )
        return {
            "status": "completed" if completed.returncode == 0 else "failed",
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    monkeypatch.setattr(module, "run_remote_process", execute)
    result = module.submit_vasp_job({**arguments, "reviewed_slurm_script": script + "#"})
    assert result["blockers"] == ["reviewed_slurm_script_sha256_mismatch"]
    old_directive = script.replace("set -euo pipefail", "#SLURM --ntasks=99\nset -euo pipefail")
    result = module.submit_vasp_job({
        **arguments,
        "reviewed_slurm_script": old_directive,
        "reviewed_slurm_script_sha256": hashlib.sha256(old_directive.encode()).hexdigest(),
    })
    assert result["blockers"] == ["reviewed_slurm_script_directive_invalid"]
    result = module.submit_vasp_job({**arguments, "authorized_nodes": ["node-b"]})
    assert "reviewed_slurm_script_nodes_outside_eligible_scope" in result["blockers"]
    assert not (workdir / "received.sbatch").exists()
    result = module.submit_vasp_job(arguments)
    assert result["job_id"] == "12345", result
    assert result["selected_nodes"] == candidates
    assert result["logical_task_id"] == "submission_case-relax"
    assert result["job_name"] == (job_name or "submission_case-relax")
    assert (workdir / "received.sbatch").read_bytes() == script.encode()
    assert ("--time=0" in (workdir / "received.args").read_text().splitlines()) is unlimited
    assert result["reviewed_slurm_script_sha256"] == arguments["reviewed_slurm_script_sha256"]
    assert not module.submit_vasp_job(arguments)["submission_performed"]


def test_reviewed_slurm_script_accepts_equivalent_short_options_and_scoped_chdir(submission_case):
    module, arguments, _, _ = submission_case
    resources = {**arguments["resources"], "mem": "1024M"}
    script = """#!/bin/bash
#SBATCH -J submission_case-relax
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 2
#SBATCH -c 1
#SBATCH -w node-a
#SBATCH --mem=1024M
#SBATCH -t 00:05:00
#SBATCH -D /scratch/project/task-1
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --signal=B:USR1@180
set -euo pipefail
mpirun -np \"${SLURM_NTASKS}\" vasp_std
"""

    nodes = module.validate_reviewed_slurm_script(
        script,
        hashlib.sha256(script.encode()).hexdigest(),
        resources,
        "submission_case-relax",
        "/scratch/project/task-1",
    )

    assert nodes == ["node-a"]
    with pytest.raises(ValueError, match="resource_mismatch:chdir"):
        module.validate_reviewed_slurm_script(
            script,
            hashlib.sha256(script.encode()).hexdigest(),
            resources,
            "submission_case-relax",
            "/scratch/project/other-task",
        )


def test_reviewed_slurm_script_rejects_chdir_outside_the_task_root(submission_case):
    module, arguments, _, _ = submission_case
    script = """#!/bin/bash
#SBATCH -J submission_case-relax
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 2
#SBATCH -w node-a
#SBATCH -t 00:05:00
#SBATCH -D /scratch/project/neighbor
vasp_std
"""
    with pytest.raises(ValueError, match="reviewed_slurm_script_resource_mismatch:chdir"):
        module.validate_reviewed_slurm_script(
            script,
            hashlib.sha256(script.encode()).hexdigest(),
            arguments["resources"],
            "submission_case-relax",
            "/scratch/project/task-1",
        )


@pytest.mark.parametrize("hosts,nodes", [("node-a,node-a", 1), ("node-a,../x", 1), ("node-a", 2), ("", 1)])
def test_reviewed_script_rejects_duplicate_invalid_or_insufficient_nodes(submission_case, hosts, nodes):
    module, arguments, _, _ = submission_case
    resources = {**arguments["resources"], "nodes": nodes}
    script = (
        "#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
        f"#SBATCH --nodes={nodes}\n#SBATCH --ntasks=2\n#SBATCH --time=00:05:00\n"
        + (f"#SBATCH --nodelist={hosts}\n" if hosts else "") + "vasp_std\n"
    )
    with pytest.raises(ValueError, match="reviewed_slurm_script_"):
        module.validate_reviewed_slurm_script(script, hashlib.sha256(script.encode()).hexdigest(), resources, "submission_case-relax")


@pytest.mark.parametrize("allowed", [["node-a", "node-a"], ["../node-a"], [1], "node-a"])
def test_project_vasp_rejects_invalid_authorized_node_collection(submission_case, allowed):
    module, arguments, _, _ = submission_case
    result = module.submit_vasp_job({**arguments, "authorized_nodes": allowed})
    assert "authorized_nodes_invalid" in result["blockers"]
    assert not result["submission_performed"]


def test_reviewed_candidate_set_rejects_unavailable_member(submission_case, monkeypatch):
    module, arguments, _, _ = submission_case
    original = module.vasp.collect_vasp_scheduler_snapshot

    def snapshot(*args):
        nodes, jobs, execution = original(*args)
        return [*nodes, {**nodes[0], "node": "node-b", "state": "down"}], jobs, execution

    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", snapshot)
    script = (
        "#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
        "#SBATCH --nodes=1\n#SBATCH --ntasks=2\n#SBATCH --time=00:05:00\n"
        "#SBATCH --nodelist=node-a,node-b\nvasp_std\n"
    )
    result = module.submit_vasp_job({
        **arguments, "authorized_nodes": ["node-a", "node-b"],
        "reviewed_slurm_script": script,
        "reviewed_slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest(),
    })
    assert "reviewed_slurm_script_nodes_outside_eligible_scope" in result["blockers"]
    assert not result["submission_performed"]


def test_reviewed_candidate_set_must_match_authorized_nodes(submission_case):
    module, arguments, _, _ = submission_case
    script = (
        "#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
        "#SBATCH --nodes=1\n#SBATCH --ntasks=2\n#SBATCH --time=00:05:00\n"
        "#SBATCH --nodelist=node-a\nvasp_std\n"
    )
    result = module.submit_vasp_job({
        **arguments,
        "authorized_nodes": ["node-a", "node-b"],
        "reviewed_slurm_script": script,
        "reviewed_slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest(),
    })
    assert "reviewed_slurm_script_node_scope_mismatch" in result["blockers"]
    assert not result["submission_performed"]


def test_reviewed_candidate_set_requires_explicit_authorized_nodes(submission_case):
    module, arguments, _, _ = submission_case
    script = (
        "#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
        "#SBATCH --nodes=1\n#SBATCH --ntasks=2\n#SBATCH --time=00:05:00\n"
        "#SBATCH --nodelist=node-a\nvasp_std\n"
    )
    result = module.submit_vasp_job({
        **arguments,
        "reviewed_slurm_script": script,
        "reviewed_slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest(),
    })
    assert "reviewed_slurm_script_authorized_nodes_required" in result["blockers"]
    assert not result["submission_performed"]


def test_vasp_input_renders_explicit_job_name(submission_case) -> None:
    module, arguments, _, _ = submission_case
    result = module.submit_vasp_job({**arguments, "job_name": "ZRT_PHE_END_R1"})
    assert result["status"] == "planned", result
    assert "#SBATCH --job-name=ZRT_PHE_END_R1" in result["slurm_script"].splitlines()


def test_project_vasp_checks_logical_task_conflicts_with_explicit_job_name(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    snapshot = module.vasp.collect_vasp_scheduler_snapshot

    def with_active_attempt(*args):
        nodes, _, execution = snapshot(*args)
        active = {
            "job_id": "123",
            "name": arguments["logical_task_id"],
            "state": "RUNNING",
            "workdir": f"{arguments['remote_root']}/previous-attempt",
        }
        return nodes, [active], execution

    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", with_active_attempt)
    result = module.submit_vasp_job({**arguments, "job_name": "ZRT_PHE_END_R1"})
    assert result["can_submit"] is False
    assert "existing_active_job_same_logical_task_id" in result["blockers"]


@pytest.mark.parametrize("changed_name", ["INCAR", "POSCAR", "candidate-source.json"])
def test_project_vasp_rejects_prepared_input_identity_drift_before_scheduler(
    submission_case, monkeypatch, changed_name
) -> None:
    module, arguments, workdir, snapshot = submission_case
    expected = _prepared_input_identity(workdir)
    (workdir / changed_name).write_bytes(
        (workdir / changed_name).read_bytes() + b"drift\n"
    )
    _update_snapshot_identity(snapshot, workdir, changed_name)
    arguments = {**arguments, "expected_input_identity": expected}
    monkeypatch.setattr(
        module.vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a, **k: pytest.fail("scheduler must not be queried after input drift"),
    )
    result = module.submit_vasp_job(arguments)
    assert result["submission_performed"] is False
    assert f"prepared_input_identity_changed:{changed_name}" in result["blockers"]


def test_project_vasp_accepts_unchanged_prepared_identity_and_submits(submission_case, monkeypatch) -> None:
    module, arguments, workdir, _ = submission_case
    arguments = {
        **arguments,
        "dry_run": False,
        "expected_input_identity": _prepared_input_identity(workdir),
    }
    calls = []
    monkeypatch.setattr(
        module,
        "submit_job_script",
        lambda **kwargs: calls.append(kwargs)
        or {"status": "submitted", "submission_performed": True, "job_id": "123",
            "slurm_script": "guarded"},
    )
    result = module.submit_vasp_job(arguments)
    assert result["submission_performed"] is True, result
    assert result["submitted_script_sha256"] != result["script_sha256"]
    assert len(calls) == 1


@pytest.mark.parametrize("missing_name", ["POSCAR", "candidate-source.json"])
def test_project_vasp_rejects_missing_prepared_identity_entry_before_scheduler(
    submission_case, monkeypatch, missing_name
) -> None:
    module, arguments, workdir, _ = submission_case
    expected = _prepared_input_identity(workdir)
    expected.pop(missing_name)
    arguments = {**arguments, "expected_input_identity": expected}
    monkeypatch.setattr(
        module.vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a, **k: pytest.fail("scheduler must not be queried for incomplete identity"),
    )
    result = module.submit_vasp_job(arguments)
    assert f"prepared_input_identity_missing:{missing_name}" in result["blockers"]


def test_project_vasp_missing_budget_requires_partition_query(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"].pop("walltime")
    monkeypatch.setattr(
        module.vasp, "vasp_validate_input_set", lambda _: pytest.fail("remote read")
    )
    monkeypatch.setattr(
        module,
        "run_remote_process",
        lambda **_: {"status": "failed", "stderr": "scontrol unavailable"},
    )
    result = module.submit_vasp_job(arguments)
    assert "partition_limits_unavailable" in result["blockers"]


def test_project_vasp_omitted_walltime_uses_unlimited_partition_default(submission_case) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"].pop("walltime")
    arguments["fixture_partition_stdout"] = (
        "PartitionName=short DefaultTime=NONE MaxTime=UNLIMITED Nodes=node-a\n"
    )
    result = module.submit_vasp_job(arguments)
    assert result["status"] == "planned", result
    assert result["resources"]["walltime"] == "UNLIMITED"
    assert "#SBATCH --time=0\n" in result["slurm_script"]
    assert result["partition_limits"]["effective_walltime"] == "UNLIMITED"


@pytest.mark.parametrize(
    ("default", "maximum", "effective"),
    [("01:30:00", "04:00:00", "01:30:00"), ("NONE", "2-00:00:00", "48:00:00")],
)
def test_project_vasp_omitted_walltime_uses_partition_default(submission_case, default, maximum, effective) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"].pop("walltime")
    arguments["fixture_partition_stdout"] = (
        f"PartitionName=short MaxTime={maximum} DefaultTime={default} Nodes=node-a\n"
    )
    result = module.submit_vasp_job(arguments)
    assert result["status"] == "planned", result
    assert result["resources"]["walltime"] == effective
    assert f"#SBATCH --time={effective}" in result["slurm_script"]


def test_project_vasp_omitted_walltime_checks_effective_lease_limit(submission_case, monkeypatch) -> None:
    from servers.authorization import evaluate_resource_scope

    module, arguments, _, _ = submission_case
    arguments["resources"].pop("walltime")
    arguments.update(dry_run=False, project_lease_path="lease.yaml")
    monkeypatch.setattr(
        module, "run_remote_process",
        lambda **_: {"status": "completed", "stdout": "PartitionName=short DefaultTime=NONE MaxTime=UNLIMITED"},
    )

    def check_lease(*_, resources, **_kwargs):
        checked = evaluate_resource_scope(
            {"resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:05:00"},
            resources,
        )
        return {"status": "denied", "blockers": checked["blockers"]}

    monkeypatch.setattr(module, "validate_project_lease_scope", check_lease)
    monkeypatch.setattr(module.vasp, "vasp_validate_input_set", lambda _: pytest.fail("remote input read"))
    result = module.submit_vasp_job(arguments)
    assert result["blockers"] == ["authorization_walltime_budget_exceeded"]
    assert result["submission_performed"] is False


def test_project_vasp_explicit_unlimited_overrides_scheduler_default(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"]["walltime"] = "UNLIMITED"
    result = module.submit_vasp_job(arguments)
    assert result["status"] == "planned", result
    assert "#SBATCH --time=0\n" in result["slurm_script"]
    assert result["resources"]["walltime"] == "UNLIMITED"


def test_day_walltime_survives_preview_and_review(submission_case):
    module, args, _, _ = submission_case
    resources = args["resources"]
    resources["walltime"] = "1-02:03:04"
    preview = module.submit_vasp_job(args, plan_only=True)
    assert preview["status"] == "planned", preview["blockers"]
    assert "#SBATCH --time=1-02:03:04\n" in preview["slurm_script"]
    script = (
        "#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
        "#SBATCH --nodelist=node-a\n#SBATCH --nodes=1\n#SBATCH --ntasks=2\n"
        "#SBATCH --time=26:03:04\nvasp_std\n"
    )
    assert module.validate_reviewed_slurm_script(
        script, hashlib.sha256(script.encode()).hexdigest(), resources, "submission_case-relax"
    ) == ["node-a"]
    for other in ["02:03:04", "1-02:03:05", "bad"]:
        changed = script.replace("26:03:04", other)
        with pytest.raises(ValueError, match="resource_mismatch:time"):
            module.validate_reviewed_slurm_script(
                changed, hashlib.sha256(changed.encode()).hexdigest(), resources, "submission_case-relax"
            )


def test_reviewed_script_accepts_only_unlimited_or_omitted_time(submission_case) -> None:
    module, arguments, _, _ = submission_case
    resources = {**arguments["resources"], "walltime": "UNLIMITED"}
    script = (
        "#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
        "#SBATCH --nodelist=node-a\n#SBATCH --nodes=1\n#SBATCH --ntasks=2\n"
        "set -euo pipefail\n"
    )
    digest = hashlib.sha256(script.encode()).hexdigest()
    assert module.validate_reviewed_slurm_script(script, digest, resources, "submission_case-relax") == ["node-a"]
    unlimited_script = script.replace("#SBATCH --ntasks=2\n", "#SBATCH --ntasks=2\n#SBATCH --time=0\n")
    assert module.validate_reviewed_slurm_script(
        unlimited_script, hashlib.sha256(unlimited_script.encode()).hexdigest(), resources, "submission_case-relax",
    ) == ["node-a"]
    finite_script = script.replace("#SBATCH --ntasks=2\n", "#SBATCH --ntasks=2\n#SBATCH --time=01:00:00\n")
    with pytest.raises(ValueError, match="resource_mismatch:time"):
        module.validate_reviewed_slurm_script(
            finite_script,
            hashlib.sha256(finite_script.encode()).hexdigest(),
            resources,
            "submission_case-relax",
        )


def test_project_vasp_memory_reaches_scheduler_and_authorization(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"]["mem"] = "1.5G"
    arguments["dry_run"] = False
    checked = []
    monkeypatch.setattr(
        module.vasp,
        "validate_vasp_mutation_authorization",
        lambda args, **kwargs: (
            checked.append(args) or {"status": "denied", "blockers": ["test-stop"]}
        ),
    )
    assert module.submit_vasp_job(arguments)["blockers"] == ["test-stop"]
    assert checked[0]["resources"]["mem"] == "1536M"
    arguments["dry_run"] = True
    result = module.submit_vasp_job(arguments)
    assert result["status"] == "planned"
    assert "#SBATCH --mem=1536M" in result["slurm_script"]


def test_project_vasp_missing_memory_is_checked_against_declared_cap(submission_case, monkeypatch) -> None:
    from servers.authorization import evaluate_resource_scope

    module, arguments, _, _ = submission_case
    arguments["dry_run"] = False

    def authorization(args, **kwargs):
        scope = evaluate_resource_scope({"resource_budget": "max_mem=1G"}, args["resources"])
        return {"status": "denied", "blockers": scope["blockers"]}

    monkeypatch.setattr(module.vasp, "validate_vasp_mutation_authorization", authorization)
    assert "authorization_memory_scope_invalid" in module.submit_vasp_job(arguments)["blockers"]


@pytest.mark.parametrize("memory", ["unlimited", "1G\n#SBATCH --exclusive", "0", "1K"])
def test_project_vasp_invalid_memory_stops_before_remote_read(submission_case, monkeypatch, memory) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"]["mem"] = memory
    monkeypatch.setattr(
        module.vasp, "vasp_validate_input_set", lambda _: pytest.fail("remote read")
    )
    assert module.submit_vasp_job(arguments)["blockers"] == [
        "memory_must_be_positive_whole_megabytes"
    ]


def test_project_vasp_requires_explicit_task_family(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    arguments.pop("task_family")
    monkeypatch.setattr(
        module.vasp, "vasp_validate_input_set", lambda _: pytest.fail("remote read")
    )
    assert "explicit_task_family_required" in module.submit_vasp_job(arguments)["blockers"]


def test_project_vasp_denied_ticket_stops_before_remote_read(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    arguments["dry_run"] = False
    monkeypatch.setattr(
        module.vasp,
        "validate_vasp_mutation_authorization",
        lambda *a, **k: {
            "status": "denied",
            "blockers": ["authorization_resource_budget_exceeded"],
        },
    )
    monkeypatch.setattr(
        module.vasp, "vasp_validate_input_set", lambda _: pytest.fail("remote read")
    )
    assert module.submit_vasp_job(arguments)["blockers"] == [
        "authorization_resource_budget_exceeded"
    ]


def test_project_vasp_keeps_family_scientific_checks(submission_case) -> None:
    module, arguments, workdir, _ = submission_case
    (workdir / "INCAR").write_text("IBRION = -1\nNSW = 0\n")
    result = module.submit_vasp_job(arguments)
    assert "family_preflight_failed" in result["blockers"]


@pytest.mark.parametrize(
    "damage",
    [
        "existing_output",
        "restart_output",
        "stdout_log",
        "broken_output_link",
        "changed_input",
        "changed_input_during_queue_check",
        "late_workdir_conflict",
        "late_logical_task_conflict",
        "unrelated_queue_entry",
        "queue_failed",
        "symlink",
        "duplicate",
        "normal",
    ],
)
def test_project_vasp_remote_guard_and_submission(submission_case, monkeypatch, tmp_path, damage) -> None:
    module, arguments, workdir, _ = submission_case
    arguments["dry_run"] = False
    if damage == "existing_output":
        (workdir / "OUTCAR").write_text("preserve\n")
    if damage == "broken_output_link":
        (workdir / "OUTCAR").symlink_to(tmp_path / "absent")
    if damage == "restart_output":
        (workdir / "WAVECAR").write_text("preserve restart\n")
    if damage == "stdout_log":
        (workdir / "stdout").write_text("preserve log\n")
    if damage == "changed_input":
        (workdir / "POTCAR").write_text("changed potential\n")
    if damage == "duplicate":
        (workdir / ".chem-compute-daily-submit.lock").mkdir()
    if damage == "symlink":
        outside = tmp_path / "outside"
        outside.mkdir()
        relocated = outside / workdir.name
        workdir.rename(relocated)
        workdir.symlink_to(relocated, target_is_directory=True)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    logical_id = arguments["logical_task_id"]
    queue_rows = {
        "late_workdir_conflict": f"other-job|{workdir.resolve()}",
        "late_logical_task_conflict": f"{logical_id}|{workdir}-other",
        "unrelated_queue_entry": f"{logical_id}-other|{workdir}-other",
    }
    queue_steps = {
        "changed_input_during_queue_check": "printf '%s\\n' 'late input change' > POTCAR\n",
        "queue_failed": "exit 1\n",
        **{case: f"printf '%s\\n' {shlex.quote(row)}\n" for case, row in queue_rows.items()},
    }
    _write_squeue_fixture(bindir, queue_steps.get(damage, ""))
    sbatch = bindir / "sbatch"
    sbatch.write_text("#!/bin/sh\ntouch sbatch-called\ncat >/dev/null\nprintf '12345;test-cluster\\n'\n")
    sbatch.chmod(0o755)

    def execute(**kwargs):
        command = kwargs["remote_command"]
        # The production path uses SSH; execute only its generated shell in this sandbox.
        script = shlex.split(command)[2]
        completed = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": str(bindir) + ":" + os.environ["PATH"]},
        )
        return {
            "status": "completed" if completed.returncode == 0 else "failed",
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    monkeypatch.setattr(module, "run_remote_process", execute)
    result = module.submit_vasp_job(arguments)
    submitted = damage in {"normal", "unrelated_queue_entry"}
    assert result["submission_performed"] is submitted, result
    assert (workdir / "sbatch-called").exists() is submitted
    if damage in queue_steps or damage == "normal":
        assert (workdir / "squeue-called").is_file()
    blockers = {
        "changed_input_during_queue_check": "submit_input_or_output_guard_failed",
        "late_workdir_conflict": "existing_active_job_same_workdir",
        "late_logical_task_conflict": "existing_active_job_same_logical_task_id",
        "queue_failed": "scheduler_observation_failed",
    }
    if damage in blockers:
        assert result["status"] == "blocked", result
        assert blockers[damage] in result["blockers"]
    if damage in queue_steps and not submitted:
        assert not (workdir / ".chem-compute-daily-submit.lock").exists()
    if damage == "normal":
        assert result["job_id"] == "12345"
        assert (
            workdir / ".chem-compute-daily-submit.lock" / "job-id"
        ).read_text().strip() == "12345;test-cluster"
        duplicate = module.submit_vasp_job(arguments)
        assert duplicate["status"] == "uncertain", duplicate
        assert not duplicate["retry_permitted"]
    if damage == "existing_output":
        assert (workdir / "OUTCAR").read_text() == "preserve\n"


def test_project_vasp_scheduler_failure_does_not_submit(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    arguments["dry_run"] = False
    monkeypatch.setattr(
        module.vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a, **k: ([], [], {"queue": {"status": "failed"}}),
    )
    monkeypatch.setattr(module, "run_remote_process", lambda **k: pytest.fail("remote write"))
    assert "scheduler_observation_failed" in module.submit_vasp_job(arguments)["blockers"]


def test_project_vasp_multi_node_requires_enough_tasks(submission_case) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"].update({"nodes": 3, "ntasks": 2})
    assert "ntasks_must_cover_requested_nodes" in module.submit_vasp_job(arguments)["blockers"]


def test_project_vasp_multi_node_preserves_explicit_resources(submission_case, monkeypatch) -> None:
    module, arguments, _, _ = submission_case
    arguments["resources"].update({"nodes": 2, "ntasks": 4})
    execution = {"node_status": {"status": "completed"}, "queue": {"status": "completed"}}
    monkeypatch.setattr(
        module.vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a, **k: (
            [
                {"node": node, "cpus": 8, "state": "idle", "eligible_partitions": ["short"]}
                for node in ("node-a", "node-b")
            ],
            [],
            execution,
        ),
    )
    result = module.submit_vasp_job(arguments)
    assert result["status"] == "planned", result
    assert "#SBATCH --nodes=2" in result["slurm_script"]
    assert "#SBATCH --ntasks=4" in result["slurm_script"]
    assert "#SBATCH --nodelist=" not in result["slurm_script"]


@pytest.mark.parametrize("launcher", ["srun", "mpirun"])
@pytest.mark.parametrize("observed", [1, 2])
def test_generated_mpi_script_checks_native_header(submission_case, tmp_path, launcher, observed):
    module, args, workdir, _ = submission_case
    script = module.submit_vasp_job({**args, "launcher": launcher})["slurm_script"]
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, command in {
        "vasp_std": "exit 0",
        launcher: f'echo " running    {observed} mpi-ranks, with   $OMP_NUM_THREADS threads/rank" > OUTCAR',
    }.items():
        path = bindir / name
        path.write_text("#!/bin/sh\n" + command + "\n")
        path.chmod(0o755)
    run = subprocess.run(
        ["bash", "-c", script], cwd=workdir, text=True, capture_output=True,
        env={**os.environ, "PATH": str(bindir) + ":" + os.environ["PATH"], "OMP_NUM_THREADS": "64",
             "SLURM_NTASKS": "2", "SLURM_CPUS_PER_TASK": "1"},
    )
    assert (run.returncode == 0) == (observed == 2)
    assert "1 threads/rank" in (workdir / "OUTCAR").read_text()
    if observed == 1:
        assert "vasp_mpi_rank_mismatch expected=2 observed=1" in run.stderr
        from chem_compute_vasp.text_output import parse_vasp_stderr
        from quantum_failure_diagnosis import quantum_failure_diagnosis

        stderr = workdir / "slurm-42.out"
        stderr.write_text(run.stderr)
        assert "mpi_rank_mismatch" in parse_vasp_stderr(stderr)["markers"]

        def reader(**kwargs):
            captured = subprocess.run(["sh", "-c", kwargs["remote_command"]],
                                      check=True, text=True, capture_output=True)
            return {"status": "completed", "exit_code": 0, "stdout": captured.stdout}

        diagnosis = quantum_failure_diagnosis(
            engine="vasp",
            observation={"jobs": [{
                "job_id": "42", "status": "failed", "terminal_confirmed": True,
                "workdir": str(workdir), "source_kind": "remote",
            }]},
            arguments={"remote_workdir": str(workdir)},
            remote_root=str(tmp_path), run_remote=reader,
        )
        assert diagnosis["failure_domain"] == "cluster_environment"
        assert diagnosis["observations"][0]["code"] == "vasp_mpi_rank_mismatch"


@pytest.mark.parametrize("exclusive", [None, False, True])
def test_vasp_explicit_ranks_respect_exclusive_choice(submission_case, exclusive):
    module, arguments, _, _ = submission_case
    if exclusive is not None:
        arguments["resources"]["exclusive"] = exclusive
    result = module.submit_vasp_job(arguments)
    assert result["can_submit"], result
    assert ("#SBATCH --exclusive\n" in result["slurm_script"]) is bool(exclusive)
    assert "#SBATCH --ntasks=2\n" in result["slurm_script"]
    assert "--oversubscribe" not in result["slurm_script"]


def test_vasp_whole_node_requires_exclusive_and_allocated_ranks(submission_case):
    module, arguments, _, _ = submission_case
    resources = arguments["resources"]
    resources.pop("ntasks")
    resources.update(whole_node=True, max_ntasks=16)
    script = module.submit_vasp_job(arguments)["slurm_script"]
    assert "#SBATCH --exclusive\n" in script
    assert "SLURM_CPUS_ON_NODE" in script
    resources.update(exclusive=False)
    assert "whole_node_requires_exclusive" in module.submit_vasp_job(arguments)["blockers"]
    resources.update(exclusive="false")
    assert "exclusive_must_be_boolean" in module.submit_vasp_job(arguments)["blockers"]


@pytest.mark.parametrize("exclusive", [True, False])
def test_reviewed_script_must_match_explicit_exclusive_choice(submission_case, exclusive):
    module, arguments, _, _ = submission_case
    resources = arguments["resources"]
    resources.update(exclusive=exclusive)
    script = ("#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
              "#SBATCH --nodes=1\n#SBATCH --ntasks=2\n#SBATCH --nodelist=node-a\n"
              "#SBATCH --time=00:05:00\n" + ("" if exclusive else "#SBATCH --exclusive\n") + "vasp_std\n")
    with pytest.raises(ValueError, match="resource_mismatch:exclusive"):
        module.validate_reviewed_slurm_script(
            script, hashlib.sha256(script.encode()).hexdigest(), resources, "submission_case-relax"
        )


def test_stack_limit_skill_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "chem_compute_project_submit", case="explicit_ranks")
    project = tmp_path / "project"
    bundle = project / "03_计算" / "h2-scf_01"
    write_minimal_vasp_input_set(bundle)
    args.update(project_root=str(project), target="test-cluster")
    env = {"CHEM_COMPUTE_COMMAND_SSH": str(tmp_path / "disabled"), "CHEM_COMPUTE_PROJECT_ROOT": str(project),
           "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        plan = call_mcp_tool(process, "chem_compute_project_prepare", {
            **args, "local_bundle_dir": str(bundle),
            "preflight_arguments": {"fixture_sinfo_stdout": "n1|idle|64|0/64/0/64|short", "fixture_squeue_stdout": ""}
        }, 1)
        assert plan["prepare_stages"]["resource_plan"]["stack_limit"] == "unlimited", plan
        assert not plan["execution_performed"]
        conflict = call_mcp_tool(process, "chem_compute_project_submit", {
            **args, "reviewed_slurm_script": "#!/bin/bash\nexit 0\n"
        }, 2)
        assert "stack_limit_requires_generated_script" in str(conflict), conflict
        assert not conflict["execution_performed"]


def test_stack_limit_is_explicit_and_bound(submission_case):
    module, args, _, _ = submission_case
    default = module.submit_vasp_job(args)
    plan = module.submit_vasp_job(dict(args, stack_limit="unlimited"))
    assert plan["status"] == "planned"
    assert "ulimit -S -s" not in default["slurm_script"]
    assert "ulimit -S -s unlimited" in plan["slurm_script"]
    assert "CHEM_LIMITS" in plan["slurm_script"]
    assert "CHEM_FP" in plan["slurm_script"]
    assert "sha256sum" in plan["slurm_script"]
    for field in ("script_sha256", "resource_plan_sha256"):
        assert default[field] != plan[field]
    for val in ("0", "-1", "123;exit", 10, True):
        assert "stack_limit_invalid" in module.submit_vasp_job(dict(args, stack_limit=val))["blockers"]


def test_project_vasp_configures_mpi_after_module_load(submission_case):
    module, arguments, _, _ = submission_case
    arguments.update(
        {
            "module": "vasp/custom",
            "mpi_library": "/cluster libraries/libpmi2.so",
            "mpi_type": "pmi2",
        }
    )
    result = module.submit_vasp_job(arguments)
    assert result["status"] == "planned", result
    script = result["slurm_script"]
    assert "test -f '/cluster libraries/libpmi2.so'" in script
    assert "export I_MPI_PMI_LIBRARY='/cluster libraries/libpmi2.so'" in script
    assert "srun --mpi='pmi2' vasp_std" in script
    assert (
        script.index("module load vasp/custom")
        < script.index("export I_MPI_PMI_LIBRARY")
        < script.index("srun --mpi=")
    )


@pytest.mark.parametrize("module_ok", [True, False])
def test_generated_script_captures_compute_node_before_module_load(submission_case, tmp_path, module_ok):
    from quantum_failure_diagnosis import quantum_failure_diagnosis

    module, args, workdir, _ = submission_case
    preview = module.submit_vasp_job({**args, "module": "vasp/custom", "mpi_type": "pmi2", "stack_limit": "4096"})
    assert preview["status"] == "planned"
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in {
        "module": "exit 0" if module_ok else "exit 1",
        "srun": "echo 'vasp_std: error while loading shared libraries: libiomp5.so: cannot open shared object file' >&2; exit 127",
        "vasp_std": "exit 1",
    }.items():
        command = tools / name
        command.write_text("#!/bin/sh\n" + body + "\n")
        command.chmod(0o755)
    launched = subprocess.run(
        ["/bin/bash", "-c", preview["slurm_script"]], cwd=workdir, capture_output=True, text=True,
        env={"PATH": str(tools), "SLURMD_NODENAME": "node11", "SLURM_NTASKS": "2"},
    )
    assert launched.returncode != 0
    (workdir / "slurm-123.out").write_text(launched.stderr)

    def reader(**kwargs):
        read = subprocess.run(["sh", "-c", kwargs["remote_command"]], check=True, capture_output=True, text=True)
        return {"status": "completed", "exit_code": 0, "stdout": read.stdout}

    diagnosis = quantum_failure_diagnosis(
        engine="vasp", remote_root=str(workdir.parent), arguments={"remote_workdir": str(workdir)},
        observation={"jobs": [{"status": "failed", "job_id": "123", "terminal_confirmed": True,
                               "workdir": str(workdir), "source_kind": "remote"}]},
        run_remote=reader,
    )
    assert diagnosis["failure_domain"] == "cluster_environment"
    assert diagnosis["startup"]["node"] == "node11"
    if module_ok:
        assert diagnosis["startup"]["mpi_type"] == "pmi2"
        assert diagnosis["startup"]["stack_limit"] == "4096"
        assert diagnosis["startup"]["threads"] == 1
        assert diagnosis["startup"]["ntasks"] == 2
        assert diagnosis["startup"]["missing_library"] == "libiomp5.so"
    else:
        assert "vasp_module_missing" in {entry["code"] for entry in diagnosis["observations"]}
        assert "ntasks" not in diagnosis["startup"]


def test_project_script_classifies_missing_launcher_before_start(submission_case, tmp_path):
    from chem_compute_vasp.text_output import parse_vasp_stderr

    module, arguments, _, _ = submission_case
    preview = module.submit_vasp_job({**arguments, "launcher": "mpirun"})
    line = next(
        line for line in preview["slurm_script"].splitlines()
        if "vasp_launcher_missing" in line
    )
    result = subprocess.run(
        ["/bin/bash", "-c", line], env={"PATH": str(tmp_path)}, capture_output=True, check=False
    )
    assert result.returncode == 97
    stderr = tmp_path / "stderr"
    stderr.write_bytes(result.stderr)
    assert "launcher_missing" in parse_vasp_stderr(stderr)["markers"]


def test_project_vasp_reads_optional_mpi_environment(submission_case, monkeypatch):
    module, arguments, _, _ = submission_case
    monkeypatch.setenv("CHEM_COMPUTE_VASP_PMI_LIBRARY", "/site/mpi/libpmi.so")
    monkeypatch.setenv("CHEM_COMPUTE_VASP_MPI_TYPE", "pmix_v3")
    script = module.submit_vasp_job(arguments)["slurm_script"]
    assert "export I_MPI_PMI_LIBRARY='/site/mpi/libpmi.so'" in script
    assert "srun --mpi='pmix_v3' vasp_std" in script


@pytest.mark.parametrize("library_exists", [True, False])
def test_project_vasp_mpi_runtime_requires_library_and_passes_launcher_configuration(
    submission_case, tmp_path, library_exists
):
    module, arguments, workdir, _ = submission_case
    library = tmp_path / "mpi libraries" / "libpmi.so"
    library.parent.mkdir()
    if library_exists:
        library.write_text("fake PMI library fixture")
    arguments.update({"mpi_library": str(library), "mpi_type": "pmi2"})
    script = module.submit_vasp_job(arguments)["slurm_script"]
    bindir = tmp_path / "mpi-bin"
    bindir.mkdir()
    launcher = bindir / "srun"
    launcher.write_text('#!/bin/sh\nprintf "%s|%s\\n" "$I_MPI_PMI_LIBRARY" "$*"\n')
    launcher.chmod(0o755)
    executable = bindir / "vasp_std"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    completed = subprocess.run(
        ["bash", "-c", script],
        cwd=workdir,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(bindir) + ":" + os.environ["PATH"]},
    )
    assert (completed.returncode == 0) is library_exists
    if library_exists:
        assert completed.stdout.strip() == f"{library}|--mpi=pmi2 vasp_std"
    else:
        assert not completed.stdout


@pytest.mark.parametrize(
    ("field", "value", "blocker"),
    [
        ("mpi_library", "/site/libpmi.so;touch /tmp/pwned", "mpi_library_invalid"),
        ("mpi_library", "/site/$(touch /tmp/pwned)/libpmi.so", "mpi_library_invalid"),
        ("mpi_library", "relative/libpmi.so", "mpi_library_invalid"),
        ("mpi_library", "/site/../other/libpmi.so", "mpi_library_invalid"),
        ("mpi_type", "pmi2;touch /tmp/pwned", "mpi_type_invalid"),
        ("mpi_type", "pmi2\nexport BAD=1", "mpi_type_invalid"),
    ],
)
def test_project_vasp_rejects_invalid_mpi_configuration_before_remote_read(
    submission_case, monkeypatch, field, value, blocker
):
    module, arguments, _, _ = submission_case
    arguments[field] = value
    monkeypatch.setattr(
        module.vasp, "vasp_validate_input_set", lambda _: pytest.fail("remote read")
    )
    assert blocker in module.submit_vasp_job(arguments)["blockers"]
