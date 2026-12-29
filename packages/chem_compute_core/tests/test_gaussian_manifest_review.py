"""Offline regression cases for the Gaussian manifest preview and batch filters."""

import hashlib
import importlib
import json

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    import_vasp_server,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from jsonschema import validate

INPUT = (
    "%chk=w.chk\n%mem=512MB\n%nprocshared=2\n# HF/STO-3G Opt\n\nWater\n\n0 1\n"
    "O 0.0 0.0 0.0\nH 0.0 0.0 0.97\nH 0.938 0.0 -0.244\n\n"
    "--Link1--\n%chk=w.chk\n%mem=512MB\n%nprocshared=2\n# HF/STO-3G Freq Geom=AllCheck Guess=Read\n\n"
)


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "water.gjf").write_text(INPUT)
    ticket = tmp_path / "ticket.yaml"
    ticket.write_text(
        "authorization_id: fixture\ntarget: cluster\nallowed_commands: [sinfo, squeue, sbatch, mkdir, scp]\n"
        "expires_at: 2099-01-01T00:00:00Z\n"
    )
    task = {"name": "water", "local_dir": ".", "remote_dir": "/isolated/water", "node": "gpu-02"}
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps({"tasks": [task]}))
    return dict(manifest_path=str(file), target="cluster", authorization_ticket_path=str(ticket),
                dry_run=True, canonical_molecule_ref="water", charge_spin_readiness_ref="singlet",
                charge_spin_readiness_status="PASS")


@pytest.fixture
def preview(manifest, monkeypatch):
    import_vasp_server()
    module = importlib.import_module("servers.gaussian_batch_tools")
    cluster = importlib.import_module("servers.remote_cluster")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOT", "/isolated")

    def run(*, nodes=None, queue=None, **options):
        def snapshot(value):
            def query(request):
                if value is None:
                    pytest.fail("unexpected remote snapshot requested")
                return value
            return query

        monkeypatch.setattr(cluster, "remote_node_status", snapshot(nodes))
        monkeypatch.setattr(cluster, "remote_slurm_queue", snapshot(queue))
        monkeypatch.setattr(module, "stage_and_submit_gaussian_manifest_task",
                            lambda **kwargs: pytest.fail("must not stage"))
        return module.remote_submit_gaussian_batch_from_manifest({**manifest, **options})

    return run


def test_authorization_failure_does_not_trigger_discovery(preview):
    result = preview(only_idle_nodes=True, avoid_nodes_with_running_jobs=True, authorization_ticket_path="")
    assert result["status"] == "BLOCK" and "authorization_ticket_required" in result["blockers"]


@pytest.mark.parametrize("idle,expected", [(0, "BLOCK"), (1, "BLOCK"), (2, "planned"), (None, "planned")])
def test_only_idle_preserves_unknown_separately_from_zero(preview, idle, expected):
    node = dict(node="gpu-02", cpus=4, effective_cpus=idle, schedulable_idle_cpus=idle)
    result = preview(only_idle_nodes=True, nodes=dict(status="ok", parse_status="valid", nodes=[node]))
    row, = result["submissions"]
    assert row["status"] == expected
    assert row["resource_contract"]["schedulable_idle_cpus"] == idle
    if expected == "BLOCK":
        assert "node_insufficient_schedulable_cpus" in row["blockers"] and not row["slurm_script"]
    elif idle is None:
        assert row["resource_contract"]["cpu_availability"] == "unverified"


@pytest.mark.parametrize("memory,expected", [(1, "BLOCK"), (512, "planned"), (None, "planned")])
def test_gaussian_idle_cpu_does_not_override_slurm_memory_limit(preview, memory, expected):
    node = dict(node="gpu-02", cpus=4, schedulable_idle_cpus=4, slurm_real_memory_mib=memory)
    result = preview(only_idle_nodes=True, nodes=dict(status="ok", parse_status="valid", nodes=[node]))
    row, = result["submissions"]
    assert row["status"] == expected
    assert row["resource_contract"]["slurm_real_memory_mib"] == memory
    if expected == "BLOCK":
        assert "node_memory_request_exceeds_real_memory" in row["blockers"]
        assert not row["slurm_script"]


def test_node_filter_uses_the_slurm_full_node_decoder(manifest, monkeypatch):
    import_vasp_server()
    module = importlib.import_module("servers.gaussian_batch_tools")
    cluster = importlib.import_module("servers.remote_cluster")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOT", "/isolated")

    def recorded(request, command, **kwargs):
        assert request["fixture_stdout"] and "sinfo" in command and kwargs["tool_id"] == "sinfo"
        return request["fixture_stdout"], {"status": "fixture", "exit_code": 0}

    monkeypatch.setattr(cluster, "remote_text_or_fixture", recorded)
    args = dict(**manifest, only_idle_nodes=True, fixture_node_stdout=(
        "gpu-01|idle|4|0/4/0/4|compute|none\ngpu-02|mixed|4|1/3/0/4|compute|none\n"
    ))
    assert module.discover_eligible_gaussian_nodes(args) == {"gpu-01"}
    result = module.remote_submit_gaussian_batch_from_manifest(args)
    assert result["eligible_nodes"] == ["gpu-01"]
    assert "node_not_idle_full_node" in result["blockers"]


@pytest.mark.parametrize("case", ["queue", "nodes", "bad_pattern", "unbound", "busy", "reason", "invalid_list"])
def test_unusable_filters_cannot_reach_staging(preview, tmp_path, case):
    queue = dict(status="ok", completeness="complete", jobs=[
        dict(state="RUNNING", name="busy", reason="gpu-[01-03],master"),
    ])
    options = dict(dry_run=False, queue=queue, avoid_nodes_with_running_jobs=True)
    if case == "nodes":
        options.update(only_idle_nodes=True, nodes=dict(status="parse_warning", parse_status="partial",
                                                       nodes=[{"node": "gpu-02"}]))
        blocker = "gaussian_node_snapshot_incomplete"
    elif case == "queue":
        queue.update(status="partial", completeness="partial", jobs=[])
        blocker = "gaussian_queue_snapshot_incomplete"
    elif case == "bad_pattern":
        options["avoid_job_name_regex"] = "["
        blocker = "invalid_avoid_job_name_regex"
    elif case in {"reason", "invalid_list"}:
        queue["jobs"][0]["reason"] = "(Resources)" if case == "reason" else "gpu-[01-02"
        blocker = "gaussian_queue_snapshot_incomplete"
    elif case == "unbound":
        file = tmp_path / "manifest.json"
        data = json.loads(file.read_text())
        data["tasks"][0].pop("node")
        file.write_text(json.dumps(data))
        blocker = "avoid_running_jobs_requires_explicit_node"
    else:
        blocker = "node_has_avoided_running_job"
    result = preview(**options)
    assert result["status"] == "BLOCK" and blocker in result["blockers"]
    assert result["submissions"][0]["submit_execution"] is None


def test_filtered_jobs_and_empty_queues_do_not_block(preview):
    queue = dict(status="ok", completeness="complete",
                 jobs=[dict(state="RUNNING", name="other", reason="gpu-02")])
    for q in (queue, dict(status="no_jobs", completeness="complete", jobs=[])):
        assert preview(queue=q, avoid_nodes_with_running_jobs=True, avoid_job_name_regex="^busy")["status"] == "ok"


@pytest.mark.parametrize(("change", "reason"), [
    (("%nprocshared=2", "%nprocshared=0"), "invalid_cpu_count"),
    (("Guess=Read", "Guess=Read\n%oldchk=old.chk"), "gaussian_external_checkpoint_requires_project_prepare"),
    (("--Link1--\n%chk=w.chk", "--Link1--\n%chk=other.chk"), "gaussian_link1_checkpoint_not_produced_by_previous_step"),
])
def test_input_and_inherited_resources_checked_in_every_step(preview, tmp_path, change, reason):
    path = tmp_path / "water.gjf"
    path.write_text(INPUT.replace(*change))
    result = preview()
    assert reason in result["blockers"]
    assert result["submissions"][0]["input_validation"] == "blocked"
    path.write_text("# HF/STO-3G\n\nWater\n\n0 1\nO 0.0 0 0\n\n")
    assert preview()["submissions"][0]["input_validation"] == "preview_only"
    assert preview(dry_run=False)["status"] == "BLOCK"


def test_limit_applies_before_duplicate_destination_review(preview, tmp_path):
    path = tmp_path / "manifest.json"
    water = json.loads(path.read_text())["tasks"][0]
    alias = {**water, "remote_dir": " /isolated/water/ "}
    path.write_text(json.dumps({"tasks": [water, alias]}))
    limited = preview(max_submissions=1)
    assert limited["status"] == "ok" and len(limited["submissions"]) == 1
    all_rows = preview(dry_run=False)
    assert "duplicate_manifest_workdir" in all_rows["blockers"]
    assert all(row["status"] == "BLOCK" and not row["slurm_script"] for row in all_rows["submissions"])


def test_manifest_selects_one_direct_regular_native_input(preview, tmp_path):
    path = tmp_path / "manifest.json"
    water = json.loads(path.read_text())["tasks"][0]
    path.write_text("{")
    assert preview()["blockers"] == ["invalid_manifest_tasks"]
    (tmp_path / "extra.com").write_text(INPUT)
    (tmp_path / "alias.gjf").symlink_to(tmp_path / "water.gjf")
    (tmp_path / "empty.gjf").touch()
    (tmp_path / "bad.com").write_bytes(b"\xff")
    for patch, reason in (
        ({}, "ambiguous_gaussian_input"),
        ({"local_dir": "absent"}, "missing_local_dir"),
        ({"input_file": "../water.gjf"}, "manifest_input_outside_task"),
        ({"input_file": "alias.gjf"}, "invalid_gaussian_input"),
        ({"input_file": "empty.gjf"}, "invalid_gaussian_input"),
        ({"input_file": "bad.com"}, "gaussian_input_not_utf8"),
        ({"input_file": "water.gjf", "pre_submit_review": "absent.txt"}, "missing_review"),
        ({"input_file": "water.gjf", "cpus": 2, "nprocshared": 4}, "link0_cpu_mismatch"),
        ({"input_file": "water.gjf", "mem": "0M"}, "invalid_memory"),
    ):
        path.write_text(json.dumps({"tasks": [{**water, **patch}]}))
        result = preview(dry_run=False)
        assert reason in result["blockers"]
        assert not result["submissions"][0]["slurm_script"]
    path.write_text(json.dumps({"tasks": [{**water, "input_file": "extra.com"}]}))
    checked, = preview()["submissions"]
    assert checked["input_validation"] == "checked" and set(checked["input_identity"]) == {"extra.com"}


def test_real_manifest_skill_previews_exact_link1_bytes_and_detects_revision_changes(tmp_path, manifest):
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_REMOTE_PROJECT_ROOT": "/isolated",
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        tool = "remote_submit_gaussian_batch_from_manifest"
        sample = skill_example("chem-gaussian-real-compute-runbook", tool, case="manifest_preview")
        sample["arguments"].update(manifest)
        assert "gaussian" in call_mcp_tool(server, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "gaussian", "tool": tool, "detail": "input",
        }, 3)["tools"][0]["inputSchema"]
        validate(sample["arguments"], schema)
        assert sample["arguments"]["dry_run"] and not sample["arguments"].get("only_idle_nodes")
        response = call_mcp_tool(server, "chem_compute_call_tool", sample, 4)["result"]
        row, = response["submissions"]
        assert row["status"] == "planned" and not row["job_id"]
        assert row["cpus"] == 2 and row["mem"] == "512MB"
        assert not response["can_promote_to_success"] and response["scheduler_completed"] is None
        digest = hashlib.sha256(INPUT.encode()).hexdigest()
        assert row["input_identity"]["water.gjf"]["sha256"] == digest
        assert row["input_validation"] == "checked"
        file = tmp_path / "manifest.json"
        data = json.loads(file.read_text())
        data["tasks"][0].update(input_sha256=digest)
        file.write_text(json.dumps(data))
        (tmp_path / "water.gjf").write_text(INPUT.replace("0.938", "0.930"))
        result = call_mcp_tool(server, "chem_compute_call_tool", sample, 5)["result"]
        assert "manifest_input_revision_mismatch" in result["blockers"]
        assert result["submissions"][0]["input_validation"] == "blocked"
        assert result["submissions"][0]["slurm_script"] == ""
        assert not list(tmp_path.glob("*.sbatch"))
    finally:
        server.stdin.close()
        server.wait(timeout=30)
