import hashlib
import os
import subprocess

from chem_compute_md.gromacs_commands import _gromacs_submit_command
from chem_compute_md.gromacs_request_plan import _gromacs_run_plan


def request(root, work, **options):
    dynamics = "integrator=md\nnsteps=100\ndt=.002\ntcoupl=v-rescale\n"
    pressure = dynamics + "pcoupl=C-rescale\ncontinuation=yes\n"
    return dict(
        operation="submit",
        remote_workdir=str(work),
        remote_root=str(root),
        pipeline=dict(
            coordinate="input.gro",
            topology="system.top",
            seeds=[7, 9],
            mdp=dict(
                em="integrator=steep\nemtol=100\nnsteps=50",
                nvt=dynamics + "gen-vel=yes",
                npt=pressure,
                production=pressure + "nstxout-compressed=10",
            ),
            **options,
        ),
        expected_input_identity={
            name: {"sha256": hashlib.sha256(b"input\n").hexdigest()}
            for name in ("input.gro", "system.top")
        },
        resources=dict(immediate=True, nodelist="cn9", partition="64cores", walltime="00:05:00"),
    )


def test_pipeline_submits_with_no_tpr_and_checks_hashes(tmp_path):
    work = tmp_path / "run"
    work.mkdir()
    params = request(work.parent, work)
    plan, blockers = _gromacs_run_plan(params, run_id="test")
    assert not blockers
    assert plan["pipeline"]["interface_inputs"]["expected_last_step"] == 100
    assert "r9_production.cpt" in plan["artifact_names"]
    for name in params["expected_input_identity"]:
        (work / name).write_text("input\n")
    fixture = tmp_path / "sbatch"
    fixture.write_text("#!/usr/bin/env bash\ncp -- \"${@: -1}\" staged.bash\nprintf '123\\n'\n")
    fixture.chmod(0o700)
    script = _gromacs_submit_command(plan)
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"}
    (work / "system.top").write_text("changed\n")
    status = subprocess.run(["bash", "-c", script], env=env, check=False, capture_output=True)
    assert status.returncode == 67
    assert not (work / "staged.bash").exists()
    (work / "system.top").write_text("input\n")
    ok = subprocess.run(["bash", "-c", script], env=env, check=True, capture_output=True)
    assert ok.stdout == b"JOB_ID=123\n"
    staged = work / "staged.bash"
    subprocess.run(["bash", "-n", str(staged)], check=True)
    content = staged.read_text()
    assert "#SBATCH --nodelist=cn9" in content
    assert "gmx grompp" in content
    assert "r9_production.tpr" in content
    dup = subprocess.run(["bash", "-c", script], env=env, check=False, capture_output=True)
    assert dup.returncode == 65


def test_source_stdio_pipeline(tmp_path):
    import asyncio
    import sys
    from pathlib import Path

    import numpy as np
    import pytest
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    from mcp import ClientSession, StdioServerParameters

    md = pytest.importorskip("mdtraj")
    root = Path(__file__).resolve().parents[3]

    async def invoke():
        server = StdioServerParameters(
            command=sys.executable,
            args=[str(root / "tools/mcp/chem_mcp_server.py")],
            env={
                "PYTHONPATH": os.pathsep.join(str(p) for p in (root / "packages").glob("*/src")),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_REMOTE_SSH_TARGET": "md-fixture",
            },
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(
                    server="md-engine",
                    detail="full",
                    tool="md_engine_gromacs_run",
                ),
            )
            assert "pipeline" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            args = request(tmp_path, tmp_path / "run", resume={"7": "complete", "9": "nvt"})
            response = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-engine",
                    tool="md_engine_gromacs_run",
                    arguments=args,
                ),
            )
            result = response.structuredContent["result"]
            assert result is not None, str(response.structuredContent.get("error"))
            assert result["status"] == "planned", response.structuredContent
            assert not result["submission_performed"]
            first, second = result["plan"]["pipeline"]["replicas"]
            assert "mdrun" not in first["bash"]
            assert "r7_production.trajectory.sha256" in first["bash"]
            assert "-cpi r9_nvt.cpt" in second["bash"]
            assert result["plan"]["pipeline"]["interface_inputs"]["paths"] == ["r7_production.xtc"]
            compact = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-engine",
                    tool="md_engine_gromacs_run",
                    arguments={**args, "response_detail": "summary"},
                ),
            )
            summary = compact.structuredContent["result"]
            assert len(str(summary)) < len(str(result)) / 2
            assert (
                summary["plan"]["pipeline"]["interface_inputs"]
                == result["plan"]["pipeline"]["interface_inputs"]
            )
            example = skill_example(
                "chem-md-real-compute-runbook", "md_system_preflight", case="gromacs_contiguous_trr"
            )
            discovered = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-engine", detail="full", tool="md_system_preflight"),
            )
            assert discovered.structuredContent["tools"][0]["inputSchema"]

            async def preflight():
                return (
                    await session.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-engine", tool="md_system_preflight", arguments=example),
                    )
                ).structuredContent["result"]

            mdps = example["parameters"]["gromacs_pipeline"]["mdp"]
            original = mdps["production"]
            mdps["production"] = original.replace("init-step=200", "init-step=190")
            broken = await preflight()
            assert broken["status"] == "BLOCK" and "must continue npt" in broken["diagnostic"]
            mdps["production"] = original.replace("nstxout=10", "nstxout=0")
            subset = await preflight()
            assert subset["status"] == "BLOCK" and "full-system" in subset["diagnostic"]
            mdps["production"] = original
            checked = await preflight()
            assert checked["status"] == "PASS"
            follow = checked["pipeline"]["interface_inputs"]
            assert follow["expected_last_step"] == 303
            assert follow["max_interval_ps"] == 0.02 and follow["sampling_tick_ps"] == 0.002
            assert "step_interval" not in follow
            assert follow["paths"] == ["r17_production.trr"]
            assert "test -s r17_production.trr" in checked["pipeline"]["replicas"][0]["bash"]
            topology = tmp_path / follow["topology"]
            topology.write_text(
                "fixture\n3\n    1ELE     AU    1   0.000   0.000   0.000\n"
                "    2MOL      C    2   0.100   0.100   0.100\n"
                "    3MOL      N    3   0.200   0.100   0.100\n 2 2 2\n"
            )
            trajectory = str(tmp_path / follow["paths"][0])
            steps = np.r_[np.arange(200, 301, 10), 303].astype(np.int32)
            with md.open(trajectory, "w") as sink:
                sink.write(
                    np.tile([[0, 0, 0], [0.1, 0.1, 0.1], [0.2, 0.1, 0.1]], (len(steps), 1, 1)),
                    time=steps * 0.002,
                    step=steps,
                    box=np.tile(2 * np.eye(3), (len(steps), 1, 1)),
                )
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", detail="full", tool="md_analysis_interface"),
            )
            assert schema.structuredContent["tools"][0]["inputSchema"]
            checked = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_interface",
                    arguments=follow
                    | dict(
                        paths=[trajectory],
                        topology=str(topology),
                        surface=[0],
                        carbon=[1],
                        nitrogen=[2],
                        discard_ps=0,
                        stride=1,
                        edges_nm=[0, 0.5],
                        block_frames=2,
                    ),
                ),
            )
            assert checked.structuredContent["result"]["time_ps"][-1] == pytest.approx(0.606)

    asyncio.run(invoke())


def test_pipeline_rejects_tpr_and_missing_hash(tmp_path):
    args = request(tmp_path, tmp_path / "run")
    args["tpr_path"] = "md.tpr"
    assert "gromacs_pipeline_invalid" in _gromacs_run_plan(args, run_id="test")[1]
    args.pop("tpr_path")
    args["expected_input_identity"].pop("system.top")
    assert "gromacs_pipeline_invalid" in _gromacs_run_plan(args, run_id="test")[1]


def test_reconcile_lost_submit_reply(tmp_path, monkeypatch):
    from chem_compute_md import gromacs_runtime

    def execute(**kwargs):
        assert kwargs["side_effect_level"] == "P3_remote_probe"
        assert "sbatch" not in kwargs["remote_command"]
        return {"status": "completed", "stdout": observation["stdout"]}

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", execute)
    args = dict(
        operation="reconcile",
        remote_root=str(tmp_path),
        remote_workdir=str(tmp_path / "run"),
        deffnm="pipeline",
    )
    observation = {}
    for stdout, state in (
        ("JOB_ID=102;unit\n", "receipt_found"),
        ("ATTEMPT_WITHOUT_RECEIPT\n", "attempt_uncertain"),
        ("", "receipt_absent"),
        ("JOB_ID=102\nJOB_ID=104\n", "attempt_uncertain"),
    ):
        observation["stdout"] = stdout
        result = gromacs_runtime.md_engine_gromacs_run(args)
        assert result["receipt_status"] == state
        assert result["retry_permitted"] is False


def test_plumed_requires_bound_single_replica_inputs(tmp_path):
    args = request(
        tmp_path,
        tmp_path / "run",
        plumed={"input_file": "plumed.dat", "outputs": ["COLVAR", "HILLS"]},
    )
    assert "gromacs_pipeline_invalid" in _gromacs_run_plan(args, run_id="test")[1]
    args["pipeline"]["seeds"] = [7]
    assert "gromacs_pipeline_invalid" in _gromacs_run_plan(args, run_id="test")[1]
    args["expected_input_identity"]["plumed.dat"] = {"sha256": "e" * 64}
    plan, blockers = _gromacs_run_plan(args, run_id="test")
    assert not blockers
    assert "COLVAR" in plan["artifact_names"]
    script = plan["pipeline"]["replicas"][0]["bash"]
    assert script.count("-plumed plumed.dat") == 1
    assert "sha256sum r7_production.xtc COLVAR HILLS" in script


def test_pipeline_collect_propagates_partial_replica(tmp_path, monkeypatch):
    from chem_compute_md import gromacs_runtime

    def execute(**kwargs):
        assert "REPLICA" in kwargs["remote_command"]
        return {"status": "completed", "stdout": "REPLICA 7 0\nREPLICA 9 70\n"}

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", execute)
    args = request(tmp_path, tmp_path / "run")
    args.update(operation="collect", execute=True, execution_mode="assist")
    result = gromacs_runtime.md_engine_gromacs_run(args)
    assert not result["collection_performed"]
    assert result["replica_results"] == [{"seed": 7, "exit_code": 0}, {"seed": 9, "exit_code": 70}]
    assert "gromacs_pipeline_not_complete" in result["blockers"]


def test_project_preparation_binds_protocol_parameters(tmp_path):
    from chem_compute_md.project_engine import MdProjectEngine

    args = request(tmp_path, tmp_path / "run")
    args["project_root"] = str(tmp_path)
    args["parameters"] = {"gromacs_pipeline": args.pop("pipeline")}
    args["resources"].update(nodes=1, ntasks=1, mem="256M")

    class Runtime:
        def prepare(self, arguments, sources, check):
            return check({name: path.read_bytes() for name, path in sources.items()}, arguments)

        def check_prepared(self, arguments):
            return None, {"preparation_plan": {"check": checked}}

    for name in ("input.gro", "system.top"):
        (tmp_path / name).write_text("sample inputs")
    project = MdProjectEngine(Runtime())
    checked = project.call("prepare", args)
    assert checked["can_submit"]
    assert checked["analysis_inputs"]["expected_last_step"] == 100
    args["parameters"]["gromacs_pipeline"]["seeds"] = [15]
    assert project.call("submit", args)["blockers"] == ["gromacs_pipeline_changed_check_stale"]
