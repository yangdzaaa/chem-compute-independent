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
    params["resources"]["exclusive"] = True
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
    assert content.count("#SBATCH --exclusive\n") == 1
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
            assert follow["expected_last_step"] == 300
            assert checked["pipeline"]["stage_timing"]["production"]["end_step"] == 303
            assert follow["step_interval"] == 10
            assert checked["pipeline"]["alchemical_output"]["state_index"] == 1
            assert checked["pipeline"]["production_max_hours"] == 0.5
            assert " -maxh 0.5" in checked["pipeline"]["replicas"][0]["bash"]
            assert checked["pipeline"]["replicas"][0]["dhdl_path"] == "r17_production.dhdl.xvg"
            assert follow["step_clock"] == dict(
                first_step=200, dt_ps=0.002, origin_ps=0, max_step_gap=10
            )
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

            def write(trajectory, frame_steps, times):
                coordinates = [[0, 0, 0], [0.1, 0.1, 0.1], [0.2, 0.1, 0.1]]
                box = [[2, 0, 0], [0.4, 2, 0], [0.2, 0.3, 2]]
                cells = np.tile(box, (len(times), 1, 1))
                cells[:, 2, 2] += times
                with md.open(trajectory, "w") as sink:
                    sink.write(
                        np.tile(coordinates, (len(times), 1, 1)),
                        time=times,
                        step=frame_steps,
                        box=cells,
                    )

            write(trajectory, steps, steps * 0.002)
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", detail="full", tool="md_analysis_interface"),
            )
            assert schema.structuredContent["tools"][0]["inputSchema"]
            analysis = follow | dict(
                paths=[trajectory],
                topology=str(topology),
                surface=[0],
                carbon=[1],
                nitrogen=[2],
                discard_ps=0,
                stride=1,
                edges_nm=[0, 0.5],
                block_frames=2,
            )

            async def analyze(args, status="ok"):
                reply = (
                    await session.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool="md_analysis_interface", arguments=args),
                    )
                ).structuredContent
                assert reply["status"] == status, reply.get("error") or reply
                return reply["result"] if status == "ok" else str(reply["error"])

            assert "missing saved frame" in await analyze(analysis, "error")
            write(trajectory, steps[1:-1], steps[1:-1] * 0.002)
            assert "first integrator step" in await analyze(analysis, "error")
            write(trajectory, steps[:-1], steps[:-1] * 0.002)
            assert (await analyze(analysis | dict(block_frames=1)))["time_ps"][-1] == pytest.approx(0.600)
            # A separately verified file with an off-grid terminal record
            # requires an explicit variable-cadence handoff.
            write(trajectory, steps, steps * 0.002)
            analysis.pop("step_interval")
            analysis.update(expected_last_step=303, sampling_tick_ps=0.002, max_interval_ps=0.02)
            checked = await analyze(analysis)
            assert checked["time_ps"][-1] == pytest.approx(0.606)
            assert checked["validated_step_clock"] == follow["step_clock"]
            first_part = str(tmp_path / "production-head.xtc")
            second_part = str(tmp_path / "production-tail.trr")
            write(first_part, steps[:8], steps[:8] * 0.002)
            wrong_steps = steps[6:].copy()
            wrong_steps[2] += 1
            write(second_part, wrong_steps, steps[6:] * 0.002)
            args = analysis | dict(detail="density", growing=True, paths=[first_part])
            args.pop("expected_last_step")
            prefix = await analyze(args)
            replay = args | dict(
                paths=[first_part, second_part],
                resume_state=prefix["resume_state"],
                expected_last_step=303,
                extract=[11, 0],
            )
            assert "integrator step clock" in await analyze(replay, "error")
            write(second_part, steps[6:], steps[6:] * 0.002)
            recovered = await analyze(replay)
            assert recovered["new_frames"] == 4
            assert recovered["duplicates_removed"] == 2
            assert [row["step"] for row in recovered["indexed_snapshots"]] == [303, 200]
            assert recovered["recovery"]["reused_selected_frames"] == 8
            assert recovered["C"]["mol_L"] == pytest.approx(checked["C"]["mol_L"])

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
        ("JOB_ID=102broken\n", "attempt_uncertain"),
        ("OLD_JOB_ID=102\n", "attempt_uncertain"),
    ):
        observation["stdout"] = stdout
        result = gromacs_runtime.md_engine_gromacs_run(args)
        assert result["receipt_status"] == state
        assert result["retry_permitted"] is False


def test_standalone_tpr_receipt_matches_launch_name_and_is_complete(tmp_path, monkeypatch):
    import shlex

    from chem_compute_md.gromacs_output_observation import _parse_job_id

    from chem_compute_md import gromacs_runtime

    assert _parse_job_id("JOB_ID=42\nJOB_ID=43\n") is None
    assert _parse_job_id("module loaded\nJOB_ID=42;cluster-a\n") == "42"

    work = tmp_path / "one"
    lock = work / ".chem-compute-gromacs-submit.lock"
    lock.mkdir(parents=True)
    args = dict(remote_root=str(tmp_path), remote_workdir=str(work), operation="reconcile",
                deffnm="sample", tpr_path="sample.tpr")

    def execute(**kwargs):
        script = shlex.split(kwargs["remote_command"])[-1]
        result = subprocess.run(["bash", "-c", script], cwd=tmp_path, text=True, capture_output=True)
        return dict(status="completed" if not result.returncode else "failed",
                    stdout=result.stdout, stderr=result.stderr, exit_code=result.returncode)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", execute)
    receipt = lock / "job-id"
    for damaged in ("", "42", "42\n43\n", "42\n43", "42;bad cluster\n"):
        receipt.write_text(damaged)
        result = gromacs_runtime.md_engine_gromacs_run(args)
        assert result["receipt_status"] == "attempt_uncertain", result
        assert result["job_id"] is None and not result["retry_permitted"]
    receipt.write_text("42;cluster-a\n")
    assert gromacs_runtime.md_engine_gromacs_run(args)["job_id"] == "42"
    (lock / "deffnm").write_text("sample\n")
    assert gromacs_runtime.md_engine_gromacs_run(args)["job_id"] == "42"
    mismatch = gromacs_runtime.md_engine_gromacs_run(args | dict(deffnm="other"))
    assert mismatch["job_id"] is None and mismatch["receipt_status"] == "attempt_uncertain"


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


def test_collect_checks_every_digest_and_stops_on_missing_directory(tmp_path, monkeypatch):
    import shlex

    from chem_compute_md import gromacs_runtime

    work = tmp_path / "run"
    names = ["nvt.log", "nvt.xtc"]
    args = dict(
        remote_root=str(tmp_path), remote_workdir=str(work),
        operation="collect", tpr_path="nvt.tpr", execute=True, artifact_names=names,
        execution_mode="assist",
    )
    (tmp_path / "nvt.log").write_text("wrong folder")

    def execute(**kwargs):
        script = shlex.split(kwargs["remote_command"])[-1]
        result = subprocess.run(
            ["bash", "-c", script], cwd=tmp_path, text=True, capture_output=True, check=False
        )
        return dict(
            status="completed" if not result.returncode else "failed",
            stdout=result.stdout, stderr=result.stderr, exit_code=result.returncode,
        )

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", execute)
    missing = gromacs_runtime.md_engine_gromacs_run(args)
    assert not missing["collection_performed"]
    assert not missing["artifact_manifest"]["present"]
    work.mkdir()
    (work / "nvt.log").write_text("actual log")
    (work / "nvt.xtc").symlink_to(tmp_path / "nvt.log")
    linked = gromacs_runtime.md_engine_gromacs_run(args)
    assert linked["artifact_manifest"]["missing"] == ["nvt.xtc"]
    (work / "nvt.xtc").unlink()
    (work / "nvt.xtc").write_bytes(b"test trajectory")
    complete = gromacs_runtime.md_engine_gromacs_run(args)
    assert complete["collection_performed"]
    rows = complete["artifact_manifest"]["present"]
    assert [row["name"] for row in rows] == names
    assert [row["remote_sha256"] for row in rows] == [
        hashlib.sha256((work / name).read_bytes()).hexdigest() for name in names
    ]
    for damaged in (
        "", "invalid  nvt.log", f"{'a' * 64}  nvt.log",
        complete["artifact_manifest"]["stdout"] + f"{'f' * 64}  nvt.log\n",
    ):
        monkeypatch.setattr(gromacs_runtime, "run_remote_process",
                            lambda stdout=damaged, **kwargs: dict(status="completed", stdout=stdout))
        result = gromacs_runtime.md_engine_gromacs_run(args)
        assert not result["collection_performed"]
        assert "gromacs_artifact_manifest_incomplete" in result["blockers"]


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


def test_pipeline_replay_and_collection_bind_the_final_gro_to_its_own_seed(tmp_path, monkeypatch):
    import shlex

    from chem_compute_md import gromacs_runtime

    work = tmp_path / "replicas"
    work.mkdir()
    args = request(tmp_path, work)
    args.update(operation="collect", execute=True, execution_mode="assist", deffnm="chain")
    plan, blockers = _gromacs_run_plan(args, run_id="fresh")
    assert not blockers
    for name in plan["artifact_names"]:
        (work / name).write_text(name + "\n")
    (work / "chain.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")
    for row in plan["pipeline"]["replicas"]:
        prefix = row["production_prefix"]
        assert row["production_artifacts"] == [prefix + ".xtc", prefix + ".gro"]
        # Execute the generated checksum step against isolated production outputs.
        command = row["bash"].splitlines()[-1]
        subprocess.run(["bash", "-ec", command], cwd=work, check=True)

    def execute(**kwargs):
        command = shlex.split(kwargs["remote_command"])[-1]
        done = subprocess.run(["bash", "-c", command], cwd=tmp_path, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return dict(status="completed", stdout=done.stdout, stderr=done.stderr, exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", execute)

    def collect(**options):
        return gromacs_runtime.md_engine_gromacs_run(args | options)

    replay = request(tmp_path, work, resume={"7": "complete"})
    checked, blockers = _gromacs_run_plan(replay, run_id="reuse")
    assert not blockers
    script = checked["pipeline"]["replicas"][0]["bash"]
    checksum = script.splitlines()[-1]

    def verify(exit_code):
        result = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", checksum], cwd=work, capture_output=True
        )
        assert result.returncode == exit_code
        if exit_code:
            assert b"PRODUCTION_ARTIFACT_MISMATCH" in result.stderr

    assert collect()["collection_performed"]
    verify(0)
    final = work / "r7_production.gro"
    original = final.read_bytes()
    final.write_bytes((work / "r9_production.gro").read_bytes())
    verify(67)
    failed = collect()
    assert not failed["collection_performed"]
    assert "gromacs_production_artifact_mismatch" in failed["blockers"]
    final.write_bytes(original)
    verify(0)
    assert collect()["collection_performed"]
    manifest = work / "r7_production.trajectory.sha256"
    manifest.write_text(manifest.read_text().splitlines()[0] + "\n")
    verify(67)
    assert not collect()["collection_performed"]
    assert collect(artifact_names=["r7_production.xtc"])["collection_performed"]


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


def test_reserved_gromacs_inputs_fail_before_em(tmp_path):
    args = request(tmp_path, tmp_path / "work")
    for key, filename in (
        ("coordinate", "r7_production.gro"),
        ("topology", "r9_production.processed.top"),
    ):
        fields = dict(args["pipeline"], **{key: filename})
        old = args["pipeline"][key]
        digests = dict(args["expected_input_identity"])
        digests[filename] = digests.pop(old)
        plan, blockers = _gromacs_run_plan(
            args | dict(pipeline=fields, expected_input_identity=digests), run_id="restart"
        )
        assert "gromacs_pipeline_invalid" in blockers
        assert filename in plan["pipeline_diagnostic"]
        assert "rename" in plan["pipeline_diagnostic"]
        fields["seeds"] = [17]
        assert not _gromacs_run_plan(
            args | dict(pipeline=fields, expected_input_identity=digests), run_id="distinct"
        )[1]
