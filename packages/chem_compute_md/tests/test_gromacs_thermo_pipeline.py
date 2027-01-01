"""Production energy exports, bound and replayed per seed without remote execution."""

import csv
import json
import shlex
import subprocess
from pathlib import Path

import pytest
from chem_compute_md.gromacs_request_plan import _gromacs_run_plan
from chem_compute_md.project_engine import MdProjectEngine
from packages.chem_compute_md.tests.test_gromacs_pipeline_submit import request

from chem_compute_md import gromacs_runtime

TERMS = ["Temperature", "Pressure", "Density", "Volume"]

STUB = r"""
gmx() {
    local method=$1 file term end units i base
    shift
    while (( $# )); do
        case "$1" in
            -o) file=$2 ;;
            -pp) echo top > "$2" ;;
            -deffnm) base=$2 ;;
            -f) input=$2 ;;
        esac
        shift
    done
    case "$method" in
        grompp) echo tpr > "$file" ;;
        mdrun)
            for ext in cpt edr gro xtc; do echo "$base.$ext" > "$base.$ext"; done
            printf 'Finished mdrun\nMaximum force = 1\nStep Time\n100 0.2\n' > "$base.log" ;;
        energy)
            read -r term && read -r end
            [[ "$end" == 0 && "$input" == "r${seed}_production.edr" ]] || return 64
            case "$term" in
                Temperature) units=K ;;
                Pressure) units=bar ;;
                Density) units='kg/m^3' ;;
                Volume) units='nm^3' ;;
                *) return 64 ;;
            esac
            printf '@ xaxis label "Time (fs)"\n@ yaxis label "(%s)"\n@ s0 legend "%s"\n' "$units" "$term" > "$file"
            for ((i=0;i<=10;i++)); do echo "$((20*i)) $((seed+100+i))" >> "$file"; done ;;
    esac
}
"""


def test_production_thermo_collection(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_REMOTE_SSH_TARGET", "md-fixture")
    from mcp_router_call import chem_compute_call_tool

    work = tmp_path / "project" / "replicas"
    work.mkdir(parents=True)
    args = request(tmp_path, work)
    args.update(operation="collect", execute=True, execution_mode="assist", deffnm="heat")
    default, blockers = _gromacs_run_plan(args, run_id="default")
    assert not blockers and not any(s.endswith(".xvg") for s in default["artifact_names"])
    for rejected in ([], ["Density"] * 2, ["Temperature;"], "Pressure"):
        args["pipeline"]["collect_thermo"] = rejected
        assert "gromacs_pipeline_invalid" in _gromacs_run_plan(args, run_id="invalid")[1]
    args["pipeline"]["collect_thermo"] = TERMS
    args["pipeline"]["mdp"]["production"] += "\nnstenergy=10"
    plan, blockers = _gromacs_run_plan(args, run_id="heat")
    assert not blockers
    assert (
        "gromacs_thermo_artifacts_missing"
        in _gromacs_run_plan(args | dict(artifact_names=default["artifact_names"]), run_id="short")[
            1
        ]
    )
    inputs = {"input.gro": b"input\n", "system.top": b"input\n"}
    prepared = MdProjectEngine(None).check(
        inputs,
        dict(parameters=dict(gromacs_pipeline=args["pipeline"]), resources=args["resources"]),
    )
    assert prepared["thermo_plans"][0]["exports"]["Temperature"] == "r7_production.Temperature.xvg"
    for name, data in inputs.items():
        (work / name).write_bytes(data)
    for row in plan["pipeline"]["replicas"]:
        subprocess.run(
            ["bash", "-ec", STUB + f"seed={row['seed']}\n" + row["bash"]], cwd=work, check=True
        )
    (work / "heat.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")

    def isolated(**kwargs):
        assert kwargs["tool_id"] == "md-gromacs-collect"
        command = shlex.split(kwargs["remote_command"])[-1]
        done = subprocess.run(
            ["bash", "-ec", command], cwd=work, capture_output=True, text=True, check=True
        )
        return dict(status="completed", stdout=done.stdout, stderr=done.stderr, exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", isolated)
    response = chem_compute_call_tool(
        dict(server="md-engine", tool="md_engine_gromacs_run", arguments=args)
    )
    assert response["status"] == "ok", str(response)[:600]
    results = response["result"]["thermo_results"]
    native = _project_collect(args, work)
    assert native["status"] == "collected", str(native)[:640]
    assert native["thermo_results"] == results
    assert native["interface_inputs"] == response["result"]["interface_inputs"]
    assert native["files_written"] is False
    assert len(native["artifacts"]) == len(set(x["name"] for x in native["artifacts"]))
    assert [row["seed"] for row in results] == [7, 9]
    for row in results:
        assert row["status"] == "ok"
        for term in TERMS:
            source = row["thermo_inputs"][term]
            reply = chem_compute_call_tool(
                dict(
                    server="md-analysis",
                    tool="md_analysis_energy_table",
                    arguments=dict(path=str(work), **source),
                )
            )
            assert reply["status"] == "ok", str(reply)[:600]
            thermo = reply["result"]
            assert thermo["mean"] == pytest.approx(row["seed"] + 105)
            assert thermo["time_range_ps"] == [0, 0.2]
            assert thermo["column"] == term
            assert (
                thermo["gromacs_energy"][0]["source_edr_sha256"]
                == source["gromacs_energy"][0]["source_edr_sha256"]
            )

    def compare(members, **params):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_energy_table",
                arguments=dict(
                    path=str(work),
                    column="Temperature",
                    thermo_results=members,
                    production_start_ps=0.04,
                    **params,
                ),
            )
        )

    measured = compare(results, execute=True, thermo_report=dict(destination="temperatures"))
    assert measured["status"] == "ok", str(measured)[:800]
    comparison = measured["result"]
    assert comparison["complete"] and "mean" not in comparison
    assert [r["mean"] for r in comparison["gromacs_runs"]] == [113, 115]
    folder = work / "temperatures"
    graph = json.loads((folder / "thermo.plot.json").read_text())
    assert [d["label"] for d in graph["datasets"]] == ["Seed 7", "Seed 9"]
    assert graph["datasets"][0]["points"][0]["x"] == 0.04
    with (folder / "seed-9.csv").open() as f:
        log = list(csv.DictReader(f))
    assert len(log) == 11 and sum(r["selected"] == "True" for r in log) == 9
    assert compare([results[0], results[0]])["status"] == "error"
    reused = compare([results[0], dict(results[0], seed=10)])["result"]
    assert reused["gromacs_runs"][0]["shared_source_with"] == [10]
    without_temperature = dict(
        results[1], thermo_inputs={"Pressure": results[1]["thermo_inputs"]["Pressure"]}
    )
    absent = compare([results[0], without_temperature])["result"]
    assert not absent["complete"] and absent["excluded_seeds"][0]["reason"] == "missing_term"
    assert [r["seed"] for r in absent["gromacs_runs"]] == [7]
    replay = args | dict(pipeline=dict(args["pipeline"], resume={"7": "complete", "9": "complete"}))
    resumed, blockers = _gromacs_run_plan(replay, run_id="replay")
    assert not blockers
    for row in resumed["pipeline"]["replicas"]:
        assert "gmx energy" not in row["bash"]
        subprocess.run(["bash", "-ec", row["bash"]], cwd=work, check=True)

    # Even an intact EDR and its XVGs cannot repair conflicting seed evidence.
    receipt = work / "r9_nvt.sha256"
    original = receipt.read_bytes()
    receipt.write_bytes((work / "r7_nvt.sha256").read_bytes())
    crossed = gromacs_runtime.md_engine_gromacs_run(args)
    assert crossed["interface_exclusions"] == [
        dict(seed=9, reason="unverified_seed_or_production_mdp")
    ]
    assert crossed["thermo_results"][1]["status"] == "unavailable"
    assert "thermo_inputs" not in crossed["thermo_results"][1]
    assert _project_collect(args, work)["thermo_results"] == crossed["thermo_results"]
    assert crossed["thermo_results"][0] == results[0]
    checked = compare(crossed["thermo_results"])["result"]
    assert checked["excluded_seeds"][0]["reason"] == "unverified_seed_or_production_mdp"
    assert [row["seed"] for row in checked["gromacs_runs"]] == [7]
    receipt.write_bytes(original)

    # A failed seed may still have files: do not offer those as measured outputs.
    result_file = work / "heat.replicas.tsv"
    passed = result_file.read_text()
    result_file.write_text(passed.replace("9\t0", "9\t69"))
    interrupted = gromacs_runtime.md_engine_gromacs_run(args)
    assert interrupted["status"] == "BLOCK"
    assert interrupted["thermo_results"][0] == results[0]
    assert "thermo_inputs" not in interrupted["thermo_results"][1]
    result_file.write_text(passed)
    changed = dict(args["pipeline"]["mdp"])
    changed["production"] = changed["production"].replace("nstenergy=10", "nstenergy=20")
    mismatch = gromacs_runtime.md_engine_gromacs_run(
        args | dict(pipeline=dict(args["pipeline"], mdp=changed))
    )
    assert "gromacs_thermo_production_mdp_mismatch" in mismatch["blockers"]
    assert all("thermo_inputs" not in row for row in mismatch["thermo_results"])

    (work / "r9_production.edr").write_text("changed")
    invalid = gromacs_runtime.md_engine_gromacs_run(args)
    assert (
        invalid["status"] == "BLOCK"
        and "gromacs_production_artifact_mismatch" in invalid["blockers"]
    )
    assert "thermo_inputs" not in invalid["thermo_results"][1]
    (work / "r9_production.Pressure.xvg").unlink()
    partial = gromacs_runtime.md_engine_gromacs_run(args)
    assert partial["status"] == "BLOCK"
    remaining = compare(
        partial["thermo_results"], execute=True, thermo_report=dict(destination="partial")
    )["result"]
    assert not remaining["complete"] and remaining["excluded_seeds"][0]["seed"] == 9
    assert [r["mean"] for r in remaining["gromacs_runs"]] == [113]
    assert compare(partial["thermo_results"][1:])["status"] == "error"
    (work / "r7_production.Temperature.xvg").write_text("edited")
    assert compare(results)["status"] == "error"
    assert partial["thermo_results"][0] == results[0]
    assert partial["thermo_results"][1] == dict(
        seed=9, status="unavailable", missing_terms=["Pressure"]
    )

    # Re-open both full and partial archives after removal of raw pressure
    # and edits to temperature. No pooled mean, no filling the missing seed.
    def reopen(manifest):
        filename = "manifest.json" if manifest else "analysis.json"
        specs = [
            dict(
                label=key,
                path=f"{key}/{filename}",
                sha256=entry["report"]["manifest_sha256"]
                if manifest
                else entry["report"]["file_sha256"][filename],
            )
            for key, entry in (("temperatures", comparison), ("partial", remaining))
        ]
        opts = (
            dict(
                thermo_window_ps=[0, 0.08],
                thermo_window_origin="first_retained",
                execute=True,
                thermo_report=dict(destination="recut"),
            )
            if manifest
            else {}
        )
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_energy_table",
                arguments=dict(path=str(work), column="temperature_k", thermo_saved=specs, **opts),
            )
        )

    for manifest in (False, True):
        reply = reopen(manifest)
        assert reply["status"] == "ok", str(reply)[:500]
        saved = reply["result"]
        assert [s["seed"] for s in saved["series"]] == [7, 9, 7]
        assert [s["mean"] for s in saved["series"]] == (
            [111, 113, 111] if manifest else [113, 115, 113]
        )
        first, second = saved["conditions"]
        assert first["shared_source_with"] == ["partial"]
        assert second["excluded_seeds"][0]["seed"] == 9
        assert all(
            c["mean"] is None and c["replica_sem"] is None and c["difference_from_first"] is None
            for c in saved["conditions"]
        )
    assert (
        len(json.loads((work / "recut/thermo.plot.json").read_text())["datasets"][0]["points"]) == 3
    )


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_collect_binds_transferred_seed_trajectories(tmp_path, monkeypatch, suffix):
    import copy
    import hashlib

    import mdtraj as md
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_REMOTE_SSH_TARGET", "md-fixture")
    from mcp_router_call import chem_compute_call_tool

    work = tmp_path / "project" / "replicas"
    work.mkdir(parents=True)
    args = request(tmp_path, work)
    args.update(operation="collect", execute=True, execution_mode="assist", deffnm="motion")
    if suffix == "trr":
        mdp = args["pipeline"]["mdp"]
        mdp["production"] = mdp["production"].replace("nstxout-compressed", "nstxout")
    gro = work / "input.gro"
    gro.write_text(
        "Ions\n2\n    1NA      NA    1   1.995   0.100   0.500\n"
        "    2CL      CL    2   0.200   1.500   1.300\n 2 2 2\n"
    )
    (work / "system.top").write_text("input\n")
    args["expected_input_identity"]["input.gro"]["sha256"] = hashlib.sha256(
        gro.read_bytes()
    ).hexdigest()
    plan, blockers = _gromacs_run_plan(args, run_id="motion")
    assert not blockers
    for row in plan["pipeline"]["replicas"]:
        steps = np.arange(11) * 10
        positions = np.zeros((11, 2, 3))
        positions[:, 0, 0] = (1.90 + row["seed"] * steps * 0.0005) % 2
        positions[:, 1, 0] = 1
        fmt = md.formats.XTCTrajectoryFile if suffix == "xtc" else md.formats.TRRTrajectoryFile
        with fmt(str(work / f"mock.{suffix}"), "w") as writer:
            writer.write(
                positions,
                time=steps * 0.002,
                step=steps,
                box=np.tile(np.eye(3) * 2, (len(steps), 1, 1)),
            )
        stub = STUB.replace(
            "            printf 'Finished",
            f'            cp mock.{suffix} "$base.{suffix}"\n            printf \'Finished',
        )
        subprocess.run(["bash", "-ec", stub + row["bash"]], cwd=work, check=True)
    (work / "motion.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")

    def isolated(**kwargs):
        assert kwargs["tool_id"] == "md-gromacs-collect"
        done = subprocess.run(
            ["bash", "-ec", shlex.split(kwargs["remote_command"])[-1]],
            cwd=work,
            capture_output=True,
            text=True,
            check=True,
        )
        return dict(status="completed", stdout=done.stdout, stderr=done.stderr, exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", isolated)

    def collect():
        reply = chem_compute_call_tool(
            dict(server="md-engine", tool="md_engine_gromacs_run", arguments=args)
        )
        assert reply["status"] == "ok", str(reply)[:600]
        return reply["result"]

    result = collect()
    assert not result["interface_exclusions"], result["interface_exclusions"]
    project = _project_collect(args, work)
    assert project["status"] == "collected", str(project)[:640]
    assert project["interface_inputs"] == result["interface_inputs"]
    inputs = project["interface_inputs"]

    def analyze(**updates):
        payload = dict(
            project_root=str(work),
            detail="msd",
            discard_ps=0,
            stride=1,
            block_frames=5,
            msd_block_max_lag_frames=3,
            msd_directional=dict(mobile_atoms=[0]),
        )
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_interface",
                arguments=copy.deepcopy(inputs | payload | updates),
            )
        )

    measured = analyze()
    assert measured["status"] == "ok", str(measured)[:800]
    for run in measured["result"]["replicas"]:
        assert run["gromacs_binding"]["status"] == "verified"
        assert "openmm_binding" not in run
        np.testing.assert_allclose(
            run["block_msd"]["lab_msd_nm2"], (np.arange(1, 4) * run["seed"] * 0.005) ** 2, atol=1e-7
        )

    def shell(**updates):
        opts = dict(
            project_root=str(work),
            detail="rdf",
            discard_ps=0,
            stride=1,
            rdf_edges_nm=[0, 0.8, 1],
            rdf_sites=dict(
                reference=[0], neighbors=[1], coordination_cutoff_nm=0.8, neighbor_exchange=True
            ),
        )
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_interface",
                arguments=copy.deepcopy(inputs | opts | updates),
            )
        )

    inherited = shell()
    assert inherited["status"] == "ok", str(inherited)[:750]
    explicit = shell(sampling_tick_ps=0.02, max_interval_ps=0.02)
    for run, baseline in zip(
        inherited["result"]["replicas"], explicit["result"]["replicas"], strict=True
    ):
        assert run["gromacs_binding"]["status"] == "verified"
        assert run["sampling_tick_ps"] == 0.02
        assert run["observed_time_range_ps"] == [0, 0.2]
        assert run["rdf"] == baseline["rdf"]
        assert run["rdf"]["neighbor_exchange"]["intervals"] == 10
    assert shell(sampling_tick_ps=0.02)["status"] == "error"
    assert shell(sampling_tick_ps=0.01, max_interval_ps=0.01)["status"] == "error"
    assert shell(stride=2)["status"] == "error"
    assert shell(step_interval=20)["status"] == "error"
    unbound = dict(inputs["replicas"][0])
    del unbound["gromacs_binding"]
    assert analyze(replicas=[unbound])["status"] == "error"
    assert analyze(seed=8)["status"] == "error"
    assert analyze(step_clock=dict(inputs["step_clock"], dt_ps=0.003))["status"] == "error"
    a, b = [work / f"r{s}_production.{suffix}" for s in (7, 9)]
    original_a, original_b = a.read_bytes(), b.read_bytes()
    a.write_bytes(original_b)
    b.write_bytes(original_a)
    assert analyze()["status"] == "error"
    a.write_bytes(original_a)
    b.write_bytes(original_b)
    before = gro.read_bytes()
    gro.write_bytes(before.replace(b"Ions", b"Other"))
    assert analyze()["status"] == "error"
    gro.write_bytes(before)
    (work / "r7_nvt.sha256").write_bytes((work / "r9_nvt.sha256").read_bytes())
    partial = collect()
    assert partial["interface_exclusions"] == [
        dict(seed=7, reason="unverified_seed_or_production_mdp")
    ]
    assert partial["interface_inputs"]["seed"] == 9
    assert "replicas" not in partial["interface_inputs"]
    partial_project = _project_collect(args, work)
    assert partial_project["interface_exclusions"] == partial["interface_exclusions"]
    assert partial_project["interface_inputs"] == partial["interface_inputs"]
    (work / "r9_production.trajectory.sha256").unlink()
    old = _project_collect(args, work)
    assert old["status"] == "collected" and "interface_inputs" not in old
    assert [s["seed"] for s in old["interface_exclusions"]] == [7, 9]


def _project_collect(args, work):
    from project_host import native_application_result

    def reject(**kwargs):
        pytest.fail("local project collection must not access remote services")

    contents = {k: (work / k).read_bytes() for k in args["expected_input_identity"]}
    params = dict(gromacs_pipeline=args["pipeline"])
    checks = MdProjectEngine(None).check(
        contents, dict(parameters=params, resources=args["resources"])
    )
    prepared = dict(
        check=checks,
        engine_adapter_version=checks["engine_adapter_version"],
        input_identity=args["expected_input_identity"],
    )
    return native_application_result(
        "collect",
        dict(
            project_root=str(work.parent),
            task_id="verify",
            engine="md",
            backend="local",
            execute=True,
            workdir=str(work),
            parameters=params,
            execution_mode="assist",
            deffnm=args["deffnm"],
            _project_preparation_plan=prepared,
        ),
        executor=reject,
        transfer=reject,
    )


def test_native_project_reuses_checked_pipeline_by_task_id(tmp_path, monkeypatch):
    from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", "assist")
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    for name in ("input.gro", "system.top"):
        (root / name).write_bytes(b"input\n")
    pipeline = request(root, root, collect_thermo=["Temperature"])["pipeline"]
    pipeline["mdp"]["production"] += "\nnstenergy=10"
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")

    def invoke(action, **args):
        outcome = server.invoke_mcp_tool(
            "compute",
            f"chem_compute_project_{action}",
            tools,
            dict(task_id="native-pipeline", execute=True, **args),
        )
        assert outcome["call_status"] == "ok", str(outcome)[:600]
        return outcome["payload"]

    prepared = invoke(
        "prepare",
        input_path="input.gro",
        engine="md",
        backend="local",
        parameters=dict(gromacs_pipeline=pipeline),
        deffnm="heat",
        task_family="gromacs_staged_pipeline",
        resources=dict(nodes=1, ntasks=1, partition="local", walltime="00:05:00", mem="256M"),
    )
    assert prepared["status"] == "prepared", str(prepared)[:700]
    work = Path(prepared["workdir"])
    from chem_compute_md.stage_chain import stage_plan

    stages = stage_plan(
        {k: v for k, v in pipeline.items() if k not in ("coordinate", "topology")},
        "input.gro",
        "system.top",
    )
    for row in stages["replicas"]:
        subprocess.run(
            ["bash", "-ec", STUB + f"seed={row['seed']}\n" + row["bash"]], cwd=work, check=True
        )
    (work / "heat.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")
    response = invoke("collect")
    assert response["status"] == "collected", str(response)[:700]
    assert response.get("interface_inputs"), sorted(response)
    assert [r["status"] for r in response["thermo_results"]] == ["ok", "ok"]

    def read_temperature():
        payload = server.invoke_mcp_tool(
            "compute",
            "chem_compute_call_tool",
            tools,
            dict(
                server="md-analysis",
                tool="md_analysis_energy_table",
                arguments=dict(
                    path=response["workdir"],
                    thermo_results=response["thermo_results"],
                    column="Temperature",
                ),
            ),
        )
        return payload["payload"]

    analysis = read_temperature()
    assert analysis["status"] == "ok", str(analysis)[:500]
    assert [row["mean"] for row in analysis["result"]["gromacs_runs"]] == [112, 114]
    (work / "r9_production.Temperature.xvg").write_text("file replaced")
    assert read_temperature()["status"] == "error"


@pytest.mark.parametrize("failure", ["return 61", 'kill -TERM "$BASHPID"'])
def test_restore_thermo_without_restarting_production(tmp_path, monkeypatch, failure):
    """A stopped second export must neither publish partial data nor rerun its siblings."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_REMOTE_SSH_TARGET", "md-fixture")
    work = tmp_path / "project" / "runs"
    work.mkdir(parents=True)
    args = request(tmp_path, work, collect_thermo=["Pressure", "Temperature"])
    for name in args["expected_input_identity"]:
        (work / name).write_text("input\n")
    calls = work / "calls"
    trace = STUB.replace("mdrun)", "mdrun) echo mdrun:$base >> calls").replace(
        'case "$term" in', 'echo "$term:$seed" >> calls; case "$term" in'
    )
    broken = trace.replace(
        "Temperature) units=K", f'Temperature) echo incomplete > "$file"; {failure}'
    )

    def run(params, index, stub=trace):
        plan, blockers = _gromacs_run_plan(params, run_id="review")
        assert not blockers
        row = plan["pipeline"]["replicas"][index]
        return subprocess.run(
            ["bash", "-ec", stub + f"seed={row['seed']}\n" + row["bash"]],
            cwd=work,
            capture_output=True,
            text=True,
        )

    assert run(args, 0, broken).returncode != 0
    assert run(args, 1).returncode == 0
    stamp = work / "r7_production.trajectory.sha256"
    pressure = work / "r7_production.Pressure.xvg"
    temperature = work / "r7_production.Temperature.xvg"
    assert pressure.is_file() and not temperature.exists() and not stamp.exists()
    before = calls.read_text().splitlines()
    assert sum(line.startswith("mdrun:") for line in before) == 8
    retry = args | dict(
        deffnm="recover", pipeline=args["pipeline"] | dict(resume={"7": "thermo", "9": "complete"})
    )
    from mcp_router_call import chem_compute_call_tool

    preview = chem_compute_call_tool(
        dict(server="md-engine", tool="md_engine_gromacs_run", arguments=retry)
    )
    assert preview["status"] == "ok", str(preview)[:400]
    plan = preview["result"]
    assert plan["status"] == "planned" and not plan["submission_performed"]
    pending, finished = plan["plan"]["pipeline"]["replicas"]
    assert "gmx energy" in pending["bash"] and "gmx energy" not in finished["bash"]
    assert not any("gmx mdrun" in r["bash"] for r in (pending, finished))
    changed = retry | dict(
        pipeline=retry["pipeline"] | dict(collect_thermo=["Pressure", "Density"])
    )
    assert "THERMO_SOURCE_MISMATCH" in run(changed, 0).stderr
    for path, reason, code in [
        (work / "r7_production.xtc", "THERMO_SOURCE_MISMATCH", 67),
        (work / "r7_production.edr", "RESTART_MISMATCH", 1),
        (pressure, "THERMO_OUTPUT_MISMATCH", 67),
    ]:
        data = path.read_bytes()
        path.write_bytes(b"wrong bytes\n")
        failed = run(retry, 0)
        assert failed.returncode == code and reason in failed.stderr
        assert path.read_bytes() == b"wrong bytes\n" and not stamp.exists()
        path.write_bytes(data)
    assert calls.read_text().splitlines() == before

    def observed():
        return {
            p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in work.glob("r*") if p.is_file()
        }

    frozen = observed()
    assert run(retry, 1).returncode == 0
    assert observed() == frozen
    done = run(retry, 0)
    assert done.returncode == 0, done.stderr
    assert calls.read_text().splitlines() == [*before, "Temperature:7"]
    assert observed() == frozen | {
        p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in (temperature, stamp)
    }
    assert run(retry, 0).returncode == 66
    checked = retry | dict(
        pipeline=retry["pipeline"] | dict(resume={"7": "complete", "9": "complete"})
    )
    assert run(checked, 0).returncode == 0
    assert calls.read_text().splitlines() == [*before, "Temperature:7"]
    (work / "recover.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")
    collected = _project_collect(retry, work)
    assert collected["status"] == "collected", str(collected)[:400]
    for report in collected["thermo_results"]:
        assert report["status"] == "ok"
        assert set(report["thermo_inputs"]) == {"Pressure", "Temperature"}


def test_fixed_box_terms_block_launch_but_not_existing_job_inspection(tmp_path):
    args = request(tmp_path, tmp_path / "run", collect_thermo=["Temperature", "Density", "Volume"])
    pipe = args["pipeline"]
    mdp = pipe["mdp"]
    original = mdp["production"]
    fixed = original.replace("pcoupl=C-rescale\n", "")
    for box in ("", "\npcoupl=no\ndeform = 0 0 -0.0 0 0 0"):
        mdp["production"] = fixed + box
        result, blockers = _gromacs_run_plan(args, run_id="fixed")
        assert "gromacs_pipeline_invalid" in blockers
        assert (
            "production: fixed-box GROMACS EDR has no Density, Volume"
            in result["pipeline_diagnostic"]
        )
        inspect, blockers = _gromacs_run_plan(args | dict(operation="collect"), run_id="old")
        assert not blockers
        assert "r7_production.Density.xvg" in inspect["artifact_names"]
        names = MdProjectEngine(None).output_names(dict(parameters=dict(gromacs_pipeline=pipe)))
        assert "r7_production.Volume.xvg" in names

    for dynamic in (original, fixed + "\ndeform = 0 0 0 0 0 1e-5"):
        mdp["production"] = dynamic
        assert not _gromacs_run_plan(args, run_id="dynamic")[1]
    mdp["production"] = fixed
    pipe["collect_thermo"] = ["Temperature", "Pressure"]
    assert not _gromacs_run_plan(args, run_id="fixed")[1]
    pipe["equilibration"] = {"nvt": {"Density": [100, 1200, 5, 4]}}
    plan, blockers = _gromacs_run_plan(args, run_id="early")
    assert "gromacs_pipeline_invalid" in blockers
    assert "nvt: fixed-box GROMACS EDR has no Density" in plan["pipeline_diagnostic"]


def test_recover_legacy_fixed_box_without_rewriting_sources(tmp_path):
    args = request(tmp_path, tmp_path / "run", collect_thermo=TERMS)
    pipe = args["pipeline"]
    pipe["seeds"] = [7]
    pipe["mdp"]["production"] = pipe["mdp"]["production"].replace("pcoupl=C-rescale", "pcoupl=no")
    for name in args["expected_input_identity"]:
        (tmp_path / name).write_text("input\n")
    # Reproduce pre-fix pending data using the original inspection plan.
    legacy, _ = _gromacs_run_plan(args | dict(operation="collect"), run_id="old")
    script = legacy["pipeline"]["replicas"][0]["bash"]
    failed = STUB.replace("Density) units='kg/m^3'", "Density) return 61")
    assert (
        subprocess.run(["bash", "-ec", failed + "seed=7\n" + script], cwd=tmp_path).returncode == 61
    )

    def recovery(**changes):
        updated = pipe | dict(resume={"7": "thermo"}, fixed_box_omissions=["Volume", "Density"])
        return _gromacs_run_plan(args | dict(pipeline=updated | changes), run_id="retry")

    for change in [
        dict(resume={}),
        dict(resume={"7": "production"}),
        dict(seeds=[7, 9]),
        dict(fixed_box_omissions=["Density"]),
        dict(fixed_box_omissions=["Pressure", "Volume", "Density"]),
        dict(collect_thermo=["Density", "Volume"]),
        dict(mdp=pipe["mdp"] | dict(production=pipe["mdp"]["production"] + "\ndeform=0 0 1")),
    ]:
        assert "gromacs_pipeline_invalid" in recovery(**change)[1]

    def export(**changes):
        plan, blockers = recovery(**changes)
        assert not blockers
        replica = plan["pipeline"]["replicas"][0]
        assert replica["thermo_plan"]["fixed_box_omissions"] == ["Density", "Volume"]
        script = replica["bash"]
        assert "gmx mdrun" not in script and "gmx grompp" not in script
        return subprocess.run(
            ["bash", "-ec", failed + "seed=7\n" + script], cwd=tmp_path, capture_output=True
        )

    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}
    changed = export(collect_thermo=["Density", "Temperature", "Volume"])
    assert changed.returncode == 67 and b"THERMO_SOURCE_MISMATCH" in changed.stderr
    assert not list(tmp_path.glob("*.xvg"))
    result = export()
    assert result.returncode == 0, result.stderr
    assert all((p.stat().st_mtime_ns, p.read_bytes()) == value for p, value in before.items())
    assert {p.name for p in tmp_path.glob("*.xvg")} == {
        "r7_production.Pressure.xvg",
        "r7_production.Temperature.xvg",
    }
    receipt = (tmp_path / "r7_production.trajectory.sha256").read_text()
    assert all(
        f"r7_production.{suffix}" in receipt
        for suffix in ("edr", "xtc", "Pressure.xvg", "Temperature.xvg")
    )
    assert export().returncode == 66
