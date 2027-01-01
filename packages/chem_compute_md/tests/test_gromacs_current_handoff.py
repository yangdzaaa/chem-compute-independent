"""Opt-in measured TRR and matching processed TOP, even with coordinate XTC."""

import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.gromacs_request_plan import _gromacs_run_plan
from chem_compute_md.project_engine import MdProjectEngine
from chem_compute_md.trr_current import current_inputs
from packages.chem_compute_md.tests.test_gromacs_pipeline_submit import request
from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import _project_collect
from packages.chem_compute_md.tests.test_trr_current import CELL, SPEED, TIMES, XYZ, _fixture

from chem_compute_md import gromacs_runtime


def _args(tmp_path):
    args = request(tmp_path, tmp_path / "replicas", collect_current=True)
    args.update(operation="collect", execute=True, execution_mode="assist", deffnm="current")
    args["pipeline"]["mdp"]["production"] = (
        "integrator=md\nnsteps=317\ndt=.002\ntcoupl=v-rescale\ncontinuation=yes\npcoupl=no\n"
        "ref-t=300\nnstxout-compressed=10\nnstxout=5\nnstvout=5\n"
    )
    return args


def test_pipeline_current_opt_in(tmp_path):
    args = _args(tmp_path)
    pipeline = args["pipeline"]
    legacy = pipeline.copy()
    legacy.pop("collect_current")
    default, blockers = _gromacs_run_plan(args | dict(pipeline=legacy), run_id="default")
    assert not blockers
    assert "r7_production.trr" not in default["artifact_names"]
    assert "r7_production.processed.top" not in default["artifact_names"]
    plan, blockers = _gromacs_run_plan(args, run_id="focused")
    assert not blockers
    assert plan["pipeline"]["interface_inputs"]["paths"] == ["r7_production.xtc"]
    assert plan["pipeline"]["interface_inputs"]["expected_last_step"] == 310
    assert {"r7_production.trr", "r7_production.processed.top", "r7_production.mdp"} <= set(
        plan["artifact_names"]
    )
    assert (
        "gromacs_current_artifacts_missing"
        in _gromacs_run_plan(args | dict(artifact_names=["r7_production.xtc"]), run_id="partial")[1]
    )
    prepared = MdProjectEngine(None).check(
        {"input.gro": b"input", "system.top": b"input"},
        dict(parameters=dict(gromacs_pipeline=pipeline), resources=args["resources"]),
    )
    assert prepared["current_plans"][0]["step_interval"] == 5
    assert prepared["current_plans"][0]["expected_last_step"] == 315
    # A velocity-only TRR may accompany an XTC; never identify the XTC as velocities.
    mdp = pipeline["mdp"]
    base = mdp["production"]
    mdp["production"] = base.replace("nstxout=5", "nstxout=0")
    assert not _gromacs_run_plan(args, run_id="velocity_only")[1]
    mdp["production"] = base.replace("nstxout-compressed=10", "nstxout-compressed=0")
    trr_plan, blockers = _gromacs_run_plan(args, run_id="trr_only")
    assert not blockers
    assert trr_plan["artifact_names"].count("r7_production.trr") == 1
    assert (
        trr_plan["pipeline"]["replicas"][0]["production_artifacts"].count("r7_production.trr") == 1
    )
    for old, new in (
        ("nstvout=5", "nstvout=0"),
        ("nstvout=5", "nstvout=10"),
        ("nstvout=5", "nstvout=5\nnstfout=2"),
        ("pcoupl=no", "pcoupl=C-rescale"),
        ("pcoupl=no", "pcoupl=no\nelectric-field-x=1 0 0 0"),
        ("pcoupl=no", "pcoupl=no\nfree-energy=yes"),
        ("317", "60"),
    ):
        mdp["production"] = base.replace(old, new)
        assert "gromacs_pipeline_invalid" in _gromacs_run_plan(args, run_id="rejected")[1]


def _ion_slab(tmp_path):
    _fixture(tmp_path)
    # Add a neutral stationary reference plane. It does not contribute to
    # the ion current, but resolves the two ions into distinct charge slabs.
    gro, topfile = tmp_path / "ions.gro", tmp_path / "ions.top"
    gro.write_text(
        gro.read_text()
        .replace("Ions\n2", "Ions\n3")
        .replace(" 2 2 2\n", "    3AU      AU    3   0.000   0.000   0.000\n 2 2 2\n")
    )
    topfile.write_text(
        topfile.read_text()
        .replace("[ atomtypes ]", "[ atomtypes ]\nAU 79 197 0.0 A 0.3 0.1")
        .replace(
            "[ system ]", "[ moleculetype ]\nAU 1\n[ atoms ]\n1 AU 1 AU AU 1 0 197\n[ system ]"
        )
        + "AU 1\n"
    )
    xyz = np.pad(XYZ.astype("f"), ((0, 0), (0, 1), (0, 0)))
    return xyz


def test_current_plan_script_manifest_to_conductivity(tmp_path, monkeypatch):
    xdr = pytest.importorskip("MDAnalysis.lib.formats.libmdaxdr")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    args = _args(tmp_path / "project")
    work = tmp_path / "project" / "replicas"
    work.mkdir(parents=True)
    xyz = _ion_slab(tmp_path)
    plan, blockers = _gromacs_run_plan(args, run_id="synthetic")
    assert not blockers
    for name in plan["artifact_names"]:
        (work / name).write_text(name + "\n")
    (work / "current.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")
    (work / "input.gro").write_bytes((tmp_path / "ions.gro").read_bytes())
    args["expected_input_identity"]["input.gro"]["sha256"] = hashlib.sha256(
        (work / "input.gro").read_bytes()
    ).hexdigest()
    for row in plan["pipeline"]["replicas"]:
        base = row["production_prefix"]
        (work / f"{base}.mdp").write_text(args["pipeline"]["mdp"]["production"])
        (work / f"{base}.processed.top").write_text(
            f"; {base}\n" + (tmp_path / "ions.top").read_text()
        )
        (work / f"{base}.gro").write_text((tmp_path / "ions.gro").read_text().replace("Ions", base))
        with xdr.TRRFile(str(work / f"{base}.trr"), "w") as writer:
            for i, v in enumerate(SPEED):
                writer.write(
                    xyz[i],
                    np.pad(v, ((0, 1), (0, 0))) * (1 if row["seed"] == 7 else 2),
                    None,
                    CELL,
                    5 * i,
                    TIMES[i],
                    0,
                    3,
                )
        with xdr.XTCFile(str(work / f"{base}.xtc"), "w") as writer:
            for i in range(0, len(SPEED), 2):
                writer.write(xyz[i], CELL, 5 * i, TIMES[i], 1000)
        # No scheduler or engine: execute just the generated production binding.
        # The actual check binds the processed TOP to its pre-mdrun receipt.
        script = row["bash"].splitlines()
        check = next(line for line in script if "CURRENT_INPUT_MISMATCH" in line)
        stamp = next(line for line in script if line.endswith(f" > {base}.sha256"))
        (work / "system.top").write_bytes((tmp_path / "ions.top").read_bytes())
        (work / f"r{row['seed']}_npt.gro").write_bytes((tmp_path / "ions.gro").read_bytes())
        for stage in ("em", "nvt"):
            prefix = f"r{row['seed']}_{stage}"
            for ext in ("tpr", "gro", "processed.top"):
                (work / f"{prefix}.{ext}").write_text(prefix)
            deck = args["pipeline"]["mdp"][stage].rstrip() + "\n"
            if stage == "nvt":
                deck += f"gen-seed = {row['seed']}\n"
            (work / f"{prefix}.mdp").write_text(deck)
            stamp_stage = next(line for line in script if line.endswith(f" > {prefix}.sha256"))
            subprocess.run(["bash", "-ec", stamp_stage], cwd=work, check=True)
        subprocess.run(["bash", "-ec", stamp], cwd=work, check=True)
        processed = work / f"{base}.processed.top"
        original = processed.read_bytes()
        processed.write_bytes(original + b"; changed\n")
        assert (
            subprocess.run(["bash", "-ec", check], cwd=work, capture_output=True).returncode == 67
        )
        processed.write_bytes(original)
        subprocess.run(["bash", "-ec", check], cwd=work, check=True)
        subprocess.run(["bash", "-ec", script[-1]], cwd=work, check=True)

    def isolated(**kwargs):
        command = shlex.split(kwargs["remote_command"])[-1]
        done = subprocess.run(
            ["bash", "-ec", command], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return dict(status="completed", stdout=done.stdout, stderr=done.stderr, exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", isolated)
    collected = chem_compute_call_tool(
        dict(server="md-engine", tool="md_engine_gromacs_run", arguments=args)
    )
    assert collected.get("result"), str(collected.get("error"))[:700]
    result = collected["result"]
    assert result["collection_performed"], result.get("blockers")
    project = _project_collect(args, work)
    assert project["status"] == "collected"
    assert project["current_exclusions"] == []
    assert project["replica_results"] == result["replica_results"]
    rows = project["replica_results"]
    assert [r["seed"] for r in rows] == [7, 9]
    first = rows[0]["trr_current"]
    assert first["paths"] == ["r7_production.trr"]
    assert first["topology"] == "r7_production.processed.top"
    assert first["coordinate"] == "r7_production.gro"
    assert first["expected_sha256"]["paths"] == [
        hashlib.sha256((work / "r7_production.trr").read_bytes()).hexdigest()
    ]
    profiles = project["charge_profile_inputs"]
    assert profiles == result["charge_profile_inputs"]
    assert [p["seed"] for p in profiles] == [7, 9]

    def profile(options):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_interface",
                arguments=options
                | dict(
                    project_root=str(work),
                    surface=[2],
                    carbon=[0],
                    nitrogen=[1],
                    edges_nm=[-0.9, 0, 0.9],
                    block_frames=4,
                    detail="density",
                    discard_ps=0,
                    stride=1,
                ),
            )
        )

    for item, row in zip(profiles, rows, strict=True):
        ref = item["charge_profile"]["processed_top"]
        current = row["trr_current"]
        assert ref["path"] == current["topology"]
        assert ref["coordinate_sha256"] != current["expected_sha256"]["coordinate"]
        assert item["paths"] == [f"r{row['seed']}_production.xtc"]
        observed = profile(item)
        assert observed["status"] == "ok", str(observed.get("error"))[:500]
        data = observed["result"]
        assert data["gromacs_binding"]["status"] == "verified"
        assert data["frames"] == 32
        assert data["charge_profile"]["cumulative_e_nm2"] == pytest.approx([0, -0.2, 0])
        wrong = dict(ref, coordinate_sha256=current["expected_sha256"]["coordinate"])
        assert "SHA-256 mismatch" in str(
            profile(item | dict(charge_profile=dict(processed_top=wrong)))
        )
    crossed_profile = profiles[0] | dict(charge_profile=profiles[1]["charge_profile"])
    assert "seed binding" in str(profile(crossed_profile))
    estimates = []
    for row in rows:
        payload = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_transport_properties",
                arguments=dict(
                    project_root=str(work),
                    method="green_kubo",
                    property="conductivity",
                    trr_current=row["trr_current"],
                    temperature_k=300,
                    max_lag=8,
                ),
            )
        )
        assert payload["status"] == "ok", str(payload)[:760]
        current = payload["result"]["current_source"]
        assert current["expected_files_verified"] and current["step_range"] == [0, 315]
        assert current["selected_rows"] == 64
        estimates.append(payload["result"]["estimate"])
    np.testing.assert_allclose(estimates[1], 4 * np.asarray(estimates[0]))

    def batch(**options):
        payload = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_transport_properties",
                arguments=dict(
                    project_root=str(work), method="green_kubo", property="conductivity", **options
                ),
            )
        )
        assert payload["status"] == "ok", str(payload)[:600]
        return payload["result"]

    common = dict(temperature_k=300, max_lag=8)
    # A distinct seed is not evidence of an independent parent trajectory.
    collection = dict(replica_results=rows)
    observed = batch(**common, trr_collection=collection)
    assert observed["replica_summary_status"] == "missing_trajectory_ref"
    assert observed["samples_appended"] == 128
    np.testing.assert_allclose([r["result"]["estimate"] for r in observed["replicas"]], estimates)
    declared = collection | dict(
        trajectory_refs={"7": "parent-a", "9": "parent-b"}, independent_replicas=True
    )
    repeated = declared | dict(replica_results=[rows[0], rows[1] | dict(trr_current=first)])
    assert batch(**common, trr_collection=repeated)["replica_summary_status"] == "reused_signal"
    paired = dict(paired_helfand=True, plateau_window_ps=[0.02, 0.06])
    combined = batch(
        **common,
        **paired,
        trr_collection=declared,
        execute=True,
        gk_report=dict(destination="review"),
        curve_page=dict(limit=0),
    )
    assert combined["replicas"][0]["result"]["lag_ps"] == []
    summary = combined["replica_summary"]
    # Conditional summary only; this synthetic factor-of-two check does not
    # establish physical independence of the two illustrative currents.
    expected = np.array([r["result"]["running_estimate"][2:7] for r in observed["replicas"]]).mean(
        axis=1
    )
    np.testing.assert_allclose(summary["mean"], expected.mean(axis=0))
    np.testing.assert_allclose(summary["sem"], abs(expected[1] - expected[0]) / 2)
    assert summary["plateau_lag_point_count"] == 5
    assert summary["paired_helfand"]["replica_count"] == 2
    for slug in ("gk-jx", "helfand-jx"):
        plot = json.loads((work / "review" / f"{slug}.plot.json").read_text())
        assert [d["label"] for d in plot["datasets"][:2]] == ["Run 1 (seed 7)", "Run 2 (seed 9)"]
    velocity = work / first["paths"][0]
    hidden = velocity.with_suffix(".offline")
    velocity.rename(hidden)
    try:
        replay = batch(
            **paired, gk_saved=combined["report"]["gk_saved"] | dict(independent_replicas=True)
        )
    finally:
        hidden.rename(velocity)
    assert replay["samples_appended"] == 0
    np.testing.assert_allclose(replay["replica_summary"]["mean"], summary["mean"])
    np.testing.assert_allclose(
        replay["replica_summary"]["paired_helfand"]["estimate"]["mean"],
        summary["paired_helfand"]["estimate"]["mean"],
    )

    for key in ("coordinate", "topology", "paths"):
        with pytest.raises(ValueError, match="SHA-256"):
            current_inputs(work.joinpath, first | {key: rows[1]["trr_current"][key]})
    with pytest.raises(ValueError, match="velocity TRR"):
        current_inputs(work.joinpath, first | dict(paths=["r7_production.xtc"]))
    changed = args["pipeline"]["mdp"]
    changed["production"] = changed["production"].replace("ref-t=300", "ref-t=330")
    assert (
        "gromacs_current_production_mdp_mismatch"
        in gromacs_runtime.md_engine_gromacs_run(args)["blockers"]
    )
    changed["production"] = changed["production"].replace("ref-t=330", "ref-t=300")
    # A copied topology with the same atom count, followed by a rewritten
    # output manifest, must still disagree with the original grompp input.
    top = work / "r7_production.processed.top"
    original_top = top.read_bytes()
    top.write_bytes((work / "r9_production.processed.top").read_bytes())
    manifest = plan["pipeline"]["replicas"][0]["bash"].splitlines()[-1]
    subprocess.run(["bash", "-ec", manifest], cwd=work, check=True)
    mixed = _project_collect(args, work)
    assert mixed["replica_results"] == rows[1:]
    assert mixed["charge_profile_inputs"] == profiles[1:]
    assert mixed["current_exclusions"] == [dict(seed=7, reason="unverified_production_inputs")]
    engine_mixed = gromacs_runtime.md_engine_gromacs_run(args)
    assert engine_mixed["current_exclusions"] == mixed["current_exclusions"]
    assert engine_mixed["charge_profile_inputs"] == profiles[1:]
    assert "trr_current" not in engine_mixed["replica_results"][0]
    assert engine_mixed["replica_results"][1] == rows[1]
    top.write_bytes(original_top)
    subprocess.run(["bash", "-ec", manifest], cwd=work, check=True)
    nvt = work / "r7_nvt.sha256"
    original = nvt.read_bytes()
    nvt.write_bytes((work / "r9_nvt.sha256").read_bytes())
    crossed = gromacs_runtime.md_engine_gromacs_run(args)
    assert crossed["current_exclusions"] == [
        dict(seed=7, reason="unverified_seed_or_production_mdp")
    ]
    assert "trr_current" not in crossed["replica_results"][0]
    assert crossed["replica_results"][1] == rows[1]
    nvt.write_bytes(original)
    (work / "r7_production.processed.top").write_bytes(b"different")
    failed = gromacs_runtime.md_engine_gromacs_run(args)
    assert "gromacs_production_artifact_mismatch" in failed["blockers"]
    assert all("trr_current" not in r for r in failed["replica_results"])
    partial = _project_collect(args, work)
    assert partial["replica_results"] == rows[1:]
    assert partial["current_exclusions"] == [dict(seed=7, reason="unverified_production_files")]


def test_existing_xtc_only_project_reuses_processed_top(tmp_path, monkeypatch):
    from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server
    from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import STUB

    md = pytest.importorskip("mdtraj")
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", "assist")
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    xyz = _ion_slab(tmp_path)
    for name, source in (("input.gro", "ions.gro"), ("system.top", "ions.top")):
        (root / name).write_bytes((tmp_path / source).read_bytes())
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")

    def invoke(action, **args):
        response = server.invoke_mcp_tool(
            "compute",
            f"chem_compute_project_{action}",
            tools,
            dict(task_id="layers", execute=True, **args),
        )
        assert response["call_status"] == "ok", str(response)[:600]
        return response["payload"]

    pipeline = request(root, root)["pipeline"]
    prepared = invoke(
        "prepare",
        input_path="input.gro",
        engine="md",
        backend="local",
        parameters=dict(gromacs_pipeline=pipeline),
        deffnm="water",
        task_family="gromacs_staged_pipeline",
        resources=dict(nodes=1, ntasks=1, partition="local", walltime="00:05:00", mem="256M"),
    )
    assert prepared["status"] == "prepared", str(prepared)[:700]
    work = Path(prepared["workdir"])
    args = request(root, work)
    args.update(operation="collect", execution_mode="assist", execute=True, deffnm="water")
    for name in args["expected_input_identity"]:
        args["expected_input_identity"][name]["sha256"] = hashlib.sha256(
            (work / name).read_bytes()
        ).hexdigest()
    plan, blockers = _gromacs_run_plan(args, run_id="existing")
    assert not blockers
    with md.open(str(tmp_path / "saved.xtc"), "w") as stream:
        steps = np.arange(0, 101, 10, dtype=np.int32)
        stream.write(xyz[:11], time=steps * 0.002, step=steps, box=np.tile(CELL, (11, 1, 1)))
    (tmp_path / "saved.xtc").rename(work / "saved.xtc")
    stub = STUB.replace('echo top > "$2"', '''(echo "; $seed"; cat system.top) > "$2"''').replace(
        "printf 'Finished mdrun", 'cp saved.xtc "$base.xtc"\n            printf \'Finished mdrun'
    )
    for row in plan["pipeline"]["replicas"]:
        subprocess.run(
            ["bash", "-ec", stub + f"seed={row['seed']}\n" + row["bash"]], cwd=work, check=True
        )
    (work / "water.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")
    assert not list(work.glob("*.trr"))
    assert "charge_profile_inputs" not in invoke("collect")
    requested = dict(collect_arguments=dict(collect_charge_profile=True))
    response = invoke("collect", **requested)
    assert response["status"] == "collected", str(response)[:500]
    profiles = response["charge_profile_inputs"]
    assert [p["seed"] for p in profiles] == [7, 9]

    def isolated(**kwargs):
        command = shlex.split(kwargs["remote_command"])[-1]
        done = subprocess.run(
            ["bash", "-ec", command], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return dict(status="completed", stdout=done.stdout, stderr=done.stderr, exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", isolated)
    args["pipeline"]["collect_charge_profile"] = True
    upgraded, blockers = _gromacs_run_plan(args, run_id="replay")
    assert not blockers
    assert upgraded["pipeline"]["replicas"][0]["bash"] == plan["pipeline"]["replicas"][0]["bash"]
    assert set(upgraded["artifact_names"]) - set(plan["artifact_names"]) == {
        "r7_production.processed.top",
        "r9_production.processed.top",
    }
    omitted = args | dict(artifact_names=plan["artifact_names"])
    assert "gromacs_charge_profile_top_missing" in _gromacs_run_plan(omitted, run_id="missing")[1]
    remote = server.invoke_mcp_tool(
        "compute",
        "chem_compute_call_tool",
        tools,
        dict(server="md-engine", tool="md_engine_gromacs_run", arguments=args),
    )["payload"]["result"]
    assert remote["charge_profile_inputs"] == profiles
    assert not any("trr_current" in r for r in remote["replica_results"])
    for item in profiles:
        payload = server.invoke_mcp_tool(
            "compute",
            "chem_compute_call_tool",
            tools,
            dict(
                server="md-analysis",
                tool="md_analysis_interface",
                arguments=item
                | dict(
                    project_root=str(work),
                    surface=[2],
                    carbon=[0],
                    nitrogen=[1],
                    edges_nm=[-0.9, 0, 0.9],
                    block_frames=4,
                    detail="density",
                    discard_ps=0,
                    stride=1,
                ),
            ),
        )["payload"]
        assert payload["status"] == "ok", str(payload.get("error"))[:500]
        assert payload["result"]["charge_profile"]["cumulative_e_nm2"] == pytest.approx(
            [0, -0.2, 0]
        )
    (work / "r7_production.processed.top").write_bytes(
        (work / "r9_production.processed.top").read_bytes()
    )
    changed = invoke("collect", **requested)
    assert changed["charge_profile_inputs"] == profiles[1:]
    assert changed["charge_profile_exclusions"] == [
        dict(seed=7, reason="unverified_production_topology")
    ]
    args["pipeline"]["mdp"]["production"] += "\nfree-energy=yes\n"
    assert "gromacs_pipeline_invalid" in _gromacs_run_plan(args, run_id="alchemy")[1]
