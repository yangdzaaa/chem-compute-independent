import subprocess

import pytest
from chem_compute_md.gromacs_runtime import md_system_preflight


def plan(**options):
    mdp = "integrator=md\nnsteps=100\ndt=.002\ntcoupl=v-rescale\n"
    pressure = mdp + "pcoupl=C-rescale\ncontinuation=yes\ngen-vel=no\n"
    params = dict(
        em="integrator=steep\nemtol=100\nnsteps=500",
        nvt=mdp + "gen-vel=yes\npcoupl=no",
        npt=pressure,
        production=pressure + "nstxout-compressed=10\n",
    )
    refs = dict(
        system_asset_ref="cell",
        topology_ref="system.top",
        coordinate_ref="input.gro",
        force_field_ref="ff",
        backend_profile_ref="gmx",
        box_ref="box",
    )
    return md_system_preflight(
        dict(**refs, parameters={"gromacs_pipeline": {"mdp": params, "seeds": [7, 11], **options}})
    )


def test_independent_resume():
    pipeline = plan(resume={"7": "production", "11": "npt"})["pipeline"]
    first, second = pipeline["replicas"]
    assert "-cpi r7_production.cpt" in first["bash"]
    assert "-cpi r11_npt.cpt" in second["bash"]
    assert "r7_nvt.mdp" in first["bash"]
    assert plan(resume={"999": "npt"})["status"] == "BLOCK"


def test_segmented_production_stop_and_resume_rechecks(tmp_path):
    for value in (0, -1, True, float("inf"), "0.02"):
        assert plan(production_max_hours=value)["status"] == "BLOCK"
    checks = {"npt": {"Temperature": [200, 400, 30, 20]}}
    options = dict(resume={"7": "production", "11": "complete"}, equilibration=checks)
    result = plan(production_max_hours=0.02, **options)["pipeline"]
    first, second = (x["bash"] for x in result["replicas"])
    assert first.count("-maxh 0.02") == 1
    assert "-cpi r7_production.cpt -append" in first
    assert first.index("INCOMPLETE_STAGE") < first.index("test -s r7_production.gro")
    assert "-maxh" not in second
    for seed, script in zip((7, 11), (first, second), strict=True):
        assert f"grep -qx 'npt:checks_passed' r{seed}_stages.log" in script
        assert f"gmx energy -f r{seed}_npt.edr" in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True, cwd=tmp_path)
    assert "-maxh" not in plan()["pipeline"]["replicas"][0]["bash"]


def test_fixed_state_dhdl_is_bound_to_each_seed_and_restart():
    from chem_compute_md.stage_chain import stage_plan

    mdp = "integrator=md\nnsteps=100\ndt=.002\ntcoupl=v-rescale\n"
    pressure = mdp + "pcoupl=C-rescale\ncontinuation=yes\ngen-vel=no\n"
    production = (
        pressure + "nstxout-compressed=10\nfree-energy=yes\ninit-lambda-state=1\n"
        "fep-lambdas=0 0.5 1\ncoul-lambdas=0 0.2 1\ncalc-lambda-neighbors=-1\nnstdhdl=10\n"
    )
    options = dict(
        mdp={
            "em": "integrator=steep\nemtol=100\nnsteps=500",
            "nvt": mdp + "gen-vel=yes\npcoupl=no",
            "npt": pressure,
            "production": production,
        },
        seeds=[7, 11],
        resume={"7": "production"},
    )
    result = stage_plan(options, "input.gro", "system.top")
    assert result["alchemical_output"]["state_index"] == 1
    assert result["alchemical_output"]["calc_lambda_neighbors"] == -1
    first, second = result["replicas"]
    assert first["dhdl_path"] == "r7_production.dhdl.xvg"
    assert second["dhdl_path"] == "r11_production.dhdl.xvg"
    assert "-dhdl r7_production.dhdl.xvg -cpi r7_production.cpt -append" in first["bash"]
    assert "sha256sum r7_production.xtc r7_production.dhdl.xvg" in first["bash"]
    assert "-dhdl r11_production.dhdl.xvg" in second["bash"]
    with pytest.raises(ValueError, match="contain init-lambda-state"):
        stage_plan(
            options | {"mdp": options["mdp"] | {"production": production.replace("state=1", "state=3")}},
            "input.gro", "system.top",
        )


@pytest.mark.parametrize("comm_mode", ["none", "no"])
def test_grompp_warning_trigger_is_rejected_before_submission(comm_mode):
    from chem_compute_md.stage_chain import stage_plan

    dynamics = (
        "integrator=md\nnsteps=100\ndt=.002\ntcoupl=v-rescale\n"
        f"comm-mode={comm_mode}"
    )
    with pytest.raises(ValueError, match="comm-mode"):
        stage_plan(
            {
                "mdp": {
                    "em": "integrator=steep\nemtol=100\nnsteps=10",
                    "nvt": dynamics + "\ngen-vel=yes\npcoupl=no",
                    "npt": dynamics + "\npcoupl=C-rescale\ncontinuation=yes\ngen-vel=no",
                    "production": dynamics
                    + "\npcoupl=C-rescale\ncontinuation=yes\ngen-vel=no\nnstxout-compressed=10",
                },
                "seeds": [7],
            },
            "input.gro",
            "system.top",
        )


def test_grompp_berendsen_warning_is_rejected_before_submission():
    from chem_compute_md.stage_chain import stage_plan

    dynamics = "integrator=md\nnsteps=100\ndt=.002\ntcoupl=v-rescale\n"
    with pytest.raises(ValueError, match="Berendsen"):
        stage_plan(
            {
                "mdp": {
                    "em": "integrator=steep\nemtol=100\nnsteps=10",
                    "nvt": dynamics + "gen-vel=yes\npcoupl=no",
                    "npt": dynamics
                    + "pcoupl=Berendsen\ncontinuation=yes\ngen-vel=no",
                    "production": dynamics
                    + "pcoupl=C-rescale\ncontinuation=yes\ngen-vel=no\nnstxout-compressed=10",
                },
                "seeds": [7],
            },
            "input.gro",
            "system.top",
        )


def test_production_resume_preserves_and_appends_existing_dhdl():
    from chem_compute_md.stage_chain import stage_plan

    common = "integrator=md\nnsteps=20\ndt=.002\ntcoupl=v-rescale\n"
    production = (
        common
        + "pcoupl=C-rescale\ncontinuation=yes\ngen-vel=no\n"
        + "nstxout-compressed=10\nfree-energy=yes\ninit-lambda-state=1\n"
        + "fep-lambdas=0 0.5 1\ncalc-lambda-neighbors=-1\nnstdhdl=10\n"
    )
    result = stage_plan(
        {
            "mdp": {
                "em": "integrator=steep\nemtol=100\nnsteps=10",
                "nvt": common + "gen-vel=yes\npcoupl=no",
                "npt": common + "pcoupl=C-rescale\ncontinuation=yes\ngen-vel=no",
                "production": production,
            },
            "seeds": [17],
            "resume": "production",
        },
        "input.gro",
        "system.top",
    )
    script = result["replicas"][0]["bash"]
    assert "test -s r17_production.dhdl.xvg" in script
    assert "dhdl_bytes_before=$(wc -c < r17_production.dhdl.xvg)" in script
    assert "-cpi r17_production.cpt -append" in script
    assert "dhdl_bytes_after=$(wc -c < r17_production.dhdl.xvg)" in script
    assert "DHDL_TRUNCATED_ON_RESUME" in script


@pytest.mark.parametrize("option", ["nstxout", "nstxout-compressed"])
def test_output_schedule_uses_absolute_steps_for_both_formats(option):
    from chem_compute_md.stage_chain import _trajectory

    _, _, layout = _trajectory(
        {option: "10", "tinit": "1.5"},
        dict(start_step=84, end_step=128, dt_ps=0.001),
    )
    assert layout == dict(
        step_interval=10,
        expected_last_step=120,
        step_clock=dict(first_step=90, origin_ps=1.5, max_step_gap=10, dt_ps=0.001),
    )


def test_pipeline(tmp_path):
    checks = {"npt": {"Density": [990, 1010, 5, 4]}}
    result = plan(equilibration=checks)["pipeline"]
    analysis = result["interface_inputs"]
    assert analysis["step_interval"] == 10 and analysis["expected_last_step"] == 100
    assert analysis["replicas"] == [dict(seed=11, paths=["r11_production.xtc"])]
    script = result["replicas"][0]["bash"]
    assert "-t r7_nvt.cpt" in script and "-t r7_npt.cpt" in script
    assert "gen-seed = 11" in result["replicas"][1]["bash"]
    stub = """gmx() {
      local cmd=$1
      shift
      if [[ $cmd == energy ]]; then
        local term end
        read -r term && read -r end && [[ $term == Density && $end == 0 ]] || return 66
      fi
      while (( $# )); do
        case "$1" in
          -o) if [[ $cmd == energy ]]; then
                printf '0 1000\\n1 1000\\n2 %s\\n3 %s\\n' "$density" "$density" > "$2"
              else echo bin > "$2"; fi ;;
          -pp) echo resolved > "$2" ;;
          -deffnm)
            if [[ "$2" != r7_nvt || $step -eq 100 ]]; then echo gro > "$2.gro"; fi
            echo cpt > "$2.cpt"
            echo energy > "$2.edr"
            echo 'Finished mdrun' > "$2.log"
            echo "Maximum force = $force" >> "$2.log"
            echo 'Step Time' >> "$2.log"
            echo "$step ${time_ps:-0.2}" >> "$2.log"
            echo traj > "$2.xtc" ;;
        esac
        shift
      done
    }
    """
    for force, step in ((101, 100), (99, 100), (98, 90), (97, 100), (96, 100)):
        work = tmp_path / str(force)
        work.mkdir()
        for name in ("input.gro", "system.top"):
            (work / name).write_text("fixture")
        status = subprocess.run(
            [
                "bash",
                "-c",
                stub
                + f"time_ps={0.4 if force == 96 else 0.2}\n"
                + f"force={force}\nstep={step}\ndensity={1010 if force == 97 else 1000}\n"
                + script,
            ],
            cwd=work,
        )
        assert (status.returncode == 0) == (force == 99)
        if force == 98:
            assert status.returncode == 69
        assert (work / "r7_production.xtc").exists() == (force == 99)
        if force == 99:
            verify = plan(resume={"7": "complete"}, equilibration=checks)["pipeline"]["replicas"][0]["bash"]
            cmd = ["bash", "-c", stub + "density=1010\n" + verify]
            assert subprocess.run(cmd, cwd=work).returncode == 70
            assert not list(work.glob(".md-check.*"))
            energy = work / "r7_npt.edr"
            energy.write_text("replaced")
            assert subprocess.run(cmd, cwd=work).returncode == 1
        if force == 97:
            resume = plan(resume="npt", equilibration=checks)["pipeline"]["replicas"][0]["bash"]
            cmd = ["bash", "-c", stub + "force=97\nstep=100\ndensity=1000\n" + resume]
            tpr = work / "r7_npt.tpr"
            tpr.write_text("swapped")
            assert subprocess.run(cmd, cwd=work).returncode != 0
            tpr.write_text("bin\n")
            cpt = work / "r7_npt.cpt"
            cpt.write_text("swapped")
            assert subprocess.run(cmd, cwd=work).returncode != 0
            cpt.write_text("cpt\n")
            assert subprocess.run(cmd, cwd=work).returncode == 0


def test_resume(tmp_path):
    script = plan(resume="npt")["pipeline"]["replicas"][0]["bash"]
    assert "-cpi r7_npt.cpt -append" in script
    assert "-o r7_npt.tpr" not in script
    assert subprocess.run(["bash", "-c", script], cwd=tmp_path).returncode != 0


@pytest.mark.parametrize("options", [{"seeds": [1, 1]}, {"resume": "em"}, {"mdp": {}}])
def test_invalid(options):
    assert plan(**options)["status"] == "BLOCK"


def test_nonfinite_gro_project_and_staged_guard(tmp_path, monkeypatch):
    from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server
    from packages.chem_compute_md.tests.test_gromacs_pipeline_submit import request

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", "assist")
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")
    pipeline = request(root, root)["pipeline"]
    (root / "system.top").write_text("fixture\n")
    gro = root / "input.gro"
    before_grompp, _, _ = plan()["pipeline"]["replicas"][0]["bash"].partition("gmx grompp")

    def prepare(task):
        return server.invoke_mcp_tool(
            "compute",
            "chem_compute_project_prepare",
            tools,
            dict(
                task_id=task,
                execute=True,
                input_path=gro.name,
                engine="md",
                backend="local",
                parameters=dict(gromacs_pipeline=pipeline),
                deffnm="heat",
                task_family="gromacs_staged_pipeline",
                resources=dict(
                    nodes=1, ntasks=1, partition="local", walltime="00:05:00", mem="256M"
                ),
            ),
        )

    def guard():
        return subprocess.run(
            ["bash", "-ec", before_grompp], cwd=root, capture_output=True, text=True, check=False
        )

    # Title and identifiers can contain NaN / Inf without invalidating a GRO.
    valid = (
        "nanostructure information\n1\n"
        "    1NAN    INF    1   0.500   0.600   0.700  0.0000  0.0000  0.0000\n"
        " 2.00000 2.00000 2.00000\n"
    )
    for task, original, bad in (
        ("position", "   0.500", "     nan"),
        ("velocity", "  0.0000", "    -Inf"),
        ("cell", " 2.00000", "     NAN"),
    ):
        broken = valid.replace(original, bad, 1)
        gro.write_text(broken)
        response = prepare(task)
        assert "nonfinite GRO" in str(response), str(response)[:600]
        failure = guard()
        assert failure.returncode == 67 and "INVALID_GRO_NUMBERS" in failure.stderr
        assert gro.read_text() == broken
        assert not (root / "r7_em.mdp").exists()
    gro.write_text(valid)
    assert prepare("finite")["payload"]["status"] == "prepared"
    assert guard().returncode == 0


def test_resume_between_completed_stages(tmp_path):
    from chem_compute_md.gromacs_request_plan import _gromacs_run_plan
    from packages.chem_compute_md.tests.test_gromacs_pipeline_submit import request
    from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import STUB

    work = tmp_path / "work"
    work.mkdir()
    for name in ("input.gro", "system.top"):
        (work / name).write_text("input\n")

    def script(**options):
        result, blockers = _gromacs_run_plan(request(tmp_path, work, **options), run_id="test")
        assert not blockers
        return result["pipeline"]["replicas"][0]["bash"]

    def run(deck):
        return subprocess.run(
            ["bash", "-ec", STUB + deck], cwd=work, text=True, capture_output=True
        )

    def through(deck, stage):
        marker = f"echo {stage}:checks_passed >> r7_stages.log"
        return deck[: deck.index(marker) + len(marker)]

    deck = script()
    for stage, following in (("em", "nvt"), ("nvt", "npt"), ("npt", "production")):
        result = run(through(deck, stage))
        assert result.returncode == 0, result.stderr
        mode = f"after_{stage}"
        deck = script(resume={"7": mode, "9": "nvt"})
        assert script(resume=mode) == deck
        assert f"gmx mdrun -s r7_{stage}.tpr" not in deck
        assert f"-c r7_{stage}.gro" in deck and "-cpi" not in deck
        if stage != "em":
            assert f"-t r7_{stage}.cpt" in deck
        for ext in ("gro", "log", "handoff.sha256", "mdp", "tpr"):
            path = work / f"r7_{stage}.{ext}"
            original = path.read_bytes()
            path.write_bytes(b"swapped")
            assert run(deck).returncode != 0
            path.write_bytes(original)
            assert not (work / f"r7_{following}.mdp").exists()
        conflict = work / f"r7_{following}.log"
        conflict.write_text("prior attempt")
        assert run(deck).returncode == 66 and conflict.read_text() == "prior attempt"
        conflict.rename(work / f"prior-{following}.log")
    assert run(deck).returncode == 0
    records = (work / "r7_stages.log").read_text().splitlines()
    for stage in ("em", "nvt", "npt", "production"):
        assert records.count(f"{stage}:running") == records.count(f"{stage}:checks_passed") == 1
    assert plan(resume="after_production")["status"] == "BLOCK"


def test_confirmed_unstarted_production_requires_intact_preparation(tmp_path):
    from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import STUB

    def script(mode):
        return plan(resume=mode)["pipeline"]["replicas"][0]["bash"]

    def run(deck):
        return subprocess.run(
            ["bash", "-ec", STUB + deck], cwd=tmp_path, text=True, capture_output=True
        )

    for name in ("input.gro", "system.top"):
        (tmp_path / name).write_text("input\n")
    initial = plan()["pipeline"]["replicas"][0]["bash"]
    assert run(initial.split("echo production:running")[0]).returncode == 0
    assert run(script("after_npt")).returncode == 66
    assert run(script("production")).returncode != 0  # No production checkpoint.
    mode = "confirmed_unstarted_production"
    deck = script({"7": mode, "11": "complete"})
    assert deck == script(mode)
    assert deck.count("gmx mdrun") == 1 and "-cpi" not in deck and "gmx grompp" not in deck
    log = tmp_path / "r7_stages.log"
    original = log.read_bytes()
    for suffix in ("log", "xtc", "cpt", "launch-claim"):
        artifact = tmp_path / f"r7_production.{suffix}"
        artifact.write_text("prior attempt")
        assert run(deck).returncode == 66 and artifact.read_text() == "prior attempt"
        artifact.unlink()
    log.write_bytes(original + b"production:running\n")
    assert run(deck).returncode == 66
    log.write_bytes(original)
    for name in ("production.tpr", "production.mdp", "production.sha256", "npt.cpt", "npt.handoff.sha256"):
        path = tmp_path / f"r7_{name}"
        old = path.read_bytes()
        path.write_bytes(b"changed")
        assert run(deck).returncode != 0
        path.write_bytes(old)
    assert log.read_bytes() == original
    assert run(deck).returncode == 0
    assert run(deck).returncode == 66
    assert log.read_bytes() == original + b"production:running\nproduction:checks_passed\n"


def test_directory_inspection_never_declares_unstarted_or_resubmits(tmp_path, monkeypatch):
    from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import STUB

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    directory = tmp_path / "old"
    directory.mkdir()
    for name in ("input.gro", "system.top"):
        (directory / name).write_text("input\n")

    def inspect(**options):
        request = dict(parameters=dict(gromacs_directory=str(directory), **options))
        result = md_system_preflight(request)
        assert result["scheduler_state"] == "unknown"
        assert not result["execution_performed"] and not result["can_promote_to_success"]
        seed, = result["replicas"]
        assert seed["seed"] == 7
        return seed

    def run(script):
        subprocess.run(["bash", "-ec", STUB + script], cwd=directory, check=True)

    script = plan()["pipeline"]["replicas"][0]["bash"]
    remaining = script[script.index("echo production:running"):]
    run(script[: -len(remaining)])
    pre = inspect()
    assert "interface_inputs" not in pre
    assert pre["state"] == "production_inputs_present" and not pre["start_evidence"]
    assert "observed_step" not in pre and "trajectory_file" not in pre
    assert not (directory / "r7_production.launch-claim").exists()
    run(remaining.split("gmx mdrun")[0])
    assert inspect()["state"] == "launch_evidence_missing_checkpoint"
    run(remaining[remaining.index("gmx mdrun"):])
    done = inspect()
    assert done["state"] == "production_complete"
    assert done["target_step"] == done["observed_step"] == 100
    assert done["trajectory_file"] == "r7_production.xtc"
    inputs = done["interface_inputs"]
    assert inputs["project_root"] == str(directory)
    assert inputs["topology"] == "input.gro" and inputs["paths"] == ["r7_production.xtc"]
    assert inputs["step_interval"] == 10 and inputs["expected_last_step"] == 100
    assert inputs["gromacs_binding"]["last_step"] == 100
    assert "input.gro" in done["interface_file_sha256"]
    assert "extension_plan" not in done
    for extra, count in ((9, 0), (10, 1), (21, 2)):
        planned = inspect(extend_production_steps=extra)
        assert planned["interface_inputs"] == inputs
        preview = planned["extension_plan"]
        assert preview["status"] == "schedule_only" and not preview["execution_supported"]
        assert preview["new_frame_count"] == count
        assert preview["first_new_frame_step"] == (110 if count else None)
        assert preview["last_new_frame_step"] == (100 + count * 10 if count else None)
    with pytest.raises(ValueError, match="positive integer"):
        inspect(extend_production_steps=0)
    for name in ("input.gro", "r7_nvt.mdp", "r7_em.sha256"):
        path = directory / name
        original = path.read_bytes()
        path.write_bytes(b"changed")
        broken = inspect()
        assert broken["state"] == "production_complete"
        assert "interface_inputs" not in broken and broken["interface_diagnostic"]
        path.write_bytes(original)
    xtc = directory / done["trajectory_file"]
    xtc.write_bytes(b"wrong trajectory")
    assert inspect()["state"] == "inconsistent_records"
    assert xtc.read_bytes() == b"wrong trajectory"
    checkpoint = directory / "r7_production.cpt"
    checkpoint.write_bytes(b"")
    assert inspect()["state"] == "launch_evidence_missing_checkpoint"
    assert inspect(extend_production_steps=40)["extension_plan"]["status"] == "unavailable"


def test_extension_starts_at_logged_target_not_last_scheduled_frame():
    from chem_compute_md.gromacs_directory import _extension

    replica = dict(
        state="production_complete",
        observed_step=303, observed_time_ps=1.606, target_time_ps=1.606,
        expected_last_frame_step=300,
        interface_inputs=dict(step_interval=10, step_clock=dict(dt_ps=0.002, origin_ps=1)),
    )
    plan = _extension(replica, 7)
    assert plan["projected_target_step"] == plan["first_new_frame_step"] == 310
    assert plan["first_new_frame_time_ps"] == pytest.approx(1.62)
    assert plan["additional_time_ps"] == pytest.approx(0.014)
    assert plan["new_frame_count"] == 1
    assert _extension(replica, 6)["new_frame_count"] == 0
    for state in ("production_checkpoint_before_target", "inconsistent_records"):
        denied = _extension(dict(replica, state=state), 100)
        assert denied["status"] == "unavailable" and "projected_target_step" not in denied


def test_directory_msd_choices_come_from_checked_top_not_gro_names(tmp_path, monkeypatch):
    from pathlib import Path

    from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import STUB
    from packages.chem_compute_md.tests.test_openmm_msd import _inputs

    pytest.importorskip("openmm")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    files = _inputs(tmp_path)
    gro = Path(files["coordinate"]).read_text()
    top = Path(files["topology"]).read_text()

    def inspect(label, text):
        directory = tmp_path / label
        directory.mkdir()
        (directory / "input.gro").write_text(gro)
        (directory / "system.top").write_text(text)
        script = plan()["pipeline"]["replicas"][0]["bash"]
        stub = STUB.replace('echo top > "$2"', 'cp system.top "$2"')
        subprocess.run(["bash", "-ec", stub + script], cwd=directory, check=True)
        result = md_system_preflight(dict(parameters=dict(gromacs_directory=str(directory))))
        seed, = result["replicas"]
        assert seed["state"] == "production_complete" and seed["interface_inputs"]["seed"] == 7
        return seed

    done = inspect("valid", top)
    opts = done["msd_options"]
    assert opts["processed_top_sha256"] == done["interface_file_sha256"][opts["processed_top"]]
    group, = opts["groups"]
    assert group["name"] == "WATBOX" and group["count"] == 2
    block, = group["com"]["molecule_blocks"]
    assert block["masses_da"] == [16, 2, 2] and block["bonds"] == [[0, 1], [0, 2], [1, 2]]
    assert group["sites"][0]["options"] == dict(msd_directional=dict(mobile_atoms=[0, 3]))
    assert "fit_ps" not in opts["sampling"]
    for label, changed in (
        ("wrong_order", top.replace("HOH H1", "HOH H2")),
        ("count", top.replace("WATBOX 2\n", "WATBOX 3\n")),
        ("mass", top.replace("0.4238 2", "0.4238 0")),
        ("disconnected", top.replace("1 3 1 0.1\n2 3 1 0.1633\n", "")),
        ("include", '#include "external.itp"\n' + top),
    ):
        failed = inspect(label, changed)
        assert failed["msd_diagnostic"] and "msd_options" not in failed
