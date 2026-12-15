import subprocess

import pytest
from chem_compute_md.daily_runtime import md_system_preflight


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


def test_pipeline(tmp_path):
    result = plan()["pipeline"]
    script = result["replicas"][0]["bash"]
    assert "-t r7_nvt.cpt" in script and "-t r7_npt.cpt" in script
    assert "gen-seed = 11" in result["replicas"][1]["bash"]
    stub = """gmx() {
      local cmd=$1
      shift
      while (( $# )); do
        case "$1" in
          -o) echo bin > "$2" ;;
          -deffnm)
            echo gro > "$2.gro"
            echo cpt > "$2.cpt"
            echo 'Finished mdrun' > "$2.log"
            echo "Maximum force = $force" >> "$2.log"
            echo 'Step Time' >> "$2.log"
            echo "$step 0.2" >> "$2.log"
            echo traj > "$2.xtc" ;;
        esac
        shift
      done
    }
    """
    for force, step in ((101, 100), (99, 100), (98, 90)):
        work = tmp_path / str(force)
        work.mkdir()
        for name in ("input.gro", "system.top"):
            (work / name).write_text("fixture")
        status = subprocess.run(
            ["bash", "-c", stub + f"force={force}\nstep={step}\n" + script], cwd=work
        )
        assert (status.returncode == 0) == (force < 100 and step == 100)
        assert (work / "r7_production.xtc").exists() == (force < 100 and step == 100)


def test_resume(tmp_path):
    script = plan(resume="npt")["pipeline"]["replicas"][0]["bash"]
    assert "-cpi r7_npt.cpt -append" in script
    assert "-o r7_npt.tpr" not in script
    assert subprocess.run(["bash", "-c", script], cwd=tmp_path).returncode != 0


@pytest.mark.parametrize("options", [{"seeds": [1, 1]}, {"resume": "em"}, {"mdp": {}}])
def test_invalid(options):
    assert plan(**options)["status"] == "BLOCK"
