import pytest
from chem_compute_md.gromacs_commands import _gromacs_submit_command
from chem_compute_md.gromacs_request_plan import _gromacs_resources


def test_immediate_single_node():
    resources, blockers = _gromacs_resources(dict(time="00:05:00", nodelist="cn9", immediate=True))
    assert not blockers
    assert resources["walltime_seconds"] == 300
    script = _gromacs_submit_command(
        dict(
            remote_workdir="/tmp/example",
            tpr_path="/tmp/example/test.tpr",
            job_name="test",
            deffnm="test",
            module="GROMACS",
            executable="gmx",
            resources=resources,
        )
    )
    assert "#SBATCH --nodelist=cn9" in script
    assert "#SBATCH --time=00:05:00" in script
    assert "sbatch --immediate " in script


@pytest.mark.parametrize(
    "spec",
    [dict(time="00:05:00", walltime="00:10:00"), dict(nodelist="cn1,cn2"), dict(immediate="false")],
)
def test_invalid_limits(spec):
    assert _gromacs_resources(spec)[1]
