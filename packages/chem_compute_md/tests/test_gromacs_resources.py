import pytest
from chem_compute_md.gromacs_commands import _gromacs_submit_command
from chem_compute_md.gromacs_request_plan import _gromacs_resources


@pytest.mark.parametrize("options", [{}, {"exclusive": True}, {"exclusive": False}])
def test_immediate_single_node(options):
    resources, blockers = _gromacs_resources(
        dict(time="00:05:00", nodelist="cn9", immediate=True, **options)
    )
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
    assert resources.get("exclusive") == options.get("exclusive")
    assert script.count("#SBATCH --exclusive") == int(options.get("exclusive", False))
    assert "#SBATCH --time=00:05:00" in script
    assert "sbatch --immediate " in script


@pytest.mark.parametrize(
    "spec",
    [dict(time="00:05:00", walltime="00:10:00"), dict(nodelist="cn1,cn2"),
     dict(immediate="false"), dict(exclusive="false"), dict(exclusive=1)],
)
def test_invalid_limits(spec):
    assert _gromacs_resources(spec)[1]


@pytest.mark.parametrize(
    ("requested", "seconds", "effective"),
    [
        ("5", 300, "00:05:00"),
        ("05:00", 300, "00:05:00"),
        ("60:00", 3600, "01:00:00"),
        ("00:05:01", 360, "00:06:00"),
        ("1-00", 86400, "24:00:00"),
        ("1-02:03", 93780, "26:03:00"),
        ("1-02:03:04", 93840, "26:04:00"),
    ],
)
def test_resources_follow_sbatch_time_and_allocation_granularity(requested, seconds, effective):
    resources, blockers = _gromacs_resources(dict(time=requested))
    assert not blockers
    assert resources["walltime_seconds"] == seconds
    assert resources["walltime"] == effective


def test_walltime_aliases_are_compared_in_seconds():
    assert not _gromacs_resources(dict(time="05:00", walltime="00:05:00"))[1]
    assert _gromacs_resources(dict(time="04:59", walltime="00:05:00"))[1]


@pytest.mark.parametrize("time", ["0", "00:00", "2:60", "1-00:60", "²:01", "5" * 4500])
def test_invalid_slurm_times_return_blockers(time):
    assert "gromacs_walltime_invalid" in _gromacs_resources(dict(time=time))[1]
