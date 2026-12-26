"""A thermo table can finish before a single MPI rank reports a fatal error."""

import pytest
from chem_compute_md.project_engine import MdProjectEngine

ARGS = {
    "parameters": {"lammps_protocol": {}},
    "_project_preparation_plan": {
        "check": {
            "lammps_observations": {
                "last_step": 10,
                "trajectory": "trace.lammpstrj",
                "native": {"engine": "lammps_real"},
            }
        }
    },
}
LOG = (
    "units real\nPer MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\n"
    "Step Temp\n0 298\n10 302\nLoop time of 1 on 2 procs for 10 steps with 2 atoms\n"
)
FATAL = "ERROR on proc 1: Bond atoms 1 2 missing on proc 1 at step 11 (src/ntopo_bond_all.cpp:59)"


class Runtime:
    def __init__(self, root, logs=()):
        self.root = root
        self.logs = logs

    def observe(self, args, names):
        assert names == ["log.lammps", "stdout", "stderr"]
        return {"logs": list(self.logs)}

    def analyze(self, args, parser):
        return parser(self.root, args)


@pytest.mark.parametrize("prefix", ["", "   ", "1: ", "[1] "])
def test_status_preserves_rank_errors_and_ignores_an_unfinished_line(tmp_path, prefix):
    logs = [
        dict(name="log.lammps", text=LOG),
        dict(name="stdout", text="WARNING on proc 1: more neighbors needed\n" + FATAL, last_line_complete=False),
        dict(name="stderr", text="starting\n" + prefix + FATAL + "\n"),
    ]
    engine = MdProjectEngine(Runtime(tmp_path, logs))
    progress = engine.call("status", ARGS)["progress"]
    assert progress["status"] == "engine_error"
    assert progress["error_logs"] == ["stderr"]
    logs[-1]["text"] = '# ERROR on proc 1: prior comment\nprint "ERROR: example"\n'
    assert engine.call("status", ARGS)["progress"]["status"] == "observed"
    logs[0]["text"] += "ERROR: Cannot write restart\n"
    logs[-1]["text"] = "WARNING: Lost atoms: original 2 current 1\n"
    assert engine.call("status", ARGS)["progress"]["error_logs"] == ["log.lammps", "stderr"]


@pytest.mark.parametrize("file", ["log.lammps", "stdout", "stderr"])
def test_collected_rank_error_cannot_be_cleared_by_completed_thermo(tmp_path, file):
    engine = MdProjectEngine(Runtime(tmp_path))
    (tmp_path / "log.lammps").write_text(LOG)
    (tmp_path / "stdout").write_text("WARNING on proc 2: benign diagnostic\n")
    assert engine.call("analyze", ARGS)["runs"][0]["converted"]["mean"] == 300
    with (tmp_path / file).open("a") as stream:
        stream.write(FATAL + "\n")
    result = engine.call("analyze", ARGS)
    assert result["status"] == "blocked"
    assert "engine error" in result["blockers"][0]
