import pytest
from chem_compute_md.thermo_log import thermo_runs


def test_thermo(tmp_path):
    pytest.importorskip("pymatgen.io.lammps.outputs")
    path = tmp_path / "log.lammps"
    block = "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\nStep Temp TotEng\n0 300 -1\n10 310 -2\n"
    path.write_text(block + "Loop time of 1 on 1 procs for 10 steps with 2 atoms\n")
    assert thermo_runs(path, "Temp", 10)[0]["mean"] == 305
    with pytest.raises(ValueError):
        thermo_runs(path, "Temp", 20)
    path.write_text(path.read_text() + block)
    with pytest.raises(ValueError):
        thermo_runs(path, "Temp", 10)
