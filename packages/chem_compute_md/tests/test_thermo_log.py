import pytest
from chem_compute_md.thermo_log import thermo_runs


@pytest.mark.parametrize("style,energy", [("real", -4.184), ("metal", -96.48533212331)])
def test_energy_restart(tmp_path, style, energy):
    path = tmp_path / "log.lammps"
    head = "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\nStep Temp TotEng\n"
    end = "Loop time of 1 on 1 procs for 10 steps with 2 atoms\n"
    first = f"units {style}\n" + head + "0 300 -1\n10 301 -1\n" + end
    path.write_text(first + head + "10 301 -1\n20 302 -2\n" + end)
    runs = thermo_runs(path, "TotEng", 20, style, True)
    assert runs[0]["converted"]["mean"] == pytest.approx(energy)
    assert runs[1]["converted"]["last"] == pytest.approx(2 * energy)
    assert runs[1]["shared_boundary"]
    path.write_text(first + head + "10 301 -4\n20 302 -2\n" + end)
    with pytest.raises(ValueError, match="boundary"):
        thermo_runs(path, "TotEng", 20, style, True)
    with pytest.raises(ValueError, match="unit"):
        thermo_runs(path, "TotEng", 20, "metal" if style == "real" else "real")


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


def test_unpaired_thermo_markers_at_a_reused_step(tmp_path):
    pytest.importorskip("pymatgen.io.lammps.outputs")
    path = tmp_path / "log.lammps"
    table = "Memory usage per processor = 1\nStep Temp\n0 298\n10 302\n"
    end = "Loop time of 1 on 1 procs for 10 steps with 2 atoms\n"
    for log in [table + end + table, table + table + end, table + end + end]:
        path.write_text(log)
        with pytest.raises(ValueError, match="LAMMPS thermo run"):
            thermo_runs(path, "Temp", 10)
