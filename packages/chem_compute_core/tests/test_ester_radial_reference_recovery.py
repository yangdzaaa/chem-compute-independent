import math

import pytest
from chem_compute_core._ester import wavefunction_analysis as wf


def reference(n):
    return f"{n}\n" + "".join(
        f"{math.tan(i * math.pi / 402) ** 2:.12f} 1.234E-01\n" for i in range(1, n + 1)
    )


def test_missing_reference_lists_eligible_states_only_on_native_failure(tmp_path):
    executable = tmp_path / "multiwfn"
    installed = tmp_path / "examples" / "atmrad"
    installed.mkdir(parents=True)
    (installed / "H_0.rad").write_text(reference(8))
    (installed / "O_0.rad").write_text("2\n0 1\n1 nan\n")
    metadata = {"atoms": [{"atomicNumber": 8}, {"atomicNumber": 1}]}
    _, missing = wf.prepare_hirshfeld_densities(executable, metadata, None, required=False)
    assert not wf.hirshfeld_missing_reference("All atomic charges have converged", missing)
    issue = wf.hirshfeld_missing_reference("upstream-disabled.exe not found", missing)
    assert all(name in issue for name in ("O_0.rad", "H-1.rad", "H+1.rad", "O+2.rad"))
    assert "H_0.rad" not in issue
    issue = wf.hirshfeld_missing_reference("O+3.rad not found", missing)
    assert "O+3.rad" in issue and "H-1.rad" not in issue
    assert wf.hirshfeld_missing_reference("Error: atmrad/O+3.rad is needed but was not prepared!") == issue


@pytest.mark.parametrize(
    "text", [reference(201), reference(3), "4\n0 1\n1 2\n2 3\n3 4\n"],
    ids=["too-many", "too-few", "wrong-grid"],
)
def test_native_reference_must_fit_implicit_grid_and_interpolator(tmp_path, text):
    metadata = {"atoms": [{"atomicNumber": 1}]}
    primary = tmp_path / "atmrad"
    fallback = tmp_path / "examples" / "atmrad"
    primary.mkdir()
    fallback.mkdir(parents=True)
    (primary / "H_0.rad").write_text(text)
    exe = tmp_path / "multiwfn"
    info, missing = wf.prepare_hirshfeld_densities(exe, metadata, None, required=False)
    assert "H_0.rad" in missing
    assert info["unusableAtomicDensityFiles"] == "H_0.rad"
    (fallback / "H_0.rad").write_text(reference(200))
    work = tmp_path / "work"
    work.mkdir()
    _, missing = wf.prepare_hirshfeld_densities(exe, metadata, work, required=False)
    assert "H_0.rad" not in missing
    assert (work / "atmrad/H_0.rad").read_text() == reference(200)
