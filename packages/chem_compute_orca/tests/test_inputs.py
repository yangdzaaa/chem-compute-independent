from __future__ import annotations

import pytest
from chem_compute_core.project_scientific import ScientificEditError
from chem_compute_orca.inputs import audit_input
from chem_compute_orca.workbench_adapter import OrcaWorkbenchAdapter

INPUT = (
    "# user comment\r\n! HF STO-3G Opt Freq\r\n%pal nprocs 2 end\r\n%maxcore 256\r\n"
    "%scf\r\n  MaxIter 250 # keep this\r\nend\r\n"
    "* xyz 0 1\r\nO 0 0 0\r\nH 0 0 0.95\r\nH 0.9 0 -0.3\r\n*\r\n"
)


def test_parameter_edits_preserve_unknown_blocks_and_geometry():
    adapter = OrcaWorkbenchAdapter()
    assert adapter.write_parameters("water.inp", INPUT.encode(), {"updates": {}}) == INPUT.encode()
    output = adapter.write_parameters(
        "water.inp",
        INPUT.encode(),
        {"updates": {"keywords": "HF def2-SVP Opt Freq", "nprocs": 4, "maxcore_mb": 512}},
    )
    assert b"%scf\r\n  MaxIter 250 # keep this\r\nend\r\n" in output
    assert INPUT[INPUT.index("* xyz") :].encode() in output
    values = {
        field["key"]: field["value"]
        for field in adapter.read_parameters("water.inp", output)["fields"]
    }
    assert values["nprocs"] == 4
    assert values["maxcore_mb"] == 512
    assert values["keywords"] == "HF def2-SVP Opt Freq"


def test_keyword_edits_preserve_inline_annotations_and_do_not_create_empty_commands():
    source = INPUT.replace("! HF STO-3G Opt Freq", "! HF STO-3G  # basis\r\n! Opt Freq # job")
    changed = OrcaWorkbenchAdapter().write_parameters("water.inp", source.encode(), {
        "updates": {"keywords": "PBE def2-SVP Opt Freq"},
    })
    assert b"! PBE def2-SVP Opt Freq  # basis\r\n" in changed
    assert b"# job\r\n" in changed
    assert changed.count(b"!") == 1
    assert audit_input(changed.decode())["keywords"] == "PBE def2-SVP Opt Freq"


def test_bohrs_input_and_geometry_edits_round_trip_in_angstrom():
    from ase.units import Bohr
    from chem_compute_orca.inputs import conformer_input

    adapter = OrcaWorkbenchAdapter()
    raw = b"! HF STO-3G Bohrs\n* xyz 0 1\nH 0 0 0\nH 0 0 1.4\n*\n"
    geometry = adapter.read_structure("h2.inp", raw)
    assert geometry["positions"][1][2] == pytest.approx(1.4 * Bohr)
    assert geometry["metadata"]["input_length_unit"] == "bohr"
    geometry["positions"][1][2] = 0.72
    edited = adapter.write_structure("h2.inp", raw, geometry)
    assert float(edited.splitlines()[3].split()[3]) == pytest.approx(0.72 / Bohr)
    changed = adapter.write_parameters("h2.inp", edited, {"updates": {"keywords": "HF STO-3G"}})
    assert float(changed.splitlines()[3].split()[3]) == pytest.approx(0.72)
    generated = conformer_input(
        dict(candidate_id="h2", coordinates="H 0 0 0\nH 0 0 0.72", charge=0, multiplicity=1),
        dict(keywords="HF STO-3G Bohrs", nprocs=1, maxcore_mb=512),
    )
    assert adapter.read_structure("h2.inp", generated.encode())["positions"][1][2] == pytest.approx(0.72)


def test_coordinate_edit_retains_container():
    adapter = OrcaWorkbenchAdapter()
    geometry = adapter.read_structure("water.inp", INPUT.encode())
    assert not geometry["blockers"]
    geometry["positions"][1][2] = 0.96
    output = adapter.write_structure("water.inp", INPUT.encode(), geometry)
    assert output[: output.index(b"O 0")] == INPUT[: INPUT.index("O 0")].encode()
    assert adapter.read_structure("water.inp", output)["positions"][1][2] == 0.96


def test_external_geometry_is_explicit_dependency_and_not_inline_editable():
    text = '! HF STO-3G\n%maxcore 256\n* xyzfile 0 1 "water.xyz"\n'
    audit = audit_input(text)
    assert audit["dependencies"] == ["water.xyz"]
    adapter = OrcaWorkbenchAdapter()
    assert adapter.read_structure("water.inp", text.encode())["blockers"]
    assert adapter.write_parameters(
        "water.inp", text.encode(), {"updates": {"charge": 1}}
    ).endswith(b'* xyzfile 1 1 "water.xyz"\n')


@pytest.mark.parametrize(
    "updates",
    [{"nprocs": 0}, {"maxcore_mb": True}, {"multiplicity": 0}, {"keywords": "HF\n%maxcore 999"}],
)
def test_invalid_parameters_are_not_silently_written(updates):
    with pytest.raises(ScientificEditError):
        OrcaWorkbenchAdapter().write_parameters("water.inp", INPUT.encode(), {"updates": updates})


def test_input_audit_keeps_multi_job_and_spin_errors_visible():
    assert (
        "orca_multiple_jobs_require_separate_tasks"
        in audit_input(INPUT + "$new_job\n" + INPUT)["blockers"]
    )
    assert (
        "orca_electron_multiplicity_parity_mismatch"
        in audit_input(INPUT.replace("xyz 0 1", "xyz 0 2"))["blockers"]
    )
