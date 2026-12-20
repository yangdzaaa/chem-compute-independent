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


def test_explicitly_positive_charge_in_inline_and_external_inputs():
    inline = audit_input("! UHF STO-3G\n* xyz +1 3\nO 0 0 0\nH 0 0 1\n*\n")
    assert inline["charge"] == 1 and not inline["blockers"]
    external = audit_input("! UHF STO-3G\n* xyzfile +1 3 test.xyz\n")
    assert external["charge"] == 1 and external["dependencies"] == ["test.xyz"]


@pytest.mark.parametrize(("before", "after"), [
    ("xyz 0 1", "xyz 0 1.5"),
    ("xyz 0 1", "xyz 0 1 trailing"),
    ("nprocs 2", "nprocs 2.5"),
    ("%maxcore 256", "%maxcore 256.5"),
    ("%pal nprocs 2 end", "%pal nprocs 2"),
])
def test_no_truncated_resource_or_multiplicity_tokens(before, after):
    assert audit_input(INPUT.replace(before, after))["blockers"]


@pytest.mark.parametrize("cores", [1, 4, 12])
def test_pal_shorthand_can_be_edited_without_creating_duplicate_parallel_directives(cores):
    raw = b"! UHF PAL2 STO-3G # PAL2 in the comment\r\n* xyz 0 2\r\nH 0 0 0\r\n*\r\n"
    result = OrcaWorkbenchAdapter().write_parameters("h.inp", raw, {"updates": {"nprocs": cores}})
    parsed = audit_input(result.decode())
    assert not parsed["blockers"] and parsed["nprocs"] == cores
    assert b"# PAL2 in the comment\r\n" in result
    assert b"PAL2" not in result.partition(b"#")[0]


def test_keyword_edit_cannot_conflict_with_an_existing_pal_block():
    with pytest.raises(ScientificEditError, match="orca_parallel_resource_conflict"):
        OrcaWorkbenchAdapter().write_parameters(
            "water.inp", INPUT.encode(), {"updates": {"keywords": "HF STO-3G PAL4"}}
        )
