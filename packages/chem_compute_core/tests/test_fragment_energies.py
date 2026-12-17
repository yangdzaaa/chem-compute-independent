import pytest
from chem_compute_core.molecular_fragments import fragment_energies


def example():
    xyz = [[0, 0, 0], [0, 0, 0.74], [3, 0, 0], [3, 0, 0.74]]

    def record(ids, energy, label, ghosts=()):
        return dict(
            source=label,
            energy=energy,
            unit="hartree",
            method="HF",
            basis="def2-SVP",
            environment="gas",
            charge=0,
            multiplicity=1,
            atom_indices=ids,
            ghost_indices=list(ghosts),
            atomnos=[1] * len(ids),
            xyz_angstrom=[xyz[i].copy() for i in ids],
        )

    fragments = []
    for label, ids, other in [("A", [0, 1], [2, 3]), ("B", [2, 3], [0, 1])]:
        relaxed = record(ids, -1.002, label + "-relaxed")
        relaxed["xyz_angstrom"][1][2] = 0.75
        relaxed["optimized"] = True
        fragments.append(
            dict(
                label=label,
                frozen=record(ids, -1, label + "-frozen"),
                ghost=record(ids, -1.005, label + "-ghost", other),
                relaxed=relaxed,
            )
        )
    return dict(
        complex_energy_kind="uncorrected_electronic",
        complex=record([0, 1, 2, 3], -2.05, "dimer"),
        fragments=fragments,
    )


def test_declared_units_and_raw_energy_only():
    args = example()
    args["complex"].update(energy=-2.05 * 27.211386246, unit="eV")
    assert fragment_energies(args)["binding_cp"]["hartree"] == pytest.approx(-0.036)
    args["complex_energy_kind"] = "corrected"
    with pytest.raises(ValueError):
        fragment_energies(args)


def test_counterpoise_and_deformation():
    args = example()
    result = fragment_energies(args)
    assert result["interaction_raw"]["hartree"] == pytest.approx(-0.05)
    assert result["bsse"]["hartree"] == pytest.approx(0.01)
    assert result["interaction_cp"]["hartree"] == pytest.approx(-0.04)
    assert result["binding_cp"]["hartree"] == pytest.approx(-0.036)
    assert result["binding_raw"]["hartree"] == pytest.approx(-0.046)
    assert result["deformation"]["hartree"] == pytest.approx(0.004)
    assert result["interaction_cp"]["kcal_mol"] == pytest.approx(-25.10038, rel=1e-5)
    for f in args["fragments"]:
        del f["relaxed"]
    assert "binding_cp" not in fragment_energies(args)
    for f in args["fragments"]:
        del f["ghost"]
    assert "interaction_cp" not in fragment_energies(args)


@pytest.mark.parametrize(
    ("role", "key", "bad"),
    [
        ("ghost", "ghost_indices", []),
        ("ghost", "atom_indices", [2, 3]),
        ("frozen", "atomnos", [8, 8]),
        ("relaxed", "method", "MP2"),
        ("relaxed", "charge", 1),
        ("relaxed", "optimized", False),
        ("ghost", "basis", "def2-TZVP"),
        ("ghost", "multiplicity", 3),
        ("ghost", "unit", "kcal"),
        ("frozen", "xyz_angstrom", [[0, 0, 0], [0, 0, 1]]),
        ("frozen", "energy", float("nan")),
        ("ghost", "source", "A-frozen"),
        ("ghost", "environment", "water"),
    ],
)
def test_incompatible_fragments(role, key, bad):
    args = example()
    args["fragments"][0][role][key] = bad
    with pytest.raises(ValueError):
        fragment_energies(args)


def test_summaries_are_cross_checks_not_an_extra_correction():
    args = example()
    summary = dict(
        counterpoise_corrected_energy_hartree=-2.04,
        bsse_energy_hartree=0.01,
        fragment_sum_hartree=-2,
    )
    assert fragment_energies(args, summary)["binding_cp"]["hartree"] == pytest.approx(-0.036)
    args["complex"]["energy"] = -2.04
    with pytest.raises(ValueError):
        fragment_energies(args, summary)
    args = example()
    args["complex"]["corrected"] = True
    with pytest.raises(ValueError):
        fragment_energies(args)
    args = example()
    del args["fragments"][0]["ghost"]
    with pytest.raises(ValueError):
        fragment_energies(args)


def test_orca_fragment_reference_skill_matches_identity_through_source_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate

    project = tmp_path / "project"
    project.mkdir()
    path = project / "dimer.out"
    original = """|  1> ! HF def2-SVP
Total Charge Charge .... 0
Multiplicity Mult .... 1
CARTESIAN COORDINATES (ANGSTROEM)
------------------
 H 0 0 0
 H 0 0 0.74

FINAL SINGLE POINT ENERGY -1.1
****ORCA TERMINATED NORMALLY****
"""
    path.write_text(original)
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-orca", tool, case="fragment_reference")
    request["arguments"]["project_root"] = str(project)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        validate(request["arguments"], schema)

        def compute(number):
            return call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]

        result = compute(4)["result"]
        assert result["interaction_raw"]["hartree"] == pytest.approx(-0.1)
        assert result["single_point"]["state"] == [0, 1]
        assert not result["scientifically_qualified"]
        for number, (bad, blocker) in enumerate((
            (original.replace("0.74", "0.94"), "orca_complex_geometry_mismatch"),
            (original.replace("HF def2", "MP2 def2"), "method_or_basis_not_confirmed"),
            (original.replace("def2-SVP", "def2-SVP QMMM"), "orca_unambiguous_uncorrected_single_point_required"),
            (original.replace("Mult .... 1", "Mult .... 3"), "orca_complex_state_or_atom_order_mismatch"),
        ), 5):
            path.write_text(bad)
            assert compute(number)["blockers"] == [blocker]
        path.write_text(original)
        assert compute(9)["result"] == result

        args = request["arguments"]["parameters"]
        for component in [args["complex"], *(f["frozen"] for f in args["fragments"])]:
            component.update(environment="water", solvation_model="SMD")
        path.write_text(original.replace("Total Charge", '|  2> %cpcm\n|  3> smd true\n|  4> SMDsolvent "water"\n|  5> end\nTotal Charge'))
        assert compute(10)["result"]["single_point"]["route"].endswith("SMD(water)")
        args["fragments"][0]["frozen"]["solvation_model"] = "CPCM"
        assert compute(11)["blockers"] == ["inconsistent_fragment_solvation_model"]
        for component in [args["complex"], *(f["frozen"] for f in args["fragments"])]:
            component.update(environment="gas", solvation_model=None)
        request["arguments"]["engine"] = "gaussian"
        cp = ("#p HF/def2-SVP Counterpoise=2\n-----\n"
              " Counterpoise corrected energy = -1.08\n BSSE energy = 0.02\n"
              " Sum of fragments = -1.0\n Normal termination of Gaussian\n")
        path.write_text(cp)
        bound = compute(12)["result"]
        assert bound["interaction_cp"]["hartree"] == pytest.approx(-0.08)
        assert bound["summary"]["fragment_count"] == 2
        for number, (bad, reason) in enumerate((
            (cp.replace("HF/def2-SVP", "HF/STO-3G"), "method_or_basis_not_confirmed"),
            (cp.replace("Counterpoise=2", "Counterpoise=3"), "gaussian_counterpoise_fragment_count_mismatch"),
            (cp + " BSSE energy = 0.02\n", "ambiguous_restart_after_termination"),
        ), 13):
            path.write_text(bad)
            assert compute(number)["blockers"] == [reason]
        path.write_text(cp)
        assert compute(16)["result"] == bound
    finally:
        process.terminate()
        process.wait(timeout=10)
