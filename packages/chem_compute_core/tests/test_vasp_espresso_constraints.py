"""A PWscf input contains constraints not captured by reading its coordinates alone."""

import hashlib

import numpy as np
import pytest
from _mcp_test_helpers import call_mcp_tool
from ase.io import read
from chem_compute_vasp.structure_review_espresso_input import checked_espresso_structure
from test_structure_directed_adsorption import structure_stdio

TEMPLATE = """&CONTROL
calculation = 'relax'
/
&SYSTEM
ibrav = 0
nat = 3
ntyp = 2
ecutwfc=35
/
&ELECTRONS
/
&IONS
/
ATOMIC_SPECIES
O 16.0 O.upf
H 1.0 H.upf
CELL_PARAMETERS angstrom
0 3 0
0 0 12
4 0 0
ATOMIC_POSITIONS crystal
H 0 0.1 0.1 0 0 0
O 0 0.2 0.2 1 0 0
H 0 0.3 0.3 1 1 1
K_POINTS gamma
"""


@pytest.mark.parametrize("flags", ["1 0", "1 0 0 0", "-1 0 0", "2 1 1", "0 1.0 1"])
def test_qe_if_pos_is_a_complete_binary_triplet(flags):
    with pytest.raises(ValueError, match="invalid_espresso_if_pos"):
        checked_espresso_structure(TEMPLATE.replace("1 0 0\nH 0", flags + "\nH 0").encode())


def test_qe_positions_constraints_and_atomic_order_through_stdio(tmp_path):
    tool = "structure_convert_with_ase"
    source = tmp_path / "pw.in"
    with structure_stdio(tmp_path, tool) as (server, _):

        def convert(i, text):
            target = tmp_path / f"POSCAR.{i}"
            source.write_text(text)
            args = dict(
                input_path=str(source),
                output_path=str(target),
                input_format="espresso-in",
                output_format="vasp",
            )
            reply = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(server="structure", tool=tool, arguments=args),
                i,
            )
            assert source.read_text() == text
            return target, reply["result"]

        target, receipt = convert(4, TEMPLATE)
        assert "espresso_electronic_boundary" not in receipt
        assert receipt["status"] == "completed", receipt
        assert receipt["constraint_round_trip"] == receipt["geometry_round_trip"] == "verified"
        assert receipt["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert receipt["output_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
        assert receipt["espresso_site_labels"] == ["H", "O", "H"]
        atoms = read(target, format="vasp")
        assert atoms.get_chemical_symbols() == ["H", "O", "H"] and atoms.pbc.all()
        np.testing.assert_allclose(atoms.cell, [[0, 3, 0], [0, 0, 12], [4, 0, 0]])
        np.testing.assert_allclose(atoms.positions, [[0.4, 0, 1.2], [0.8, 0, 2.4], [1.2, 0, 3.6]])
        # QE's mobile Cartesian x is the third direct vector, not the first.
        rows = target.read_text().splitlines()[-3:]
        assert ["".join(r.split()[-3:]) for r in rows] == ["FFF", "FFT", "TTT"]

        def vasp(i, tool, **kwargs):
            reply = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(server="vasp", tool=tool, arguments=kwargs),
                i,
            )
            return reply["result"]

        settings = dict(
            workdir=str(tmp_path),
            structure_path=target.name,
            periodic_boundary_flags=[True, False, True],
            expected_structure_sha256=receipt["output_sha256"],
        )
        phonon = vasp(9, "vasp_recommend_task_settings", task_family="phonon", **settings)
        assert "cartesian_hessian_differs_from_relaxation_subspace" in phonon["warnings"]
        assert phonon["application_plan"]["preview_parameters"] is None
        relax = vasp(10, "vasp_recommend_task_settings", task_family="relax", **settings)
        plan = relax["application_plan"]["preview_parameters"]
        compiled = vasp(11, "vasp_input_bundle_compile", workdir=str(tmp_path / "child"), **plan)
        assert compiled["status"] == "preview"
        assert compiled["structure_identity"]["planned_sha256"] == receipt["output_sha256"]
        assert compiled["kpoints_plan"]["mesh"][1] == 1
        target.write_bytes(target.read_bytes() + b"\n")
        stale = vasp(12, "vasp_recommend_task_settings", task_family="relax", **settings)
        assert stale["blockers"] == ["structure_identity_changed"]

        skew = TEMPLATE.replace("4 0 0\nATOMIC", "4 1 0\nATOMIC")
        for i, (body, reason) in enumerate(
            [
                (
                    TEMPLATE + "CONSTRAINTS\n1\n'distance' 2 3 1.0\n",
                    "espresso_constraints_not_representable",
                ),
                (TEMPLATE.replace("1 0 0\nH 0", "2 0 0\nH 0"), "invalid_espresso_if_pos"),
                (skew, "constraint_basis_not_representable_in_target"),
            ],
            5,
        ):
            target, receipt = convert(i, body)
            assert receipt["blockers"] == [reason], receipt
            assert receipt["constraint_round_trip"] == "blocked"
            assert not target.exists()

        target, receipt = convert(
            8,
            skew.replace("1 0 0\nH 0", "1 1 0\nH 0")
            .replace("CELL_PARAMETERS angstrom", "CELL_PARAMETERS bohr")
            .replace("ibrav = 0", "ibrav = 0\nassume_isolated='mt'"),
        )
        assert receipt["espresso_electronic_boundary"] == {
            "source": "&SYSTEM",
            "declared": {"assume_isolated": "mt"},
            "transferred_to_poscar": False,
            "physical_periodicity_inferred": False,
        }
        assert receipt["constraint_round_trip"] == "verified"
        rows = target.read_text().splitlines()[-3:]
        assert ["".join(r.split()[-3:]) for r in rows] == ["FFF", "TFT", "TTT"]
        np.testing.assert_allclose(
            read(target, format="vasp").cell,
            np.array([[0, 3, 0], [0, 0, 12], [4, 1, 0]]) * 0.52917721,
            rtol=1e-6,
        )
