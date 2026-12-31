"""Recovered grid profiles through the documented compute MCP route."""

import hashlib
from itertools import count

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)

from .test_workbench_fields import native_field

CELL = np.array([[5., 0, 0], [3., 4, 0], [0., 0, 2.]])
PROFILE = np.broadcast_to(np.array([5., 5., 6., 8., 10., 9., 7., 7.])[:, None, None], (8, 2, 2))
ION = ".5 .25 .5"


def outcar(fermi=1.5, spin=1):
    return f"""vasp.6.4.3
 ISPIN = {spin}   NIONS = 1   NGXF = 8  NGYF = 2  NGZF = 2
 LVHAR = T
 direct lattice vectors reciprocal lattice vectors
 5 0 0
 3 4 0
 0 0 2
 Iteration 1( 1)
 aborting loop because EDIFF is reached
 E-fermi : {fermi}
 POSITION TOTAL-FORCE
 ---------
 3.25 1 1 .01 0 0
 ---------
 General timing and accounting informations
"""


@pytest.fixture(scope="module")
def charge():
    with start_mcp_server("compute") as server:
        initialize_mcp(server)
        ids = count(2)

        def invoke(folder, operation="work_function", **attrs):
            request = skill_example("chem-vasp-real-compute-runbook", "vasp_charge_post_check",
                                    case="slab_work_function")
            options = request["arguments"].get(operation, {})
            request["arguments"] = {"workdir": str(folder), operation: {**options, **attrs}}
            envelope = call_mcp_tool(server, "chem_compute_call_tool", request, next(ids))
            assert envelope.get("result"), envelope.get("error")
            return envelope["result"]

        yield invoke


def test_tilted_slab_asymmetric_work_functions_and_partial_review(tmp_path, charge):
    from pymatgen.io.vasp.outputs import Locpot

    log, grid = tmp_path / "OUTCAR", tmp_path / "LOCPOT"
    log.write_text(outcar())
    grid.write_bytes(native_field([PROFILE], cell=CELL, positions=ION))
    result = charge(tmp_path)
    assert result["status"] == "review", result
    assert result["outcar_positions_checked"] and result["outcar_lattice_checked"] and result["outcar_grid_checked"]
    assert result["potential_definition"] == "ionic_hartree"
    assert result["outcar_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert result["source_sha256"] == hashlib.sha256(grid.read_bytes()).hexdigest()
    # b x c = (8,-6,0); V = 40, |b x c| = 10, d = 4, not |a| = 5.
    assert result["normal_cartesian"] == pytest.approx([.8, -.6, 0])
    assert result["distance_angstrom"] == pytest.approx(np.arange(8)*.5)
    reference = Locpot.from_file(grid).get_average_along_axis(0)
    assert result["planar_potential_ev"] == pytest.approx(reference)
    assert result["sides"]["upper"]["work_function_ev"] == pytest.approx(5.5)
    assert result["sides"]["lower"]["work_function_ev"] == pytest.approx(3.5)
    shifted = charge(tmp_path, origin_fraction=.125)
    assert shifted["native_fraction"][0] == .125 and shifted["planar_potential_ev"][-1] == 5
    changed = PROFILE.copy()
    changed[-1] += 1
    grid.write_bytes(native_field([changed], cell=CELL, positions=ION))
    partial = charge(tmp_path)
    assert partial["status"] == "partial"
    assert partial["sides"]["lower"]["work_function_ev"] == pytest.approx(3.5)
    assert partial["sides"]["upper"]["reason"] == "nonflat_vacuum_window"
    assert partial["sides"]["upper"]["work_function_ev"] is None


def test_work_function_rejects_conflicting_sources_and_implicit_spin(tmp_path, charge):
    log, grid = tmp_path / "OUTCAR", tmp_path / "LOCPOT"
    log.write_text(outcar(spin=2))
    for reason, raw in (
        ("locpot_outcar_lattice_mismatch", native_field([PROFILE], cell=CELL*2, positions=ION)),
        ("locpot_outcar_position_mismatch", native_field([PROFILE], cell=CELL, positions=".5625 .25 .5")),
        ("locpot_outcar_fine_grid_mismatch", native_field([PROFILE[:-1]], cell=CELL, positions=ION)),
        ("two_channel_locpot_requires_explicit_spin_selection", native_field([PROFILE, PROFILE+1], cell=CELL, positions=ION)),
    ):
        grid.write_bytes(raw)
        assert charge(tmp_path)["reason"] == reason
    assert charge(tmp_path, component="spin_up")["sides"]["upper"]["work_function_ev"] == pytest.approx(5.5)
    assert charge(tmp_path, component="spin_down")["sides"]["upper"]["work_function_ev"] == pytest.approx(6.5)
    log.write_text(outcar().replace("LVHAR = T", "LVHAR = T LVTOT = T"))
    assert charge(tmp_path)["reason"] == "conflicting_locpot_definitions"
    log.write_text(outcar().replace(" E-fermi : 1.5", ""))
    assert charge(tmp_path)["reason"] == "final_outcar_fermi_required"


def test_charge_series_cannot_borrow_one_vacuum_for_multiple_fermi_levels(tmp_path, charge):
    options = dict(vacuum_side="upper", reference_energy_ev=4.5, locpot_windows={"upper": [.75, 1]},
                   points=[{"charge_e": n, "outcar": f"out{n}", "locpot": "pot0"} for n in range(3)])
    for n in range(3):
        (tmp_path / f"pot{n}").write_bytes(native_field(
            [PROFILE.transpose(1, 2, 0)+n, PROFILE.transpose(1, 2, 0)+n+1], cell=CELL[[1, 2, 0]], positions=".25 .5 .5"
        ))
        (tmp_path / f"out{n}").write_text(
            outcar(1.5-n/2, spin=2).replace("5 0 0\n 3 4 0\n 0 0 2", "3 4 0\n 0 0 2\n 5 0 0")
            .replace("NGXF = 8", "NGXF = 2").replace("NGZF = 2", "NGZF = 8")
        )

    def run():
        return charge(tmp_path, "fixed_charge_series", **options)

    assert run()["reason"] == "two_channel_locpot_requires_explicit_spin_selection"
    options["locpot_component"] = "spin_down"
    assert run()["reason"] == "distinct_charge_series_locpot_sources_required"
    for n, point in enumerate(options["points"]):
        point["locpot"] = f"pot{n}"
    correct = run()
    assert correct["status"] == "review", correct
    assert correct["points"][0]["potential_v"] == pytest.approx(2.)
    (tmp_path / "pot2").write_bytes((tmp_path / "pot1").read_bytes())
    assert run()["reason"] == "distinct_charge_series_locpot_sources_required"
