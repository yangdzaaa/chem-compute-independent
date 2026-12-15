from io import StringIO
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from ase.io import read


def plan(data, family="md_interface", gate="PASS"):
    module = load_mcp_module("mcp_campaign_tools")
    assert Path(module.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    return module.chem_compute_campaign_plan_followups(
        {"task": {"task_id": "run1", "task_family": family, "gate_status": gate, "handoff": data}}
    )


@pytest.fixture
def interface():
    return dict(
        source="run1.xtc",
        topology="run1.tpr",
        length_unit="nm",
        center=9,
        neighbors=[7],
        cutoff_angstrom=2.0,
        target="aimd",
        equilibrated_after_ps=1,
        pbc=[True, True, True],
        frames=[
            dict(
                time_ps=i,
                particle_ids=[9, 7],
                symbols=["Pt", "O"],
                cell=[[1, 0, 0], [0, 1, 0], [0, 0, 2]],
                positions=[[0, 0, 0], [x, 0, 0]],
            )
            for i, x in enumerate([0.4, 0.4, 0.9, 0.85])
        ],
    )


def test_modal_environment_and_poscar(interface):
    out = plan(interface)
    assert out["can_promote_to_success"] is False
    entry = out["required_followups"][0]
    assert entry["coordination_histogram"] == {"0": 1, "1": 2}
    assert entry["time_ps"] == 2 and entry["particle_ids"] == [9, 7]
    atoms = read(StringIO(entry["poscar"]), format="vasp")
    assert atoms.get_chemical_symbols() == ["Pt", "O"]
    assert atoms.get_distance(0, 1, mic=True) == pytest.approx(1)
    assert entry["geometry_only"]


@pytest.mark.parametrize(
    "change",
    [
        dict(particle_ids=[7, 9]),
        dict(symbols=["Pt", "H"]),
        dict(time_ps=2),
        dict(positions=[[0, 0, 0], [float("nan"), 0, 0]]),
        dict(cell=[[0, 0, 0]] * 3),
    ],
)
def test_bad_frame(interface, change):
    interface["frames"][-1].update(change)
    assert plan(interface)["status"] == "BLOCK"


def test_no_gate_or_wrong_unit(interface):
    assert plan(interface, gate="PENDING")["status"] == "BLOCK"
    assert plan(dict(interface, length_unit="bohr"))["status"] == "BLOCK"
    assert plan({})["status"] == "BLOCK"
