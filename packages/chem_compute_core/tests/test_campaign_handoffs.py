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


@pytest.fixture
def kinetics():
    action = load_mcp_module("project_vasp")._ProjectVaspActions(None)
    states = [
        dict(
            state_id=name,
            unit="eV",
            method_profile="test",
            temperature_k=300,
            delta_static_ev=energy,
            delta_frequency_ev=0.0,
            delta_reference_ev=0.0,
            evidence=[name + "-freq"],
            net_formula="H2",
            charge=0,
            site="top",
            reference_state="gas-1bar",
            imaginary_modes=int(name == "TS"),
            trajectory=dict(
                identity="graph_preserved",
                retain_original_label=True,
                initial={"bonds": [[0, 1]]},
                final={"bonds": [[0, 1]]},
            ),
        )
        for name, energy in [("A", 0.0), ("B", 0.02), ("TS", 0.8)]
    ]
    energy = action.free_energy(
        dict(
            states=states,
            method_profile="test",
            temperature_k=300,
            reference_stoichiometry={s["state_id"]: {"H2": -1} for s in states},
        )
    )
    return dict(
        free_energy=energy,
        steps=[
            dict(
                reactant="A",
                product="B",
                ts="TS",
                verified_endpoints=["A", "B"],
                connectivity_evidence="irc.log",
            )
        ],
        initial={"A": 1.0, "B": 0.0},
        time_s=1.0,
    )


def test_transient(kinetics):
    import math

    result = plan(kinetics, "microkinetics")["required_followups"][0]
    step = result["rates"][0]
    kf, kr = step["forward_s_inv"], step["reverse_s_inv"]
    assert kf / kr == pytest.approx(math.exp(-0.02 / (8.617333262e-5 * 300)))
    assert result["coverage"]["B"] == pytest.approx(kf / (kf + kr) * (1 - math.exp(-(kf + kr))))
    assert result["residual_s_inv"] > 0


@pytest.mark.parametrize(
    "change",
    [
        {"unit": "Ha"},
        {"reference_state": "solution"},
        {"reference_stoichiometry": {"H": -2}},
        {"temperature_k": 310},
        {"charge": 1},
        {"imaginary_modes": 0},
        {"evidence": []},
        {"delta_g_ev": 0.9},
        {"delta_static_ev": 0.01, "delta_g_ev": 0.01},
    ],
)
def test_bad_ts(kinetics, change):
    kinetics["free_energy"]["rows"][-1].update(change)
    assert plan(kinetics, "microkinetics")["status"] == "BLOCK"


def test_bad_connectivity(kinetics):
    kinetics["steps"][0]["verified_endpoints"] = ["B", "C"]
    assert plan(kinetics, "microkinetics")["status"] == "BLOCK"
