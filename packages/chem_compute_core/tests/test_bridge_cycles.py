import pytest
from test_campaign_handoffs import plan
from test_campaign_molecular_kinetics import model
from test_periodic_neb_handoff import network, receipt


def case():
    data = model()
    run = data.pop("molecular")
    r = run["reactions"][0]
    r.update(label="f", stoichiometry={"A": -1, "B": 1}, cycle_energy_kj_mol=r["delta_g_kj_mol"])
    run["reactions"].append(
        dict(
            status="complete",
            label="b",
            reactants={"B": 1},
            products={"A": 1},
            stoichiometry={"A": 1, "B": -1},
            delta_g_kj_mol=-r["delta_g_kj_mol"],
            cycle_energy_kj_mol=-r["delta_g_kj_mol"],
        )
    )
    run.update(id="gas", closures=[dict(terms={"f": 1, "b": 1}, residual_kj_mol=0.0)])
    data.update(
        molecular=dict(schema_version="molecular.cycles.v1", analysis_id="batch", runs=[run]),
        case_id="gas",
    )
    return data


def test_closure():
    data = case()
    r = plan(data, "microkinetics")
    assert r["status"] == "ok", r
    result = r["required_followups"][0]
    assert len(result["rates"]) == 1 and result["cycle"]["case_id"] == "gas"
    assert result["fractions"] == pytest.approx(
        plan(model(), "microkinetics")["required_followups"][0]["fractions"]
    )


@pytest.mark.parametrize("change", ["stoich", "energy", "id", "repeat"])
def test_block(change):
    data = case()
    run = data["molecular"]["runs"][0]
    if change == "stoich":
        run["closures"][0]["terms"]["b"] = -1
    if change == "energy":
        run["reactions"][1]["cycle_energy_kj_mol"] += 1
    if change == "id":
        data["case_id"] = "other"
    if change == "repeat":
        data["molecular"]["runs"].append(run)
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_tst_direction():
    r = receipt()
    r["endpoint_comparison"]["tst"] = dict(
        status="review",
        transmission_coefficient=1.0,
        scope="unimolecular_harmonic",
        forward_s_inv=1.0,
        reverse_s_inv=1.0,
        forward_log_s_inv=0.0,
        reverse_log_s_inv=0.0,
    )
    assert plan(network(r), "microkinetics")["status"] == "BLOCK"


def test_no_repeated_correction():
    from test_kinetic_conditions import thermal
    from test_open_kinetics import competition

    data = thermal(competition.__wrapped__())
    out = plan(data, "microkinetics")["required_followups"][0]["molecular_thermal"]
    assert sum(out["components_ev"].values()) == pytest.approx(out["correction_ev"])
    data["molecular_thermal"]["applied_corrections"] = ["standard_state"]
    assert plan(data, "microkinetics")["status"] == "BLOCK"


@pytest.mark.parametrize("integrated", [False, True])
def test_rotor_replacement_in_kinetic_receipt(integrated):
    import numpy as np
    from chem_compute_core.molecular_thermochemistry import classical_rotor
    from scipy.constants import Avogadro, elementary_charge, physical_constants
    from test_kinetic_conditions import thermal
    from test_open_kinetics import competition

    data = thermal(competition.__wrapped__())
    report = data["molecular_thermal"]["report"]
    conditions = report["conditions"]
    conditions["rrho_confirmed"] = True
    state = report["conformers"][0]
    state.update(frequencies_cm1=[100.0], scan_max_step_deg=15.0, scan_closure_kj_mol=0.0)
    rotor = dict(
        mode_index=0,
        frequency_cm1=100.0,
        stationary_sha256=state["sha256"],
        segment_index=0,
        temperature_k=300.0,
        scan_path="scan.csv",
        scan_sha256="a" * 64,
        method=conditions["method"],
        basis=conditions["basis"],
        environment=conditions["environment"],
    )
    if integrated:
        rotor.update(moment_amu_angstrom2=12.0, symmetry_number=2, separate_conformer_wells=False)
        scan = np.column_stack((np.arange(0, 361, 15), np.zeros(25)))
        rotor.update(classical_rotor(scan, 100.0, 300.0, rotor))
        state["integrated_rotor"] = rotor
    else:
        rotor["replacement_minus_rrho_kj_mol"] = 2.0
        state["external_rotor"] = rotor
    delta = rotor["replacement_minus_rrho_kj_mol"]
    state["g_hartree"] += delta * 1000 / (Avogadro * physical_constants["Hartree energy"][0])
    report["ensembles"]["A"]["g_hartree"] = state["g_hartree"]
    for key in ("forward_barrier_kj_mol", "delta_g_kj_mol"):
        report["reactions"][0][key] -= delta
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out.get("caveats")
    value = out["required_followups"][0]["molecular_thermal"]
    assert value["components_ev"]["rotor"] == pytest.approx(
        delta * 1000 / (Avogadro * elementary_charge)
    )
    assert sum(value["components_ev"].values()) == pytest.approx(value["correction_ev"])
    rotor["scan_sha256"] = state["sha256"]
    assert plan(data, "microkinetics")["status"] == "BLOCK"
