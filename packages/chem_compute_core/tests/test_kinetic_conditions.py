import math

import pytest
from test_campaign_handoffs import plan
from test_open_kinetics import competition


def redox(voltage=0.1, temp=300.0):
    data = competition.__wrapped__()
    context = dict(temperature_k=temp, unit="eV", method_profile="test", reference_state="CHE")

    def state(formula, sites, charge=0):
        return dict(
            **context,
            formula=formula,
            sites=sites,
            charge=charge,
            g_ev=0.0,
            evidence="fixture",
            **({} if sites else dict(activity=1.0)),
        )

    data["species"] = {
        "*": state("", {"M": 1}),
        "H*": state("H", {"M": 1}),
        "H+": state("H", {}, 1),
        "e": state("", {}, -1),
    }
    data["initial"] = {"*": 1.0, "H*": 0.0}
    data["steps"] = [
        dict(
            data["steps"][0],
            **context,
            reactants={"*": 1, "H+": 1, "e": 1},
            products={"H*": 1},
            forward_barrier_ev=0.65,
        )
    ]
    data["che"] = dict(
        temperature_k=temp,
        potential_v=voltage,
        potential_reference_v=0.0,
        ph=0.0,
        ph_reference=0.0,
        convention=dict(potential_scale="SHE", potential_reference_scale="SHE"),
        electron="e",
        proton="H+",
        transfer_coefficients={"tsC": 0.5},
        model="linear_free_energy",
        reference_ref="fixture",
    )
    return data


@pytest.mark.parametrize("temp,voltage", [(300.0, 0.1), (350.0, -0.1)])
def test_balance(temp, voltage):
    out = plan(redox(voltage, temp), "microkinetics")
    assert out["status"] == "ok", out
    r = out["required_followups"][0]
    step = r["rates"][0]
    assert step["forward_barrier_ev"] == pytest.approx(0.65 + voltage / 2)
    assert step["reverse_barrier_ev"] == pytest.approx(0.65 - voltage / 2)
    ratio = math.exp(-voltage / (8.617333262e-5 * temp))
    assert step["forward_s_inv"] / step["reverse_s_inv"] == pytest.approx(ratio)
    assert r["coverage"]["H*"] == pytest.approx(ratio / (1 + ratio))
    assert not r["che"]["constant_potential_verified"]


def test_mismatch():
    data = redox()
    data["che"]["temperature_k"] = 325.0
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def check(data):
    result = plan(data, "microkinetics")
    assert result["status"] == "ok", result
    return result["required_followups"][0]


def test_multistart():
    data = redox()
    data["steady_review"] = dict(initials=[{"*": 0.0, "H*": 1.0}], coverage_tolerance=1e-6)
    out = check(data)
    assert out["steady_review"]["status"] == "consistent_sampled_endpoints"
    data["time_s"] = 1e-10
    assert check(data)["steady_review"]["status"] == "unresolved"


def test_control(competition):
    data = competition
    data["species"]["out"] = dict(data["species"]["CO"], pressure_bar=0.0)
    data["steps"].append(
        dict(data["steps"][0], reactants={"CO*": 1}, products={"out": 1, "*": 1}, ts="release")
    )
    data["steady_review"] = dict(
        initials=[{"*": 0.0, "CO*": 1.0, "N2*": 0.0}],
        coverage_tolerance=1e-6,
        product="out",
        step_ev=0.0001,
    )
    data["time_s"] = 150.0
    out = check(data)["steady_review"]
    assert sum(out["degree_of_rate_control"].values()) == pytest.approx(1, abs=1e-4)
    data["steady_review"]["step_ev"] = 1.0
    base = check(data)
    partial = base["steady_review"]
    assert partial["status"] == "consistent_sampled_endpoints"
    assert partial["control_unavailable"] == "invalid_barrier_perturbation"
    assert partial["perturbation_failure"]["shift_ev"] == -1.0
    assert "degree_of_rate_control" not in partial
    data["steady_review"]["step_ev"] = 0.0001
    assert check(data)["steady_review"] == out


def test_double_count():
    data = redox()
    data["species"]["H+"]["activity"] = 0.1
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_distinct(competition):
    competition["steps"] = competition["steps"][:1]
    competition["steady_review"] = dict(
        initials=[{"*": 0.5, "CO*": 0.0, "N2*": 0.5}], coverage_tolerance=1e-5
    )
    r = check(competition)["steady_review"]
    assert r["status"] == "distinct_stationary_candidates" and not r["uniqueness_proven"]
    assert r["same_conservation_class"] is False


def thermal(data):
    from test_campaign_molecular_kinetics import model

    report = model()["molecular"]
    for r in report["conformers"]:
        r["electronic_hartree"] -= 0.001
        r["thermal_correction_hartree"] = 0.001
    for row in [*data["species"].values(), *data["steps"]]:
        row["reference_state"] = "gas-1atm"
    data["species"]["A"] = data["species"].pop("CO")
    del data["species"]["A"]["g_ev"]
    data["steps"][0]["reactants"] = {"*": 1, "A": 1}
    data["molecular_thermal"] = dict(
        report=report,
        species="A",
        sha256="0" * 64,
        method_profile="test",
        formula="CO",
        alignment_ref="aligned-fixture",
        aligned_electronic_ev=0.0,
    )
    return data


def test_thermal(competition):
    data = thermal(competition)
    assert check(data)["species"]["A"]["g_ev"] == pytest.approx(0.027211386)
    data["molecular_thermal"]["report"]["conditions"]["temperature_k"] = 310.0
    assert plan(data, "microkinetics")["status"] == "BLOCK"
