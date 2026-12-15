import math

import pytest
from test_campaign_handoffs import plan
from test_open_kinetics import competition as competition


def network(data):
    del data["species"]["N2"], data["species"]["N2*"], data["initial"]["N2*"]
    data["steps"] = data["steps"][:1]
    for name in ("P", "Q"):
        data["species"][name] = dict(data["species"]["CO"], pressure_bar=0.0)
        data["steps"].append(
            dict(
                data["steps"][0],
                reactants={"CO*": 1},
                products={name: 1, "*": 1},
                ts=name,
                connectivity_evidence=name + ".irc",
            )
        )
    data["steady_review"] = dict(
        initials=[{"*": 0.0, "CO*": 1.0}],
        coverage_tolerance=1e-6,
        product="P",
        step_ev=0.0001,
        products=["P", "Q"],
        barrier_covariance_ev2=[[0.0, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]],
    )
    data["time_s"] = 150.0
    return data


def test_selectivity(competition):
    out = plan(network(competition), "microkinetics")
    assert out["status"] == "ok", out
    review = out["required_followups"][0]["steady_review"]
    assert review["selectivity"] == pytest.approx({"P": 0.5, "Q": 0.5})
    assert review["selectivity_sigma"]["P"] == pytest.approx(
        math.sqrt(2) * 0.001 / (4 * 8.617333262e-5 * 300), rel=1e-4
    )
    assert sum(review["degree_of_rate_control"].values()) == pytest.approx(1.0, abs=1e-4)


def test_duplicate(competition):
    data = competition
    data["steps"].append(dict(data["steps"][0], ts="copy"))
    assert plan(data, "microkinetics")["status"] == "BLOCK"
    data["steps"][-1]["connectivity_evidence"] = "another.irc"
    assert plan(data, "microkinetics")["status"] == "ok"


def test_extrapolation():
    from test_kinetic_conditions import redox

    data = redox()
    data["che"]["potential_range_v"] = [-0.2, 0.0]
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_correlated(competition):
    data = network(competition)
    matrix = data["steady_review"]["barrier_covariance_ev2"]
    matrix[1][2] = matrix[2][1] = 1e-6
    r = plan(data, "microkinetics")["required_followups"][0]
    assert r["steady_review"]["selectivity_sigma"]["P"] < 1e-9
    matrix[1][2] = matrix[2][1] = 2e-6
    assert plan(data, "microkinetics")["status"] == "BLOCK"
