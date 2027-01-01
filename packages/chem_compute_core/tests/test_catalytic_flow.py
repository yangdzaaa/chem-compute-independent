import pytest
from test_campaign_handoffs import plan
from test_open_kinetics import competition as competition
from test_parallel_channels import network


def loop(data):
    data = network(data)
    del data["steady_review"]["barrier_covariance_ev2"]
    data["species"]["I"] = dict(data["species"]["CO*"])
    data["initial"]["I"] = 0.0
    data["steady_review"]["initials"][0]["I"] = 0.0
    for step in data["steps"][1:]:
        step["reactants"] = {"I": 1}
    data["steps"].append(
        dict(
            data["steps"][0],
            reactants={"CO*": 1},
            products={"I": 1},
            ts="convert",
            connectivity_evidence="convert.irc",
        )
    )
    return data


def test_analytic_loop(competition):
    data = loop(competition)
    out = plan(data, "microkinetics")["required_followups"][0]
    # 2*vac - CO = CO - I = 2I and vac+CO+I=1.
    assert out["coverage"] == pytest.approx({"*": 5 / 13, "CO*": 6 / 13, "I": 2 / 13})
    k = out["rates"][0]["forward_s_inv"]
    for r in out["rates"]:
        assert r["net_flux_per_site_s"] == pytest.approx(
            (2 if r["ts"] in {"P", "Q"} else 4) * k / 13
        )
        assert r["forward_flux_per_site_s"] - r["reverse_flux_per_site_s"] == pytest.approx(
            r["net_flux_per_site_s"]
        )
    assert sum(out["reservoir_production_per_site_s"].values()) == pytest.approx(0, abs=1e-10)
    assert sum(out["steady_review"]["degree_of_rate_control"].values()) == pytest.approx(
        1, abs=1e-4
    )


def test_unresolved_flux(competition):
    data = network(competition)
    for key in ("P", "Q"):
        data["species"][key]["pressure_bar"] = 2.0 - 1e-11
    out = plan(data, "microkinetics")["required_followups"][0]
    review = out["steady_review"]
    assert "selectivity" not in review and "degree_of_rate_control" not in review
    assert review["control_unavailable"] == "net_flux_below_resolution"

    data["species"]["P"]["pressure_bar"] = 3.0
    out = plan(data, "microkinetics")["required_followups"][0]
    assert out["reservoir_production_per_site_s"]["P"] < -out["flux_resolution_per_site_s"]["P"]
    assert out["steady_review"]["control_unavailable"] == "negative_net_product"
    assert "selectivity" not in out["steady_review"]


@pytest.mark.parametrize("key", ["formula", "charge", "sites"])
def test_broken_loop(competition, key):
    data = loop(competition)
    data["species"]["I"][key] = {"formula": "N", "charge": 1, "sites": {"M": 2}}[key]
    assert plan(data, "microkinetics")["status"] == "BLOCK"
