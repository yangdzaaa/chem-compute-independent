"""A sampled block is a fixed interval, not an event count or a steady-state claim."""

from copy import deepcopy

import pytest
from _mcp_router_helpers import load_mcp_module
from test_kmc_router import _task


def test_first_last_fraction_review_survives_resume_and_uses_all_seeds():
    call = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    task = _task()
    handoff = task["handoff"]
    document = handoff["document"]
    (feed,) = document["rules"]
    feed["rate"]["reverse_s_inv"] = 0.0
    for name, rate in (("p1", 2.0), ("p2", 3.0)):
        rule = deepcopy(feed)
        rule["id"] = name
        rule["roles"][0].update(before="C", after="*")
        rule["rate"].update(forward_s_inv=rate, reservoir_change={name: 1})
        document["rules"].append(rule)
    definition = dict(products={"p1": 1.0, "p2": 1.0}, basis="gross_production", source="synthetic")
    tolerances = dict(coverage=1.0, pair_probability=1.0, tof_per_site_s=100.0)
    handoff["options"].update(
        detail="replicas",
        include_checkpoint=True,
        event_budget=1000,
        sampling_tolerance=tolerances,
        selectivity=definition,
    )

    def run():
        reply = call(dict(task=task))
        assert reply["status"] in ("partial", "ok"), reply.get("caveats")
        (model,) = reply["required_followups"]
        window = model["windows"]["production"]
        return model, window["block_sampling"]["first_last_comparison"]

    original, unchecked = run()
    assert (
        unchecked["status"] == "within_tolerance" and "selectivity" not in unchecked["observables"]
    )
    tolerances["selectivity"] = 0.001
    direct, review = run()
    assert direct["checkpoint"] == original["checkpoint"]
    assert review["status"] == "above_tolerance"
    result = review["observables"]["selectivity"]
    assert "uncertainty_evidence" not in result
    # P1/P2 counts on two trajectories: (1,8)+(2,7), then (3,1)+(5,2).
    # Last block is 8/11, not (3/4+5/7)/2.
    first, last = 1 / 6, 8 / 11
    if result["observable"]["reservoir"] == "p2":
        first, last = 1 - first, 1 - last
    assert result["first_fraction"] == pytest.approx(first)
    assert result["last_fraction"] == pytest.approx(last)
    assert result["last_minus_first_fraction"] == pytest.approx(last - first)
    handoff["options"]["event_budget"] = min(r["events_total"] for r in direct["replicas"])
    stopped, pending = run()
    assert stopped["windows"]["production"]["completed_replica_count"] == 1
    assert pending == {"status": "incomplete"}
    handoff["checkpoint"] = stopped["checkpoint"]
    handoff["options"]["event_budget"] = 1000
    resumed, checked = run()
    assert checked == review and resumed["checkpoint"] == direct["checkpoint"]
    # A stored complete trajectory can be reviewed without drawing new events.
    handoff["checkpoint"] = original["checkpoint"]
    definition.update(basis="net_production", products={"p1": 2.0, "p2": 1.0})
    tolerances["selectivity"] = 0.56
    reopened, weighted = run()
    assert all(r["events_this_call"] == 0 for r in reopened["replicas"])
    assert weighted["status"] == "within_tolerance"
    assert weighted["observables"]["selectivity"]["maximum_absolute_difference"] == pytest.approx(
        16 / 19 - 2 / 7
    )
    del handoff["checkpoint"]
    document["end_time_s"] = 0.2
    sparse, missing = run()
    assert missing["status"] == "incomplete"
    detail = missing["observables"]["selectivity"]
    assert detail["within_tolerance"] is None and detail["first_status"] == "zero_product_flux"
    # One observed zero-flux replica differs from a missing trajectory.
    last_blocks = [r["production_blocks"][-1]["selectivity"]["status"] for r in sparse["replicas"]]
    assert sorted(last_blocks) == ["defined", "zero_product_flux"]
    assert detail["last_status"] == "defined"
    del handoff["options"]["selectivity"]
    _, undefined = run()
    assert undefined["observables"]["selectivity"]["first_status"] == "product_definition_missing"
