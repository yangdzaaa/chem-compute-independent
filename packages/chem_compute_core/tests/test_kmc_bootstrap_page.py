"""A compact page is not an event-selection filter for bootstrap first passage."""

import math
from copy import deepcopy

from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import skill_example
from scipy.constants import Boltzmann, Planck, elementary_charge

TOOL = "chem_compute_campaign_plan_followups"


def test_bootstrap_reuses_unpaged_tracked_rules_after_reopening(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    run = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    fit = skill_example("chem-reaction-kinetics", TOOL, case="correlated_adsorption")["task"]
    fit["task_id"] = "fit"
    fit["handoff"]["max_forward_solves"] = 1000
    document = fit["handoff"]["document"]
    document["settings"] = dict(starts=1, bootstrap_replicates=3)
    document["parameters"][0]["initial_ev"] = 0.0
    held = deepcopy(document["conditions"][0])
    held.update(id="half", group="half", partition="holdout",
                source=dict(kind="synthetic", ref="analytical half-activity adsorption"))
    held["network"]["species"]["CO"]["activity"] = 0.5
    kt = 300 * Boltzmann
    k = kt / Planck * math.exp(-0.77 * elementary_charge / kt)
    for obs in held["observations"]:
        obs["value"] = (1 - math.exp(-1.5 * k * obs["time"]["end_s"])) / 3
    document["conditions"].append(held)

    def task(name, **kwargs):
        return dict(task_id=name, task_family="microkinetics", gate_status="PASS", **kwargs)

    scope = dict(task_family="bridge_batch", project_id="audit", batch_ref="passage",
                 source_ref="synthetic", changes_only=True)
    items = [fit]
    deps = []
    for i in range(3):
        forward, child = f"forward{i}", f"sites{i}"
        deps.append(child)
        items.append(task(forward, handoff=dict(model="open", time_s=1.0), depends_on=["fit"],
                          fit_from_task=dict(task_id="fit", condition_id="half", bootstrap_index=i,
                                             max_validation_weighted_rmse=0.001)))
        doc = dict(
            lattice=dict(mode="explicit", source="synthetic", sites=[
                dict(id=name, site_type="A", initial="*") for name in ("L", "R")]),
            site_types={"A": ["*", "X*"]},
            network=dict(site_type_pools=dict(A="M"), evidence_kind="synthetic"),
            rules=[dict(id="adsorb", roles=[dict(site_type="A", before="*", after="X*")],
                        rate=dict(mode="open_network", ts="ads", factor_per_assignment=1.0,
                                  mapping_source="synthetic"))],
            seeds=[2 * i, 2 * i + 1], end_time_s=1.0, equilibration_s=0.0, track_exposure=["adsorb"],
        )
        options = dict(detail="compact", row_offset=1, row_limit=1, event_budget=1000)
        items.append(task(child, handoff=dict(model="lattice_kmc", document=doc, options=options),
                          depends_on=[forward], spatial_from_task=dict(
                              task_id=forward, mapping_ref="synthetic", products=["CO"])))
    stored = run(dict(task=dict(scope, items=items, detail_ids=deps)))
    assert stored["status"] == "ok"
    parents = [stored["details"][key]["required_followups"][0] for key in deps]
    assert all(p["windows"]["production"]["event_exposure"] == [] for p in parents)

    def project(rule):
        reducer = task("pooled", depends_on=deps, handoff=dict(model="lattice_kmc"),
                       spatial_bootstrap=dict(first_passage_rules=[rule]))
        result = run(dict(task=dict(scope, since_token=stored["snapshot_token"],
                                    changes=[reducer], detail_ids=["pooled"])))
        assert result["solver_invocations"] == 0 and result["reused"] == len(items)
        return result["details"]["pooled"]

    pooled = project("adsorb")
    assert pooled["status"] == "ok", pooled.get("caveats")
    draws = pooled["required_followups"][0]["conditions"]["half"]["first_passage_by_draw"]
    for draw, parent in zip(draws, parents, strict=True):
        rule = draw["rules"]["adsorb"]
        assert rule["observed_events"] == sum(row["events_total"] for row in parent["replicas"])
    assert draws[0]["rules"]["adsorb"]["status"] == "exposed_without_event"
    assert draws[1]["rules"]["adsorb"]["status"] == "observed"
    assert project("not-selected")["caveats"] == ["paired_spatial_first_passage_requires_tracked_rules"]
