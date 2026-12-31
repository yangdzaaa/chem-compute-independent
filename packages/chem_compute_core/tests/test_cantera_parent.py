"""Compare the same pressure-resolved open prediction with the actual Cantera adapter."""

import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Boltzmann, Planck, elementary_charge
from test_kinetic_conditions import redox

TOOL = "chem_compute_campaign_plan_followups"


def test_cantera_open_parent_reuses_standard_states_and_resolved_rates(tmp_path):
    ct = pytest.importorskip("cantera")
    task = skill_example("chem-reaction-kinetics", TOOL, case="cantera-pathway")["task"]
    mapped = task["handoff"]["cantera_mapped"]
    mapped.pop("sensitivity")
    mapped["selectivity_products"] = ["B", "C"]
    model = mapped.pop("network")
    model["species"]["C"] = dict(model["species"]["B"], standard_pressure_bar=1.25)
    model["steps"].append(dict(
        model["steps"][-1], ts="other", products={"C": 1, "*": 1},
        forward_barrier_ev=0.81, connectivity_evidence="synthetic second release",
    ))
    source = dict(task, task_id="internal", handoff=model)
    task.update(task_id="native", depends_on=["internal"], cantera_from_task={"task_id": "internal"})
    scope = dict(task_family="bridge_batch", batch_ref="engine", project_id="comparison",
                 source_ref="analytic", changes_only=True, detail_ids=["internal", "native"])
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        assert call_mcp_tool(server, TOOL, {"task": dict(task_family="microkinetics", schema="backend_probe")}, 3)
        numbers = count(5)

        def call(**kwargs):
            return call_mcp_tool(server, TOOL, {"task": scope | kwargs}, next(numbers))

        def run(parent, child=task):
            batch = call(items=[child, parent])
            return batch["details"]

        baseline = call(items=[task, source])
        records = baseline["details"]
        assert records["native"]["status"] == "ok", records["native"]["caveats"]
        native, = records["native"]["required_followups"]
        prediction, = records["internal"]["required_followups"]
        assert native["cantera_version"] == ct.__version__
        assert native["gas_pressure_pa"] == pytest.approx(75000.0)
        assert native["gas_standard_pressures_bar"] == {"A": 0.5, "B": 2.0, "C": 1.25}
        link = native["parent_comparison"]
        assert link["task_id"] == "internal" and len(link["parent_sha256"]) == 64
        assert link["gas_partial_pressures_bar"] == {"A": 0.75, "B": 0, "C": 0}
        assert link["reference_state"] == "gas" and link["method_profile"] == "test"
        assert link["normalization"] == "per_reference_site"
        assert link["history_max_abs_coverage_difference"] < 1e-8
        assert link["history_max_abs_net_flux_difference_per_site_s"] < 1e-8
        assert link["max_abs_selectivity_difference"] < 1e-8
        assert native["scientific_qualification"] == "not_assessed"
        k = Boltzmann * 300 / Planck
        kt = Boltzmann * 300 / elementary_charge
        a, b, c = [k * math.exp(-v / kt) for v in (0.76, 0.79, 0.81)]
        decay = 2.5*a + b + c
        for row, ref in zip(native["history"], prediction["history"], strict=True):
            assert row["time_s"] == ref["time_s"]
            theta = -1.5 * a * math.expm1(-decay * row["time_s"]) / decay
            assert row["coverage"]["X"] == pytest.approx(theta, abs=1e-8)
            for name, rate in {"B": b, "C": c}.items():
                assert row["reservoir_production_per_site_s"][name] == pytest.approx(rate * theta, abs=1e-8)
                if theta > 0:
                    assert row["selectivity"][name] == pytest.approx(rate / (b + c))

        changed = deepcopy(source)
        changed["handoff"]["species"]["A"]["pressure_bar"] = 0.25
        updated = call(since_token=baseline["snapshot_token"], changes=[changed])
        assert updated["recomputed"] == 2
        second, = updated["details"]["native"]["required_followups"]
        assert second["gas_pressure_pa"] == pytest.approx(25000)
        assert second["parent_comparison"]["parent_sha256"] != link["parent_sha256"]
        assert second["endpoint"]["coverage"]["X"] < native["endpoint"]["coverage"]["X"]

        ambiguous = deepcopy(task)
        ambiguous["handoff"]["cantera_mapped"]["network"] = model
        assert run(source, ambiguous)["native"]["caveats"] == ["provide_one_cantera_network_source"]
        assert run(source, dict(task, system_ref="other"))["native"]["status"] == "BLOCK"
        loss = deepcopy(source)
        gas = loss["handoff"]["species"]["A"]
        gas["activity"] = gas.pop("pressure_bar") / gas.pop("standard_pressure_bar")
        blocked = run(loss)
        assert blocked["internal"]["status"] == "ok"
        assert "explicit_ideal_gas_pressure" in str(blocked["native"]["caveats"])
        electrochemical = run(dict(source, handoff=redox()))
        assert electrochemical["internal"]["status"] == "ok"
        assert "electrochemical_conditions" in str(electrochemical["native"]["caveats"])
        assert run(source)["native"]["required_followups"] == [native]


def test_cantera_temperature_and_activity_page_match_recorded_endpoint(tmp_path):
    pytest.importorskip("cantera")
    task = skill_example("chem-reaction-kinetics", TOOL, case="cantera-pathway")["task"]
    mapped = task["handoff"]["cantera_mapped"]
    mapped.pop("sensitivity")
    model = mapped.pop("network")
    model.update(
        page=dict(offset=1, limit=3),
        condition_sweep=dict(
            temperatures=[
                dict(temperature_k=t, species_g_ev=dict.fromkeys(model["species"], 0.0),
                     forward_barriers_ev=dict(ads=barrier, release=0.79), evidence=f"analytic at {t} K")
                for t, barrier in ((300, 0.76), (340, 0.78))
            ],
            reservoir_cases=[
                dict(id="lean", activities={"A": 0.25}, evidence="dilute fixture"),
                dict(id="rich", activities={"A": 2.5}, evidence="concentrated fixture"),
            ],
        ),
    )
    source = dict(task, task_id="grid", handoff=model)
    task.update(task_id="warm", depends_on=["grid"], cantera_from_task={"task_id": "grid", "condition_index": 2})
    missing = dict(task, task_id="missing", cantera_from_task={"task_id": "grid", "condition_index": 0})
    rich = dict(task, task_id="rich", cantera_from_task={"task_id": "grid", "condition_index": 3})
    scope = dict(task_family="bridge_batch", detail_ids=["grid", "warm", "rich", "missing"])
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        args = dict(task=dict(scope, items=[missing, task, rich, source]))
        records = call_mcp_tool(server, TOOL, args, 3)["details"]
        assert records["grid"]["status"] == "ok"
        assert records["warm"]["status"] == "ok", records["warm"]["caveats"]
        assert records["missing"]["caveats"] == ["cantera_condition_not_on_recorded_page"]
        grid, = records["grid"]["required_followups"]
        for key, index, activity in [("warm", 2, 0.25), ("rich", 3, 2.5)]:
            native, = records[key]["required_followups"]
            assert native["temperature_k"] == 340
            assert native["gas_pressure_pa"] == pytest.approx(activity * 50000)
            link = native["parent_comparison"]
            assert link["comparison_scope"] == "recorded_endpoint"
            assert "history_max_abs_coverage_difference" not in link
            assert link["condition_index"] == index and link["grid_sha256"] == grid["grid_sha256"]
            assert link["temperature_evidence"] == "analytic at 340 K"
            assert link["reservoir"]["activities"] == {"A": activity}
            assert link["gas_partial_pressures_bar"]["A"] == pytest.approx(activity * 0.5)
            assert abs(link["coverage_difference"]["X"]) < 1e-8
            assert abs(link["net_flux_difference_per_site_s"]["B"]) < 1e-8
            # The active case uses a different adsorption barrier, not the baseline.
            theta = activity / (1 + activity + math.exp(-0.01 * elementary_charge / (Boltzmann * 340)))
            assert native["endpoint"]["coverage"]["X"] == pytest.approx(theta, abs=1e-8)
