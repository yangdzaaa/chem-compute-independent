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
