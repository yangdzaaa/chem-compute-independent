import pytest
from test_campaign_handoffs import plan
from test_open_kinetics import competition


def network(report):
    data = competition.__wrapped__()
    for s in [*data["species"].values(), *data["steps"]]:
        s["method_profile"] = report["method_profile"]["profile_id"]
    for old, name in (("CO", "H"), ("CO*", "H_top")):
        data["species"][name] = dict(data["species"].pop(old), formula="H")
    data["initial"]["H_top"] = data["initial"].pop("CO*")
    data["steps"][0].update(
        reactants={"H": 1, "*": 1}, products={"H_top": 1}, ts="tsH", connectivity_evidence="tsH.irc"
    )
    data["species"]["H_bridge"] = dict(data["species"]["H_top"], g_ev=0.2)
    data["initial"]["H_bridge"] = 0.0
    step = dict(
        data["steps"][0],
        reactants={"H_top": 1},
        products={"H_bridge": 1},
        ts="diffusion",
        connectivity_evidence=report["qualification_id"],
    )
    del step["forward_barrier_ev"]
    step["neb"] = dict(
        report=report,
        method_version="1",
        reference_state="fixture-1bar",
        tolerance_ev=1e-5,
        initial="H_top",
        final="H_bridge",
    )
    data["steps"].append(step)
    return data


def receipt():
    states = {
        k: dict(
            status="computed",
            outcar_sha256="f" * 64,
            temperature_k=300.0,
            includes_zero_point_energy=True,
            frequency_correction_ev=v,
            zero_point_energy_ev=0.01,
            excluded_imaginary_mode_indices=[1] if k == "transition" else [],
        )
        for k, v in [("initial", 0.01), ("final", 0.01), ("transition", 0.04)]
    }

    def terms(barrier):
        return dict(
            electronic_barrier_ev=barrier,
            zero_point_corrected_barrier_ev=barrier,
            harmonic_free_energy_barrier_ev=barrier + 0.03,
        )

    return dict(
        qualification_ceiling="internal_review_candidate",
        gate=dict(status="pass"),
        qualification_id="neb",
        method_profile=dict(profile_id="test", profile_version="1"),
        transition_image_id="01",
        forward_barrier_ev=0.8,
        reverse_barrier_ev=0.6,
        reaction_energy_ev=0.2,
        harmonic_barriers=dict(
            status="review",
            temperature_k=300.0,
            transition_image_id="01",
            states=states,
            forward=terms(0.8),
            reverse=terms(0.6),
            reaction_harmonic_free_energy_ev=0.2,
        ),
        endpoint_comparison=dict(
            status="review",
            reaction_free_energy_ev=0.2,
            closure_error_ev=0.0,
            constant_potential_barrier=False,
        ),
    )


def test_direction_and_thermal_closure():
    import math

    from scipy.constants import Boltzmann, Planck, electron_volt

    r = receipt()
    h = r["harmonic_barriers"]
    h["direction"] = dict(status="review", downhill_relaxations_verified=False)
    tst = dict(
        status="review",
        scope="unimolecular_harmonic",
        transmission_coefficient=1.0,
        mode_direction_verified=True,
        direction=h["direction"],
    )
    r["endpoint_comparison"]["tst"] = tst
    kt = Boltzmann * 300
    for side in ("forward", "reverse"):
        log = (
            math.log(kt / Planck) - h[side]["harmonic_free_energy_barrier_ev"] * electron_volt / kt
        )
        tst[side + "_log_s_inv"] = log
        tst[side + "_s_inv"] = math.exp(log)
    for state in h["states"].values():
        state.update(
            vibrational_internal_energy_ev=state["frequency_correction_ev"],
            vibrational_entropy_ev_per_k=0.0,
        )
    for side in ("forward", "reverse"):
        h[side].update(
            delta_vibrational_energy_ev=0.03, delta_entropy_ev_per_k=0.0, closure_error_ev=0.0
        )
    assert plan(network(r), "microkinetics")["status"] == "ok"
    h["reverse"]["delta_entropy_ev_per_k"] = 0.001
    assert plan(network(r), "microkinetics")["status"] == "BLOCK"
    h["reverse"]["delta_entropy_ev_per_k"] = 0.0
    h["direction"] = dict(status="blocked")
    assert plan(network(r), "microkinetics")["status"] == "BLOCK"


def test_neb():
    data = network(receipt())
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out
    step = out["required_followups"][0]["rates"][-1]
    assert step["forward_barrier_ev"] == pytest.approx(0.83)
    assert step["reverse_barrier_ev"] == pytest.approx(0.63)
    assert step["neb_evidence"]["status"] == "review"


def test_direction_and_electrode_scope_stdio():
    from math import exp

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from scipy.constants import Boltzmann, Planck, electron_volt

    call = "chem_compute_campaign_plan_followups"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=call, detail="full"),
            2,
        )
        assert schema["tools"][0]["inputSchema"]
        report = receipt()
        data = network(report)
        update = skill_example("chem-reaction-kinetics", call, case="strict-neb-directions")
        data["steps"][-1]["neb"].update(update["task"]["handoff"]["steps"][0]["neb"])
        request = dict(
            task=dict(
                task_id="saddle",
                task_family="microkinetics",
                gate_status="PASS",
                handoff=dict(data, model="open"),
            )
        )
        reject = call_mcp_tool(process, call, request, 3)
        assert reject["caveats"] == ["neb_downhill_handoffs_not_verified"]
        direction = dict(
            status="review",
            downhill_relaxations_verified=True,
            downhill={
                side: dict(status="review", segments=[dict(outcar_sha256=char * 64)])
                for side, char in (("forward", "a"), ("reverse", "b"))
            },
        )
        harmonic = report["harmonic_barriers"]
        harmonic["direction"] = direction
        thermal = Boltzmann * 300
        from math import log

        tst = dict(
            status="review",
            scope="unimolecular_harmonic",
            transmission_coefficient=1,
            mode_direction_verified=True,
            direction=direction,
        )
        for side in ("forward", "reverse"):
            log_rate = (
                log(thermal / Planck)
                - harmonic[side]["harmonic_free_energy_barrier_ev"] * electron_volt / thermal
            )
            tst[side + "_log_s_inv"] = log_rate
            tst[side + "_s_inv"] = exp(log_rate)
        report["endpoint_comparison"]["tst"] = tst
        passed = call_mcp_tool(process, call, request, 4)
        assert passed["status"] == "ok", passed
        rate = passed["required_followups"][0]["rates"][-1]
        assert rate["neb_evidence"]["downhill_relaxations_verified"]
        assert rate["forward_s_inv"] / rate["reverse_s_inv"] == pytest.approx(
            exp(-0.2 * electron_volt / thermal)
        )
        for binding, field, invalid_value in (
            (harmonic, "temperature_k", 350),
            (data["steps"][-1]["neb"], "reference_state", "different-standard-state"),
        ):
            old = binding.get(field)
            binding[field] = invalid_value
            result = call_mcp_tool(process, call, request)
            assert result["status"] == "BLOCK", result
            if old is None:
                del binding[field]
            else:
                binding[field] = old
        segments = direction["downhill"]["reverse"]["segments"]
        segments[0]["outcar_sha256"] = "a" * 64
        assert call_mcp_tool(process, call, request, 5)["caveats"] == [
            "neb_downhill_receipt_source_mismatch"
        ]
        segments[0]["outcar_sha256"] = "b" * 64
        report["endpoint_comparison"]["constant_potential_barrier"] = True
        assert call_mcp_tool(process, call, request, 6)["caveats"] == [
            "neb_context_or_direction_mismatch"
        ]
        report["endpoint_comparison"]["constant_potential_barrier"] = False
        assert call_mcp_tool(process, call, request, 7) == passed
        simple = competition.__wrapped__()
        grid = simple["potential_response"] = dict(
            model="linear_grand_free_energy_interpolation",
            potential_v=0.2,
            reference_potential_v=0,
            potential_scale="SHE",
            temperature_k=300,
            method_profile="test",
            reference_state="fixture-1bar",
            points=[
                dict(
                    potential_v=potential,
                    evidence="synthetic grand-energy array",
                    surface_ev=dict.fromkeys(simple["initial"], 0.0),
                    transition_ev={
                        step["ts"]: step["forward_barrier_ev"] for step in simple["steps"]
                    },
                )
                for potential in (0.0, 0.5)
            ],
        )
        constant = skill_example("chem-reaction-kinetics", call, case="require-constant-potential")
        grid.update(constant["task"]["handoff"]["potential_response"])
        request["task"]["handoff"] = dict(simple, model="open")
        assert call_mcp_tool(process, call, request, 8)["caveats"] == [
            "caller_potential_grid_has_no_verified_constant_potential_evidence"
        ]
        grid.pop("require_verified_constant_potential")
        exploratory = call_mcp_tool(process, call, request, 9)["required_followups"][0]
        assert exploratory["potential_response"]["constant_potential_verified"] is False
    finally:
        process.terminate()
        process.communicate(timeout=10)


@pytest.mark.parametrize(
    "key", ["thermal", "blocked", "closure", "reference", "temperature", "missing"]
)
def test_bad_neb(key):
    r = receipt()
    data = network(r)
    if key == "thermal":
        r["harmonic_barriers"]["forward"]["harmonic_free_energy_barrier_ev"] = 0.8
    elif key == "blocked":
        r["endpoint_comparison"]["status"] = "blocked"
    elif key == "closure":
        data["species"]["H_bridge"]["g_ev"] = 0.3
    elif key == "reference":
        data["steps"][-1]["neb"]["reference_state"] = "other"
    elif key == "temperature":
        r["harmonic_barriers"]["temperature_k"] = 350.0
    else:
        del r["harmonic_barriers"]
    assert plan(data, "microkinetics")["status"] == "BLOCK"
