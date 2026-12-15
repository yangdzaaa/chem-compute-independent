import pytest
from test_campaign_handoffs import plan
from test_open_kinetics import competition


def network(report):
    data = competition.__wrapped__()
    for s in [*data["species"].values(), *data["steps"]]:
        s["method_profile"] = report["method_profile"]["profile_id"]
    for name in ("CO", "CO*"):
        data["species"][name]["formula"] = "H"
    data["species"]["H2site"] = dict(data["species"]["CO*"], g_ev=0.2)
    data["initial"]["H2site"] = 0.0
    step = dict(data["steps"][0], reactants={"CO*": 1}, products={"H2site": 1}, ts="diffusion")
    del step["forward_barrier_ev"]
    step["neb"] = dict(
        report=report,
        method_version="1",
        reference_state="fixture-1bar",
        tolerance_ev=1e-5,
        initial="CO*",
        final="H2site",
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


def test_neb():
    data = network(receipt())
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out
    step = out["required_followups"][0]["rates"][-1]
    assert step["forward_barrier_ev"] == pytest.approx(0.83)
    assert step["reverse_barrier_ev"] == pytest.approx(0.63)
    assert step["neb_evidence"]["status"] == "review"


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
        data["species"]["H2site"]["g_ev"] = 0.3
    elif key == "reference":
        data["steps"][-1]["neb"]["reference_state"] = "other"
    elif key == "temperature":
        r["harmonic_barriers"]["temperature_k"] = 350.0
    else:
        del r["harmonic_barriers"]
    assert plan(data, "microkinetics")["status"] == "BLOCK"
