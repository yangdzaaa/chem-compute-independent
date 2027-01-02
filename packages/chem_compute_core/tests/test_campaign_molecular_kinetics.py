import pytest
from scipy.constants import Avogadro, physical_constants
from test_campaign_handoffs import plan


def model():
    kj = physical_constants["Hartree energy"][0] * Avogadro / 1000
    values = {"A": -10.0, "B": -10.01, "TS": -9.97}
    conformers = [
        dict(
            species=k,
            status="used",
            sha256=str(i) * 64,
            segment_index=0,
            state=[0, 1],
            degeneracy=1,
            electronic_hartree=g,
            thermal_correction_hartree=0.0,
            printed_g_hartree=g,
            standard_shift_hartree=0.0,
            qh_shift_hartree=0.0,
            bsse_hartree=0.0,
            g_hartree=g,
            imaginary_cm1=[-100] if k == "TS" else [],
        )
        for i, (k, g) in enumerate(values.items())
    ]
    conformers[-1]["irc"] = dict(
        status="matched",
        records={
            k: dict(sha256=str(i) * 64, segment={"segment_index": 0})
            for i, k in enumerate(("reactant", "product"))
        },
    )
    return dict(
        initial={"A": 1.0, "B": 0.0},
        time_s=0.1,
        molecular=dict(
            status="complete",
            schema_version="molecular.reaction.v1",
            engine="orca",
            analysis_id="case",
            conditions=dict(
                temperature_k=300.0,
                target="1atm",
                reference="1atm",
                environment="gas",
                method="HF",
                basis="fixture",
            ),
            ensembles={
                k: dict(status="complete", used=1, requested=1, g_hartree=g)
                for k, g in values.items()
            },
            conformers=conformers,
            reactions=[
                dict(
                    status="complete",
                    reactants={"A": 1},
                    products={"B": 1},
                    ts="TS",
                    forward_barrier_kj_mol=0.03 * kj,
                    reverse_barrier_kj_mol=0.04 * kj,
                    delta_g_kj_mol=-0.01 * kj,
                )
            ],
        ),
    )


def test_molecular():
    data = model()
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out
    result = out["required_followups"][0]
    assert result["rates"][0]["forward_barrier_ev"] == pytest.approx(0.81634159)
    assert sum(result["fractions"].values()) == pytest.approx(1)
    data["molecular"]["reactions"][0]["reverse_barrier_kj_mol"] += 1
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_router_receipt():
    data = model()
    data["molecular"] = dict(result=data["molecular"], status="ok")
    assert plan(data, "microkinetics")["status"] == "ok"
    data["molecular"]["status"] = "partial"
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_rate_receipt_carries_log_pins_without_reopening_sources():
    data = model()
    report = data["molecular"]
    original = plan(data, "microkinetics")["required_followups"][0]
    report["reader"] = "synthetic"
    for row in report["conformers"]:
        row.update(path=row["species"] + ".out", observed_temperature_k=300, observed_pressure_atm=1)
    records = report["conformers"][-1]["irc"]["records"]
    records["reactant"]["path"] = "A.out"
    records["product"]["path"] = "B.out"
    records["forward"] = dict(path="forward.out", sha256="3"*64, segment=dict(segment_index=1))
    records["reverse"] = dict(path="reverse.out", sha256="4"*64, segment=dict(segment_index=0))
    result = plan(data, "microkinetics")["required_followups"][0]
    review = result.pop("source_review")
    assert result == original and review["current_files"] == "not_checked"
    assert len(review["sources"]) == 5
    assert dict(path="forward.out", engine="orca", expected_sha256="3"*64, level="FINAL",
                segment_index=1) in review["sources"]
