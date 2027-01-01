"""Exercise QE occupation evidence at the manifest and standalone-label boundary."""

import pytest
from chem_compute_ml.mlp_aimd import AimdFrameBinding, feedback_report, import_aimd_labels
from chem_compute_ml.mlp_fitting_data import MlpError
from packages.chem_compute_ml.tests.test_mlp_workflow import STATE, _label, _manifest


def test_qe_aimd_import_pins_input_width_through_partial_feedback():
    plan = _manifest([2.56, 2.57])
    labels = []
    bindings = {}
    for i, frame in enumerate(plan["frames"]):
        frame.update(parent_id="pair", trajectory_id="s1", electronic_state=STATE)
        bindings[frame["frame_id"]] = AimdFrameBinding(
            frame_id=frame["frame_id"], parent_id="pair", trajectory_id="s1",
            split="train", electronic_state=STATE,
        )
        labels.append(dict(
            _label(frame, i), force_source="qe_pwscf",
            qe_smearing=dict(
                input_kind="gaussian", input_degauss_ry=.02, check="compatible_at_printed_precision",
                stdout=dict(kind="gaussian", width_ry="0.0200"),
            ),
        ))

    def ingest(*items, previous=None, **fields):
        report = feedback_report(
            plan, items, method_ref=items[0]["method_ref"], energy_kind=items[0]["energy_kind"],
        )
        return import_aimd_labels(
            report | fields, [bindings[item["frame_id"]] for item in items],
            energy_reference="pbe-ref", expected_manifest=plan, previous=previous,
        )

    a, b = labels
    contract = dict(kind="gaussian", degauss_ry=.02)
    prior = ingest(a, qe_smearing_contract=contract)
    assert prior["status"] == "partial" and prior["qe_smearing_contract"] == contract
    complete = ingest(b, previous=prior)
    assert complete["status"] == "ok"
    for frame in complete["frames"]:
        assert frame["source"]["energy_kind"] == "free_energy"
        assert frame["source"]["qe_smearing_contract"] == contract
    with pytest.raises(MlpError, match="aimd_qe_smearing_mismatch"):
        ingest(a, mlp_lineage=dict(qe_smearing_contract=dict(contract, degauss_ry=.04)))

    # Same printed width, distinct actual declarations. Neither can be inferred from the other.
    b["qe_smearing"]["input_degauss_ry"] = .02004
    with pytest.raises(MlpError, match="aimd_qe_smearing_mismatch"):
        ingest(a, b)
    with pytest.raises(MlpError, match="aimd_qe_smearing_mismatch"):
        ingest(b, previous=prior)
    # A copied compatibility marker must not excuse a contradiction in a standalone label.
    b["qe_smearing"]["input_degauss_ry"] = .04
    with pytest.raises(MlpError, match="aimd_qe_smearing_mismatch"):
        ingest(b)
    b.pop("qe_smearing")
    with pytest.raises(MlpError, match="aimd_qe_smearing_unverified"):
        ingest(b)
    prior.pop("qe_smearing_contract")
    prior["frames"][0]["source"].pop("qe_smearing_contract")
    b["qe_smearing"] = a["qe_smearing"]
    with pytest.raises(MlpError, match="aimd_qe_smearing_unverified"):
        ingest(b, previous=prior)
